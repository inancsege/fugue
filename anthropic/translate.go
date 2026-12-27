package anthropic

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	sdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/packages/param"
	"github.com/inancsege/fugue"
)

// splitSystem extracts the system prompt from the input messages and returns
// the body messages stripped of any leading RoleSystem entries.
//
// Resolution: optionPrompt wins if non-empty; otherwise consecutive leading
// RoleSystem messages are concatenated with newlines. A RoleSystem message
// that appears after any non-system message returns an error — Anthropic's
// API does not support mid-conversation system messages.
func splitSystem(in []fugue.Message, optionPrompt string) (system string, body []fugue.Message, err error) {
	body = in
	var leading []string
	for i, m := range in {
		if m.Role == fugue.RoleSystem {
			leading = append(leading, partsToText(m.Content))
			continue
		}
		body = in[i:]
		break
	}
	if len(leading) == len(in) {
		body = nil
	}

	for _, m := range body {
		if m.Role == fugue.RoleSystem {
			return "", nil, errors.New("anthropic: RoleSystem must lead the conversation; the API only supports a top-level system parameter")
		}
	}

	if optionPrompt != "" {
		return optionPrompt, body, nil
	}
	return strings.Join(leading, "\n"), body, nil
}

// partsToText extracts only Text parts from a message's content, joined with
// no separator. Used by splitSystem since system prompts are plain strings.
func partsToText(parts []fugue.Part) string {
	var b strings.Builder
	for _, p := range parts {
		if t, ok := p.(fugue.Text); ok {
			b.WriteString(t.Text)
		}
	}
	return b.String()
}

// toAPIMessages translates a fugue conversation body (post-splitSystem) into
// Anthropic MessageParams. Returns an error for empty input. Consecutive
// RoleTool messages collapse into a single user-role message containing
// multiple tool_result blocks (Anthropic's required shape).
func toAPIMessages(in []fugue.Message) ([]sdk.MessageParam, error) {
	out := make([]sdk.MessageParam, 0, len(in))
	i := 0
	for i < len(in) {
		m := in[i]
		switch m.Role {
		case fugue.RoleUser:
			blocks, err := contentToBlocks(m.Content, m.ToolCalls)
			if err != nil {
				return nil, err
			}
			if len(blocks) == 0 {
				return nil, errors.New("anthropic: user message has no content")
			}
			out = append(out, sdk.NewUserMessage(blocks...))
			i++
		case fugue.RoleAssistant:
			blocks, err := contentToBlocks(m.Content, m.ToolCalls)
			if err != nil {
				return nil, err
			}
			// A turn of nothing but reasoning has nothing the API would accept.
			if len(blocks) > 0 {
				out = append(out, sdk.NewAssistantMessage(blocks...))
			}
			i++
		case fugue.RoleTool:
			var blocks []sdk.ContentBlockParamUnion
			for i < len(in) && in[i].Role == fugue.RoleTool {
				tm := in[i]
				if tm.ToolCallID == "" {
					return nil, errors.New("anthropic: RoleTool message requires ToolCallID")
				}
				block, err := toolResultBlock(tm)
				if err != nil {
					return nil, err
				}
				blocks = append(blocks, block)
				i++
			}
			out = append(out, sdk.NewUserMessage(blocks...))
		case fugue.RoleSystem:
			return nil, errors.New("anthropic: RoleSystem must be handled by splitSystem")
		default:
			return nil, fmt.Errorf("anthropic: unknown role %v", m.Role)
		}
	}
	if len(out) == 0 {
		return nil, errors.New("anthropic: at least one non-system message with content is required")
	}
	return out, nil
}

// awaitsHandoff reports whether messages end with an assistant turn that needs
// no tool results, so that the next turn is the user's.
func awaitsHandoff(messages []sdk.MessageParam) bool {
	if len(messages) == 0 {
		return false
	}
	last := messages[len(messages)-1]
	return last.Role == sdk.MessageParamRoleAssistant &&
		!slices.ContainsFunc(last.Content, func(b sdk.ContentBlockParamUnion) bool { return b.OfToolUse != nil })
}

// toolResultBlock translates a RoleTool message. An empty result is sent
// without content, since the API rejects blank text; a failure must say
// something.
func toolResultBlock(m fugue.Message) (sdk.ContentBlockParamUnion, error) {
	content, err := contentToBlocks(m.Content, nil)
	if err != nil {
		return sdk.ContentBlockParamUnion{}, err
	}
	if len(content) == 0 && m.IsError {
		content = append(content, sdk.NewTextBlock("the tool failed without a message"))
	}
	result := sdk.ToolResultBlockParam{ToolUseID: m.ToolCallID, IsError: sdk.Bool(m.IsError)}
	for _, b := range content {
		result.Content = append(result.Content, sdk.ToolResultBlockParamContentUnion{OfText: b.OfText, OfImage: b.OfImage})
	}
	return sdk.ContentBlockParamUnion{OfToolResult: &result}, nil
}

// contentToBlocks translates fugue Parts (plus any ToolCalls) into Anthropic
// content blocks. Blank text is dropped because the API rejects it. Reasoning
// parts are dropped too: Anthropic's thinking blocks are signed for the model
// and conversation that produced them, so they cannot be sent on to another
// agent. Within one agent's tool loop they are replayed; see continueWith.
func contentToBlocks(parts []fugue.Part, calls []fugue.ToolCall) ([]sdk.ContentBlockParamUnion, error) {
	out := make([]sdk.ContentBlockParamUnion, 0, len(parts)+len(calls))
	for _, p := range parts {
		switch v := p.(type) {
		case fugue.Text:
			if strings.TrimSpace(v.Text) != "" {
				out = append(out, sdk.NewTextBlock(v.Text))
			}
		case fugue.Reasoning:
			continue
		case fugue.Image:
			block, err := imageBlock(v)
			if err != nil {
				return nil, err
			}
			out = append(out, block)
		default:
			return nil, fmt.Errorf("anthropic: unknown Part type %T", p)
		}
	}
	for _, tc := range calls {
		// SDK's NewToolUseBlock wraps Input as `any` — pass json.RawMessage
		// through; it implements MarshalJSON, so the SDK encodes it verbatim.
		args := tc.Arguments
		if len(args) == 0 {
			args = json.RawMessage(`{}`) // the API requires an object
		}
		out = append(out, sdk.NewToolUseBlock(tc.ID, args, tc.Name))
	}
	return out, nil
}

// imageBlock translates a fugue.Image into an Anthropic image content block.
// Per spec: Data wins over URL when both are set.
func imageBlock(img fugue.Image) (sdk.ContentBlockParamUnion, error) {
	switch {
	case len(img.Data) > 0:
		if img.MIMEType == "" {
			return sdk.ContentBlockParamUnion{}, errors.New("anthropic: Image with Data requires non-empty MIMEType")
		}
		return sdk.NewImageBlockBase64(img.MIMEType, base64.StdEncoding.EncodeToString(img.Data)), nil
	case img.URL != "":
		return sdk.NewImageBlock(sdk.URLImageSourceParam{URL: img.URL}), nil
	default:
		return sdk.ContentBlockParamUnion{}, errors.New("anthropic: Image requires Data or URL")
	}
}

// fromAPIResponse translates an Anthropic Messages API response into a single
// assistant fugue.Message. Text blocks become Text parts, thinking blocks
// become Reasoning parts, tool_use blocks become ToolCalls. The stop_reason
// is exposed via Message.Name. No slice in it has spare capacity, so whoever
// appends to one gets a copy.
func fromAPIResponse(resp *sdk.Message) (fugue.Message, error) {
	out := fugue.Message{Role: fugue.RoleAssistant}
	for _, block := range resp.Content {
		switch block.Type {
		case "text":
			out.Content = append(out.Content, fugue.Text{Text: block.Text})
		case "thinking":
			out.Content = append(out.Content, fugue.Reasoning{Text: block.Thinking})
		case "tool_use":
			out.ToolCalls = append(out.ToolCalls, fugue.ToolCall{
				ID:        block.ID,
				Name:      block.Name,
				Arguments: slices.Clip(block.Input),
			})
		case "redacted_thinking":
			// Drop silently — caller cannot meaningfully use redacted content.
			continue
		default:
			return fugue.Message{}, fmt.Errorf("anthropic: unsupported response block type %q", block.Type)
		}
	}
	out.Content, out.ToolCalls = slices.Clip(out.Content), slices.Clip(out.ToolCalls)
	out.Name = string(resp.StopReason)
	return out, nil
}

// toolDefToSDKToolUnion translates a fugue.ToolDef into an Anthropic
// ToolUnionParam (variant: OfTool). The SDK has typed fields for the schema's
// properties and required; every other keyword ($defs, additionalProperties,
// ...) travels in its ExtraFields.
//
// An invalid schema (cannot parse as a JSON object, or properties not an
// object) returns an error. Callers (the anthropic agent constructor) should
// panic on this — it indicates a buggy RawTool schema, not a runtime
// condition.
func toolDefToSDKToolUnion(td fugue.ToolDef) (sdk.ToolUnionParam, error) {
	schema := td.Schema()
	if len(schema) == 0 {
		// No schema (e.g., RawTool called with nil schema) — emit empty
		// object schema so the API accepts it.
		schema = json.RawMessage(`{"type":"object"}`)
	}
	var keywords map[string]json.RawMessage
	if err := json.Unmarshal(schema, &keywords); err != nil {
		return sdk.ToolUnionParam{}, fmt.Errorf("anthropic: tool %q has invalid JSON schema: %w", td.Name(), err)
	}
	input := sdk.ToolInputSchemaParam{ExtraFields: map[string]any{}}
	for keyword, value := range keywords {
		switch keyword {
		case "type": // always "object", which the SDK fills in
		case "properties":
			var props map[string]json.RawMessage
			if err := json.Unmarshal(value, &props); err != nil {
				return sdk.ToolUnionParam{}, fmt.Errorf("anthropic: tool %q properties must be a JSON object: %w", td.Name(), err)
			}
			input.Properties = props
		case "required":
			if err := json.Unmarshal(value, &input.Required); err != nil {
				return sdk.ToolUnionParam{}, fmt.Errorf("anthropic: tool %q required must be a list of names: %w", td.Name(), err)
			}
		default:
			input.ExtraFields[keyword] = value
		}
	}
	tool := sdk.ToolParam{Name: td.Name(), InputSchema: input}
	if td.Description() != "" {
		tool.Description = sdk.String(td.Description())
	}
	return sdk.ToolUnionParam{OfTool: &tool}, nil
}

// fixSchemas returns tools with their schemas' keywords in a fixed order. The
// SDK would shuffle the ones it has no field for, and tools whose bytes change
// miss the prompt cache. The given tools are left alone, since a WithParams func
// may share them between calls.
func fixSchemas(tools []sdk.ToolUnionParam) ([]sdk.ToolUnionParam, error) {
	out := slices.Clone(tools)
	for i, t := range out {
		if t.OfTool == nil {
			continue
		}
		raw, err := json.Marshal(t.OfTool.InputSchema)
		if err != nil {
			return nil, fmt.Errorf("anthropic: tool %q schema: %w", t.OfTool.Name, err)
		}
		var schema map[string]json.RawMessage // encoded with its keys sorted
		if err := json.Unmarshal(raw, &schema); err != nil {
			return nil, fmt.Errorf("anthropic: tool %q schema: %w", t.OfTool.Name, err)
		}
		tool := *t.OfTool
		tool.InputSchema = param.Override[sdk.ToolInputSchemaParam](schema)
		out[i].OfTool = &tool
	}
	return out, nil
}
