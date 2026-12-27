package fugue

import (
	"bytes"
	"encoding/json"
	"fmt"
)

// Role identifies the speaker of a [Message].
type Role uint8

const (
	RoleUser Role = iota + 1
	RoleAssistant
	RoleSystem
	RoleTool
)

func (r Role) String() string {
	switch r {
	case RoleUser:
		return "user"
	case RoleAssistant:
		return "assistant"
	case RoleSystem:
		return "system"
	case RoleTool:
		return "tool"
	default:
		return "unknown"
	}
}

// MarshalText gives the role's name, so that JSON has "user" and not a number.
func (r Role) MarshalText() ([]byte, error) {
	if r < RoleUser || r > RoleTool {
		return nil, fmt.Errorf("fugue: cannot encode unknown role %d", uint8(r))
	}
	return []byte(r.String()), nil
}

// UnmarshalText reads a role's name.
func (r *Role) UnmarshalText(name []byte) error {
	for known := RoleUser; known <= RoleTool; known++ {
		if known.String() == string(name) {
			*r = known
			return nil
		}
	}
	return fmt.Errorf("fugue: unknown role %q", name)
}

// Message is the unit of conversation between agents and providers.
//
// fugue uses a single struct with role discrimination — matching the dominant
// framework-layer pattern (Eino schema.Message, Genkit Go ai.Message). Multimodal
// content is modeled as a slice of [Part], a sealed interface, so provider adapters
// and renderers can switch exhaustively on content kind.
//
// A []Message can be stored with encoding/json and read back, so that a
// conversation can continue later. A Role or a kind of Part that is not known is
// an error then; a Message without a Role is not, but providers refuse it. As
// always with encoding/json, the Arguments of a ToolCall keep their meaning but
// not their spacing, and text that is not valid UTF-8 is repaired.
type Message struct {
	Role       Role       `json:"role,omitempty"`
	Content    Parts      `json:"content,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"` // set when Role == RoleTool
	Name       string     `json:"name,omitempty"`         // on a model's reply, the provider's stop reason (e.g. "end_turn", "max_tokens")
	IsError    bool       `json:"is_error,omitempty"`     // when Role == RoleTool, marks the tool_result as a failure
}

// Part is a sealed interface for message content blocks.
//
// New content kinds are added by implementing this interface. Provider adapters
// should switch exhaustively on the concrete type.
type Part interface {
	isPart()
}

// Text is a plain-text content block.
type Text struct {
	Text string
}

// Image is an image content block. Either Data (with MIMEType) or URL must
// be set. If both are set, Data wins — provider adapters base64-encode Data
// and ignore URL. Data without MIMEType is an error at translation time.
type Image struct {
	MIMEType string
	Data     []byte
	URL      string
}

// Reasoning is a model reasoning / chain-of-thought block.
//
// Surfaced separately from [Text] so adapters can choose to forward, hide, or
// persist it independently of the user-visible response.
type Reasoning struct {
	Text string
}

func (Text) isPart()      {}
func (Image) isPart()     {}
func (Reasoning) isPart() {}

// Parts is a []Part that survives encoding/json: each part is written with its
// kind in "type". A kind that this version does not know is an error.
type Parts []Part

type partJSON struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	MIMEType string `json:"mime_type,omitempty"`
	Data     []byte `json:"data,omitempty"`
	URL      string `json:"url,omitempty"`
}

// MarshalJSON implements [json.Marshaler].
func (ps Parts) MarshalJSON() ([]byte, error) {
	out := make([]partJSON, len(ps))
	for i, p := range ps {
		switch p := p.(type) {
		case Text:
			out[i] = partJSON{Type: "text", Text: p.Text}
		case Image:
			out[i] = partJSON{Type: "image", MIMEType: p.MIMEType, Data: p.Data, URL: p.URL}
		case Reasoning:
			out[i] = partJSON{Type: "reasoning", Text: p.Text}
		default:
			return nil, fmt.Errorf("fugue: cannot encode message content of type %T", p)
		}
	}
	return marshalPlain(out)
}

// marshalPlain is json.Marshal without its escaping for HTML, which writes < as
// \u003c. A model reads a tool's result as text, and would see just that in a
// piece of code.
func marshalPlain(v any) ([]byte, error) {
	var out bytes.Buffer
	enc := json.NewEncoder(&out)
	enc.SetEscapeHTML(false)
	err := enc.Encode(v)
	return bytes.TrimSuffix(out.Bytes(), []byte("\n")), err
}

// UnmarshalJSON implements [json.Unmarshaler].
func (ps *Parts) UnmarshalJSON(data []byte) error {
	var in []partJSON
	if err := json.Unmarshal(data, &in); err != nil {
		return err
	}
	var out Parts
	for _, p := range in {
		switch p.Type {
		case "text":
			out = append(out, Text{Text: p.Text})
		case "image":
			out = append(out, Image{MIMEType: p.MIMEType, Data: p.Data, URL: p.URL})
		case "reasoning":
			out = append(out, Reasoning{Text: p.Text})
		default:
			return fmt.Errorf("fugue: unknown message content type %q", p.Type)
		}
	}
	*ps = out
	return nil
}

// ToolCall is a request from an assistant to invoke a named tool with JSON arguments.
type ToolCall struct {
	ID        string          `json:"id"`
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments,omitempty"`
}
