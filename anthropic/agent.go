// Package anthropic adapts Anthropic's Messages API as a fugue.Agent.
package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"slices"
	"strings"
	"time"

	sdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/inancsege/fugue"
)

// ErrRefusal is wrapped by the error an agent returns when the model declines a
// request (stop reason "refusal"). It is an error rather than an empty reply so
// that a pipeline stops instead of handing nothing to its next stage.
var ErrRefusal = errors.New("anthropic: the model refused the request")

const (
	defaultMaxTokens = 16000
	defaultMaxSteps  = 8
	defaultHandoff   = "Continue from the conversation above, following your instructions."
	drainTimeout     = 100 * time.Millisecond
)

// New returns a fugue.Agent that calls Anthropic's Messages API.
//
// model is the Anthropic model identifier, e.g. "claude-sonnet-4-6".
// At minimum, one of WithAPIKey or the ANTHROPIC_API_KEY environment
// variable must provide credentials.
//
// The agent is safe for concurrent use. The stop reason of each reply is in
// its Message.Name: anything but "end_turn", "stop_sequence" or "tool_use"
// means the reply is incomplete.
//
// New("") panics — an empty model is a programming bug.
func New(model string, opts ...Option) fugue.Agent {
	if model == "" {
		panic("anthropic: New() requires a non-empty model")
	}
	cfg := config{
		maxTokens: defaultMaxTokens,
		handoff:   defaultHandoff,
	}
	for _, opt := range opts {
		opt(&cfg)
	}
	if cfg.maxSteps <= 0 {
		cfg.maxSteps = defaultMaxSteps
	}
	if cfg.client == nil {
		var clientOpts []option.RequestOption
		if cfg.apiKey != "" {
			clientOpts = append(clientOpts, option.WithAPIKey(cfg.apiKey))
		}
		c := sdk.NewClient(clientOpts...)
		cfg.client = &c
	}
	a := &agent{model: model, cfg: cfg}
	if _, err := a.toolParams(); err != nil {
		panic("anthropic.New: " + err.Error())
	}
	return a
}

// Option configures an agent at construction.
type Option func(*config)

type config struct {
	apiKey       string
	systemPrompt string
	maxTokens    int
	temperature  *float64
	client       *sdk.Client
	tools        []fugue.ToolDef
	toolByName   map[string]fugue.ToolDef
	maxSteps     int
	handoff      string
	params       []func(*sdk.MessageNewParams)
	onResponse   func(context.Context, *sdk.Message)
}

// WithAPIKey sets the API key. Overrides ANTHROPIC_API_KEY from the environment.
func WithAPIKey(key string) Option { return func(c *config) { c.apiKey = key } }

// WithSystemPrompt sets the system prompt. Overrides any leading RoleSystem
// messages in the input (which would otherwise be concatenated into the system
// parameter).
func WithSystemPrompt(prompt string) Option {
	return func(c *config) { c.systemPrompt = prompt }
}

// WithMaxTokens sets the maximum tokens to generate per model turn, thinking
// included. Defaults to 16000. The SDK refuses values above about 21000 in
// Invoke (8192 for Claude Opus 4 and dated Opus 4.1 models), because such a
// reply could outlast an HTTP request; use Stream, or set a request timeout on
// a client passed to WithClient.
func WithMaxTokens(n int) Option { return func(c *config) { c.maxTokens = n } }

// WithTemperature sets the sampling temperature. Unset uses the API default.
// Models from Claude Opus 4.7 on reject it.
func WithTemperature(t float64) Option { return func(c *config) { c.temperature = &t } }

// WithClient injects a custom *anthropic.Client — for tests, timeouts, retry
// limits or custom transports. The client's own credentials are used, so
// WithAPIKey then has no effect.
func WithClient(client *sdk.Client) Option { return func(c *config) { c.client = client } }

// WithHandoffPrompt sets the user message sent after a conversation that ends
// with an assistant message, which is what every stage of a fugue.Sequential
// after the first receives. Current models reject such a conversation; older
// ones would carry on writing the previous stage's reply instead of answering
// it. The message goes to the API only and never appears in the transcript.
//
// The empty string sends the conversation as it is, which is what prefilling a
// reply takes on the older models that allow it.
func WithHandoffPrompt(prompt string) Option { return func(c *config) { c.handoff = prompt } }

// WithParams adjusts the request after the agent has built it, for API features
// without an option of their own: thinking, effort, prompt caching, tool
// choice. It may be given more than once. adjust runs once per Invoke or
// Stream, concurrently if the agent is used concurrently, and its changes hold
// for every turn of a tool loop. The exception is a tool choice that forces a
// call: it holds for the first turn, since the model could never answer
// otherwise.
//
// Features that add new kinds of block to the reply, such as server tools, are
// not supported: the agent returns an error for a block it cannot represent.
func WithParams(adjust func(*sdk.MessageNewParams)) Option {
	return func(c *config) { c.params = append(c.params, adjust) }
}

// WithOnResponse registers a function called with each complete API response,
// refusals included, for recording token usage, response IDs and stop details.
// A tool loop makes one call per turn. It must be safe for concurrent use if
// the agent is, and must not modify the response. A stream abandoned by its
// consumer is not reported.
func WithOnResponse(fn func(ctx context.Context, resp *sdk.Message)) Option {
	return func(c *config) { c.onResponse = fn }
}

type agent struct {
	model string
	cfg   config
}

// Invoke runs the model, and any registered tools it calls, until it answers.
// It returns every message produced on the way. When a later step fails, the
// messages produced before it are returned along with the error.
func (a *agent) Invoke(ctx context.Context, in []fugue.Message) ([]fugue.Message, error) {
	params, err := a.buildParams(in)
	if err != nil {
		return nil, err
	}
	var produced []fugue.Message
	for range a.cfg.maxSteps {
		resp, err := a.cfg.client.Messages.New(ctx, params)
		if err != nil {
			return produced, err
		}
		turn, err := a.finishTurn(ctx, resp)
		if err != nil {
			return produced, err
		}
		produced = append(produced, turn)
		if !a.mustRunTools(turn) {
			return produced, nil
		}
		results, err := a.runTools(ctx, turn.ToolCalls)
		if err != nil {
			return produced, err
		}
		produced = append(produced, results...)
		if err := continueWith(&params, resp, results); err != nil {
			return produced, err
		}
	}
	return produced, &fugue.ToolLoopError{Steps: a.cfg.maxSteps}
}

// Stream is Invoke with a frame per server event. Each frame's Delta holds
// every message produced so far, across tool turns; only the last frame of the
// last turn has Done=true. Nothing is emitted while tools run.
//
// Until a turn is complete, the Arguments of its ToolCalls may be cut-off JSON.
func (a *agent) Stream(ctx context.Context, in []fugue.Message) iter.Seq2[fugue.Event[[]fugue.Message], error] {
	return func(yield func(fugue.Event[[]fugue.Message], error) bool) {
		fail := func(err error) { yield(fugue.Event[[]fugue.Message]{}, err) }

		params, err := a.buildParams(in)
		if err != nil {
			fail(err)
			return
		}
		var produced []fugue.Message
		for range a.cfg.maxSteps {
			resp, err := a.streamTurn(ctx, params, func(partial fugue.Message) bool {
				return yield(fugue.Event[[]fugue.Message]{Delta: append(slices.Clip(produced), partial)}, nil)
			})
			if errors.Is(err, errConsumerStopped) {
				return
			}
			if err != nil {
				fail(err)
				return
			}
			turn, err := a.finishTurn(ctx, resp)
			if err != nil {
				fail(err)
				return
			}
			produced = append(slices.Clip(produced), turn)
			done := !a.mustRunTools(turn)
			if !yield(fugue.Event[[]fugue.Message]{Delta: produced, Done: done}, nil) || done {
				return
			}
			results, err := a.runTools(ctx, turn.ToolCalls)
			if err != nil {
				fail(err)
				return
			}
			produced = append(slices.Clip(produced), results...)
			if err := continueWith(&params, resp, results); err != nil {
				fail(err)
				return
			}
		}
		fail(&fugue.ToolLoopError{Steps: a.cfg.maxSteps})
	}
}

// errConsumerStopped reports that emit returned false. It never leaves the
// package.
var errConsumerStopped = errors.New("anthropic: consumer stopped")

// streamTurn streams one model turn, passing emit each partial message, and
// returns the complete response.
func (a *agent) streamTurn(ctx context.Context, params sdk.MessageNewParams, emit func(fugue.Message) bool) (*sdk.Message, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stream := a.cfg.client.Messages.NewStreaming(ctx, params)
	defer stream.Close()

	var resp sdk.Message
	for stream.Next() {
		event := stream.Current()
		// At the end of a tool call that was cut off, the SDK fails to re-encode
		// it. The stop reason is still to come, so leave this to finishTurn.
		if err := resp.Accumulate(event); err != nil && !(strings.HasSuffix(event.Type, "_stop") && hasCutToolCall(&resp)) {
			return nil, err
		}
		switch event.Type {
		case "message_stop":
			// Complete, whatever the connection does next. HTTP/1.1 reuses it only
			// if the body is read to its end, so do that, but don't wait long. (To
			// Close here instead would race with the deferred one.)
			defer time.AfterFunc(drainTimeout, cancel).Stop()
			stream.Next()
			return &resp, nil // the caller emits it
		case "message_delta":
			resp.StopDetails = event.Delta.StopDetails // Accumulate leaves this out
		}
		partial, err := fromAPIResponse(&resp)
		if err != nil {
			return nil, err
		}
		if !emit(partial) {
			return nil, errConsumerStopped
		}
	}
	if err := stream.Err(); err != nil {
		return nil, err
	}
	return nil, fmt.Errorf("anthropic: stream ended before the message was complete: %w", io.ErrUnexpectedEOF)
}

// hasCutToolCall reports whether resp has a tool call whose arguments stop
// short of being JSON.
func hasCutToolCall(resp *sdk.Message) bool {
	return slices.ContainsFunc(resp.Content, func(b sdk.ContentBlockUnion) bool {
		return b.Type == "tool_use" && !json.Valid(b.Input)
	})
}

// finishTurn reports a complete response to the hook and translates it,
// refusing the ones that must not be acted on.
func (a *agent) finishTurn(ctx context.Context, resp *sdk.Message) (fugue.Message, error) {
	if a.cfg.onResponse != nil {
		a.cfg.onResponse(ctx, resp)
	}
	if resp.StopReason == sdk.StopReasonRefusal {
		return fugue.Message{}, fmt.Errorf("%w (category %q): %s", ErrRefusal, resp.StopDetails.Category, resp.StopDetails.Explanation)
	}
	turn, err := fromAPIResponse(resp)
	if err != nil {
		return fugue.Message{}, err
	}
	// Any other stop reason (max_tokens above all) means the model was cut off,
	// and the arguments it had written so far may be truncated.
	if len(turn.ToolCalls) > 0 && (resp.StopReason != sdk.StopReasonToolUse || hasCutToolCall(resp)) {
		return fugue.Message{}, fmt.Errorf("anthropic: the model stopped with %q before its tool calls were complete", resp.StopReason)
	}
	return turn, nil
}

// mustRunTools reports whether turn calls tools that are this agent's to run.
// Without registered tools, tool calls are the caller's business.
func (a *agent) mustRunTools(turn fugue.Message) bool {
	return len(a.cfg.tools) > 0 && len(turn.ToolCalls) > 0
}

// continueWith adds a finished tool turn to the request. The model's turn goes
// back as it arrived, because the API needs its signed thinking blocks and
// fugue.Message cannot carry them. Only blank text is left out: the model may
// write it, but the API rejects it.
func continueWith(params *sdk.MessageNewParams, resp *sdk.Message, results []fugue.Message) error {
	messages, err := toAPIMessages(results)
	if err != nil {
		return err
	}
	turn := resp.ToParam()
	turn.Content = slices.DeleteFunc(turn.Content, func(b sdk.ContentBlockParamUnion) bool {
		return b.OfText != nil && strings.TrimSpace(b.OfText.Text) == ""
	})
	params.Messages = append(append(params.Messages, turn), messages...)

	if choice := params.ToolChoice; choice.OfAny != nil || choice.OfTool != nil {
		auto := &sdk.ToolChoiceAutoParam{}
		if single := choice.GetDisableParallelToolUse(); single != nil {
			auto.DisableParallelToolUse = sdk.Bool(*single)
		}
		params.ToolChoice = sdk.ToolChoiceUnionParam{OfAuto: auto}
	}
	return nil
}

// toolParams translates the registered tools. Each request gets its own,
// because a WithParams func may edit them.
func (a *agent) toolParams() ([]sdk.ToolUnionParam, error) {
	var out []sdk.ToolUnionParam
	for _, t := range a.cfg.tools {
		param, err := toolDefToSDKToolUnion(t)
		if err != nil {
			return nil, err
		}
		out = append(out, param)
	}
	return out, nil
}

// buildParams assembles the request for the first turn.
func (a *agent) buildParams(in []fugue.Message) (sdk.MessageNewParams, error) {
	system, body, err := splitSystem(in, a.cfg.systemPrompt)
	if err != nil {
		return sdk.MessageNewParams{}, err
	}
	apiMessages, err := toAPIMessages(body)
	if err != nil {
		return sdk.MessageNewParams{}, err
	}
	if a.cfg.handoff != "" && awaitsHandoff(apiMessages) {
		apiMessages = append(apiMessages, sdk.NewUserMessage(sdk.NewTextBlock(a.cfg.handoff)))
	}
	tools, err := a.toolParams()
	if err != nil {
		return sdk.MessageNewParams{}, err
	}
	params := sdk.MessageNewParams{
		Model:     sdk.Model(a.model),
		MaxTokens: int64(a.cfg.maxTokens),
		Messages:  apiMessages,
		Tools:     tools,
	}
	if system != "" {
		params.System = []sdk.TextBlockParam{{Text: system}}
	}
	if a.cfg.temperature != nil {
		params.Temperature = sdk.Float(*a.cfg.temperature)
	}
	for _, adjust := range a.cfg.params {
		adjust(&params)
	}
	params.Tools, err = fixSchemas(params.Tools)
	return params, err
}
