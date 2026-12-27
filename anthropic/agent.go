// Package anthropic adapts Anthropic's Messages API as a fugue.Agent.
package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"net/http"
	"os"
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

// ErrIncomplete is wrapped by the error an agent returns when the model was cut
// off before it finished its reply, usually by WithMaxTokens (stop reason
// "max_tokens"). The messages returned with the error, or the last frame before
// it, end with the reply as far as it got, in case that is of use. Invoke leaves
// out a reply with tool calls, because their arguments may be cut off too.
var ErrIncomplete = errors.New("anthropic: the reply is incomplete")

const (
	defaultMaxTokens = 16000
	defaultMaxSteps  = 8
	defaultHandoff   = "Continue from the conversation above, following your instructions."
	drainTimeout     = 100 * time.Millisecond
)

// New returns a fugue.Agent that calls Anthropic's Messages API.
//
// model is the Anthropic model identifier, e.g. "claude-sonnet-4-6".
// Credentials come from WithAPIKey or, without it, from where the SDK looks for
// them: the ANTHROPIC_API_KEY environment variable first, and a profile that
// "ant auth login" stored on this machine last. ANTHROPIC_BASE_URL sets another
// host. Model requests go through http.DefaultClient; see WithClient to change
// that.
//
// The agent is safe for concurrent use. The stop reason of each reply is in
// its Message.Name. Any but "end_turn", "stop_sequence" and "tool_use" means
// that there is no answer to go on with, and comes with an error: ErrRefusal or
// ErrIncomplete.
//
// Invoke returns every message produced on the way to the answer. If a later step
// fails, those produced before it come with the error. They hold a result for
// every tool call, so the conversation can go on from there.
//
// Stream is Invoke with a frame per server event, and one with the results once
// all tools of a turn have run. Each frame's Delta holds every message produced
// so far, across tool turns; only the last frame of the last turn has Done=true.
// Nothing is emitted while tools run.
//
// If Stream fails, the last frame before the error holds what there is. If that
// happened in the middle of a reply, the reply is its last message, as far as it
// got, perhaps with tool calls that never ran. Leave it out of the conversation
// if it has any, since neither encoding/json nor the API takes cut-off Arguments,
// or if the error is ErrRefusal.
//
// If you run tools yourself, wait for the frame with Done=true. Until then the
// Arguments of a ToolCall may be cut-off JSON, or {} in place of what the model
// has yet to write or never finished.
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
		// Without this the SDK would give each agent connections of its own.
		clientOpts := []option.RequestOption{option.WithHTTPClient(http.DefaultClient)}
		// The SDK would also send the API the program's trace context, with any
		// baggage that is in it.
		clientOpts = append(clientOpts, option.WithOpenTelemetryPropagation(false))
		if cfg.apiKey != nil {
			// Or the SDK would add the settings of a profile on disk, and send the
			// key to the host that the profile names.
			clientOpts = append(clientOpts, option.WithoutEnvironmentDefaults(), option.WithAPIKey(*cfg.apiKey))
			if url := os.Getenv("ANTHROPIC_BASE_URL"); url != "" {
				clientOpts = append(clientOpts, option.WithBaseURL(url))
			}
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
	apiKey       *string // nil if WithAPIKey was not used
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

// WithAPIKey sets the API key. No other credentials are then looked for, not even
// if key is empty: the API will refuse the request.
func WithAPIKey(key string) Option { return func(c *config) { c.apiKey = &key } }

// WithSystemPrompt sets the system prompt. Overrides any leading RoleSystem
// messages in the input (which would otherwise be concatenated into the system
// parameter).
func WithSystemPrompt(prompt string) Option {
	return func(c *config) { c.systemPrompt = prompt }
}

// WithMaxTokens sets the maximum tokens to generate per model turn, thinking
// included. Defaults to 16000. A reply that needs more is cut off, which is an
// error: see ErrIncomplete. The SDK refuses values above about 21000 in
// Invoke (8192 for some model IDs of Claude Opus 4 and 4.1), because such a reply
// could outlast an HTTP request; use Stream, or set a request timeout on a client
// passed to WithClient.
func WithMaxTokens(n int) Option { return func(c *config) { c.maxTokens = n } }

// WithTemperature sets the sampling temperature. Unset uses the API default.
// Models from Claude Opus 4.7 on reject it.
func WithTemperature(t float64) Option { return func(c *config) { c.temperature = &t } }

// WithClient injects a custom *anthropic.Client — for tests, timeouts, retry
// limits or custom transports. The client's own credentials are used, so
// WithAPIKey then has no effect.
//
// Give a client that you create with a key option.WithoutEnvironmentDefaults()
// too. Without it, a profile that "ant auth login" stored on the machine can send
// the key and the conversation to another host, ANTHROPIC_AUTH_TOKEN can be sent
// along with the key, and each client has connections of its own, so reuse it.
// With it, ANTHROPIC_BASE_URL is ignored and requests go through
// http.DefaultClient unless you add option.WithHTTPClient.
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

// WithOnResponse registers a function called with each API response that arrived
// whole, refusals and replies that hit a limit included, for recording token
// usage, response IDs and stop details. A tool loop makes one call per turn. It
// must be safe for concurrent use if the agent is, and must not modify the
// response. A stream abandoned by its consumer is not reported.
func WithOnResponse(fn func(ctx context.Context, resp *sdk.Message)) Option {
	return func(c *config) { c.onResponse = fn }
}

type agent struct {
	model string
	cfg   config
}

// Invoke runs the model, and any registered tools it calls, until it answers. New
// describes what it returns.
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
		turn, err := a.finishTurn(ctx, resp, false)
		if turn.Role != 0 { // a cut-off reply comes along with its error
			produced = append(produced, turn)
		}
		if err != nil {
			return produced, err
		}
		if !a.mustRunTools(turn) {
			return produced, nil
		}
		results, err := a.runTools(ctx, turn.ToolCalls)
		produced = append(produced, results...)
		if err != nil {
			return produced, err
		}
		if err := continueWith(&params, resp, results); err != nil {
			return produced, err
		}
	}
	return produced, &fugue.ToolLoopError{Steps: a.cfg.maxSteps}
}

// Stream is Invoke with frames as the reply arrives. New describes them.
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
			resp, cut, err := a.streamTurn(ctx, params, func(partial fugue.Message) bool {
				return yield(fugue.Event[[]fugue.Message]{Delta: append(slices.Clip(produced), partial)}, nil)
			})
			if errors.Is(err, errConsumerStopped) {
				return
			}
			if err != nil {
				fail(err)
				return
			}
			turn, err := a.finishTurn(ctx, resp, cut)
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
			produced = append(slices.Clip(produced), results...)
			if !yield(fugue.Event[[]fugue.Message]{Delta: produced}, nil) {
				return
			}
			if err != nil {
				fail(err)
				return
			}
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
// returns the complete response. cut reports whether it has a tool call that the
// model did not finish.
func (a *agent) streamTurn(ctx context.Context, params sdk.MessageNewParams, emit func(fugue.Message) bool) (_ *sdk.Message, cut bool, _ error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stream := a.cfg.client.Messages.NewStreaming(ctx, params)
	defer stream.Close()

	var resp sdk.Message
	ended := map[int64]bool{} // the blocks that did
	for stream.Next() {
		event := stream.Current()
		// When a block ends, the SDK puts {} in place of arguments that are not
		// JSON, so look before it does. The error is left to finishTurn, because
		// the stop reason is still to come.
		switch event.Type {
		case "message_start": // drops the blocks so far, if there are any
			clear(ended)
		case "content_block_stop":
			ended[event.Index] = true
			cut = cut || event.Index >= 0 && event.Index < int64(len(resp.Content)) && isCut(resp.Content[event.Index])
		case "message_stop":
			for i, block := range resp.Content {
				cut = cut || isCut(block) || block.Type == "tool_use" && !ended[int64(i)]
			}
		}
		if err := resp.Accumulate(event); err != nil {
			return nil, false, err
		}
		if event.Type == "message_stop" {
			// Complete, whatever the connection does next. HTTP/1.1 reuses it only
			// if the body is read to its end, so do that, but don't wait long. (To
			// Close here instead would race with the deferred one.)
			defer time.AfterFunc(drainTimeout, cancel).Stop()
			stream.Next()
			return &resp, cut, nil // the caller emits it
		}
		partial, err := fromAPIResponse(&resp)
		if err != nil {
			return nil, false, err
		}
		if !emit(partial) {
			return nil, false, errConsumerStopped
		}
	}
	if err := stream.Err(); err != nil {
		return nil, false, err
	}
	return nil, false, fmt.Errorf("anthropic: stream ended before the message was complete: %w", io.ErrUnexpectedEOF)
}

// isCut reports whether b is a tool call whose arguments stop short of being
// JSON.
func isCut(b sdk.ContentBlockUnion) bool {
	return b.Type == "tool_use" && !json.Valid(b.Input)
}

// finishTurn reports a complete response to the hook and translates it,
// refusing the ones that must not be acted on. A cut-off reply comes with its
// error, unless it holds tool calls. cut is as streamTurn returns it.
func (a *agent) finishTurn(ctx context.Context, resp *sdk.Message, cut bool) (fugue.Message, error) {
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
	if len(turn.ToolCalls) > 0 && (resp.StopReason != sdk.StopReasonToolUse || cut) {
		return fugue.Message{}, fmt.Errorf("%w: the model stopped with %q before its tool calls were complete", ErrIncomplete, resp.StopReason)
	}
	switch resp.StopReason {
	case sdk.StopReasonEndTurn, sdk.StopReasonStopSequence, sdk.StopReasonToolUse:
		return turn, nil
	}
	return turn, fmt.Errorf("%w: the model stopped with %q", ErrIncomplete, resp.StopReason)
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
