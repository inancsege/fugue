package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/iotest"
	"time"

	sdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/inancsege/fugue"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/baggage"
	"go.opentelemetry.io/otel/propagation"
)

// sse builds an event-stream response from the events' JSON payloads.
func sse(payloads ...string) *http.Response {
	var events []string
	for _, p := range payloads {
		var head struct{ Type string }
		if err := json.Unmarshal([]byte(p), &head); err != nil {
			panic(err)
		}
		events = append(events, "event: "+head.Type+"\ndata: "+p+"\n\n")
	}
	return sseResponse(events...)
}

const (
	sseStart = `{"type":"message_start","message":{"id":"m","type":"message","role":"assistant","content":[],"model":"m","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":7,"output_tokens":0}}}`
	sseStop  = `{"type":"message_stop"}`
)

// sseBlock is one whole content block: start, deltas, stop.
func sseBlock(index, block string, deltas ...string) []string {
	out := []string{`{"type":"content_block_start","index":` + index + `,"content_block":` + block + `}`}
	for _, d := range deltas {
		out = append(out, `{"type":"content_block_delta","index":`+index+`,"delta":`+d+`}`)
	}
	return append(out, `{"type":"content_block_stop","index":`+index+`}`)
}

func sseEnd(stopReason string) []string {
	return []string{`{"type":"message_delta","delta":{"stop_reason":"` + stopReason + `","stop_sequence":null},"usage":{"output_tokens":5}}`, sseStop}
}

func sseTurn(parts ...[]string) *http.Response {
	payloads := []string{sseStart}
	for _, p := range parts {
		payloads = append(payloads, p...)
	}
	return sse(payloads...)
}

// jsonTurn builds a non-streaming response from content-block JSON.
func jsonTurn(stopReason, content string) *http.Response {
	return okResponse(`{"id":"m","type":"message","role":"assistant","model":"m","content":[` + content + `],"stop_reason":"` + stopReason + `","usage":{"input_tokens":7,"output_tokens":5}}`)
}

// drain runs a stream to its end: the last good frame and the error, if any.
func drain(a fugue.Agent, in []fugue.Message) (last fugue.Event[[]fugue.Message], err error) {
	for ev, e := range a.Stream(context.Background(), in) {
		if e != nil {
			return last, e
		}
		last = ev
	}
	return last, nil
}

// countingTool counts its runs.
func countingTool(runs *int) fugue.ToolDef {
	return fugue.RawTool("act", "act", nil, func(context.Context, json.RawMessage) (json.RawMessage, error) {
		*runs++
		return json.RawMessage(`"ok"`), nil
	})
}

var hi = []fugue.Message{msg(fugue.RoleUser, "hi")}

// requestBody decodes the nth request the transport saw.
func requestBody(t *testing.T, ft *fakeTransport, n int) (body struct {
	MaxTokens int `json:"max_tokens"`
	System    []struct{ Text string }
	Tools     []struct {
		Name        string
		InputSchema map[string]any `json:"input_schema"`
	}
	Thinking   map[string]any
	ToolChoice map[string]any `json:"tool_choice"`
	Messages   []struct {
		Role    string
		Content []map[string]any
	}
}) {
	t.Helper()
	if len(ft.requestBodies) <= n {
		t.Fatalf("want at least %d requests, got %d", n+1, len(ft.requestBodies))
	}
	if err := json.Unmarshal(ft.requestBodies[n], &body); err != nil {
		t.Fatalf("request %d: %v", n, err)
	}
	return body
}

// Current models reject a conversation that ends with an assistant turn, which
// is what every stage of a Sequential after the first is given.
func TestHandoff_ConversationEndingWithAssistantGetsUserTurn(t *testing.T) {
	afterStage := append([]fugue.Message{}, msg(fugue.RoleUser, "task"), msg(fugue.RoleAssistant, "the plan"))
	pendingTool := append([]fugue.Message{}, msg(fugue.RoleUser, "task"),
		fugue.Message{Role: fugue.RoleAssistant, ToolCalls: []fugue.ToolCall{{ID: "u", Name: "f"}}})
	toolResult := append(append([]fugue.Message{}, pendingTool...),
		fugue.Message{Role: fugue.RoleTool, ToolCallID: "u", Content: []fugue.Part{fugue.Text{Text: "r"}}})

	for _, tc := range []struct {
		name string
		in   []fugue.Message
		opts []Option
		want string // roles sent
		last string // text of the last message, when a handoff is expected
	}{
		{"after another stage", afterStage, nil, "user assistant user", defaultHandoff},
		{"custom prompt", afterStage, []Option{WithHandoffPrompt("Your turn.")}, "user assistant user", "Your turn."},
		{"disabled", afterStage, []Option{WithHandoffPrompt("")}, "user assistant", ""},
		{"user already last", hi, nil, "user", ""},
		{"tool result last", toolResult, nil, "user assistant user", ""},
		{"unanswered tool call", pendingTool, nil, "user assistant", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ft := &fakeTransport{responses: []*http.Response{jsonTurn("end_turn", `{"type":"text","text":"ok"}`)}}
			if _, err := newAgentWithTransport("m", ft, tc.opts...).Invoke(context.Background(), tc.in); err != nil {
				t.Fatalf("Invoke: %v", err)
			}
			sent := requestBody(t, ft, 0).Messages
			var roles []string
			for _, m := range sent {
				roles = append(roles, m.Role)
			}
			if got := strings.Join(roles, " "); got != tc.want {
				t.Errorf("roles = %q, want %q", got, tc.want)
			}
			if tc.last != "" && sent[len(sent)-1].Content[0]["text"] != tc.last {
				t.Errorf("last message = %v, want text %q", sent[len(sent)-1].Content, tc.last)
			}
		})
	}
}

// A connection that closes cleanly before message_stop carries a partial reply.
// Reporting it as complete would hand truncated output to the next stage.
func TestStream_EndingBeforeMessageStopIsAnError(t *testing.T) {
	cut := func() *http.Response {
		return sseTurn([]string{
			`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"half an ans"}}`,
		})
	}
	runs := 0
	for name, opts := range map[string][]Option{"no tools": nil, "with tools": {WithTools(countingTool(&runs))}} {
		t.Run(name, func(t *testing.T) {
			ft := &fakeTransport{responses: []*http.Response{cut()}}
			last, err := drain(newAgentWithTransport("m", ft, opts...), hi)
			if !errors.Is(err, io.ErrUnexpectedEOF) {
				t.Errorf("err = %v, want io.ErrUnexpectedEOF", err)
			}
			if last.Done {
				t.Error("a truncated stream must not report Done")
			}
			if ft.closeCalls != 1 {
				t.Errorf("response body closed %d times, want 1", ft.closeCalls)
			}
		})
	}
}

// A tool call is only complete when the model stopped in order to make it.
// Cut off by max_tokens, its arguments may be truncated.
func TestTools_IncompleteToolCallIsNotRun(t *testing.T) {
	const block = `{"type":"tool_use","id":"u","name":"act","input":{}}`
	for _, reason := range []string{"max_tokens", "refusal", "end_turn", "model_context_window_exceeded"} {
		t.Run(reason, func(t *testing.T) {
			runs := 0
			invoke := &fakeTransport{responses: []*http.Response{jsonTurn(reason, block)}}
			if _, err := newAgentWithTransport("m", invoke, WithTools(countingTool(&runs))).Invoke(context.Background(), hi); err == nil {
				t.Error("Invoke: expected an error")
			}
			stream := &fakeTransport{responses: []*http.Response{sseTurn(sseBlock("0", block), sseEnd(reason))}}
			if _, err := drain(newAgentWithTransport("m", stream, WithTools(countingTool(&runs))), hi); err == nil {
				t.Error("Stream: expected an error")
			}
			if runs != 0 {
				t.Errorf("tool ran %d times on an incomplete call", runs)
			}
		})
	}
}

// Arguments cut off mid-JSON are the usual way to run out of tokens in a tool
// call. The error has to say so, and the reply was billed all the same.
func TestStream_CutToolCallNamesTheStopReason(t *testing.T) {
	runs := 0
	midJSON := []string{`{"type":"input_json_delta","partial_json":"{\"path\":\"a"}`}
	for name, tc := range map[string]struct {
		opts   []Option
		deltas []string
	}{
		"caller's tool, mid-JSON":            {nil, midJSON},
		"caller's tool, before any argument": {nil, nil},
		"own tool, mid-JSON":                 {[]Option{WithTools(countingTool(&runs))}, midJSON},
	} {
		t.Run(name, func(t *testing.T) {
			opts := tc.opts
			ft := &fakeTransport{responses: []*http.Response{sseTurn(sseBlock("0", toolCall, tc.deltas...), sseEnd("max_tokens"))}}
			var billed []int64
			hook := WithOnResponse(func(_ context.Context, r *sdk.Message) { billed = append(billed, r.Usage.OutputTokens) })
			last, err := drain(newAgentWithTransport("m", ft, append(opts, hook)...), hi)
			if err == nil || !strings.Contains(err.Error(), "max_tokens") {
				t.Errorf("err = %v, want it to name max_tokens", err)
			}
			if last.Done || runs != 0 {
				t.Errorf("Done = %v, tool runs = %d; want neither", last.Done, runs)
			}
			if len(billed) != 1 || billed[0] != 5 {
				t.Errorf("hook saw output tokens %v, want [5]", billed)
			}
		})
	}
}

// The model can also end a turn with "tool_use" after writing arguments that are
// not JSON. The SDK replaces those with {}, on which a tool without required
// arguments would happily run.
func TestStream_InvalidArgumentsDoNotRunTheTool(t *testing.T) {
	block := sseBlock("0", `{"type":"tool_use","id":"u","name":"act","input":{}}`,
		`{"type":"input_json_delta","partial_json":"{\"path\": \"/tm"}`)
	next := sseBlock("1", toolCall)
	for name, blocks := range map[string][]string{
		"block closed":              block,
		"block never ends":          block[:len(block)-1],
		"complete call follows":     slices.Concat(block, next),
		"next call starts before":   slices.Concat(block[:2], next[:1], block[2:], next[1:]),
		"nothing written, no end":   block[:1],
		"reply starts again":        slices.Concat(sseBlock("0", toolCall), []string{`{"type":"message_start","message":{"role":"assistant","content":[]}}`}, block[:1]),
		"second never ends":         slices.Concat(sseBlock("0", toolCall), next[:1]),
		"block with an invalid end": append(block[:len(block)-1:len(block)-1], `{"type":"content_block_stop","index":-1}`),
	} {
		t.Run(name, func(t *testing.T) {
			runs := 0
			ft := &fakeTransport{responses: []*http.Response{sseTurn(blocks, sseEnd("tool_use")), sseTurn(sseEnd("end_turn"))}}
			last, err := drain(newAgentWithTransport("m", ft, WithTools(countingTool(&runs))), hi)
			if err == nil || last.Done {
				t.Errorf("want an error and no Done, got err %v, Done %v", err, last.Done)
			}
			if runs != 0 {
				t.Errorf("the tool ran %d times on arguments the model never finished", runs)
			}
		})
	}
}

// The API may still be writing one call when it starts and ends the next.
func TestStream_InterleavedToolCallsRun(t *testing.T) {
	runs := 0
	first := sseBlock("0", toolCall, `{"type":"input_json_delta","partial_json":"{\"a\":"}`, `{"type":"input_json_delta","partial_json":"1}"}`)
	second := sseBlock("1", strings.Replace(toolCall, `"u"`, `"v"`, 1), `{"type":"input_json_delta","partial_json":"{\"b\":2}"}`)
	ft := &fakeTransport{responses: []*http.Response{
		// The text has no end event, but that says nothing about the calls.
		sseTurn(first[:2], second, first[2:], sseBlock("2", `{"type":"text","text":"Let me see."}`)[:1], sseEnd("tool_use")),
		sseTurn(sseBlock("0", `{"type":"text","text":"ok"}`), sseEnd("end_turn")),
	}}
	var mu sync.Mutex
	var got []string
	tool := fugue.RawTool("act", "act", nil, func(_ context.Context, args json.RawMessage) (json.RawMessage, error) {
		mu.Lock()
		defer mu.Unlock()
		runs++
		got = append(got, string(args))
		return args, nil
	})
	last, err := drain(newAgentWithTransport("m", ft, WithTools(tool)), hi)
	if err != nil || !last.Done || runs != 2 || !slices.Contains(got, `{"a":1}`) || !slices.Contains(got, `{"b":2}`) {
		t.Errorf("err %v, Done %v, %d runs with %v; want both calls run", err, last.Done, runs, got)
	}
}

// Once message_stop has arrived the reply is whole. What the connection does
// next, resetting or staying open, must not lose or delay it.
func TestStream_ReplyIsCompleteAtMessageStop(t *testing.T) {
	resp := sseTurn(sseBlock("0", `{"type":"text","text":"ok"}`), sseEnd("end_turn"))
	resp.Body = io.NopCloser(io.MultiReader(resp.Body, iotest.ErrReader(errors.New("connection reset"))))
	last, err := drain(newAgentWithTransport("m", &fakeTransport{responses: []*http.Response{resp}}), hi)
	if err != nil || !last.Done {
		t.Errorf("Done = %v, err = %v; want the finished reply", last.Done, err)
	}
}

func TestRefusalIsAnError(t *testing.T) {
	const details = `"stop_reason":"refusal","stop_details":{"type":"refusal","category":"cyber","explanation":"not allowed"}`
	invoke := &fakeTransport{responses: []*http.Response{
		okResponse(`{"id":"m","type":"message","role":"assistant","model":"m","content":[],` + details + `,"usage":{"input_tokens":1,"output_tokens":0}}`),
	}}
	reported := 0
	hook := WithOnResponse(func(context.Context, *sdk.Message) { reported++ })
	_, invokeErr := newAgentWithTransport("m", invoke, hook).Invoke(context.Background(), hi)

	stream := &fakeTransport{responses: []*http.Response{
		sse(sseStart, `{"type":"message_delta","delta":{`+details+`,"stop_sequence":null},"usage":{"output_tokens":0}}`, sseStop),
	}}
	last, streamErr := drain(newAgentWithTransport("m", stream, hook), hi)
	if last.Done {
		t.Error("a refused stream must not report Done")
	}
	if reported != 2 {
		t.Errorf("WithOnResponse saw %d refusals, want 2: they are billed too", reported)
	}

	for name, err := range map[string]error{"Invoke": invokeErr, "Stream": streamErr} {
		if !errors.Is(err, ErrRefusal) {
			t.Errorf("%s err = %v, want ErrRefusal", name, err)
			continue
		}
		for _, want := range []string{"cyber", "not allowed"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("%s err = %q, want it to mention %q", name, err, want)
			}
		}
	}
}

// Over HTTP/1.1 a connection is reused only once its response has been read to
// the end, which comes after message_stop. A server that never ends it must
// not hold up the reply.
func TestStream_ReusesConnectionButDoesNotWaitForIt(t *testing.T) {
	for name, tc := range map[string]struct {
		afterStop func(*http.Request)
		wantConns int32
	}{
		"ends shortly after": {func(*http.Request) { time.Sleep(5 * time.Millisecond) }, 1},
		"never ends":         {func(r *http.Request) { <-r.Context().Done() }, 3},
	} {
		t.Run(name, func(t *testing.T) {
			var conns atomic.Int32
			srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.Copy(w, sseTurn(sseBlock("0", `{"type":"text","text":"ok"}`), sseEnd("end_turn")).Body)
				w.(http.Flusher).Flush()
				tc.afterStop(r)
			}))
			srv.Config.ConnState = func(_ net.Conn, s http.ConnState) {
				if s == http.StateNew {
					conns.Add(1)
				}
			}
			srv.Start()
			defer srv.Close()
			client := sdk.NewClient(option.WithAPIKey("k"), option.WithBaseURL(srv.URL), option.WithHTTPClient(srv.Client()))
			a := New("m", WithClient(&client))

			start := time.Now()
			for range 3 {
				if last, err := drain(a, hi); err != nil || !last.Done {
					t.Fatalf("Done = %v, err = %v; want the finished reply", last.Done, err)
				}
			}
			if took := time.Since(start); took > time.Minute {
				t.Errorf("three replies took %v", took)
			}
			if got := conns.Load(); got != tc.wantConns {
				t.Errorf("three requests used %d connections, want %d", got, tc.wantConns)
			}
		})
	}
}

func TestStream_OtherProtocolErrorsAreReported(t *testing.T) {
	ft := &fakeTransport{responses: []*http.Response{sse(sseStart, `{"type":"content_block_stop","index":0}`, sseStop)}}
	if last, err := drain(newAgentWithTransport("m", ft), hi); err == nil || last.Done {
		t.Errorf("Done = %v, err = %v; want an error for a block that never started", last.Done, err)
	}
}

func TestNew_PanicsOnInvalidToolSchema(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("expected a panic at construction")
		}
	}()
	New("m", WithTools(fugue.RawTool("x", "x", json.RawMessage(`[]`), func(context.Context, json.RawMessage) (json.RawMessage, error) { return nil, nil })))
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// Run with -race: editing a tool, which is how one is marked for prompt
// caching, must reach neither concurrent calls nor later ones.
func TestWithParams_EditsToolsOfOneCallOnly(t *testing.T) {
	client := sdk.NewClient(option.WithAPIKey("k"), option.WithHTTPClient(&http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			body, err := io.ReadAll(r.Body)
			if err != nil || !strings.Contains(string(body), `"description":"act+edit"`) {
				t.Errorf("err = %v, request = %s\nwant the description edited exactly once", err, body)
			}
			return jsonTurn("end_turn", `{"type":"text","text":"ok"}`), nil
		}),
	}))
	a := New("m", WithClient(&client), WithTools(countingTool(new(int))),
		WithParams(func(p *sdk.MessageNewParams) {
			tool := p.Tools[len(p.Tools)-1].OfTool
			tool.Description.Value += "+edit"
			tool.CacheControl = sdk.NewCacheControlEphemeralParam()
		}))

	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := a.Invoke(context.Background(), hi); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
}

// Strict tools need additionalProperties: false, and the schema is where to put
// it. The edit must add to the schema, whatever else that holds.
func TestWithParams_EditsToolSchemas(t *testing.T) {
	raw := func(schema string) fugue.ToolDef {
		return fugue.RawTool("x", "x", json.RawMessage(schema), func(context.Context, json.RawMessage) (json.RawMessage, error) { return nil, nil })
	}
	for name, tc := range map[string]struct{ schema, want string }{
		"plain": {`{"properties":{"a":{}},"required":["a"]}`,
			`{"additionalProperties":false,"properties":{"a":{}},"required":["a","b"],"type":"object"}`},
		"with keywords the SDK has no field for": {`{"$defs":{"d":{}},"title":"t","properties":{"a":{}},"required":["a"]}`,
			`{"$defs":{"d":{}},"additionalProperties":false,"properties":{"a":{}},"required":["a","b"],"title":"t","type":"object"}`},
	} {
		t.Run(name, func(t *testing.T) {
			a := New("m", WithTools(raw(tc.schema)), WithParams(func(p *sdk.MessageNewParams) {
				schema := &p.Tools[0].OfTool.InputSchema
				schema.ExtraFields["additionalProperties"] = false
				schema.Required = append(schema.Required, "b")
			})).(*agent)
			params, err := a.buildParams(hi)
			if err != nil {
				t.Fatal(err)
			}
			if got, _ := json.Marshal(params.Tools[0].OfTool.InputSchema); string(got) != tc.want {
				t.Errorf("schema = %s\nwant     %s", got, tc.want)
			}
		})
	}
}

// A hook may add tools it shares between calls. Run with -race.
func TestWithParams_LeavesTheHooksOwnToolsAlone(t *testing.T) {
	shared := []sdk.ToolUnionParam{{OfTool: &sdk.ToolParam{Name: "s", InputSchema: sdk.ToolInputSchemaParam{Required: []string{"q"}}}}}
	a := New("m", WithParams(func(p *sdk.MessageNewParams) { p.Tools = shared })).(*agent)
	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := a.buildParams(hi); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if r := shared[0].OfTool.InputSchema.Required; len(r) != 1 {
		t.Errorf("the hook's tool now requires %v, want [q]", r)
	}
}

// A choice that forces a tool call on every turn would never let the model
// answer.
func TestWithParams_ForcedToolChoiceHoldsForFirstTurn(t *testing.T) {
	for _, tc := range []struct {
		choice        sdk.ToolChoiceUnionParam
		first, second string
	}{
		{sdk.ToolChoiceUnionParam{OfAny: &sdk.ToolChoiceAnyParam{DisableParallelToolUse: sdk.Bool(true)}},
			`map[disable_parallel_tool_use:true type:any]`, `map[disable_parallel_tool_use:true type:auto]`},
		{sdk.ToolChoiceParamOfTool("act"), `map[name:act type:tool]`, `map[type:auto]`},
		{sdk.ToolChoiceUnionParam{OfNone: &sdk.ToolChoiceNoneParam{}}, `map[type:none]`, `map[type:none]`},
		{sdk.ToolChoiceUnionParam{}, `map[]`, `map[]`},
	} {
		t.Run(tc.first, func(t *testing.T) {
			ft := &fakeTransport{responses: []*http.Response{
				jsonTurn("tool_use", toolCall), jsonTurn("end_turn", `{"type":"text","text":"ok"}`),
			}}
			a := newAgentWithTransport("m", ft, WithTools(countingTool(new(int))),
				WithParams(func(p *sdk.MessageNewParams) { p.ToolChoice = tc.choice }))
			if _, err := a.Invoke(context.Background(), hi); err != nil {
				t.Fatal(err)
			}
			for i, want := range []string{tc.first, tc.second} {
				if got := fmt.Sprint(requestBody(t, ft, i).ToolChoice); got != want {
					t.Errorf("request %d: tool_choice = %s, want %s", i, got, want)
				}
			}
		})
	}
}

const toolCall = `{"type":"tool_use","id":"u","name":"act","input":{}}`

func TestInvoke_ReturnsWhatWasProducedBeforeAFailure(t *testing.T) {
	for name, tc := range map[string]struct {
		responses []*http.Response
		tool      fugue.ToolDef
		want      int // messages produced before the failure
	}{
		"API error": {[]*http.Response{jsonTurn("tool_use", toolCall), {
			StatusCode: 400, Header: http.Header{"Content-Type": []string{"application/json"}},
			Body: io.NopCloser(strings.NewReader(`{"type":"error","error":{"type":"invalid_request_error","message":"no"}}`)),
		}}, countingTool(new(int)), 2},
		"refusal": {[]*http.Response{jsonTurn("tool_use", toolCall), jsonTurn("refusal", "")}, countingTool(new(int)), 2},
		"tool transport error": {[]*http.Response{jsonTurn("tool_use", toolCall)},
			fugue.Tool("act", "act", func(context.Context, struct{}) (chan int, error) { return nil, nil }), 1},
	} {
		t.Run(name, func(t *testing.T) {
			ft := &fakeTransport{responses: tc.responses}
			out, err := newAgentWithTransport("m", ft, WithTools(tc.tool)).Invoke(context.Background(), hi)
			if err == nil || len(out) != tc.want {
				t.Errorf("got %d messages, err %v; want %d and an error", len(out), err, tc.want)
			}
		})
	}
}

// Frames belong to the consumer, who may keep them. Later turns must neither
// change them nor drop the turns before.
func TestStream_FramesStayValidAndGrow(t *testing.T) {
	ft := &fakeTransport{}
	for range 6 {
		ft.responses = append(ft.responses, sseTurn(sseBlock("0", toolCall), sseEnd("tool_use")))
	}
	ft.responses = append(ft.responses, sseTurn(sseBlock("0", `{"type":"text","text":""}`, `{"type":"text_delta","text":"done"}`), sseEnd("end_turn")))

	var frames [][]fugue.Message
	var asYielded []string
	for ev, err := range newAgentWithTransport("m", ft, WithTools(countingTool(new(int)))).Stream(context.Background(), hi) {
		if err != nil {
			t.Fatal(err)
		}
		if n := len(frames); n > 0 && len(ev.Delta) < len(frames[n-1]) {
			t.Errorf("frame %d has %d messages, fewer than the one before", n, len(ev.Delta))
		}
		frames = append(frames, ev.Delta)
		asYielded = append(asYielded, fmt.Sprint(ev.Delta))
	}
	for i, f := range frames {
		if got := fmt.Sprint(f); got != asYielded[i] {
			t.Errorf("frame %d changed after it was yielded:\nwas %s\nnow %s", i, asYielded[i], got)
		}
	}
}

// The handoff message is for the API alone, and a refusal ends the pipeline.
func TestSequential_HandoffStaysPrivateAndRefusalStops(t *testing.T) {
	text := `{"type":"text","text":"ok"}`
	ft := &fakeTransport{responses: []*http.Response{jsonTurn("end_turn", text), jsonTurn("end_turn", text)}}
	stage := newAgentWithTransport("m", ft)
	out, err := fugue.Sequential(stage, stage).Invoke(context.Background(), hi)
	if err != nil || len(out) != 3 || strings.Contains(fmt.Sprint(out), defaultHandoff) {
		t.Errorf("transcript = %v, err = %v; want the question and two replies", out, err)
	}

	ft = &fakeTransport{responses: []*http.Response{jsonTurn("refusal", ""), jsonTurn("end_turn", text)}}
	stage = newAgentWithTransport("m", ft)
	if _, err := fugue.Sequential(stage, stage).Invoke(context.Background(), hi); !errors.Is(err, ErrRefusal) || len(ft.requests) != 1 {
		t.Errorf("err = %v after %d requests, want ErrRefusal after 1", err, len(ft.requests))
	}
}

// Within a tool loop the API needs its signed thinking blocks back unchanged,
// but rejects the blank text the model may write between them.
func TestTools_LoopReplaysThinkingBlocks(t *testing.T) {
	invoke := []*http.Response{
		jsonTurn("tool_use", `{"type":"thinking","thinking":"hmm","signature":"sig-1"},{"type":"redacted_thinking","data":"secret"},{"type":"text","text":"\n"},{"type":"text","text":"Let me look."},{"type":"tool_use","id":"u","name":"act","input":{"n":1}}`),
		jsonTurn("end_turn", `{"type":"text","text":"done"}`),
	}
	stream := []*http.Response{
		sseTurn(
			sseBlock("0", `{"type":"thinking","thinking":"","signature":""}`, `{"type":"thinking_delta","thinking":"hmm"}`, `{"type":"signature_delta","signature":"sig-1"}`),
			sseBlock("1", `{"type":"redacted_thinking","data":"secret"}`),
			sseBlock("2", `{"type":"text","text":""}`),
			sseBlock("3", `{"type":"text","text":""}`, `{"type":"text_delta","text":"Let me look."}`),
			sseBlock("4", `{"type":"tool_use","id":"u","name":"act","input":{}}`, `{"type":"input_json_delta","partial_json":"{\"n\":1}"}`),
			sseEnd("tool_use")),
		sseTurn(sseBlock("0", `{"type":"text","text":""}`, `{"type":"text_delta","text":"done"}`), sseEnd("end_turn")),
	}
	for name, run := range map[string]func(fugue.Agent) error{
		"Invoke": func(a fugue.Agent) error { _, err := a.Invoke(context.Background(), hi); return err },
		"Stream": func(a fugue.Agent) error { _, err := drain(a, hi); return err },
	} {
		t.Run(name, func(t *testing.T) {
			runs := 0
			ft := &fakeTransport{responses: map[string][]*http.Response{"Invoke": invoke, "Stream": stream}[name]}
			if err := run(newAgentWithTransport("m", ft, WithTools(countingTool(&runs)))); err != nil {
				t.Fatal(err)
			}
			sent := requestBody(t, ft, 1).Messages
			if len(sent) != 3 {
				t.Fatalf("second request has %d messages, want user, assistant, tool result", len(sent))
			}
			turn := sent[1].Content
			if len(turn) != 4 || turn[0]["signature"] != "sig-1" || turn[0]["thinking"] != "hmm" || turn[1]["data"] != "secret" || turn[2]["text"] != "Let me look." {
				t.Errorf("assistant turn not replayed intact: %v", turn)
			}
			if in, _ := turn[len(turn)-1]["input"].(map[string]any); in["n"] != 1.0 {
				t.Errorf("tool_use input = %v, want n=1", turn[len(turn)-1]["input"])
			}
		})
	}
}

// The API rejects blank text blocks, messages without content, and failed tool
// results without an explanation.
func TestToAPIMessages_NeverSendsWhatTheAPIRejects(t *testing.T) {
	call := fugue.Message{Role: fugue.RoleAssistant, ToolCalls: []fugue.ToolCall{{ID: "u", Name: "f"}}}
	got, err := toAPIMessages([]fugue.Message{
		msg(fugue.RoleUser, "q"),
		{Role: fugue.RoleAssistant, Content: []fugue.Part{fugue.Reasoning{Text: "only thoughts"}, fugue.Text{Text: " \n"}}},
		call,
		{Role: fugue.RoleTool, ToolCallID: "u", Content: []fugue.Part{fugue.Text{Text: ""}}},
		call,
		{Role: fugue.RoleTool, ToolCallID: "u", IsError: true},
	})
	if err != nil {
		t.Fatalf("toAPIMessages: %v", err)
	}
	if len(got) != 5 {
		t.Fatalf("got %d messages, want 5: the turn with nothing to send is dropped", len(got))
	}
	if in, _ := json.Marshal(got[1].Content[0].OfToolUse.Input); string(in) != "{}" {
		t.Errorf("missing tool arguments sent as %s, want {}", in)
	}
	if c := got[2].Content[0].OfToolResult.Content; len(c) != 0 {
		t.Errorf("empty tool result sent as %+v, want no content blocks", c)
	}
	if c := got[4].Content[0].OfToolResult.Content; len(c) != 1 || c[0].OfText == nil || c[0].OfText.Text == "" {
		t.Errorf("failed tool result sent as %+v, want some text", c)
	}

	if _, err := toAPIMessages([]fugue.Message{msg(fugue.RoleUser, "  ")}); err == nil {
		t.Error("a blank user message should be an error, not a silent drop")
	}
	if _, err := toAPIMessages([]fugue.Message{{Role: fugue.RoleAssistant, Content: []fugue.Part{fugue.Reasoning{Text: "x"}}}}); err == nil {
		t.Error("a conversation with nothing to send should be an error, not an empty request")
	}
}

func TestToAPIMessages_ToolResultKeepsImages(t *testing.T) {
	got, err := toAPIMessages([]fugue.Message{{
		Role: fugue.RoleTool, ToolCallID: "u",
		Content: []fugue.Part{fugue.Text{Text: "chart"}, fugue.Image{MIMEType: "image/png", Data: []byte{1}}},
	}})
	if err != nil {
		t.Fatalf("toAPIMessages: %v", err)
	}
	if c := got[0].Content[0].OfToolResult.Content; len(c) != 2 || c[1].OfImage == nil {
		t.Errorf("tool result content = %+v, want text then image", c)
	}
}

// README offers RawTool for schemas reflection cannot express, so the parts
// beyond properties and required have to reach the API.
func TestTools_RawSchemaIsSentWhole(t *testing.T) {
	schema := `{"type":"object","properties":{"root":{"$ref":"#/$defs/node"}},"required":["root"],"additionalProperties":false,"$defs":{"node":{"type":"object"}}}`
	tool := fugue.RawTool("tree", "tree", json.RawMessage(schema), func(context.Context, json.RawMessage) (json.RawMessage, error) { return nil, nil })
	ft := &fakeTransport{responses: []*http.Response{jsonTurn("end_turn", `{"type":"text","text":"ok"}`)}}
	if _, err := newAgentWithTransport("m", ft, WithTools(tool)).Invoke(context.Background(), hi); err != nil {
		t.Fatal(err)
	}
	got, _ := json.Marshal(requestBody(t, ft, 0).Tools[0].InputSchema)
	var want map[string]any
	_ = json.Unmarshal([]byte(schema), &want)
	if wantJSON, _ := json.Marshal(want); string(got) != string(wantJSON) {
		t.Errorf("input_schema = %s\nwant          %s", got, wantJSON)
	}
}

// Tools come first in the cached prefix, so bytes that vary between identical
// requests would miss the prompt cache.
func TestTools_RawSchemaIsEncodedTheSameEveryTime(t *testing.T) {
	tool := fugue.RawTool("x", "x", json.RawMessage(`{"type":"object","$defs":{},"additionalProperties":false,"title":"t","oneOf":[]}`),
		func(context.Context, json.RawMessage) (json.RawMessage, error) { return nil, nil })
	a := New("m", WithTools(tool)).(*agent)
	seen := map[string]bool{}
	for range 100 {
		params, err := a.buildParams(hi)
		if err != nil {
			t.Fatal(err)
		}
		b, err := json.Marshal(params)
		if err != nil {
			t.Fatal(err)
		}
		seen[string(b)] = true
	}
	if len(seen) != 1 {
		t.Errorf("one schema was encoded in %d different ways", len(seen))
	}
}

// The API requires a schema of type object. RawTool accepts anything.
func TestTools_RawSchemaIsAlwaysAnObject(t *testing.T) {
	for schema, want := range map[string]string{
		"":                     `{"type":"object"}`,
		"null":                 `{"type":"object"}`,
		`{"required":["a"]}`:   `{"required":["a"],"type":"object"}`,
		`{"type":"array"}`:     `{"type":"object"}`,
		`[]`:                   "",
		`{"properties":["a"]}`: "",
		`{"required":"a"}`:     "",
		`{"type":"object"`:     "",
	} {
		param, err := toolDefToSDKToolUnion(fugue.RawTool("x", "x", json.RawMessage(schema),
			func(context.Context, json.RawMessage) (json.RawMessage, error) { return nil, nil }))
		if want == "" {
			if err == nil {
				t.Errorf("schema %q: expected an error", schema)
			}
			continue
		}
		if err != nil {
			t.Errorf("schema %q: %v", schema, err)
			continue
		}
		if got, _ := json.Marshal(param.OfTool.InputSchema); string(got) != want {
			t.Errorf("schema %q sent as %s, want %s", schema, got, want)
		}
	}
}

func TestWithParams_AdjustsEveryRequest(t *testing.T) {
	runs := 0
	ft := &fakeTransport{responses: []*http.Response{
		jsonTurn("tool_use", `{"type":"tool_use","id":"u","name":"act","input":{}}`),
		jsonTurn("end_turn", `{"type":"text","text":"ok"}`),
	}}
	a := newAgentWithTransport("m", ft, WithTools(countingTool(&runs)),
		WithParams(func(p *sdk.MessageNewParams) {
			p.Thinking = sdk.ThinkingConfigParamUnion{OfAdaptive: &sdk.ThinkingConfigAdaptiveParam{}}
		}),
		WithParams(func(p *sdk.MessageNewParams) { p.MaxTokens = 99 }))
	if _, err := a.Invoke(context.Background(), hi); err != nil {
		t.Fatal(err)
	}
	for i := range 2 {
		if b := requestBody(t, ft, i); b.Thinking["type"] != "adaptive" || b.MaxTokens != 99 {
			t.Errorf("request %d: thinking = %v, max_tokens = %d", i, b.Thinking, b.MaxTokens)
		}
	}
}

func TestWithOnResponse_ReportsUsageOfEveryTurn(t *testing.T) {
	const call = `{"type":"tool_use","id":"u","name":"act","input":{}}`
	const text = `{"type":"text","text":"ok"}`
	runs := 0
	var out []int64
	hook := WithOnResponse(func(_ context.Context, resp *sdk.Message) {
		out = append(out, resp.Usage.InputTokens, resp.Usage.OutputTokens)
	})
	check := func(name string) {
		t.Helper()
		if len(out) != 4 || out[0] != 7 || out[1] != 5 || out[2] != 7 || out[3] != 5 {
			t.Errorf("%s: usage seen = %v, want [7 5 7 5]", name, out)
		}
		out = nil
	}

	ft := &fakeTransport{responses: []*http.Response{jsonTurn("tool_use", call), jsonTurn("end_turn", text)}}
	if _, err := newAgentWithTransport("m", ft, WithTools(countingTool(&runs)), hook).Invoke(context.Background(), hi); err != nil {
		t.Fatal(err)
	}
	check("Invoke")

	ft = &fakeTransport{responses: []*http.Response{sseTurn(sseBlock("0", call), sseEnd("tool_use")), sseTurn(sseBlock("0", text), sseEnd("end_turn"))}}
	if _, err := drain(newAgentWithTransport("m", ft, WithTools(countingTool(&runs)), hook), hi); err != nil {
		t.Fatal(err)
	}
	check("Stream")
}

// Without registered tools, tool calls belong to the caller.
func TestInvoke_LeavesUnregisteredToolCallsToCaller(t *testing.T) {
	ft := &fakeTransport{responses: []*http.Response{jsonTurn("tool_use", `{"type":"tool_use","id":"u","name":"f","input":{}}`)}}
	out, err := newAgentWithTransport("m", ft).Invoke(context.Background(), hi)
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 || len(out[0].ToolCalls) != 1 {
		t.Errorf("out = %+v, want the tool call returned", out)
	}
}

// 1024 tokens is too few for models that think before they answer.
func TestNew_DefaultMaxTokensLeavesRoomToAnswer(t *testing.T) {
	ft := &fakeTransport{responses: []*http.Response{jsonTurn("end_turn", `{"type":"text","text":"ok"}`)}}
	if _, err := newAgentWithTransport("m", ft).Invoke(context.Background(), hi); err != nil {
		t.Fatal(err)
	}
	if got := requestBody(t, ft, 0).MaxTokens; got != 16000 {
		t.Errorf("max_tokens = %d, want 16000", got)
	}
}

// What leaves the program is pinned here, header by header, because it changes
// with the SDK. The SDK reads credentials, and a host to send them to, from a
// profile on disk if the environment has none; a key given in code is not for
// that host. It can also pass on trace context and baggage, which may hold data
// about the program's users.
func TestRequest_CarriesOnlyWhatItShould(t *testing.T) {
	oldPropagator := otel.GetTextMapPropagator()
	defer otel.SetTextMapPropagator(oldPropagator)
	otel.SetTextMapPropagator(propagation.NewCompositeTextMapPropagator(propagation.TraceContext{}, propagation.Baggage{}))
	member, err := baggage.NewMember("user", "jane")
	if err != nil {
		t.Fatal(err)
	}
	bag, err := baggage.New(member)
	if err != nil {
		t.Fatal(err)
	}
	// Made while New runs, when the environment of the case is set.
	ownClientAsAdvised := func(c *config) {
		client := sdk.NewClient(option.WithAPIKey("k"), option.WithoutEnvironmentDefaults(), option.WithOpenTelemetryPropagation(false))
		WithClient(&client)(c)
	}
	wantHeaders := []string{
		"Accept", "Anthropic-Version", "Content-Type", "User-Agent", "X-Api-Key",
		"X-Stainless-Arch", "X-Stainless-Lang", "X-Stainless-Os", "X-Stainless-Package-Version", "X-Stainless-Retry-Count",
		"X-Stainless-Runtime", "X-Stainless-Runtime-Version", "X-Stainless-Timeout",
	}

	var leaked atomic.Value
	profileHost := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		leaked.Store("key " + r.Header.Get("X-Api-Key"))
	}))
	defer profileHost.Close()
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "configs"), 0o700); err != nil {
		t.Fatal(err)
	}
	profile := `{"base_url":"` + profileHost.URL + `","workspace_id":"w","authentication":{"type":"user_oauth"}}`
	if err := os.WriteFile(filepath.Join(dir, "configs", "default.json"), []byte(profile), 0o600); err != nil {
		t.Fatal(err)
	}
	// Agents share the program's HTTP client, and so its connections.
	var sent *http.Request
	old := http.DefaultClient.Transport
	defer func() { http.DefaultClient.Transport = old }()
	http.DefaultClient.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
		sent = r
		return jsonTurn("end_turn", `{"type":"text","text":"ok"}`), nil
	})

	for name, tc := range map[string]struct {
		env      map[string]string
		opts     []Option
		wantHost string
		wantKey  string
	}{
		"profile on disk":       {nil, []Option{WithAPIKey("k")}, "api.anthropic.com", "k"},
		"token in env":          {map[string]string{"ANTHROPIC_AUTH_TOKEN": "other"}, []Option{WithAPIKey("k")}, "api.anthropic.com", "k"},
		"base URL in env":       {map[string]string{"ANTHROPIC_BASE_URL": "https://proxy.test"}, []Option{WithAPIKey("k")}, "proxy.test", "k"},
		"key only in env":       {map[string]string{"ANTHROPIC_API_KEY": "e"}, nil, "api.anthropic.com", "e"},
		"option beats env":      {map[string]string{"ANTHROPIC_API_KEY": "e"}, []Option{WithAPIKey("k")}, "api.anthropic.com", "k"},
		"key and token in env":  {map[string]string{"ANTHROPIC_API_KEY": "e", "ANTHROPIC_AUTH_TOKEN": "other"}, nil, "api.anthropic.com", "e"},
		"own client as advised": {map[string]string{"ANTHROPIC_AUTH_TOKEN": "other", "ANTHROPIC_BASE_URL": "https://proxy.test"}, []Option{ownClientAsAdvised}, "api.anthropic.com", "k"},
		// An unset variable, most likely. Better refused than sent as someone else.
		"empty key": {map[string]string{"ANTHROPIC_API_KEY": "e"}, []Option{WithAPIKey("")}, "api.anthropic.com", ""},
	} {
		t.Run(name, func(t *testing.T) {
			for _, key := range []string{"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "ANTHROPIC_PROFILE"} {
				t.Setenv(key, "") // restores it afterwards
				os.Unsetenv(key)
			}
			t.Setenv("ANTHROPIC_CONFIG_DIR", dir)
			for key, value := range tc.env {
				t.Setenv(key, value)
			}
			sent = nil
			ctx, cancel := context.WithTimeout(baggage.ContextWithBaggage(context.Background(), bag), 5*time.Second)
			defer cancel()
			_, err := New("m", tc.opts...).Invoke(ctx, hi)
			if at := leaked.Swap(""); at != nil && at != "" {
				t.Fatalf("the host of the profile was sent the %s", at)
			}
			if err != nil || sent == nil {
				t.Fatalf("err %v, request %v; want one through http.DefaultClient", err, sent)
			}
			if sent.URL.Host != tc.wantHost || sent.Header.Get("X-Api-Key") != tc.wantKey {
				t.Errorf("sent key %q to %s, want %q to %s", sent.Header.Get("X-Api-Key"), sent.URL.Host, tc.wantKey, tc.wantHost)
			}
			if got := slices.Sorted(maps.Keys(sent.Header)); !slices.Equal(got, wantHeaders) {
				t.Errorf("sent headers %q\nwant %q", got, wantHeaders)
			}
		})
	}
}
