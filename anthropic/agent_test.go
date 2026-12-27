package anthropic

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"

	sdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/inancsege/fugue"
)

// fakeTransport returns canned responses in order. Captures requests for
// assertion. Each test constructs one inline with the responses it needs.
type fakeTransport struct {
	responses     []*http.Response
	requests      []*http.Request
	requestBodies [][]byte // captured before the body is consumed
	cursor        int

	// closeCalls tracks how many response bodies have been Close()d. Used to
	// verify Stream releases the connection on early termination.
	closeCalls int
}

func (t *fakeTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		body, err := io.ReadAll(req.Body)
		if err != nil {
			return nil, fmt.Errorf("fakeTransport: read body: %w", err)
		}
		req.Body.Close()
		t.requestBodies = append(t.requestBodies, body)
		req.Body = io.NopCloser(bytes.NewReader(body))
	} else {
		t.requestBodies = append(t.requestBodies, nil)
	}
	t.requests = append(t.requests, req)
	if t.cursor >= len(t.responses) {
		return nil, fmt.Errorf("fakeTransport: out of canned responses (cursor=%d)", t.cursor)
	}
	r := t.responses[t.cursor]
	t.cursor++
	if r.Body != nil {
		r.Body = &countingCloser{ReadCloser: r.Body, parent: t}
	}
	return r, nil
}

type countingCloser struct {
	io.ReadCloser
	parent *fakeTransport
	closed bool
}

func (c *countingCloser) Close() error {
	if !c.closed {
		c.closed = true
		c.parent.closeCalls++
	}
	return c.ReadCloser.Close()
}

// okResponse builds a 200 application/json response from a body string.
func okResponse(body string) *http.Response {
	return &http.Response{
		StatusCode: 200,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

// sseResponse builds a 200 text/event-stream response from one or more SSE
// event blocks. Each event must include the trailing blank line.
func sseResponse(events ...string) *http.Response {
	return &http.Response{
		StatusCode: 200,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(strings.Join(events, ""))),
	}
}

// newAgentWithTransport wires fakeTransport into an agent via WithClient.
func newAgentWithTransport(model string, ft *fakeTransport, opts ...Option) fugue.Agent {
	httpClient := &http.Client{Transport: ft}
	c := sdk.NewClient(option.WithHTTPClient(httpClient), option.WithAPIKey("test-key"))
	all := append([]Option{WithClient(&c)}, opts...)
	return New(model, all...)
}

// msg is a tiny helper for building text-only Messages in tests.
func msg(role fugue.Role, text string) fugue.Message {
	return fugue.Message{Role: role, Content: []fugue.Part{fugue.Text{Text: text}}}
}

func TestNew_PanicsOnEmptyModel(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("New(\"\") should panic")
		}
	}()
	New("")
}

func TestSplitSystem_FromOption(t *testing.T) {
	body := []fugue.Message{msg(fugue.RoleUser, "hello")}
	sys, rest, err := splitSystem(body, "you are helpful")
	if err != nil {
		t.Fatalf("splitSystem: %v", err)
	}
	if sys != "you are helpful" {
		t.Errorf("sys = %q, want %q", sys, "you are helpful")
	}
	if !reflect.DeepEqual(rest, body) {
		t.Errorf("rest = %v, want unchanged %v", rest, body)
	}
}

func TestSplitSystem_FromLeadingRoleSystem(t *testing.T) {
	in := []fugue.Message{
		msg(fugue.RoleSystem, "be brief"),
		msg(fugue.RoleSystem, "no markdown"),
		msg(fugue.RoleUser, "hello"),
	}
	sys, rest, err := splitSystem(in, "")
	if err != nil {
		t.Fatalf("splitSystem: %v", err)
	}
	wantSys := "be brief\nno markdown"
	if sys != wantSys {
		t.Errorf("sys = %q, want %q", sys, wantSys)
	}
	wantRest := []fugue.Message{msg(fugue.RoleUser, "hello")}
	if !reflect.DeepEqual(rest, wantRest) {
		t.Errorf("rest = %v, want %v", rest, wantRest)
	}
}

func TestSplitSystem_OptionOverridesLeadingRoleSystem(t *testing.T) {
	in := []fugue.Message{
		msg(fugue.RoleSystem, "be brief"),
		msg(fugue.RoleUser, "hello"),
	}
	sys, rest, err := splitSystem(in, "use option text")
	if err != nil {
		t.Fatalf("splitSystem: %v", err)
	}
	if sys != "use option text" {
		t.Errorf("sys = %q, want option text", sys)
	}
	wantRest := []fugue.Message{msg(fugue.RoleUser, "hello")}
	if !reflect.DeepEqual(rest, wantRest) {
		t.Errorf("rest = %v, want %v", rest, wantRest)
	}
}

func TestSplitSystem_MidConversationSystemErrors(t *testing.T) {
	in := []fugue.Message{
		msg(fugue.RoleUser, "hello"),
		msg(fugue.RoleSystem, "INTERRUPT"),
		msg(fugue.RoleAssistant, "hi"),
	}
	_, _, err := splitSystem(in, "")
	if err == nil {
		t.Fatal("expected error for mid-conversation RoleSystem")
	}
	if !strings.Contains(err.Error(), "system") {
		t.Errorf("error should mention system, got: %v", err)
	}
}

func TestToAPIMessages_EmptyInputErrors(t *testing.T) {
	if _, err := toAPIMessages(nil); err == nil {
		t.Fatal("expected error for nil input")
	}
	if _, err := toAPIMessages([]fugue.Message{}); err == nil {
		t.Fatal("expected error for zero-length input")
	}
}

// firstTextOf walks the first text block of a MessageParam.
func firstTextOf(m sdk.MessageParam) string {
	for _, b := range m.Content {
		if b.OfText != nil {
			return b.OfText.Text
		}
	}
	return ""
}

func TestToAPIMessages_TextRoundTrip(t *testing.T) {
	in := []fugue.Message{
		msg(fugue.RoleUser, "hello"),
		msg(fugue.RoleAssistant, "hi back"),
		msg(fugue.RoleUser, "how are you"),
	}
	got, err := toAPIMessages(in)
	if err != nil {
		t.Fatalf("toAPIMessages: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("want 3 messages, got %d", len(got))
	}
	wantRoles := []sdk.MessageParamRole{
		sdk.MessageParamRoleUser,
		sdk.MessageParamRoleAssistant,
		sdk.MessageParamRoleUser,
	}
	wantTexts := []string{"hello", "hi back", "how are you"}
	for i, m := range got {
		if m.Role != wantRoles[i] {
			t.Errorf("msg %d role = %q, want %q", i, m.Role, wantRoles[i])
		}
		if text := firstTextOf(m); text != wantTexts[i] {
			t.Errorf("msg %d text = %q, want %q", i, text, wantTexts[i])
		}
	}
}

func TestFromAPIResponse_TextOnly(t *testing.T) {
	// Build a Message manually. ContentBlockUnion is a flattened union with
	// Type discriminator + variant fields populated.
	resp := &sdk.Message{
		Content: []sdk.ContentBlockUnion{
			{Type: "text", Text: "hello world"},
		},
		StopReason: sdk.StopReasonEndTurn,
	}
	got, err := fromAPIResponse(resp)
	if err != nil {
		t.Fatalf("fromAPIResponse: %v", err)
	}
	if got.Role != fugue.RoleAssistant {
		t.Errorf("role = %v, want assistant", got.Role)
	}
	if len(got.Content) != 1 {
		t.Fatalf("want 1 content part, got %d", len(got.Content))
	}
	if txt, ok := got.Content[0].(fugue.Text); !ok || txt.Text != "hello world" {
		t.Errorf("content[0] = %v, want Text{hello world}", got.Content[0])
	}
	if got.Name != string(sdk.StopReasonEndTurn) {
		t.Errorf("Name = %q, want %q", got.Name, sdk.StopReasonEndTurn)
	}
}

// Agents in a Parallel share the messages they are given, and a frame's
// arguments sit in a buffer that the SDK goes on filling. Whoever appends to a
// part of a message must get a copy.
func TestFromAPIResponse_AppendingCopies(t *testing.T) {
	var resp sdk.Message
	for range 3 { // append makes room for 4
		resp.Content = append(resp.Content,
			sdk.ContentBlockUnion{Type: "text", Text: "a"},
			sdk.ContentBlockUnion{Type: "tool_use", ID: "u", Name: "act", Input: append(make(json.RawMessage, 0, 64), `{"n":1`...)})
	}
	m, err := fromAPIResponse(&resp)
	if err != nil {
		t.Fatal(err)
	}
	one, _ := append(m.Content, fugue.Text{Text: "one"}), append(m.Content, fugue.Text{Text: "two"})
	if got := one[len(one)-1]; got != (fugue.Text{Text: "one"}) {
		t.Errorf("Content: the first one to append now has %v", got)
	}
	calls, _ := append(m.ToolCalls, fugue.ToolCall{ID: "one"}), append(m.ToolCalls, fugue.ToolCall{ID: "two"})
	if got := calls[len(calls)-1].ID; got != "one" {
		t.Errorf("ToolCalls: the first one to append now has %v", got)
	}
	args, _ := append(m.ToolCalls[0].Arguments, "2}"...), append(resp.Content[1].Input, "3}"...)
	if got := string(args); got != `{"n":12}` {
		t.Errorf("Arguments: the one who appended to a frame now has %s", got)
	}
}

// hasBase64ImageBlock returns true if m has an image block whose source is
// base64 with the given media type and decoded bytes equal to wantBytes.
func hasBase64ImageBlock(m sdk.MessageParam, mime string, wantBytes []byte) bool {
	for _, b := range m.Content {
		if b.OfImage == nil {
			continue
		}
		src := b.OfImage.Source.OfBase64
		if src == nil {
			continue
		}
		if string(src.MediaType) == mime && src.Data == base64.StdEncoding.EncodeToString(wantBytes) {
			return true
		}
	}
	return false
}

// hasURLImageBlock returns true if m has an image block with source URL == wantURL.
func hasURLImageBlock(m sdk.MessageParam, wantURL string) bool {
	for _, b := range m.Content {
		if b.OfImage == nil {
			continue
		}
		src := b.OfImage.Source.OfURL
		if src == nil {
			continue
		}
		if src.URL == wantURL {
			return true
		}
	}
	return false
}

func TestToAPIMessages_ImageWithData(t *testing.T) {
	imgBytes := []byte{0x89, 0x50, 0x4E, 0x47}
	in := []fugue.Message{{
		Role: fugue.RoleUser,
		Content: []fugue.Part{
			fugue.Image{MIMEType: "image/png", Data: imgBytes},
			fugue.Text{Text: "what's in this image?"},
		},
	}}
	got, err := toAPIMessages(in)
	if err != nil {
		t.Fatalf("toAPIMessages: %v", err)
	}
	if !hasBase64ImageBlock(got[0], "image/png", imgBytes) {
		t.Errorf("expected base64 image block in message content")
	}
}

func TestToAPIMessages_ImageWithURL(t *testing.T) {
	in := []fugue.Message{{
		Role: fugue.RoleUser,
		Content: []fugue.Part{
			fugue.Image{URL: "https://example.com/x.png"},
		},
	}}
	got, err := toAPIMessages(in)
	if err != nil {
		t.Fatalf("toAPIMessages: %v", err)
	}
	if !hasURLImageBlock(got[0], "https://example.com/x.png") {
		t.Errorf("expected URL image block")
	}
}

// hasToolUseBlock returns true if m has a tool_use block with matching id+name.
func hasToolUseBlock(m sdk.MessageParam, id, name string) bool {
	for _, b := range m.Content {
		if b.OfToolUse == nil {
			continue
		}
		if b.OfToolUse.ID == id && b.OfToolUse.Name == name {
			return true
		}
	}
	return false
}

// hasToolResultBlock returns true if m has a tool_result block with matching
// tool_use_id and content text equal to wantText.
func hasToolResultBlock(m sdk.MessageParam, toolUseID, wantText string) bool {
	for _, b := range m.Content {
		if b.OfToolResult == nil || b.OfToolResult.ToolUseID != toolUseID {
			continue
		}
		for _, c := range b.OfToolResult.Content {
			if t := c.GetText(); t != nil && *t == wantText {
				return true
			}
		}
	}
	return false
}

func isUserRole(m sdk.MessageParam) bool {
	return m.Role == sdk.MessageParamRoleUser
}

func TestFromAPIResponse_ToolUseBecomesToolCalls(t *testing.T) {
	resp := &sdk.Message{
		Content: []sdk.ContentBlockUnion{
			{Type: "text", Text: "let me check the weather"},
			{Type: "tool_use", ID: "toolu_123", Name: "get_weather", Input: json.RawMessage(`{"city":"NYC"}`)},
		},
		StopReason: sdk.StopReasonToolUse,
	}
	got, err := fromAPIResponse(resp)
	if err != nil {
		t.Fatalf("fromAPIResponse: %v", err)
	}
	if len(got.ToolCalls) != 1 {
		t.Fatalf("want 1 tool call, got %d", len(got.ToolCalls))
	}
	tc := got.ToolCalls[0]
	if tc.ID != "toolu_123" || tc.Name != "get_weather" {
		t.Errorf("tool call mismatch: %+v", tc)
	}
	if string(tc.Arguments) != `{"city":"NYC"}` {
		t.Errorf("Arguments = %s, want %s", tc.Arguments, `{"city":"NYC"}`)
	}
}

func TestToAPIMessages_AssistantWithToolCalls(t *testing.T) {
	in := []fugue.Message{
		msg(fugue.RoleUser, "weather please"),
		{
			Role:    fugue.RoleAssistant,
			Content: []fugue.Part{fugue.Text{Text: "checking"}},
			ToolCalls: []fugue.ToolCall{{
				ID: "toolu_1", Name: "weather", Arguments: json.RawMessage(`{"city":"NYC"}`),
			}},
		},
	}
	got, err := toAPIMessages(in)
	if err != nil {
		t.Fatalf("toAPIMessages: %v", err)
	}
	if !hasToolUseBlock(got[1], "toolu_1", "weather") {
		t.Errorf("expected tool_use block in assistant message")
	}
}

func TestToAPIMessages_RoleToolBecomesUserToolResult(t *testing.T) {
	in := []fugue.Message{
		msg(fugue.RoleUser, "weather please"),
		{
			Role: fugue.RoleAssistant,
			ToolCalls: []fugue.ToolCall{{
				ID: "toolu_1", Name: "weather", Arguments: json.RawMessage(`{}`),
			}},
		},
		{
			Role:       fugue.RoleTool,
			ToolCallID: "toolu_1",
			Content:    []fugue.Part{fugue.Text{Text: "72F sunny"}},
		},
	}
	got, err := toAPIMessages(in)
	if err != nil {
		t.Fatalf("toAPIMessages: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("want 3 messages, got %d", len(got))
	}
	if !isUserRole(got[2]) {
		t.Errorf("tool result message should have user role, got %v", got[2].Role)
	}
	if !hasToolResultBlock(got[2], "toolu_1", "72F sunny") {
		t.Errorf("expected tool_result block")
	}
}

func TestToAPIMessages_ConsecutiveRoleToolsCollapse(t *testing.T) {
	in := []fugue.Message{
		msg(fugue.RoleUser, "two tools"),
		{Role: fugue.RoleAssistant, ToolCalls: []fugue.ToolCall{
			{ID: "a", Name: "x", Arguments: json.RawMessage(`{}`)},
			{ID: "b", Name: "y", Arguments: json.RawMessage(`{}`)},
		}},
		{Role: fugue.RoleTool, ToolCallID: "a", Content: []fugue.Part{fugue.Text{Text: "ra"}}},
		{Role: fugue.RoleTool, ToolCallID: "b", Content: []fugue.Part{fugue.Text{Text: "rb"}}},
	}
	got, err := toAPIMessages(in)
	if err != nil {
		t.Fatalf("toAPIMessages: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("want 3 messages (consecutive tool results collapse), got %d", len(got))
	}
	if !hasToolResultBlock(got[2], "a", "ra") || !hasToolResultBlock(got[2], "b", "rb") {
		t.Errorf("expected both tool_result blocks in collapsed message")
	}
}

func TestToAPIMessages_RoleToolWithoutIDErrors(t *testing.T) {
	in := []fugue.Message{
		msg(fugue.RoleUser, "x"),
		{Role: fugue.RoleTool, Content: []fugue.Part{fugue.Text{Text: "no id"}}},
	}
	if _, err := toAPIMessages(in); err == nil {
		t.Fatal("expected error for RoleTool without ToolCallID")
	}
}

// blockCount returns the number of content blocks in a MessageParam.
func blockCount(m sdk.MessageParam) int { return len(m.Content) }

func TestToAPIMessages_ReasoningPartDropped(t *testing.T) {
	in := []fugue.Message{
		msg(fugue.RoleUser, "hi"),
		{Role: fugue.RoleAssistant, Content: []fugue.Part{
			fugue.Reasoning{Text: "internal thoughts"},
			fugue.Text{Text: "visible text"},
		}},
	}
	got, err := toAPIMessages(in)
	if err != nil {
		t.Fatalf("toAPIMessages: %v", err)
	}
	if blockCount(got[1]) != 1 {
		t.Errorf("expected 1 block (Reasoning dropped), got %d", blockCount(got[1]))
	}
}

func TestFromAPIResponse_ThinkingBecomesReasoning(t *testing.T) {
	resp := &sdk.Message{
		Content: []sdk.ContentBlockUnion{
			{Type: "thinking", Thinking: "step 1: ..."},
			{Type: "text", Text: "visible answer"},
		},
		StopReason: sdk.StopReasonEndTurn,
	}
	got, err := fromAPIResponse(resp)
	if err != nil {
		t.Fatalf("fromAPIResponse: %v", err)
	}
	if len(got.Content) != 2 {
		t.Fatalf("want 2 parts, got %d", len(got.Content))
	}
	if r, ok := got.Content[0].(fugue.Reasoning); !ok || r.Text != "step 1: ..." {
		t.Errorf("content[0] = %v, want Reasoning", got.Content[0])
	}
	if txt, ok := got.Content[1].(fugue.Text); !ok || txt.Text != "visible answer" {
		t.Errorf("content[1] = %v, want Text", got.Content[1])
	}
}

func TestInvoke_HappyPath(t *testing.T) {
	respJSON := `{
		"id": "msg_abc",
		"type": "message",
		"role": "assistant",
		"model": "claude-sonnet-4-6",
		"content": [{"type":"text","text":"hello yourself"}],
		"stop_reason": "end_turn",
		"usage": {"input_tokens":5,"output_tokens":3}
	}`
	ft := &fakeTransport{responses: []*http.Response{okResponse(respJSON)}}
	a := newAgentWithTransport("claude-sonnet-4-6", ft)

	got, err := a.Invoke(context.Background(), []fugue.Message{msg(fugue.RoleUser, "hello")})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if len(got) != 1 {
		t.Fatalf("want 1 returned message, got %d", len(got))
	}
	m := got[0]
	if m.Role != fugue.RoleAssistant {
		t.Errorf("role = %v, want assistant", m.Role)
	}
	if txt, ok := m.Content[0].(fugue.Text); !ok || txt.Text != "hello yourself" {
		t.Errorf("content[0] = %v, want hello yourself", m.Content[0])
	}
	if m.Name != "end_turn" {
		t.Errorf("Name = %q, want end_turn", m.Name)
	}
	if len(ft.requests) != 1 {
		t.Errorf("want 1 HTTP request, got %d", len(ft.requests))
	}
}

func TestInvoke_SDKErrorPassesThrough(t *testing.T) {
	// SDK retries 5xx with backoff. Provide multiple fresh-body responses
	// so the fakeTransport doesn't run out before retries exhaust.
	responses := make([]*http.Response, 0, 5)
	for i := 0; i < 5; i++ {
		responses = append(responses, &http.Response{
			StatusCode: 500,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"type":"error","error":{"type":"api_error","message":"boom"}}`)),
		})
	}
	ft := &fakeTransport{responses: responses}
	a := newAgentWithTransport("claude-sonnet-4-6", ft, WithMaxTokens(8))

	_, err := a.Invoke(context.Background(), []fugue.Message{msg(fugue.RoleUser, "x")})
	if err == nil {
		t.Fatal("expected error from 500 response")
	}
	// Don't assert wording — just that the error surfaced. Our contract is
	// "pass SDK errors through unwrapped"; the SDK formats them in its own style.
}

// streamingResponseTwoTextDeltas builds an SSE response: one text block,
// two deltas ("hel" + "lo"), then message_stop.
func streamingResponseTwoTextDeltas() *http.Response {
	events := []string{
		"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-sonnet-4-6\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n",
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hel\"}}\n\n",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}\n\n",
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":2}}\n\n",
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
	}
	return sseResponse(events...)
}

type readerFunc func([]byte) (int, error)

func (f readerFunc) Read(p []byte) (int, error) { return f(p) }

func TestStream_ContextCancelSurfacesError(t *testing.T) {
	resp := streamingResponseTwoTextDeltas()
	ft := &fakeTransport{responses: []*http.Response{resp}}
	a := newAgentWithTransport("claude-sonnet-4-6", ft)

	// Like a real connection, the body fails once its request is cancelled. The
	// caller does that at the first frame, before anything else is read.
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	start, rest, _ := bytes.Cut(body, []byte("\n\n"))
	unread := bytes.NewReader(rest)
	resp.Body = io.NopCloser(io.MultiReader(bytes.NewReader(start), strings.NewReader("\n\n"), readerFunc(func(p []byte) (int, error) {
		if err := ft.requests[0].Context().Err(); err != nil {
			return 0, err
		}
		return unread.Read(p)
	})))

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var sawErr error
	frames := 0
	for _, err := range a.Stream(ctx, []fugue.Message{msg(fugue.RoleUser, "hi")}) {
		if err != nil {
			sawErr = err
			break
		}
		frames++
		cancel()
	}
	if !errors.Is(sawErr, context.Canceled) || frames != 1 {
		t.Errorf("err = %v after %d frames, want context.Canceled after 1", sawErr, frames)
	}
}

func TestInvoke_ContextCancelSurfacesError(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	client := sdk.NewClient(option.WithAPIKey("k"), option.WithHTTPClient(&http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			cancel() // while the request is under way
			if err := r.Context().Err(); err != nil {
				return nil, err
			}
			return textResponse("too late"), nil
		}),
	}))
	if out, err := New("m", WithClient(&client)).Invoke(ctx, hi); !errors.Is(err, context.Canceled) {
		t.Errorf("got %v, err = %v; want context.Canceled", out, err)
	}
}

func TestStream_ConsumerCancelClosesBody(t *testing.T) {
	ft := &fakeTransport{responses: []*http.Response{streamingResponseTwoTextDeltas()}}
	a := newAgentWithTransport("claude-sonnet-4-6", ft)

	count := 0
	for _, err := range a.Stream(context.Background(), []fugue.Message{msg(fugue.RoleUser, "hi")}) {
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
		count++
		if count >= 1 {
			break
		}
	}

	if ft.closeCalls != 1 {
		t.Errorf("expected response body to be closed exactly once, got %d", ft.closeCalls)
	}
}

func TestStream_CumulativeDeltas(t *testing.T) {
	ft := &fakeTransport{responses: []*http.Response{streamingResponseTwoTextDeltas()}}
	a := newAgentWithTransport("claude-sonnet-4-6", ft)

	var frames []fugue.Event[[]fugue.Message]
	for ev, err := range a.Stream(context.Background(), []fugue.Message{msg(fugue.RoleUser, "hi")}) {
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
		frames = append(frames, ev)
	}

	if len(frames) == 0 {
		t.Fatal("expected at least one frame")
	}
	// Only the last frame has Done=true.
	for i, f := range frames[:len(frames)-1] {
		if f.Done {
			t.Errorf("frame %d should have Done=false", i)
		}
	}
	last := frames[len(frames)-1]
	if !last.Done {
		t.Errorf("final frame should have Done=true")
	}
	// Cumulative: last frame's text equals "hello".
	if len(last.Delta) != 1 {
		t.Fatalf("final frame should have 1 message, got %d", len(last.Delta))
	}
	finalMsg := last.Delta[0]
	if len(finalMsg.Content) == 0 {
		t.Fatal("final message has no content")
	}
	if txt, ok := finalMsg.Content[0].(fugue.Text); !ok || txt.Text != "hello" {
		t.Errorf("final cumulative text = %v, want hello", finalMsg.Content[0])
	}
	// Monotonic: text length never shrinks across frames.
	prevLen := -1
	for i, f := range frames {
		if len(f.Delta) == 0 || len(f.Delta[0].Content) == 0 {
			continue
		}
		if txt, ok := f.Delta[0].Content[0].(fugue.Text); ok {
			if prevLen >= 0 && len(txt.Text) < prevLen {
				t.Errorf("frame %d text shrank: %d < %d (not cumulative)", i, len(txt.Text), prevLen)
			}
			prevLen = len(txt.Text)
		}
	}
}

func TestToAPIMessages_RoleToolIsErrorPropagates(t *testing.T) {
	in := []fugue.Message{
		msg(fugue.RoleUser, "weather please"),
		{
			Role: fugue.RoleAssistant,
			ToolCalls: []fugue.ToolCall{{
				ID: "toolu_1", Name: "weather", Arguments: json.RawMessage(`{}`),
			}},
		},
		{
			Role:       fugue.RoleTool,
			ToolCallID: "toolu_1",
			Content:    []fugue.Part{fugue.Text{Text: "rate limited"}},
			IsError:    true,
		},
	}
	got, err := toAPIMessages(in)
	if err != nil {
		t.Fatalf("toAPIMessages: %v", err)
	}
	for _, b := range got[2].Content {
		if b.OfToolResult != nil && b.OfToolResult.ToolUseID == "toolu_1" {
			if b.OfToolResult.IsError.Value != true {
				t.Errorf("IsError = %v, want true", b.OfToolResult.IsError.Value)
			}
			return
		}
	}
	t.Fatal("expected tool_result block with IsError=true")
}

func TestWithTools_DuplicateNamePanics(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected panic on duplicate tool name")
		}
	}()
	t1 := fugue.RawTool("dup", "first", nil,
		func(_ context.Context, _ json.RawMessage) (json.RawMessage, error) { return nil, nil })
	t2 := fugue.RawTool("dup", "second", nil,
		func(_ context.Context, _ json.RawMessage) (json.RawMessage, error) { return nil, nil })
	New("claude-sonnet-4-6", WithTools(t1, t2))
}

func TestWithTools_DefaultMaxStepsIs8WhenToolsPresent(t *testing.T) {
	tool := fugue.RawTool("noop", "no op", json.RawMessage(`{}`),
		func(_ context.Context, _ json.RawMessage) (json.RawMessage, error) { return nil, nil })
	a := New("claude-sonnet-4-6", WithTools(tool)).(*agent)
	if a.cfg.maxSteps != 8 {
		t.Errorf("maxSteps = %d, want 8", a.cfg.maxSteps)
	}
}

func TestWithMaxSteps_Overrides(t *testing.T) {
	tool := fugue.RawTool("noop", "no op", json.RawMessage(`{}`),
		func(_ context.Context, _ json.RawMessage) (json.RawMessage, error) { return nil, nil })
	a := New("claude-sonnet-4-6", WithTools(tool), WithMaxSteps(3)).(*agent)
	if a.cfg.maxSteps != 3 {
		t.Errorf("maxSteps = %d, want 3", a.cfg.maxSteps)
	}
}

func TestWithTools_CrossCallDuplicatePanics(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected panic on cross-call duplicate tool name")
		}
	}()
	t1 := fugue.RawTool("dup", "first", nil,
		func(_ context.Context, _ json.RawMessage) (json.RawMessage, error) { return nil, nil })
	t2 := fugue.RawTool("dup", "second", nil,
		func(_ context.Context, _ json.RawMessage) (json.RawMessage, error) { return nil, nil })
	New("claude-sonnet-4-6", WithTools(t1), WithTools(t2))
}

func TestBuildParams_InjectsTools(t *testing.T) {
	tool := fugue.RawTool("search", "search the corpus",
		json.RawMessage(`{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}`),
		func(_ context.Context, _ json.RawMessage) (json.RawMessage, error) { return nil, nil })
	a := New("claude-sonnet-4-6", WithTools(tool)).(*agent)

	params, err := a.buildParams([]fugue.Message{msg(fugue.RoleUser, "hi")})
	if err != nil {
		t.Fatalf("buildParams: %v", err)
	}
	if len(params.Tools) != 1 {
		t.Fatalf("want 1 tool in params, got %d", len(params.Tools))
	}
	got := params.Tools[0].OfTool
	if got == nil {
		t.Fatal("OfTool should be set")
	}
	if got.Name != "search" {
		t.Errorf("Name = %q, want search", got.Name)
	}
	if got.Description.Value != "search the corpus" {
		t.Errorf("Description = %q, want search the corpus", got.Description.Value)
	}
	schema, err := json.Marshal(got.InputSchema)
	if err != nil {
		t.Fatalf("marshal schema: %v", err)
	}
	if want := `{"properties":{"q":{"type":"string"}},"required":["q"],"type":"object"}`; string(schema) != want {
		t.Errorf("InputSchema = %s, want %s", schema, want)
	}
}
