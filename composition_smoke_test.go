package fugue

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// Smoke test for cross-combinator composition. Catches the input-duplication
// regression that prompted the Parallel output-shape fix.
func TestComposition_SequentialOfParallel(t *testing.T) {
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "out-a")}}
	b := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "out-b")}}
	c := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "out-c")}}

	in := []Message{msg(RoleUser, "hi")}
	got, err := Sequential(a, Parallel(b, c)).Invoke(context.Background(), in)
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}

	want := []Message{
		msg(RoleAssistant, "out-a"),
		msg(RoleAssistant, "out-b"),
		msg(RoleAssistant, "out-c"),
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("Sequential(a, Parallel(b, c)) duplicated input\n got: %v\nwant: %v", got, want)
	}
}

func TestComposition_SequentialOfRouter(t *testing.T) {
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "answer-a")}}
	b := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "answer-b")}}

	classifier := agentFunc(func(ctx context.Context, in []Message) ([]Message, error) {
		return []Message{msg(RoleAssistant, "classified-as-a")}, nil
	})
	decide := func(ctx context.Context, in []Message) (string, error) {
		// A real router would inspect the classifier's output (last message).
		return "a", nil
	}

	in := []Message{msg(RoleUser, "hi")}
	got, err := Sequential(classifier, Router(decide, map[string]Agent{"a": a, "b": b})).Invoke(context.Background(), in)
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}

	want := []Message{
		msg(RoleAssistant, "classified-as-a"),
		msg(RoleAssistant, "answer-a"),
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("Sequential(classifier, Router(...)) composition mismatch\n got: %v\nwant: %v", got, want)
	}
}

// stubToolAgent is a fake fugue.Agent that returns a fixed trace.
// Mimics a tool-using agent (multi-message output) without needing a real
// Anthropic adapter. Used to pin that Sequential/Router compose with the
// multi-message shape produced by invokeWithTools.
type stubToolAgent struct {
	trace []Message
}

func (s *stubToolAgent) Invoke(_ context.Context, _ []Message) ([]Message, error) {
	return s.trace, nil
}

func (s *stubToolAgent) Stream(_ context.Context, _ []Message) iter.Seq2[Event[[]Message], error] {
	return func(yield func(Event[[]Message], error) bool) {
		yield(Event[[]Message]{Delta: s.trace, Done: true}, nil)
	}
}

func TestComposition_SequentialOfToolUsingAgent(t *testing.T) {
	toolAgent := &stubToolAgent{trace: []Message{
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "u1", Name: "f", Arguments: []byte(`{}`)}}},
		{Role: RoleTool, ToolCallID: "u1", Content: []Part{Text{Text: "result"}}},
		{Role: RoleAssistant, Content: []Part{Text{Text: "final"}}},
	}}
	// downstream "formatter" prefixes the last text with "OUT:".
	formatter := AgentFunc(func(_ context.Context, in []Message) ([]Message, error) {
		last := in[len(in)-1]
		var text string
		if t, ok := last.Content[0].(Text); ok {
			text = t.Text
		}
		return []Message{{Role: RoleAssistant, Content: []Part{Text{Text: "OUT:" + text}}}}, nil
	})

	pipeline := Sequential(toolAgent, formatter)
	out, err := pipeline.Invoke(context.Background(), []Message{{Role: RoleUser, Content: []Part{Text{Text: "go"}}}})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	// Sequential returns every stage's output. Find the formatter's.
	found := false
	for _, m := range out {
		if len(m.Content) > 0 {
			if t, ok := m.Content[0].(Text); ok && t.Text == "OUT:final" {
				found = true
				break
			}
		}
	}
	if !found {
		t.Errorf("expected formatter output OUT:final in trace, got %+v", out)
	}
}

func TestComposition_RouterOfToolUsingAgent(t *testing.T) {
	toolAgent := &stubToolAgent{trace: []Message{
		{Role: RoleAssistant, Content: []Part{Text{Text: "tool-using answer"}}},
	}}
	plain := AgentFunc(func(_ context.Context, _ []Message) ([]Message, error) {
		return []Message{{Role: RoleAssistant, Content: []Part{Text{Text: "plain answer"}}}}, nil
	})
	r := Router(
		func(_ context.Context, _ []Message) (string, error) { return "tool", nil },
		map[string]Agent{"tool": toolAgent, "plain": plain},
	)
	out, err := r.Invoke(context.Background(), []Message{{Role: RoleUser, Content: []Part{Text{Text: "x"}}}})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if len(out) != 1 {
		t.Fatalf("expected 1 message in out, got %d", len(out))
	}
	if txt, ok := out[0].Content[0].(Text); !ok || txt.Text != "tool-using answer" {
		t.Errorf("router did not forward tool-using agent's trace verbatim: %+v", out)
	}
}

// say is an agent that replies with one fixed assistant message.
func say(text string) Agent {
	return AgentFunc(func(context.Context, []Message) ([]Message, error) {
		return []Message{msg(RoleAssistant, text)}, nil
	})
}

// texts flattens messages to their text, for readable comparisons.
func texts(ms []Message) string {
	var out []string
	for _, m := range ms {
		for _, p := range m.Content {
			if t, ok := p.(Text); ok {
				out = append(out, t.Text)
			}
		}
	}
	return strings.Join(out, " ")
}

// wrapper is a type like those that users put around an agent, for retries or
// timeouts. The combinators cannot see what is in it.
type wrapper struct{ Agent }

// outcome is what an agent produced. For Stream that is its last frame, before
// the error if there is one.
type outcome struct {
	out  []Message
	done bool // whether Stream's last frame said so; true for Invoke without an error
	err  error
}

// run gives the outcome of both of a's methods.
func run(ctx context.Context, a Agent, in []Message) map[string]outcome {
	return map[string]outcome{"Invoke": runOne(ctx, "Invoke", a, in), "Stream": runOne(ctx, "Stream", a, in)}
}

func runOne(ctx context.Context, method string, a Agent, in []Message) (got outcome) {
	if method == "Invoke" {
		got.out, got.err = a.Invoke(ctx, in)
		got.done = got.err == nil
		return got
	}
	for ev, err := range a.Stream(ctx, in) {
		if err != nil {
			got.err = err
			break
		}
		got.out, got.done = ev.Delta, ev.Done
	}
	return got
}

// Every way of nesting combinators must produce each message exactly once and
// never the input, also through a type of the user's own, and Stream's terminal
// frame must equal what Invoke returns.
func TestComposition_NestingLosesAndDuplicatesNothing(t *testing.T) {
	route := func(a Agent) Agent {
		return Router(func(context.Context, []Message) (string, error) { return "k", nil }, map[string]Agent{"k": a})
	}
	ab := Sequential(say("a"), say("b"))
	one := Sequential(say("a"))

	for _, tc := range []struct {
		name  string
		agent Agent
		want  string
	}{
		{"Seq(a,b)", ab, "a b"},
		{"Seq(x,Seq(a,b))", Sequential(say("x"), ab), "x a b"},
		{"Seq(Seq(a,b),x)", Sequential(ab, say("x")), "a b x"},
		{"Seq(x,Router(Seq(a,b)))", Sequential(say("x"), route(ab)), "x a b"},
		{"Seq(x,Router(Router(Seq(a,b))))", Sequential(say("x"), route(route(ab))), "x a b"},
		{"Seq(x,Par(Seq(a,b),y))", Sequential(say("x"), Parallel(ab, say("y"))), "x a b y"},
		{"Par(Seq(a,b),y)", Parallel(ab, say("y")), "a b y"},
		{"Par(Seq(a,b))", Parallel(ab), "a b"},
		{"Par(Router(Seq(a,b)))", Parallel(route(ab)), "a b"},
		{"Seq(x,Seq(a,silent))", Sequential(say("x"), Sequential(say("a"), &streamlessAgent{})), "x a"},
		{"Par(Router(Seq(a,b)),y)", Parallel(route(ab), say("y")), "a b y"},
		{"Router(Seq(a,b))", route(ab), "a b"},
		{"Seq(a)", one, "a"},
		{"Seq(x,Seq(a))", Sequential(say("x"), one), "x a"},
		{"Par(Seq(a),y)", Parallel(one, say("y")), "a y"},
		{"Router(Seq(a))", route(one), "a"},
		{"Seq(x,Router(Seq(a)))", Sequential(say("x"), route(one)), "x a"},
		{"Router(a)", route(say("a")), "a"},
		{"wrapped Seq(a,b)", wrapper{ab}, "a b"},
		{"Seq(x,wrapped Seq(a,b),y)", Sequential(say("x"), wrapper{ab}, say("y")), "x a b y"},
		{"Seq(x,Router(wrapped Seq(a,b)))", Sequential(say("x"), route(wrapper{ab})), "x a b"},
		{"Par(wrapped Seq(a,b),y)", Parallel(wrapper{ab}, say("y")), "a b y"},
		{"Seq(x,wrapped Router(Seq(a,b)))", Sequential(say("x"), wrapper{route(ab)}), "x a b"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for method, got := range run(context.Background(), tc.agent, []Message{msg(RoleUser, "in")}) {
				if got.err != nil || !got.done || texts(got.out) != tc.want {
					t.Errorf("%s = %q, done %v, %v; want %q", method, texts(got.out), got.done, got.err, tc.want)
				}
			}
		})
	}
}

func TestComposition_StageAfterNestedPipelineSeesAllOfIt(t *testing.T) {
	spy := &fakeAgent{streamFrames: []Event[[]Message]{{Done: true}}}
	pipeline := Sequential(Sequential(say("a"), say("b")), spy)
	in := []Message{msg(RoleUser, "in")}

	if _, err := pipeline.Invoke(context.Background(), in); err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if got := texts(spy.seenInvokeIn); got != "in a b" {
		t.Errorf("Invoke: next stage saw %q, want %q", got, "in a b")
	}

	for _, err := range pipeline.Stream(context.Background(), in) {
		if err != nil {
			t.Fatalf("Stream: %v", err)
		}
	}
	if got := texts(spy.seenStreamIn); got != "in a b" {
		t.Errorf("Stream: next stage saw %q, want %q", got, "in a b")
	}
}

func TestCombinators_PanicOnNilAgent(t *testing.T) {
	decide := func(context.Context, []Message) (string, error) { return "", nil }
	for name, build := range map[string]func(){
		"Sequential":      func() { Sequential(say("a"), nil) },
		"Sequential(nil)": func() { Sequential(nil) },
		"Parallel":        func() { Parallel(say("a"), nil) },
		"Parallel(nil)":   func() { Parallel(nil) },
		"Router":          func() { Router(decide, map[string]Agent{"k": nil}) },
	} {
		t.Run(name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Error("expected a panic at construction")
				}
			}()
			build()
		})
	}
}

func TestCombinators_StartNothingAfterTheDeadline(t *testing.T) {
	ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancel()
	var ran atomic.Int32
	spy := AgentFunc(func(context.Context, []Message) ([]Message, error) { ran.Add(1); return nil, nil })
	for name, a := range map[string]Agent{
		"Sequential":            Sequential(spy, spy),
		"Parallel":              Parallel(spy, spy),
		"Parallel of one agent": Parallel(spy),
		"Router":                Router(func(context.Context, []Message) (string, error) { return "k", nil }, map[string]Agent{"k": spy}),
	} {
		for method, got := range run(ctx, a, nil) {
			if !errors.Is(got.err, context.DeadlineExceeded) {
				t.Errorf("%s.%s: err = %v, want DeadlineExceeded", name, method, got.err)
			}
		}
	}
	if n := ran.Load(); n != 0 {
		t.Errorf("%d agents ran", n)
	}
}

// A server builds its agents once and uses them for every request.
func TestCombinators_ConcurrentUseIsSafe(t *testing.T) {
	echo := AgentFunc(func(_ context.Context, in []Message) ([]Message, error) { return in[:1:1], nil })
	for name, tc := range map[string]struct {
		agent Agent
		want  string
	}{
		"Sequential":                 {Sequential(echo, echo), "%[1]s %[1]s"},
		"Parallel":                   {Parallel(echo, echo), "%[1]s %[1]s"},
		"Sequential(echo, Parallel)": {Sequential(echo, Parallel(echo, echo)), "%[1]s %[1]s %[1]s"},
		"Parallel(echo, Sequential)": {Parallel(echo, Sequential(echo, echo)), "%[1]s %[1]s %[1]s"},
		"Parallel(Parallel of one)":  {Parallel(Parallel(echo)), "%[1]s"},
	} {
		var wg sync.WaitGroup
		for i := range 20 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				request := fmt.Sprintf("request-%d", i)
				for method, got := range run(context.Background(), tc.agent, []Message{msg(RoleUser, request)}) {
					if want := fmt.Sprintf(tc.want, request); got.err != nil || !got.done || texts(got.out) != want {
						t.Errorf("%s.%s = %q, done %v, %v; want %q", name, method, texts(got.out), got.done, got.err, want)
					}
				}
			}()
		}
		wg.Wait()
	}
}

// Stream only prepares; a sequence that nobody reads costs nothing.
func TestCombinators_StreamRunsNothingUntilRead(t *testing.T) {
	ran := false
	spy := AgentFunc(func(context.Context, []Message) ([]Message, error) { ran = true; return nil, nil })
	for name, a := range map[string]Agent{"AgentFunc": spy, "Sequential": Sequential(spy), "Parallel": Parallel(spy, say("a"))} {
		ran = false
		stream := a.Stream(context.Background(), nil)
		if ran {
			t.Errorf("%s ran before anything was read from the stream", name)
		}
		for range stream {
		}
		if !ran {
			t.Errorf("%s did not run", name)
		}
	}
}

// Without the caller's context an agent would not know its deadline.
func TestCombinators_PassTheContextOn(t *testing.T) {
	type key struct{}
	check := func(ctx context.Context) error {
		if ctx.Value(key{}) == nil {
			return errors.New("got another context than the caller's")
		}
		return nil
	}
	ctx := context.WithValue(context.Background(), key{}, "marked")

	spy := AgentFunc(func(ctx context.Context, _ []Message) ([]Message, error) { return nil, check(ctx) })
	decide := func(ctx context.Context, _ []Message) (string, error) { return "k", check(ctx) }
	for name, a := range map[string]Agent{
		"AgentFunc":  spy,
		"Sequential": Sequential(spy, spy),
		"Parallel":   Parallel(spy, spy),
		"Router":     Router(decide, map[string]Agent{"k": spy}),
	} {
		for method, got := range run(ctx, a, nil) {
			if got.err != nil {
				t.Errorf("%s.%s: %v", name, method, got.err)
			}
		}
	}

	for _, tool := range []ToolDef{
		Tool("Tool", "d", func(ctx context.Context, _ struct{}) (string, error) { return "", check(ctx) }),
		RawTool("RawTool", "d", nil, func(ctx context.Context, _ json.RawMessage) (json.RawMessage, error) { return nil, check(ctx) }),
	} {
		if out, isErr, err := tool.Invoke(ctx, json.RawMessage(`{}`)); isErr || err != nil {
			t.Errorf("%s: %s %v", tool.Name(), out, err)
		}
	}
}

// Nil is null in JSON, and an empty list is not.
func TestComposition_EmptyInputStaysAsItIs(t *testing.T) {
	for _, input := range [][]Message{nil, {}} {
		sees := AgentFunc(func(_ context.Context, in []Message) ([]Message, error) {
			if (in == nil) != (input == nil) {
				return nil, fmt.Errorf("got %#v, want %#v", in, input)
			}
			return nil, nil
		})
		for name, a := range map[string]Agent{"Sequential": Sequential(sees, sees), "Parallel": Parallel(sees, sees)} {
			if _, err := a.Invoke(context.Background(), input); err != nil {
				t.Errorf("%s: Invoke: %v", name, err)
			}
			for _, err := range a.Stream(context.Background(), input) {
				if err != nil {
					t.Errorf("%s: Stream: %v", name, err)
				}
			}
		}
	}
}
