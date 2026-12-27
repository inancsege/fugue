package fugue

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"reflect"
	"slices"
	"testing"
)

// fakeAgent is a controllable Agent for tests. Implements Runnable[[]Message, []Message].
//
// Invoke returns invokeOut and invokeErr (in that order — err overrides out).
// Stream emits each Event in streamFrames in order, then yields streamErr if non-nil.
// seenInvokeIn / seenStreamIn capture the input each method received, for assertions.
type fakeAgent struct {
	invokeOut    []Message
	invokeErr    error
	streamFrames []Event[[]Message]
	streamErr    error
	seenInvokeIn []Message
	seenStreamIn []Message
}

func (f *fakeAgent) Invoke(ctx context.Context, in []Message) ([]Message, error) {
	f.seenInvokeIn = append([]Message(nil), in...) // snapshot, defend against later mutation
	if f.invokeErr != nil {
		return nil, f.invokeErr
	}
	return f.invokeOut, nil
}

func (f *fakeAgent) Stream(ctx context.Context, in []Message) iter.Seq2[Event[[]Message], error] {
	f.seenStreamIn = append([]Message(nil), in...)
	return func(yield func(Event[[]Message], error) bool) {
		for _, ev := range f.streamFrames {
			if !yield(ev, nil) {
				return
			}
		}
		if f.streamErr != nil {
			yield(Event[[]Message]{}, f.streamErr)
		}
	}
}

// msg is a tiny helper for building text-only Messages in tests.
func msg(role Role, text string) Message {
	return Message{Role: role, Content: []Part{Text{Text: text}}}
}

func TestStageError_ErrorAndUnwrap(t *testing.T) {
	underlying := errors.New("provider rejected request")
	se := &StageError{
		Index:   2,
		Err:     underlying,
		Partial: []Message{msg(RoleUser, "hi")},
	}

	if got := se.Error(); got != "stage 2: provider rejected request" {
		t.Errorf("Error() = %q, want %q", got, "stage 2: provider rejected request")
	}
	if !errors.Is(se, underlying) {
		t.Errorf("errors.Is should find the wrapped error")
	}
	var asTarget *StageError
	if !errors.As(se, &asTarget) || asTarget.Index != 2 {
		t.Errorf("errors.As should recover *StageError with Index=2")
	}
}

func TestSequential_PanicsOnZeroAgents(t *testing.T) {
	defer func() {
		r := recover()
		if r == nil {
			t.Fatal("Sequential() should panic with zero agents")
		}
		if _, ok := r.(string); !ok {
			if _, ok := r.(error); !ok {
				t.Errorf("panic value should be string or error, got %T", r)
			}
		}
	}()
	Sequential()
}

func TestSequential_SingleAgentReturnsOnlyItsOutput(t *testing.T) {
	a := &fakeAgent{
		invokeOut: []Message{msg(RoleAssistant, "final")},
		streamFrames: []Event[[]Message]{
			{Delta: []Message{msg(RoleAssistant, "partial")}},
			{Delta: []Message{msg(RoleAssistant, "final")}, Done: true},
		},
	}
	in := []Message{msg(RoleUser, "q1"), msg(RoleAssistant, "a1"), msg(RoleUser, "q2")}
	want := []Message{msg(RoleAssistant, "final")}

	out, err := Sequential(a).Invoke(context.Background(), in)
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if !reflect.DeepEqual(out, want) {
		t.Errorf("Invoke = %v, want %v", out, want)
	}

	var frames []Event[[]Message]
	for ev, err := range Sequential(a).Stream(context.Background(), in) {
		if err != nil {
			t.Fatalf("Stream: %v", err)
		}
		frames = append(frames, ev)
	}
	wantFrames := []Event[[]Message]{
		{Delta: []Message{msg(RoleAssistant, "partial")}},
		{Delta: want, Done: true},
	}
	if !reflect.DeepEqual(frames, wantFrames) {
		t.Errorf("Stream frames = %v, want %v", frames, wantFrames)
	}
}

func TestSequential_SingleAgentWrapsErrors(t *testing.T) {
	boom := errors.New("boom")
	in := []Message{msg(RoleUser, "hi")}
	pipeline := Sequential(&fakeAgent{invokeErr: boom, streamErr: boom})

	_, invokeErr := pipeline.Invoke(context.Background(), in)
	var streamErr error
	for _, err := range pipeline.Stream(context.Background(), in) {
		streamErr = err
	}

	for name, err := range map[string]error{"Invoke": invokeErr, "Stream": streamErr} {
		var se *StageError
		if !errors.As(err, &se) {
			t.Errorf("%s: expected *StageError, got %T: %v", name, err, err)
			continue
		}
		if se.Index != 0 || !errors.Is(err, boom) || !reflect.DeepEqual(se.Partial, in) {
			t.Errorf("%s: got %+v, want Index 0, Err boom, Partial %v", name, *se, in)
		}
	}
}

func TestSequential_InvokeThreadsTranscript(t *testing.T) {
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-a")}}
	b := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-b")}}
	c := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-c")}}

	in := []Message{msg(RoleUser, "hello")}
	got, err := Sequential(a, b, c).Invoke(context.Background(), in)
	if err != nil {
		t.Fatalf("Invoke returned error: %v", err)
	}

	want := []Message{
		msg(RoleAssistant, "from-a"),
		msg(RoleAssistant, "from-b"),
		msg(RoleAssistant, "from-c"),
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("output mismatch\n got: %v\nwant: %v", got, want)
	}

	wantA := []Message{msg(RoleUser, "hello")}
	wantB := []Message{msg(RoleUser, "hello"), msg(RoleAssistant, "from-a")}
	wantC := []Message{msg(RoleUser, "hello"), msg(RoleAssistant, "from-a"), msg(RoleAssistant, "from-b")}
	if !reflect.DeepEqual(a.seenInvokeIn, wantA) {
		t.Errorf("a.seenInvokeIn = %v, want %v", a.seenInvokeIn, wantA)
	}
	if !reflect.DeepEqual(b.seenInvokeIn, wantB) {
		t.Errorf("b.seenInvokeIn = %v, want %v", b.seenInvokeIn, wantB)
	}
	if !reflect.DeepEqual(c.seenInvokeIn, wantC) {
		t.Errorf("c.seenInvokeIn = %v, want %v", c.seenInvokeIn, wantC)
	}
}

// An agent is told not to change its input. If one does, the caller's own
// history must stay as it was.
func TestSequential_AgentsCannotChangeTheCallersInput(t *testing.T) {
	changes := AgentFunc(func(_ context.Context, in []Message) ([]Message, error) {
		in[0] = msg(RoleUser, "changed")
		return nil, nil
	})
	in := []Message{msg(RoleUser, "hi")}
	for method, got := range run(context.Background(), Sequential(changes, changes), in) {
		if got.err != nil || texts(in) != "hi" {
			t.Errorf("%s left the caller with %q, %v; want %q", method, texts(in), got.err, "hi")
		}
	}
}

// The failed agent may still hold what it was given, and the caller has the
// input. A retry that appends to Partial must reach neither.
func TestStageError_PartialIsTheCallersAlone(t *testing.T) {
	for n := range 40 {
		in := slices.Grow(slices.Repeat([]Message{msg(RoleUser, "in")}, n), 8)
		var kept []Message
		fails := AgentFunc(func(_ context.Context, in []Message) ([]Message, error) {
			kept = append(in, msg(RoleAssistant, "kept"))
			return nil, errors.New("boom")
		})
		idle := AgentFunc(func(context.Context, []Message) ([]Message, error) { return nil, nil })
		for name, a := range map[string]Agent{"Sequential": Sequential(fails), "Parallel": Parallel(fails, idle)} {
			_, invokeErr := a.Invoke(context.Background(), in)
			errs := []error{invokeErr}
			keptBy := [][]Message{kept}
			for _, err := range a.Stream(context.Background(), in) {
				errs, keptBy = append(errs, err), append(keptBy, kept)
			}
			for i, err := range errs {
				var se *StageError
				if !errors.As(err, &se) {
					t.Fatalf("%s: err = %v, want a *StageError", name, err)
				}
				_ = append(se.Partial, msg(RoleUser, "retry"))
				if got := texts(keptBy[i][n:]); got != "kept" {
					t.Errorf("%s of %d messages: the agent now has %q", name, n, got)
				}
			}
			if got := in[:n+1][n]; got.Content != nil {
				t.Errorf("%s of %d messages: the caller's slice now has %v", name, n, got)
			}
		}
	}
}

func TestSequential_InvokeWrapsStageError(t *testing.T) {
	boom := errors.New("provider blew up")
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-a")}}
	b := &fakeAgent{invokeErr: boom}
	c := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-c")}}

	in := []Message{msg(RoleUser, "hi")}
	got, err := Sequential(a, b, c).Invoke(context.Background(), in)
	if want := []Message{msg(RoleAssistant, "from-a")}; !reflect.DeepEqual(got, want) {
		t.Errorf("on error, output = %v, want what a produced: %v", got, want)
	}
	if err == nil {
		t.Fatal("expected error, got nil")
	}

	var se *StageError
	if !errors.As(err, &se) {
		t.Fatalf("expected *StageError, got %T: %v", err, err)
	}
	if se.Index != 1 {
		t.Errorf("StageError.Index = %d, want 1", se.Index)
	}
	if !errors.Is(se, boom) {
		t.Errorf("errors.Is should find the underlying error")
	}

	wantPartial := []Message{msg(RoleUser, "hi"), msg(RoleAssistant, "from-a")}
	if !reflect.DeepEqual(se.Partial, wantPartial) {
		t.Errorf("StageError.Partial = %v, want %v", se.Partial, wantPartial)
	}

	if c.seenInvokeIn != nil {
		t.Errorf("agent c was invoked despite earlier failure: seenInvokeIn=%v", c.seenInvokeIn)
	}
}

// agentFunc adapts a function to Agent for tests. Stream is a no-op.
type agentFunc func(ctx context.Context, in []Message) ([]Message, error)

func (f agentFunc) Invoke(ctx context.Context, in []Message) ([]Message, error) {
	return f(ctx, in)
}
func (f agentFunc) Stream(ctx context.Context, in []Message) iter.Seq2[Event[[]Message], error] {
	return func(yield func(Event[[]Message], error) bool) {}
}

func TestSequential_InvokePropagatesContextCancel(t *testing.T) {
	stage0 := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-0")}}
	stage1 := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-1")}}

	ctx, cancel := context.WithCancel(context.Background())
	stage2 := agentFunc(func(ctx context.Context, in []Message) ([]Message, error) {
		cancel()
		return nil, ctx.Err()
	})

	in := []Message{msg(RoleUser, "hi")}
	_, err := Sequential(stage0, stage1, stage2).Invoke(ctx, in)
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	var se *StageError
	if !errors.As(err, &se) {
		t.Fatalf("expected *StageError, got %T: %v", err, err)
	}
	if se.Index != 2 {
		t.Errorf("StageError.Index = %d, want 2", se.Index)
	}
	if !errors.Is(se, context.Canceled) {
		t.Errorf("errors.Is should find context.Canceled, got: %v", se.Err)
	}
	wantPartial := []Message{
		msg(RoleUser, "hi"),
		msg(RoleAssistant, "from-0"),
		msg(RoleAssistant, "from-1"),
	}
	if !reflect.DeepEqual(se.Partial, wantPartial) {
		t.Errorf("StageError.Partial = %v, want %v", se.Partial, wantPartial)
	}
}

func TestSequential_StreamSingleAgentForwardsFrames(t *testing.T) {
	a := &fakeAgent{
		streamFrames: []Event[[]Message]{
			{Delta: []Message{msg(RoleAssistant, "partial")}, Done: false},
			{Delta: []Message{msg(RoleAssistant, "final")}, Done: true},
		},
	}
	noop := &fakeAgent{
		streamFrames: []Event[[]Message]{
			{Delta: nil, Done: true},
		},
	}

	var got []Event[[]Message]
	for ev, err := range Sequential(a, noop).Stream(context.Background(), []Message{msg(RoleUser, "hi")}) {
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
		got = append(got, ev)
	}

	if len(got) != 3 {
		t.Fatalf("expected 3 frames (a's 2 + noop's 1), got %d: %v", len(got), got)
	}
	if got[1].Done {
		t.Errorf("a's terminal frame should have Done=false, got Done=true")
	}
	if !got[2].Done {
		t.Errorf("final frame should have Done=true, got Done=false")
	}
}

func TestSequential_StreamThreadsTranscriptAcrossStages(t *testing.T) {
	a := &fakeAgent{
		streamFrames: []Event[[]Message]{
			{Delta: []Message{msg(RoleAssistant, "from-a")}, Done: true},
		},
	}
	b := &fakeAgent{
		streamFrames: []Event[[]Message]{
			{Delta: []Message{msg(RoleAssistant, "from-b")}, Done: true},
		},
	}

	in := []Message{msg(RoleUser, "hi")}
	for _, err := range Sequential(a, b).Stream(context.Background(), in) {
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
	}

	wantA := []Message{msg(RoleUser, "hi")}
	wantB := []Message{msg(RoleUser, "hi"), msg(RoleAssistant, "from-a")}
	if !reflect.DeepEqual(a.seenStreamIn, wantA) {
		t.Errorf("a.seenStreamIn = %v, want %v", a.seenStreamIn, wantA)
	}
	if !reflect.DeepEqual(b.seenStreamIn, wantB) {
		t.Errorf("b.seenStreamIn = %v, want %v", b.seenStreamIn, wantB)
	}
}

func TestSequential_StreamWrapsStageError(t *testing.T) {
	boom := errors.New("stream blew up")
	a := &fakeAgent{
		streamFrames: []Event[[]Message]{
			{Delta: []Message{msg(RoleAssistant, "from-a")}, Done: true},
		},
	}
	b := &fakeAgent{ // fails mid-reply: Partial is what it was given, not what it began
		streamFrames: []Event[[]Message]{{Delta: []Message{msg(RoleAssistant, "from-b")}}},
		streamErr:    boom,
	}
	c := &fakeAgent{
		streamFrames: []Event[[]Message]{
			{Delta: []Message{msg(RoleAssistant, "from-c")}, Done: true},
		},
	}

	in := []Message{msg(RoleUser, "hi")}
	var sawErr error
	for _, err := range Sequential(a, b, c).Stream(context.Background(), in) {
		if err != nil {
			sawErr = err
			break
		}
	}

	if sawErr == nil {
		t.Fatal("expected error, got nil")
	}
	var se *StageError
	if !errors.As(sawErr, &se) {
		t.Fatalf("expected *StageError, got %T: %v", sawErr, sawErr)
	}
	if se.Index != 1 {
		t.Errorf("StageError.Index = %d, want 1", se.Index)
	}
	if !errors.Is(se, boom) {
		t.Errorf("errors.Is should find the underlying error")
	}
	wantPartial := []Message{msg(RoleUser, "hi"), msg(RoleAssistant, "from-a")}
	if !reflect.DeepEqual(se.Partial, wantPartial) {
		t.Errorf("StageError.Partial = %v, want %v", se.Partial, wantPartial)
	}
	if c.seenStreamIn != nil {
		t.Errorf("agent c was streamed despite earlier failure: seenStreamIn=%v", c.seenStreamIn)
	}
}

// streamlessAgent violates the Stream contract: it yields zero frames on
// success. Used to assert Sequential.Stream defends downstream consumers
// from agents that fail to emit a terminal Done frame.
type streamlessAgent struct {
	invokeOut []Message
}

func (s *streamlessAgent) Invoke(ctx context.Context, in []Message) ([]Message, error) {
	return s.invokeOut, nil
}

func (s *streamlessAgent) Stream(ctx context.Context, in []Message) iter.Seq2[Event[[]Message], error] {
	return func(yield func(Event[[]Message], error) bool) {}
}

func TestSequential_StreamSynthesisesTerminalDoneOnEmptyLastStage(t *testing.T) {
	a := &fakeAgent{
		streamFrames: []Event[[]Message]{
			{Delta: []Message{msg(RoleAssistant, "from-a")}, Done: true},
		},
	}
	last := &streamlessAgent{}

	var got []Event[[]Message]
	for ev, err := range Sequential(a, last).Stream(context.Background(), []Message{msg(RoleUser, "hi")}) {
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
		got = append(got, ev)
	}

	if len(got) == 0 {
		t.Fatal("expected at least one frame")
	}
	if !got[len(got)-1].Done {
		t.Errorf("final frame must have Done=true, got %v", got[len(got)-1])
	}
}

// Only the end of the last stage is the end of the pipeline.
func TestSequential_StreamHasOneDoneFrame(t *testing.T) {
	neverDone := &fakeAgent{streamFrames: []Event[[]Message]{{Delta: []Message{msg(RoleAssistant, "x")}}}}
	for name, tc := range map[string]struct {
		agent Agent
		want  []string // the frames, with "!" for Done
	}{
		"both have one":             {Sequential(say("a"), say("b")), []string{"a", "a b!"}},
		"first stage has none":      {Sequential(neverDone, say("a")), []string{"x", "x a!"}},
		"first stage has no frames": {Sequential(&streamlessAgent{}, say("a")), []string{"a!"}},
		"neither has one":           {Sequential(neverDone, neverDone), []string{"x", "x x", "x x!"}},
	} {
		var got []string
		for ev, err := range tc.agent.Stream(context.Background(), []Message{msg(RoleUser, "in")}) {
			if err != nil {
				t.Fatal(err)
			}
			frame := texts(ev.Delta)
			if ev.Done {
				frame += "!"
			}
			got = append(got, frame)
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s: frames = %q, want %q", name, got, tc.want)
		}
	}
}

func TestSequential_StreamStopsOnConsumerCancel(t *testing.T) {
	a := &fakeAgent{
		streamFrames: []Event[[]Message]{
			{Delta: []Message{msg(RoleAssistant, "first")}, Done: false},
			{Delta: []Message{msg(RoleAssistant, "second")}, Done: true},
		},
	}
	b := &fakeAgent{
		streamFrames: []Event[[]Message]{
			{Delta: nil, Done: true},
		},
	}

	count := 0
	for ev, err := range Sequential(a, b).Stream(context.Background(), []Message{msg(RoleUser, "hi")}) {
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
		_ = ev
		count++
		if count == 1 {
			break
		}
	}

	if count != 1 {
		t.Errorf("expected to consume exactly 1 frame, consumed %d", count)
	}
	if b.seenStreamIn != nil {
		t.Errorf("agent b was streamed despite consumer cancel: seenStreamIn=%v", b.seenStreamIn)
	}
}

func TestSequential_StreamFramesGrow(t *testing.T) {
	a := &fakeAgent{streamFrames: []Event[[]Message]{
		{Delta: []Message{msg(RoleAssistant, "a1")}},
		{Delta: []Message{msg(RoleAssistant, "a2")}, Done: true},
	}}
	b := &fakeAgent{streamFrames: []Event[[]Message]{
		{Delta: []Message{msg(RoleAssistant, "b")}, Done: true},
	}}

	var got []string
	for ev, err := range Sequential(a, b).Stream(context.Background(), []Message{msg(RoleUser, "in")}) {
		if err != nil {
			t.Fatalf("Stream: %v", err)
		}
		got = append(got, texts(ev.Delta))
	}
	if want := []string{"a1", "a2", "a2 b"}; !reflect.DeepEqual(got, want) {
		t.Errorf("frames = %q, want %q", got, want)
	}
}

// halfway is an agent that fails after it has produced a message.
func halfway(err error) Agent {
	return AgentFunc(func(context.Context, []Message) ([]Message, error) {
		return []Message{msg(RoleAssistant, "half")}, err
	})
}

// What an agent finished may have cost money or changed something, so a failure
// must not take it away.
func TestSequential_FinishedWorkSurvivesAFailure(t *testing.T) {
	boom := errors.New("boom")
	in := []Message{msg(RoleUser, "in")}
	for _, tc := range []struct {
		name                 string
		agent                Agent
		want, partial, inner string
	}{
		{"Seq(a,fails)", Sequential(say("a"), halfway(boom), say("never")), "a half", "in a", ""},
		{"Seq(x,Seq(a,fails))", Sequential(say("x"), Sequential(say("a"), halfway(boom))), "x a half", "in x", "in x a"},
	} {
		for method, got := range run(context.Background(), tc.agent, in) {
			if texts(got.out) != tc.want || got.done {
				t.Errorf("%s %s: output %q, done %v; want %q, false", tc.name, method, texts(got.out), got.done, tc.want)
			}
			var se *StageError
			if !errors.As(got.err, &se) || !errors.Is(se, boom) || se.Index != 1 || texts(se.Partial) != tc.partial {
				t.Fatalf("%s %s: err = %+v; want boom in stage 1, which was given %q", tc.name, method, got.err, tc.partial)
			}
			var inner *StageError
			if errors.As(se.Err, &inner) != (tc.inner != "") || inner != nil && texts(inner.Partial) != tc.inner {
				t.Errorf("%s %s: inner error = %+v, want one that was given %q", tc.name, method, inner, tc.inner)
			}
		}
	}
}

// A stage may send an email, or cost money. After a deadline nobody waits for it.
func TestSequential_StartsNoStageOnceCancelled(t *testing.T) {
	in := []Message{msg(RoleUser, "in")}
	for _, tc := range []struct {
		name          string
		cancelIn      int // the stage that cancels, or -1 for before all of them
		want, partial string
		ran           int
	}{
		{"before the first", -1, "", "in", 0},
		{"during the first", 0, "s", "in s", 1},
		{"during the last", 2, "s s s", "", 3}, // all the work is done: a success
	} {
		for _, method := range []string{"Invoke", "Stream"} {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			if tc.cancelIn < 0 {
				cancel()
			}
			ran := 0
			stage := AgentFunc(func(context.Context, []Message) ([]Message, error) {
				if ran == tc.cancelIn {
					cancel()
				}
				ran++
				return []Message{msg(RoleAssistant, "s")}, nil
			})
			got := runOne(ctx, method, Sequential(stage, stage, stage), in)
			if ran != tc.ran || texts(got.out) != tc.want {
				t.Errorf("%s, %s: ran %d stages with output %q; want %d, %q", tc.name, method, ran, texts(got.out), tc.ran, tc.want)
			}
			if tc.partial == "" {
				if got.err != nil || !got.done {
					t.Errorf("%s, %s: err = %v, done %v; want a success", tc.name, method, got.err, got.done)
				}
				continue
			}
			var se *StageError
			if !errors.As(got.err, &se) || se.Err != context.Canceled || se.Index != tc.ran || texts(se.Partial) != tc.partial {
				t.Errorf("%s, %s: err = %+v; want context.Canceled for stage %d, given %q", tc.name, method, got.err, tc.ran, tc.partial)
			}
		}
	}
}

// An agent may append to its input and keep the result, as its own history for
// one, and a consumer to a frame. Neither may write into what the other has.
func TestSequential_WhatSomeoneKeptIsNotOverwritten(t *testing.T) {
	for _, method := range []string{"Invoke", "Stream"} {
		var kept [][]Message
		keep := func(ms []Message) { kept = append(kept, append(ms, msg(RoleUser, fmt.Sprint(len(kept))))) }
		keeper := AgentFunc(func(_ context.Context, in []Message) ([]Message, error) {
			keep(in)
			return []Message{msg(RoleAssistant, "out")}, nil
		})
		// Many, because Go leaves room at the end of a slice at some lengths only.
		// After the last one, Stream repeats the messages in a frame with Done.
		pipeline := Sequential(append(slices.Repeat([]Agent{keeper}, 20), &streamlessAgent{})...)
		in := []Message{msg(RoleUser, "1"), msg(RoleAssistant, "2"), msg(RoleUser, "3")}
		if method == "Invoke" {
			out, err := pipeline.Invoke(context.Background(), in)
			if err != nil {
				t.Fatal(err)
			}
			keep(out)
		} else {
			for ev, err := range pipeline.Stream(context.Background(), in) {
				if err != nil {
					t.Fatal(err)
				}
				keep(ev.Delta)
			}
		}
		for i, ms := range kept {
			if last := texts(ms[len(ms)-1:]); last != fmt.Sprint(i) {
				t.Errorf("%s: the end of what was kept as number %d is now %q", method, i, last)
			}
		}
	}
}

func TestSequential_IgnoresLaterChangesToTheAgents(t *testing.T) {
	agents := []Agent{say("a"), say("b")}
	pipeline, fan := Sequential(agents...), Parallel(agents...)
	agents[0] = say("changed")
	for name, a := range map[string]Agent{"Sequential": pipeline, "Parallel": fan} {
		if out, err := a.Invoke(context.Background(), nil); err != nil || texts(out) != "a b" {
			t.Errorf("%s = %q, %v; want %q", name, texts(out), err, "a b")
		}
	}
}
