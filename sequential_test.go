package fugue

import (
	"context"
	"errors"
	"iter"
	"reflect"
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

func TestSequential_SingleAgentReturnsInputAndOutput(t *testing.T) {
	a := &fakeAgent{
		invokeOut: []Message{msg(RoleAssistant, "final")},
		streamFrames: []Event[[]Message]{
			{Delta: []Message{msg(RoleAssistant, "partial")}},
			{Delta: []Message{msg(RoleAssistant, "final")}, Done: true},
		},
	}
	in := []Message{msg(RoleUser, "q1"), msg(RoleAssistant, "a1"), msg(RoleUser, "q2")}
	want := append(in[:len(in):len(in)], msg(RoleAssistant, "final"))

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
		{Delta: append(in[:len(in):len(in)], msg(RoleAssistant, "partial"))},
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
		msg(RoleUser, "hello"),
		msg(RoleAssistant, "from-a"),
		msg(RoleAssistant, "from-b"),
		msg(RoleAssistant, "from-c"),
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("transcript mismatch\n got: %v\nwant: %v", got, want)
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

func TestSequential_InvokeDoesNotMutateInput(t *testing.T) {
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "out")}}
	in := []Message{msg(RoleUser, "hi")}
	inCopy := append([]Message(nil), in...)

	if _, err := Sequential(a, a).Invoke(context.Background(), in); err != nil {
		t.Fatalf("Invoke error: %v", err)
	}

	if !reflect.DeepEqual(in, inCopy) {
		t.Errorf("input was mutated\n got: %v\nwant: %v", in, inCopy)
	}
}

func TestSequential_InvokeWrapsStageError(t *testing.T) {
	boom := errors.New("provider blew up")
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-a")}}
	b := &fakeAgent{invokeErr: boom}
	c := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-c")}}

	in := []Message{msg(RoleUser, "hi")}
	got, err := Sequential(a, b, c).Invoke(context.Background(), in)
	if got != nil {
		t.Errorf("on error, returned transcript should be nil, got %v", got)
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

func TestSequential_StreamFramesGrowTheTranscript(t *testing.T) {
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
	if want := []string{"in a1", "in a2", "in a2 b"}; !reflect.DeepEqual(got, want) {
		t.Errorf("frames = %q, want %q", got, want)
	}
}
