package fugue

import (
	"context"
	"errors"
	"log/slog"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestParallel_PanicsOnZeroAgents(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("Parallel() should panic with zero agents")
		}
	}()
	Parallel()
}

// With one agent there is nothing to wait for, so its frames come as they arrive.
// Errors look the same as with more agents, since the list may vary at run time.
func TestParallel_SingleAgentStreamsThrough(t *testing.T) {
	boom := errors.New("boom")
	a := &fakeAgent{streamErr: boom, streamFrames: []Event[[]Message]{
		{Delta: []Message{msg(RoleAssistant, "on")}},
		{Delta: []Message{msg(RoleAssistant, "one")}},
	}}
	var frames []string
	var err error
	for ev, e := range Parallel(a).Stream(context.Background(), []Message{msg(RoleUser, "in")}) {
		if err = e; err == nil {
			frames = append(frames, texts(ev.Delta))
		}
	}
	if want := []string{"on", "one"}; !reflect.DeepEqual(frames, want) {
		t.Errorf("frames = %q, want %q", frames, want)
	}
	var se *StageError
	if !errors.As(err, &se) || se.Err != boom || se.Index != 0 || texts(se.Partial) != "in" {
		t.Errorf("err = %+v, want a *StageError for agent 0", err)
	}
}

func TestParallel_SingleAgentsPanicIsNotRecovered(t *testing.T) {
	panics := AgentFunc(func(context.Context, []Message) ([]Message, error) { panic("boom") })
	for _, method := range []string{"Invoke", "Stream"} {
		func() {
			defer func() {
				if r := recover(); r != "boom" {
					t.Errorf("%s: recovered %v, want the agent's own panic", method, r)
				}
			}()
			got := runOne(context.Background(), method, Parallel(panics), nil)
			t.Errorf("%s returned %v", method, got.err)
		}()
	}
}

func TestParallel_InvokeThreadsOutputsInIndexOrder(t *testing.T) {
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-a")}}
	b := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-b")}}
	c := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-c")}}

	in := []Message{msg(RoleUser, "hello")}
	got, err := Parallel(a, b, c).Invoke(context.Background(), in)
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
}

func TestParallel_EachAgentSeesOriginalInput(t *testing.T) {
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-a")}}
	b := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-b")}}
	c := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-c")}}

	in := []Message{msg(RoleUser, "hello")}
	if _, err := Parallel(a, b, c).Invoke(context.Background(), in); err != nil {
		t.Fatalf("Invoke: %v", err)
	}

	for name, fa := range map[string]*fakeAgent{"a": a, "b": b, "c": c} {
		if !reflect.DeepEqual(fa.seenInvokeIn, in) {
			t.Errorf("agent %s saw %v, want original input %v", name, fa.seenInvokeIn, in)
		}
	}
}

func TestParallel_InvokeWrapsStageError(t *testing.T) {
	boom := errors.New("provider blew up")
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-a")}}
	b := &fakeAgent{invokeErr: boom}
	c := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-c")}}

	in := []Message{msg(RoleUser, "hi")}
	_, err := Parallel(a, b, c).Invoke(context.Background(), in)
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
	if !reflect.DeepEqual(se.Partial, in) {
		t.Errorf("StageError.Partial = %v, want input %v", se.Partial, in)
	}
}

func TestParallel_ErrorCancelsSiblingContexts(t *testing.T) {
	boom := errors.New("explode")
	var siblingSawCancel bool
	started := make(chan struct{}) // no agent starts once another has failed
	slow := agentFunc(func(ctx context.Context, in []Message) ([]Message, error) {
		close(started)
		select {
		case <-time.After(2 * time.Second):
			return []Message{msg(RoleAssistant, "shouldn't reach")}, nil
		case <-ctx.Done():
			siblingSawCancel = true
			return nil, ctx.Err()
		}
	})
	fast := agentFunc(func(ctx context.Context, in []Message) ([]Message, error) {
		<-started
		return nil, boom
	})

	_, err := Parallel(slow, fast).Invoke(context.Background(), []Message{msg(RoleUser, "x")})
	if err == nil {
		t.Fatal("expected error from fast stage")
	}
	if !siblingSawCancel {
		t.Error("slow sibling should have observed ctx.Done() after fast failed")
	}
}

func TestParallel_InvokePropagatesCallerContextCancel(t *testing.T) {
	started := make(chan struct{})
	agent := agentFunc(func(ctx context.Context, in []Message) ([]Message, error) {
		started <- struct{}{}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(10 * time.Second):
			return []Message{msg(RoleAssistant, "x")}, nil
		}
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		<-started
		<-started
		cancel()
	}()

	_, err := Parallel(agent, agent).Invoke(ctx, []Message{msg(RoleUser, "x")})
	if err == nil {
		t.Fatal("expected error from cancelled context")
	}
	var se *StageError
	if !errors.As(err, &se) {
		t.Fatalf("expected *StageError, got %T: %v", err, err)
	}
	if !errors.Is(se, context.Canceled) {
		t.Errorf("errors.Is should find context.Canceled, got: %v", se.Err)
	}
}

func TestParallel_OutputOrderIsDeterministicDespiteTiming(t *testing.T) {
	slow := agentFunc(func(ctx context.Context, in []Message) ([]Message, error) {
		select {
		case <-time.After(50 * time.Millisecond):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
		return []Message{msg(RoleAssistant, "slow")}, nil
	})
	fast := agentFunc(func(ctx context.Context, in []Message) ([]Message, error) {
		return []Message{msg(RoleAssistant, "fast")}, nil
	})

	in := []Message{msg(RoleUser, "go")}
	got, err := Parallel(slow, fast).Invoke(context.Background(), in)
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	want := []Message{
		msg(RoleAssistant, "slow"), // index 0 first, despite finishing last
		msg(RoleAssistant, "fast"),
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("ordering mismatch\n got: %v\nwant: %v", got, want)
	}
}

func TestParallel_InvokeDoesNotMutateInput(t *testing.T) {
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "out-a")}}
	b := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "out-b")}}
	in := []Message{msg(RoleUser, "hi")}
	inCopy := append([]Message(nil), in...)

	if _, err := Parallel(a, b).Invoke(context.Background(), in); err != nil {
		t.Fatalf("Invoke: %v", err)
	}

	if !reflect.DeepEqual(in, inCopy) {
		t.Errorf("input was mutated\n got: %v\nwant: %v", in, inCopy)
	}
}

func TestParallel_StreamEmitsSingleDoneFrame(t *testing.T) {
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-a")}}
	b := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-b")}}

	in := []Message{msg(RoleUser, "hi")}
	var frames []Event[[]Message]
	for ev, err := range Parallel(a, b).Stream(context.Background(), in) {
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
		frames = append(frames, ev)
	}

	if len(frames) != 1 {
		t.Fatalf("expected 1 frame, got %d", len(frames))
	}
	if !frames[0].Done {
		t.Errorf("frame should have Done=true")
	}
	want := []Message{
		msg(RoleAssistant, "from-a"),
		msg(RoleAssistant, "from-b"),
	}
	if !reflect.DeepEqual(frames[0].Delta, want) {
		t.Errorf("frame.Delta mismatch\n got: %v\nwant: %v", frames[0].Delta, want)
	}
}

func TestParallel_RecoversChildPanic(t *testing.T) {
	var siblingSawCancel bool
	started := make(chan struct{}) // no agent starts once another has failed
	slow := agentFunc(func(ctx context.Context, in []Message) ([]Message, error) {
		close(started)
		select {
		case <-time.After(2 * time.Second):
			return []Message{msg(RoleAssistant, "shouldn't reach")}, nil
		case <-ctx.Done():
			siblingSawCancel = true
			return nil, ctx.Err()
		}
	})

	panicker := agentFunc(func(ctx context.Context, in []Message) ([]Message, error) {
		<-started
		panic("boom")
	})

	in := []Message{msg(RoleUser, "x")}
	got, err := Parallel(slow, panicker).Invoke(context.Background(), in)
	if got != nil {
		t.Errorf("on panic, output should be nil, got %v", got)
	}
	if err == nil {
		t.Fatal("expected *StageError from recovered panic")
	}
	var se *StageError
	if !errors.As(err, &se) {
		t.Fatalf("expected *StageError, got %T: %v", err, err)
	}
	if se.Index != 1 {
		t.Errorf("StageError.Index = %d, want 1 (the panicking agent)", se.Index)
	}
	if !strings.Contains(se.Err.Error(), "panic") {
		t.Errorf("StageError.Err should mention panic, got %q", se.Err.Error())
	}
	if !reflect.DeepEqual(se.Partial, in) {
		t.Errorf("StageError.Partial should be the input passed to the panicking agent")
	}
	if !siblingSawCancel {
		t.Error("slow sibling should have observed ctx.Done() after the panic")
	}
}

func TestParallel_EmptyOutputsConcatenateCleanly(t *testing.T) {
	empty1 := &fakeAgent{invokeOut: nil}
	full := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "ok")}}
	empty2 := &fakeAgent{invokeOut: nil}

	got, err := Parallel(empty1, full, empty2).Invoke(context.Background(), []Message{msg(RoleUser, "hi")})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	want := []Message{msg(RoleAssistant, "ok")}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("output mismatch\n got: %v\nwant: %v", got, want)
	}
}

func TestParallel_StreamPropagatesInvokeError(t *testing.T) {
	boom := errors.New("stream blew up")
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-a")}}
	b := &fakeAgent{invokeErr: boom}

	var sawErr error
	for _, err := range Parallel(a, b).Stream(context.Background(), []Message{msg(RoleUser, "hi")}) {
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
}

// A recovered panic is only diagnosable if its stack is recorded somewhere.
func TestParallel_LogsStackOfRecoveredPanic(t *testing.T) {
	logs := captureLogs(t)
	explodes := AgentFunc(func(context.Context, []Message) ([]Message, error) { panic("boom") })

	if _, err := Parallel(explodes, say("ok")).Invoke(context.Background(), nil); err == nil {
		t.Fatal("expected an error")
	}
	for _, want := range []string{"boom", "parallel_test.go"} {
		if !strings.Contains(logs.String(), want) {
			t.Errorf("log should contain %q, got: %s", want, logs)
		}
	}
}

// What an agent finished may have cost money or changed something, so a failure
// must not take it away, nor what the failing agent did before.
func TestParallel_FinishedWorkSurvivesAFailure(t *testing.T) {
	boom := errors.New("boom")
	build := func() Agent {
		var others sync.WaitGroup
		others.Add(2)
		finishes := func(text string) Agent {
			return AgentFunc(func(context.Context, []Message) ([]Message, error) {
				others.Done()
				return []Message{msg(RoleAssistant, text)}, nil
			})
		}
		fails := AgentFunc(func(context.Context, []Message) ([]Message, error) {
			others.Wait()
			return []Message{msg(RoleAssistant, "half")}, boom
		})
		return Parallel(finishes("a"), fails, finishes("c"))
	}
	for _, method := range []string{"Invoke", "Stream"} {
		got := runOne(context.Background(), method, build(), []Message{msg(RoleUser, "in")})
		if texts(got.out) != "a half c" || got.done {
			t.Errorf("%s: output %q, done %v; want %q, false", method, texts(got.out), got.done, "a half c")
		}
		var se *StageError
		if !errors.As(got.err, &se) || se.Index != 1 || !errors.Is(se, boom) || texts(se.Partial) != "in" {
			t.Errorf("%s: err = %+v, want boom in stage 1, which was given the input", method, got.err)
		}
	}
}

func TestParallel_StreamOfAFailureWithoutOutputIsOnlyTheError(t *testing.T) {
	fails := AgentFunc(func(context.Context, []Message) ([]Message, error) { return nil, errors.New("boom") })
	var frames, errs int
	for _, err := range Parallel(fails, fails).Stream(context.Background(), nil) {
		if err != nil {
			errs++
		} else {
			frames++
		}
	}
	if frames != 0 || errs != 1 {
		t.Errorf("got %d frames and %d errors, want only one error", frames, errs)
	}
}

// The others then stop because of the failure, which says nothing of the cause.
func TestParallel_ReportsTheFailureThatCameFirst(t *testing.T) {
	boom := errors.New("boom")
	const others = 2000 // so many that some report before all have been cancelled
	var waiting sync.WaitGroup
	waits := AgentFunc(func(ctx context.Context, _ []Message) ([]Message, error) {
		waiting.Done()
		<-ctx.Done()
		return nil, ctx.Err()
	})
	fails := AgentFunc(func(context.Context, []Message) ([]Message, error) {
		waiting.Wait()
		return nil, boom
	})
	fan := Parallel(append(slices.Repeat([]Agent{waits}, others), fails)...)
	for range 10 {
		waiting.Add(others)
		if _, err := fan.Invoke(context.Background(), nil); !errors.Is(err, boom) {
			t.Fatalf("err = %v, want %v", err, boom)
		}
	}
}

type writerFunc func([]byte) (int, error)

func (f writerFunc) Write(p []byte) (int, error) { return f(p) }

// The other agents must not run on until the log of a panic is written.
func TestParallel_CancelsBeforeItLogsAPanic(t *testing.T) {
	started, stopped := make(chan struct{}), make(chan struct{})
	prev := slog.Default()
	t.Cleanup(func() { slog.SetDefault(prev) })
	slog.SetDefault(slog.New(slog.NewTextHandler(writerFunc(func(p []byte) (int, error) {
		select {
		case <-stopped:
		case <-time.After(5 * time.Second):
			t.Error("the other agent still runs while the panic is being logged")
		}
		return len(p), nil
	}), nil)))

	waits := AgentFunc(func(ctx context.Context, _ []Message) ([]Message, error) {
		close(started)
		<-ctx.Done()
		close(stopped)
		return nil, ctx.Err()
	})
	panics := AgentFunc(func(context.Context, []Message) ([]Message, error) {
		<-started
		panic("boom")
	})
	if _, err := Parallel(waits, panics).Invoke(context.Background(), nil); err == nil {
		t.Error("expected an error")
	}
}

func TestParallel_StartsNoAgentOnceCancelled(t *testing.T) {
	var ran atomic.Int32
	agent := AgentFunc(func(context.Context, []Message) ([]Message, error) {
		ran.Add(1)
		return nil, nil
	})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	for method, got := range run(ctx, Parallel(agent, agent), nil) {
		var se *StageError
		if !errors.As(got.err, &se) || se.Err != context.Canceled {
			t.Errorf("%s: err = %v, want a *StageError with context.Canceled", method, got.err)
		}
	}
	if n := ran.Load(); n != 0 {
		t.Errorf("%d agents ran", n)
	}
}

func TestParallel_StartsNoAgentOnceAnotherFailed(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1)) // or they might all start at once
	var ran atomic.Int32
	fails := AgentFunc(func(context.Context, []Message) ([]Message, error) {
		ran.Add(1)
		return nil, errors.New("boom")
	})
	_, err := Parallel(slices.Repeat([]Agent{fails}, 20)...).Invoke(context.Background(), nil)
	if n := ran.Load(); err == nil || n > 10 {
		t.Errorf("%d of 20 agents ran, %v; want hardly any after the first failure", n, err)
	}
}

// An agent is told not to change its input, but if one does, the others must
// not see it.
func TestParallel_EachAgentHasItsOwnInput(t *testing.T) {
	changed := make(chan struct{})
	changes := AgentFunc(func(_ context.Context, in []Message) ([]Message, error) {
		in[0] = msg(RoleUser, "changed")
		close(changed)
		return nil, nil
	})
	echoes := AgentFunc(func(_ context.Context, in []Message) ([]Message, error) {
		<-changed
		return in, nil
	})
	in := []Message{msg(RoleUser, "in")}
	out, err := Parallel(changes, echoes).Invoke(context.Background(), in)
	if err != nil || texts(out) != "in" || texts(in) != "in" {
		t.Errorf("the other agent saw %q, the caller %q, %v; want %q for both", texts(out), texts(in), err, "in")
	}
}
