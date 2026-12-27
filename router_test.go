package fugue

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"
)

func TestRouter_PanicsOnNilDecide(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("Router(nil, ...) should panic")
		}
	}()
	Router(nil, map[string]Agent{"a": &fakeAgent{}})
}

func TestRouter_PanicsOnNilRoutes(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("Router(decide, nil) should panic")
		}
	}()
	decide := func(ctx context.Context, in []Message) (string, error) { return "x", nil }
	Router(decide, nil)
}

func TestRouter_PanicsOnEmptyRoutes(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("Router(decide, emptyMap) should panic")
		}
	}()
	decide := func(ctx context.Context, in []Message) (string, error) { return "x", nil }
	Router(decide, map[string]Agent{})
}

func TestRouteError_ErrorAndUnwrap(t *testing.T) {
	underlying := errors.New("classifier offline")

	// With Key set: message includes the key.
	re := &RouteError{Key: "plan", Err: underlying}
	if !strings.Contains(re.Error(), "plan") || !strings.Contains(re.Error(), "classifier offline") {
		t.Errorf("Error() = %q, should contain key and underlying", re.Error())
	}
	if !errors.Is(re, underlying) {
		t.Errorf("errors.Is should find the wrapped error")
	}

	// With Key empty (decide-error case): message still surfaces underlying.
	re2 := &RouteError{Key: "", Err: underlying}
	if !strings.Contains(re2.Error(), "classifier offline") {
		t.Errorf("Error() should surface underlying even with empty Key, got %q", re2.Error())
	}
	if !errors.Is(re2, underlying) {
		t.Errorf("errors.Is should still find the wrapped error with empty Key")
	}
}

func TestRouter_InvokeDispatchesToChosenAgent(t *testing.T) {
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-a")}}
	b := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-b")}}

	decide := func(ctx context.Context, in []Message) (string, error) {
		return "a", nil
	}
	r := Router(decide, map[string]Agent{"a": a, "b": b})

	in := []Message{msg(RoleUser, "hi")}
	got, err := r.Invoke(context.Background(), in)
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}

	want := []Message{msg(RoleAssistant, "from-a")}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("output mismatch\n got: %v\nwant: %v", got, want)
	}
	if b.seenInvokeIn != nil {
		t.Errorf("agent b should not have been invoked, saw %v", b.seenInvokeIn)
	}
}

func TestRouter_InvokeDispatchesPerCall(t *testing.T) {
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-a")}}
	b := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-b")}}

	calls := 0
	decide := func(ctx context.Context, in []Message) (string, error) {
		calls++
		if calls%2 == 1 {
			return "a", nil
		}
		return "b", nil
	}
	r := Router(decide, map[string]Agent{"a": a, "b": b})

	in := []Message{msg(RoleUser, "hi")}
	out1, err := r.Invoke(context.Background(), in)
	if err != nil {
		t.Fatalf("Invoke #1: %v", err)
	}
	out2, err := r.Invoke(context.Background(), in)
	if err != nil {
		t.Fatalf("Invoke #2: %v", err)
	}

	if !reflect.DeepEqual(out1, []Message{msg(RoleAssistant, "from-a")}) {
		t.Errorf("out1 = %v, want from-a", out1)
	}
	if !reflect.DeepEqual(out2, []Message{msg(RoleAssistant, "from-b")}) {
		t.Errorf("out2 = %v, want from-b", out2)
	}
}

func TestRouter_InvokeWrapsDecideError(t *testing.T) {
	boom := errors.New("classifier offline")
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-a")}}

	decide := func(ctx context.Context, in []Message) (string, error) {
		return "", boom
	}
	r := Router(decide, map[string]Agent{"a": a})

	_, err := r.Invoke(context.Background(), []Message{msg(RoleUser, "hi")})
	if err == nil {
		t.Fatal("expected error")
	}

	var re *RouteError
	if !errors.As(err, &re) {
		t.Fatalf("expected *RouteError, got %T: %v", err, err)
	}
	if re.Key != "" {
		t.Errorf("RouteError.Key = %q, want empty (decide-error case)", re.Key)
	}
	if !errors.Is(re, boom) {
		t.Error("errors.Is should find the underlying error")
	}
	if a.seenInvokeIn != nil {
		t.Errorf("agent should not have been invoked when decide errored")
	}
}

func TestRouter_InvokeWrapsUnknownKey(t *testing.T) {
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-a")}}

	decide := func(ctx context.Context, in []Message) (string, error) {
		return "missing", nil
	}
	r := Router(decide, map[string]Agent{"a": a})

	_, err := r.Invoke(context.Background(), []Message{msg(RoleUser, "hi")})
	if err == nil {
		t.Fatal("expected error")
	}

	var re *RouteError
	if !errors.As(err, &re) {
		t.Fatalf("expected *RouteError, got %T: %v", err, err)
	}
	if re.Key != "missing" {
		t.Errorf("RouteError.Key = %q, want %q", re.Key, "missing")
	}
	if a.seenInvokeIn != nil {
		t.Errorf("agent a should not have been invoked when key was unknown")
	}
}

func TestRouter_InvokeAgentErrorIsBare(t *testing.T) {
	boom := errors.New("agent blew up")
	failing := &fakeAgent{invokeErr: boom}

	decide := func(ctx context.Context, in []Message) (string, error) {
		return "fail", nil
	}
	r := Router(decide, map[string]Agent{"fail": failing})

	_, err := r.Invoke(context.Background(), []Message{msg(RoleUser, "hi")})
	if err == nil {
		t.Fatal("expected error")
	}
	if !errors.Is(err, boom) {
		t.Errorf("errors.Is should find boom, got: %v", err)
	}

	var re *RouteError
	if errors.As(err, &re) {
		t.Errorf("agent error should not be wrapped in *RouteError, got: %+v", re)
	}
}

func TestRouter_DecideReceivesCallerContextAndInput(t *testing.T) {
	type ctxKey struct{}
	ctx := context.WithValue(context.Background(), ctxKey{}, "marker")
	in := []Message{msg(RoleUser, "hi")}

	var seenCtx context.Context
	var seenIn []Message
	decide := func(ctx context.Context, msgs []Message) (string, error) {
		seenCtx = ctx
		seenIn = msgs
		return "a", nil
	}
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "ok")}}
	r := Router(decide, map[string]Agent{"a": a})

	if _, err := r.Invoke(ctx, in); err != nil {
		t.Fatalf("Invoke: %v", err)
	}

	if seenCtx == nil || seenCtx.Value(ctxKey{}) != "marker" {
		t.Errorf("decide did not receive the caller's context")
	}
	if !reflect.DeepEqual(seenIn, in) {
		t.Errorf("decide saw %v, want %v", seenIn, in)
	}
	if !reflect.DeepEqual(a.seenInvokeIn, in) {
		t.Errorf("chosen agent saw %v, want %v", a.seenInvokeIn, in)
	}
}

func TestRouter_StreamForwardsFramesVerbatim(t *testing.T) {
	a := &fakeAgent{
		streamFrames: []Event[[]Message]{
			{Delta: []Message{msg(RoleAssistant, "partial")}, Done: false},
			{Delta: []Message{msg(RoleAssistant, "final")}, Done: true},
		},
	}
	decide := func(ctx context.Context, in []Message) (string, error) {
		return "a", nil
	}
	r := Router(decide, map[string]Agent{"a": a})

	var got []Event[[]Message]
	for ev, err := range r.Stream(context.Background(), []Message{msg(RoleUser, "hi")}) {
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
		got = append(got, ev)
	}

	if len(got) != 2 {
		t.Fatalf("expected 2 frames, got %d", len(got))
	}
	if got[0].Done {
		t.Errorf("frame 0 should have Done=false (verbatim from agent)")
	}
	if !got[1].Done {
		t.Errorf("frame 1 should have Done=true (verbatim from agent)")
	}
}

func TestRouter_StreamWrapsDecideError(t *testing.T) {
	boom := errors.New("classifier offline")
	a := &fakeAgent{streamFrames: []Event[[]Message]{{Delta: nil, Done: true}}}

	decide := func(ctx context.Context, in []Message) (string, error) {
		return "", boom
	}
	r := Router(decide, map[string]Agent{"a": a})

	var sawErr error
	for _, err := range r.Stream(context.Background(), []Message{msg(RoleUser, "hi")}) {
		if err != nil {
			sawErr = err
			break
		}
	}

	var re *RouteError
	if !errors.As(sawErr, &re) {
		t.Fatalf("expected *RouteError, got %T: %v", sawErr, sawErr)
	}
	if re.Key != "" {
		t.Errorf("RouteError.Key = %q, want empty", re.Key)
	}
	if !errors.Is(re, boom) {
		t.Error("errors.Is should find the underlying error")
	}
	if a.seenStreamIn != nil {
		t.Error("agent's Stream should not have been called when decide errored")
	}
}

func TestRouter_StreamWrapsUnknownKey(t *testing.T) {
	a := &fakeAgent{streamFrames: []Event[[]Message]{{Delta: nil, Done: true}}}

	decide := func(ctx context.Context, in []Message) (string, error) {
		return "missing", nil
	}
	r := Router(decide, map[string]Agent{"a": a})

	var sawErr error
	for _, err := range r.Stream(context.Background(), []Message{msg(RoleUser, "hi")}) {
		if err != nil {
			sawErr = err
			break
		}
	}

	var re *RouteError
	if !errors.As(sawErr, &re) {
		t.Fatalf("expected *RouteError, got %T: %v", sawErr, sawErr)
	}
	if re.Key != "missing" {
		t.Errorf("RouteError.Key = %q, want %q", re.Key, "missing")
	}
	if a.seenStreamIn != nil {
		t.Error("agent's Stream should not have been called when key was unknown")
	}
}

func TestRouter_UnknownKeyIsErrNoRoute(t *testing.T) {
	a := &fakeAgent{invokeOut: []Message{msg(RoleAssistant, "from-a")}}
	decide := func(ctx context.Context, in []Message) (string, error) {
		return "missing", nil
	}
	r := Router(decide, map[string]Agent{"a": a})

	_, err := r.Invoke(context.Background(), []Message{msg(RoleUser, "hi")})
	if err == nil {
		t.Fatal("expected error")
	}
	if !errors.Is(err, ErrNoRoute) {
		t.Errorf("errors.Is(err, ErrNoRoute) should be true; got err=%v", err)
	}

	// Decide-itself-failed must NOT be confused with unknown-key.
	boom := errors.New("classifier offline")
	rDecide := Router(func(ctx context.Context, in []Message) (string, error) {
		return "", boom
	}, map[string]Agent{"a": a})
	_, err = rDecide.Invoke(context.Background(), []Message{msg(RoleUser, "hi")})
	if err == nil {
		t.Fatal("expected error")
	}
	if errors.Is(err, ErrNoRoute) {
		t.Error("decide-error case should NOT match ErrNoRoute")
	}
}

func TestRouter_ConcurrentInvokeIsSafe(t *testing.T) {
	// Use stateless agentFunc fixtures so the race detector only flags races
	// inside Router itself, not in shared test-fixture mutation.
	a := agentFunc(func(ctx context.Context, in []Message) ([]Message, error) {
		return []Message{msg(RoleAssistant, "from-a")}, nil
	})
	b := agentFunc(func(ctx context.Context, in []Message) ([]Message, error) {
		return []Message{msg(RoleAssistant, "from-b")}, nil
	})
	decide := func(ctx context.Context, in []Message) (string, error) {
		if t, ok := in[0].Content[0].(Text); ok && strings.Contains(t.Text, "b") {
			return "b", nil
		}
		return "a", nil
	}
	r := Router(decide, map[string]Agent{"a": a, "b": b})

	const N = 32
	errCh := make(chan error, N)
	for i := 0; i < N; i++ {
		go func(i int) {
			key := "a-msg"
			if i%2 == 1 {
				key = "b-msg"
			}
			_, err := r.Invoke(context.Background(), []Message{msg(RoleUser, key)})
			errCh <- err
		}(i)
	}
	for i := 0; i < N; i++ {
		if err := <-errCh; err != nil {
			t.Errorf("concurrent Invoke #%d: %v", i, err)
		}
	}
}

func TestRouter_StreamStopsOnConsumerCancel(t *testing.T) {
	a := &fakeAgent{
		streamFrames: []Event[[]Message]{
			{Delta: []Message{msg(RoleAssistant, "first")}, Done: false},
			{Delta: []Message{msg(RoleAssistant, "second")}, Done: false},
			{Delta: []Message{msg(RoleAssistant, "third")}, Done: true},
		},
	}
	decide := func(ctx context.Context, in []Message) (string, error) { return "a", nil }
	r := Router(decide, map[string]Agent{"a": a})

	count := 0
	for ev, err := range r.Stream(context.Background(), []Message{msg(RoleUser, "hi")}) {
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
}

func TestRouter_IgnoresLaterChangesToRoutesMap(t *testing.T) {
	routes := map[string]Agent{"k": say("original")}
	r := Router(func(context.Context, []Message) (string, error) { return "k", nil }, routes)
	delete(routes, "k")

	out, err := r.Invoke(context.Background(), nil)
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if got := texts(out); got != "original" {
		t.Errorf("Invoke = %q, want %q", got, "original")
	}
}

func TestRouteError_ErrorSurvivesNilErr(t *testing.T) {
	for _, e := range []*RouteError{{}, {Key: "k"}} {
		if e.Error() == "" {
			t.Error("Error() should describe the failure")
		}
	}
}

func TestRouter_FinishedWorkSurvivesAFailure(t *testing.T) {
	boom := errors.New("connection lost")
	r := Router(func(context.Context, []Message) (string, error) { return "k", nil }, map[string]Agent{"k": halfway(boom)})
	for method, got := range run(context.Background(), r, nil) {
		if got.err != boom || texts(got.out) != "half" || got.done {
			t.Errorf("%s = %q, done %v, %v; want %q and the agent's own error", method, texts(got.out), got.done, got.err, "half")
		}
	}
}

func TestRouter_StreamDecidesWhenIterated(t *testing.T) {
	decided := false
	r := Router(func(context.Context, []Message) (string, error) { decided = true; return "k", nil }, map[string]Agent{"k": say("a")})
	stream := r.Stream(context.Background(), nil)
	if decided {
		t.Error("decide ran before anything was read from the stream")
	}
	for range stream {
	}
	if !decided {
		t.Error("decide did not run")
	}
}

// decide may itself be a call to a model, during which the deadline passes.
func TestRouter_StartsNoAgentOnceCancelled(t *testing.T) {
	boom := errors.New("boom")
	for _, tc := range []struct {
		key       string
		err, want error
	}{
		{"k", nil, context.Canceled},
		{"", nil, context.Canceled}, // no choice made: not a route that is missing
		{"", boom, boom},
	} {
		for _, method := range []string{"Invoke", "Stream"} {
			ctx, cancel := context.WithCancel(context.Background())
			ran := false
			agent := AgentFunc(func(context.Context, []Message) ([]Message, error) { ran = true; return nil, nil })
			r := Router(func(context.Context, []Message) (string, error) { cancel(); return tc.key, tc.err }, map[string]Agent{"k": agent})

			got := runOne(ctx, method, r, nil)
			var re *RouteError
			if !errors.Is(got.err, tc.want) || errors.As(got.err, &re) != (tc.err != nil) {
				t.Errorf("%s, decide = %q, %v: err = %v, want %v", method, tc.key, tc.err, got.err, tc.want)
			}
			if ran {
				t.Errorf("%s: the agent ran", method)
			}
		}
	}
}
