package fugue

import (
	"context"
	"fmt"
	"iter"
	"maps"
)

// RouteFunc is the decision function for a Router. It receives the same
// context and input the chosen agent would receive, and returns the key
// of the route to dispatch to.
type RouteFunc func(ctx context.Context, in []Message) (string, error)

// Router dispatches input to exactly one of the named agents based on the
// decide function. The chosen agent's output is returned unchanged.
//
// Router panics on a nil decide, on an empty routes map and on a nil agent —
// all are programming bugs. The map is copied, so later changes to it have no
// effect.
//
// If decide returns an error, or returns a key absent from routes, the error
// is wrapped in *RouteError. The unknown-key case wraps [ErrNoRoute], so
// callers can write errors.Is(err, fugue.ErrNoRoute) to distinguish it from
// a decide-itself-failed error. If the chosen agent itself errors, that
// error passes through bare, with whatever the agent returned along with it. If
// ctx is done by the time decide returns a key, no agent is started and ctx.Err()
// is returned bare.
//
// RouteFunc returns only (key, error) — it cannot transform the input passed
// to the chosen agent. If you need that, wrap the chosen agents in
// [AgentFunc] adapters that do the transformation.
//
// Stream passes through the chosen agent's stream verbatim — full provider-
// level token streaming through Router. decide runs lazily on the consumer's
// first iteration of the returned sequence, not at Stream call time.
func Router(decide RouteFunc, routes map[string]Agent) Agent {
	if decide == nil {
		panic("fugue: Router() requires a non-nil decide function")
	}
	if len(routes) == 0 {
		panic("fugue: Router() requires at least one route")
	}
	for key, a := range routes {
		if a == nil {
			panic(fmt.Sprintf("fugue: Router() agent for route %q is nil", key))
		}
	}
	return &router{decide: decide, routes: maps.Clone(routes)}
}

type router struct {
	decide RouteFunc
	routes map[string]Agent
}

// choose returns the agent that decide picks, and an error if it must not run.
func (r *router) choose(ctx context.Context, in []Message) (Agent, error) {
	key, err := r.decide(ctx, in)
	if err != nil {
		return nil, &RouteError{Err: err}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	chosen, ok := r.routes[key]
	if !ok {
		return nil, &RouteError{Key: key, Err: fmt.Errorf("%w for %q", ErrNoRoute, key)}
	}
	return chosen, nil
}

func (r *router) Invoke(ctx context.Context, in []Message) ([]Message, error) {
	chosen, err := r.choose(ctx, in)
	if err != nil {
		return nil, err
	}
	return chosen.Invoke(ctx, in)
}

func (r *router) Stream(ctx context.Context, in []Message) iter.Seq2[Event[[]Message], error] {
	return func(yield func(Event[[]Message], error) bool) {
		chosen, err := r.choose(ctx, in)
		if err != nil {
			yield(Event[[]Message]{}, err)
			return
		}
		chosen.Stream(ctx, in)(yield)
	}
}
