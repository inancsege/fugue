package fugue

import (
	"context"
	"fmt"
	"iter"
	"slices"
	"sync"
)

// Parallel runs agents concurrently against the same input.
//
// Each agent receives a clone of the input messages. The returned Agent's
// output is each agent's output concatenated in agent-index order — no input
// prefix. Sequential is the framework's transcript-builder; Parallel is a
// payload-producer. This lets Sequential(planner, Parallel(...)) compose
// without duplicating the input.
//
// Parallel panics if given no agents or a nil agent — both are programming
// bugs.
//
// One agent is an exception to the rest of this comment: Parallel(a) runs a
// directly, still without an input prefix. So a receives the caller's slice
// and not a clone, its errors are not wrapped in a *StageError, its panics are
// not recovered, and Stream passes its frames through as they arrive. Code
// that builds the list of agents at run time must expect both behaviours.
//
// Errors are fail-fast: the first non-nil error cancels sibling contexts and
// is returned wrapped in a *StageError carrying the failing agent's index.
// Sibling outputs are discarded; *StageError.Partial is the input that was
// passed to the failing stage. Panics in a child agent are recovered and
// surfaced the same way (as *StageError) — they do not crash the host. The
// stack is logged through log/slog's default logger.
//
// Invoke returns only once every agent has returned, so an agent that ignores
// context cancellation holds up the whole fan-out even after a failure.
//
// When two agents fail concurrently (independent failures, not cancel-induced),
// which one is reported is goroutine-scheduling dependent.
//
// Stream collects all agents' outputs first via Invoke, then emits one
// terminal Done=true frame — frames do not interleave, and there is no
// per-token streaming through the fan-out. If you need interleaved
// per-agent streaming, route by hand and stream each chosen agent.
func Parallel(agents ...Agent) Agent {
	if len(agents) == 0 {
		panic("fugue: Parallel() requires at least one agent")
	}
	children := nestAll("Parallel", agents)
	if len(agents) == 1 {
		return children[0]
	}
	return &parallel{agents: children}
}

type parallel struct {
	agents []Agent
}

func (p *parallel) Invoke(ctx context.Context, in []Message) ([]Message, error) {
	outs := make([][]Message, len(p.agents))

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	errs := make(chan error, len(p.agents))
	var wg sync.WaitGroup
	wg.Add(len(p.agents))
	for i, a := range p.agents {
		go func() {
			defer wg.Done()
			inClone := slices.Clone(in)
			defer func() {
				if r := recover(); r != nil {
					logPanic(ctx, fmt.Sprintf("Parallel agent %d", i), r)
					errs <- &StageError{Index: i, Err: fmt.Errorf("panic: %v", r), Partial: inClone}
					cancel()
				}
			}()
			out, err := a.Invoke(ctx, inClone)
			if err != nil {
				errs <- &StageError{Index: i, Err: err, Partial: inClone}
				cancel()
				return
			}
			outs[i] = out
		}()
	}
	wg.Wait()
	close(errs)

	for err := range errs {
		if err != nil {
			return nil, err
		}
	}

	// Return only the agents' outputs concatenated in index order — no input
	// prefix. Sequential is the transcript-builder; Parallel is a payload-
	// producer. This lets Sequential(planner, Parallel(...)) compose without
	// duplicating the input.
	var collected []Message
	for _, out := range outs {
		collected = append(collected, out...)
	}
	return collected, nil
}

func (p *parallel) Stream(ctx context.Context, in []Message) iter.Seq2[Event[[]Message], error] {
	return func(yield func(Event[[]Message], error) bool) {
		out, err := p.Invoke(ctx, in)
		if err != nil {
			yield(Event[[]Message]{}, err)
			return
		}
		yield(Event[[]Message]{Delta: out, Done: true}, nil)
	}
}
