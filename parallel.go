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
// output is each agent's output concatenated in agent-index order.
//
// Parallel panics if given no agents or a nil agent — both are programming
// bugs.
//
// Errors are fail-fast: the first non-nil error cancels sibling contexts and
// is returned wrapped in a *StageError carrying the failing agent's index.
// *StageError.Partial is the input that was passed to the failing stage. The
// error comes with everything the agents returned, in agent-index order: what
// finished before the failure, and what an agent had produced when it failed or
// was cancelled. Panics in a child agent are recovered and surfaced the same way
// (as *StageError) — they do not crash the host. The stack is logged through
// log/slog's default logger.
//
// Invoke returns only once every agent has returned, so an agent that ignores
// context cancellation holds up the whole fan-out even after a failure. An agent
// that has not started by then never does.
//
// When two agents fail concurrently (independent failures, not cancel-induced),
// which one is reported is goroutine-scheduling dependent.
//
// Stream collects all agents' outputs first via Invoke, then emits one
// terminal Done=true frame — frames do not interleave, and there is no
// per-token streaming through the fan-out. After a failure, whatever the agents
// returned comes in one frame with Done=false before the error. If you need
// interleaved per-agent streaming, route by hand and stream each chosen agent.
//
// One agent is an exception: Parallel(a) works like Sequential(a). So Stream
// passes a's frames through as they arrive, and a's panics are not recovered.
func Parallel(agents ...Agent) Agent {
	if len(agents) == 0 {
		panic("fugue: Parallel() requires at least one agent")
	}
	agents = copyAgents("Parallel", agents)
	if len(agents) == 1 {
		return &sequential{agents: agents}
	}
	return &parallel{agents: agents}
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
			inClone := extend(in, nil)
			// Report before cancelling, so that the failure comes ahead of the
			// cancellations it causes.
			fail := func(err error) {
				errs <- &StageError{Index: i, Err: err, Partial: inClone}
				cancel()
			}
			defer func() {
				if r := recover(); r != nil {
					fail(fmt.Errorf("panic: %v", r)) // first, since the log may be slow
					logPanic(ctx, fmt.Sprintf("Parallel agent %d", i), r)
				}
			}()
			err := ctx.Err()
			if err == nil {
				outs[i], err = a.Invoke(ctx, inClone)
			}
			if err != nil {
				fail(err)
			}
		}()
	}
	wg.Wait()
	close(errs)

	return slices.Concat(outs...), <-errs // the first one, or nil
}

func (p *parallel) Stream(ctx context.Context, in []Message) iter.Seq2[Event[[]Message], error] {
	return AgentFunc(p.Invoke).Stream(ctx, in)
}
