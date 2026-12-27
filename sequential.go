package fugue

import (
	"context"
	"fmt"
	"iter"
	"slices"
)

// Sequential runs agents in order, threading the conversation forward.
//
// Each agent receives the input messages plus everything every prior agent
// emitted, concatenated in order. The returned Agent's output is every agent's
// output, in order. Like that of any [Agent], it does not include the input:
// append it to the input to get the whole transcript.
//
// Every Stream frame holds the output as of that frame, and the terminal frame
// equals what Invoke returns.
//
// When an agent fails, the error is wrapped in a *StageError with the agent's
// index. It comes with everything produced until then, by the failing agent too:
// Invoke returns that along with the error, and Stream has it in the last frame
// before the error. Once ctx is done no further agent is started, and the error
// is a *StageError with the index of the first one that was not.
//
// Sequential panics if given no agents or a nil agent — both are programming
// bugs.
func Sequential(agents ...Agent) Agent {
	if len(agents) == 0 {
		panic("fugue: Sequential() requires at least one agent")
	}
	return &sequential{agents: copyAgents("Sequential", agents)}
}

type sequential struct {
	agents []Agent
}

// copyAgents copies agents, so that later changes to the list have no effect. It
// panics on a nil one.
func copyAgents(combinator string, agents []Agent) []Agent {
	for i, a := range agents {
		if a == nil {
			panic(fmt.Sprintf("fugue: %s() agent %d is nil", combinator, i))
		}
	}
	return slices.Clone(agents)
}

// extend returns a new transcript with out at its end. It has no spare capacity,
// so whoever appends to it, or to a part of it, gets a copy: the agent that is
// given it, or the consumer of a frame.
func extend(transcript, out []Message) []Message {
	return slices.Clip(append(slices.Clone(transcript), out...))
}

func (s *sequential) Invoke(ctx context.Context, in []Message) ([]Message, error) {
	transcript := extend(in, nil)
	for i, a := range s.agents {
		if err := ctx.Err(); err != nil {
			return transcript[len(in):], &StageError{Index: i, Err: err, Partial: transcript}
		}
		given := transcript
		out, err := a.Invoke(ctx, given)
		transcript = extend(given, out)
		if err != nil {
			return transcript[len(in):], &StageError{Index: i, Err: err, Partial: given}
		}
	}
	return transcript[len(in):], nil
}

func (s *sequential) Stream(ctx context.Context, in []Message) iter.Seq2[Event[[]Message], error] {
	return func(yield func(Event[[]Message], error) bool) {
		transcript := extend(in, nil)
		last := len(s.agents) - 1

		for i, a := range s.agents {
			fail := func(err error) {
				yield(Event[[]Message]{}, &StageError{Index: i, Err: err, Partial: transcript})
			}
			if err := ctx.Err(); err != nil {
				fail(err)
				return
			}
			sofar := transcript // transcript including this stage's latest frame
			sawDone := false

			for ev, err := range a.Stream(ctx, transcript) {
				if err != nil {
					fail(err)
					return
				}
				sawDone = sawDone || ev.Done
				// Event.Delta is cumulative for []Message Runnables — see runnable.go
				// godoc. Each frame's Delta holds the stage's complete output so far.
				sofar = extend(transcript, ev.Delta)
				if !yield(Event[[]Message]{Delta: sofar[len(in):], Done: ev.Done && i == last}, nil) {
					return
				}
			}
			transcript = sofar
			// Defensive: a last stage that violated the Runnable.Stream contract
			// by emitting no terminal Done frame would otherwise leave the
			// consumer waiting, so synthesise the Done they're promised.
			if i == last && !sawDone {
				yield(Event[[]Message]{Delta: transcript[len(in):], Done: true}, nil)
			}
		}
	}
}
