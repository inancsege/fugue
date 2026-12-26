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
// emitted, concatenated in order. The returned Agent's output is the final
// transcript: input + every agent's output, in order.
//
// Inside another combinator a Sequential contributes only the messages its
// stages produced, so nesting never repeats the input:
// Sequential(x, Sequential(a, b)) yields the same transcript as
// Sequential(x, a, b).
//
// Every Stream frame holds the transcript as of that frame, and the terminal
// frame equals what Invoke returns.
//
// Sequential panics if given no agents or a nil agent — both are programming
// bugs. Sequential(a) returns a directly.
func Sequential(agents ...Agent) Agent {
	if len(agents) == 0 {
		panic("fugue: Sequential() requires at least one agent")
	}
	stages := nestAll("Sequential", agents)
	if len(agents) == 1 {
		return agents[0]
	}
	return &sequential{agents: stages}
}

type sequential struct {
	agents []Agent
	nested bool // leave the input out of the output
}

// nestAll returns the nested form of each agent, panicking on a nil one.
func nestAll(combinator string, agents []Agent) []Agent {
	out := make([]Agent, len(agents))
	for i, a := range agents {
		if a == nil {
			panic(fmt.Sprintf("fugue: %s() agent %d is nil", combinator, i))
		}
		out[i] = nest(a)
	}
	return out
}

// nest returns a as a surrounding combinator must run it: producing only new
// messages. Sequential is the one combinator that echoes its input, so it is
// the one that changes, whether used directly or behind a Router. (Parallel
// nests its own children when it is built.)
func nest(a Agent) Agent {
	switch a := a.(type) {
	case *sequential:
		return &sequential{agents: a.agents, nested: true}
	case *router:
		routes := make(map[string]Agent, len(a.routes))
		for key, agent := range a.routes {
			routes[key] = nest(agent)
		}
		return &router{decide: a.decide, routes: routes}
	}
	return a
}

// output is the part of transcript this Sequential reports to its caller.
func (s *sequential) output(in, transcript []Message) []Message {
	if s.nested {
		return transcript[len(in):]
	}
	return transcript
}

func (s *sequential) Invoke(ctx context.Context, in []Message) ([]Message, error) {
	transcript := slices.Clone(in)
	for i, a := range s.agents {
		out, err := a.Invoke(ctx, transcript)
		if err != nil {
			return nil, &StageError{Index: i, Err: err, Partial: transcript}
		}
		// Clip before append so a misbehaving agent that resliced its input
		// past len cannot observe writes from subsequent stages through the
		// shared backing array.
		transcript = append(slices.Clip(transcript), out...)
	}
	return s.output(in, transcript), nil
}

func (s *sequential) Stream(ctx context.Context, in []Message) iter.Seq2[Event[[]Message], error] {
	return func(yield func(Event[[]Message], error) bool) {
		transcript := slices.Clone(in)
		last := len(s.agents) - 1

		for i, a := range s.agents {
			sofar := transcript // transcript including this stage's latest frame
			sawDone := false

			for ev, err := range a.Stream(ctx, transcript) {
				if err != nil {
					yield(Event[[]Message]{}, &StageError{Index: i, Err: err, Partial: transcript})
					return
				}
				sawDone = sawDone || ev.Done
				// Event.Delta is cumulative for []Message Runnables — see runnable.go
				// godoc. Each frame's Delta holds the stage's complete output so far.
				sofar = append(slices.Clip(transcript), ev.Delta...)
				frame := Event[[]Message]{Delta: s.output(in, sofar), Done: ev.Done && i == last}
				if !yield(frame, nil) {
					return
				}
			}
			transcript = sofar
			// Defensive: a last stage that violated the Runnable.Stream contract
			// by emitting no terminal Done frame would otherwise leave the
			// consumer waiting, so synthesise the Done they're promised.
			if i == last && !sawDone {
				yield(Event[[]Message]{Delta: s.output(in, transcript), Done: true}, nil)
			}
		}
	}
}
