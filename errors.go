package fugue

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"runtime/debug"
)

// logPanic records a recovered panic with its stack. The caller also reports
// the panic as an error, but an error has no room for the stack, and without
// it a production panic cannot be traced. Call it from the deferred recover.
func logPanic(ctx context.Context, where string, r any) {
	slog.ErrorContext(ctx, "fugue: recovered panic", "in", where, "panic", r, "stack", string(debug.Stack()))
}

// ErrNoRoute is the sentinel that wraps a Router's "decide returned a key
// absent from the routes map" condition. It is exposed inside the *RouteError
// returned by Router so callers can write errors.Is(err, fugue.ErrNoRoute) to
// distinguish unknown-key from decide-itself-failed.
var ErrNoRoute = errors.New("no route")

// StageError reports which stage of a combinator failed.
//
// Returned by Sequential and Parallel when an underlying agent fails, or is not
// started because the context is done. Use errors.As to recover the index and
// Partial. The failing agent's own output is not in here. It is returned along
// with the error, after that of the agents before it.
type StageError struct {
	Index   int       // 0-based position in the combinator
	Err     error     // the underlying error
	Partial []Message // what the failing stage was given: the transcript so far (may be nil)
}

func (e *StageError) Error() string {
	return fmt.Sprintf("stage %d: %v", e.Index, e.Err)
}

func (e *StageError) Unwrap() error { return e.Err }

// RouteError reports a routing-layer failure from a Router combinator.
//
// Distinct from *StageError (which is for ordered combinator stages). Routing
// is dispatch, not a numbered stage — the failing key is more useful than an
// index.
//
// Returned by Router when:
//   - decide itself returns an error (Key is empty)
//   - decide returns a key not present in routes (Key is the unknown key)
//
// When the chosen agent itself fails, that error passes through bare — it is
// not wrapped in *RouteError.
type RouteError struct {
	Key string // the key returned by decide (empty if decide itself errored)
	Err error  // the underlying error
}

func (e *RouteError) Error() string {
	if e.Key == "" {
		return fmt.Sprintf("route: %v", e.Err)
	}
	return fmt.Sprintf("route %q: %v", e.Key, e.Err)
}

func (e *RouteError) Unwrap() error { return e.Err }

// ToolLoopError is returned when an agent's tool-use loop exceeds its step
// budget (set via the provider's WithMaxSteps option). Steps reports the
// budget that was exhausted.
//
// ToolLoopError does not Unwrap — there is no underlying cause; the loop
// simply did not converge before the budget was hit.
type ToolLoopError struct {
	Steps int
}

func (e *ToolLoopError) Error() string {
	return fmt.Sprintf("fugue: tool-use loop exceeded %d steps", e.Steps)
}
