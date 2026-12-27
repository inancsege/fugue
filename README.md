# fugue

[![CI](https://github.com/inancsege/fugue/actions/workflows/ci.yml/badge.svg)](https://github.com/inancsege/fugue/actions/workflows/ci.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/inancsege/fugue.svg)](https://pkg.go.dev/github.com/inancsege/fugue)

Multi-voice agent orchestration for Go. Code-first composition — no YAML, no Markdown, just Go.

> **Status:** v0, operational with Anthropic. The API may still change before v1; the [changelog](CHANGELOG.md) lists what does. Some pieces are still missing — the agent-as-tool primitive, more providers — but you can wire real multi-agent pipelines today.

## Why fugue

Most multi-agent frameworks define agents in YAML or Markdown. fugue defines them in Go.

That trade buys real type safety, real refactoring, real testing, and a real debugger — in
exchange for a few extra lines at construction time. Orchestration composes like the rest of
your code, not like a config file.

## Quickstart

Needs Go 1.24 or later (1.23 for the core module alone).

```sh
go get github.com/inancsege/fugue@latest github.com/inancsege/fugue/anthropic@latest
```

```go
import (
    "context"
    "github.com/inancsege/fugue"
    "github.com/inancsege/fugue/anthropic"
)

planner := anthropic.New("claude-sonnet-4-6",
    anthropic.WithSystemPrompt("Plan, don't execute. One sentence per step."))
executor := anthropic.New("claude-sonnet-4-6",
    anthropic.WithSystemPrompt("Execute the plan. Return only the result."))

pipeline := fugue.Sequential(planner, executor)

out, err := pipeline.Invoke(ctx, []fugue.Message{{
    Role: fugue.RoleUser,
    Content: []fugue.Part{fugue.Text{Text: "Migrate the users table to UUIDs"}},
}})
```

Set `ANTHROPIC_API_KEY` and run a working end-to-end example with `go run ./examples/quickstart`
from the `anthropic/` directory.

## Design

A few decisions are locked. They shape everything that follows.

- **Combinators first.** `Sequential`, `Parallel`, and `Router` are the headline API. Most
  real workflows are sequential / parallel / routing, and Go's `io` and `errgroup` show how
  far small composable operators can take you.
- **Agent-as-tool** is a supported primitive for swarm-style delegation when combinators
  aren't enough. _Not yet shipped._
- **No graph builder in v1.** Outer iteration is a `for` loop in your code. Inner iteration
  is the agent's `MaxSteps`. That's the entire point of being code-first.
- **One `Runnable[I, O]` interface** for agents and combinators alike, carrying both `Invoke`
  and `Stream`. Streaming uses Go 1.23's `iter.Seq2`.
- **Typed tools.** Tool input/output schemas come from Go struct tags via reflection — not
  hand-written JSON schema, not a YAML descriptor.

## Combinators

### Sequential — chain agents, thread the conversation

```go
pipeline := fugue.Sequential(planner, critic, executor)
```

Each stage receives `input + every prior stage's output`. Returns what the stages produced
(`out_0 + out_1 + ...`), without the input. To carry on a conversation, append it:
`history = append(history, out...)`.

Every agent and combinator returns only new messages, so nesting never repeats any:
`Sequential(x, Sequential(a, b))` gives the same as `Sequential(x, a, b)`, also with a wrapper of
your own around the inner one.

### Parallel — fan out, collect outputs

```go
ensemble := fugue.Parallel(claude1, claude2, claude3)
```

All agents run concurrently against the same input. Returns `out_0 + out_1 + out_2` in
agent-index order (deterministic regardless of completion timing). Fail-fast: the first
non-nil error cancels sibling contexts, and `Parallel` returns once every agent has stopped.
With one agent, `Parallel(a)` works like `Sequential(a)`: its panics are not recovered, and
`Stream` passes its frames through.

### Router — dispatch to one agent based on input

```go
router := fugue.Router(
    func(ctx context.Context, in []fugue.Message) (string, error) {
        if isCodeQuestion(in) {
            return "code", nil
        }
        return "writing", nil
    },
    map[string]fugue.Agent{
        "code":    coder,
        "writing": writer,
    },
)
```

Returns the chosen agent's output verbatim. `Stream` passes provider tokens through
unchanged — full per-token streaming through the router. Routing-layer failures
(decide errors, unknown keys) are wrapped in `*RouteError`; the chosen agent's errors
pass through bare.

### Composing them

```go
fugue.Sequential(
    classifier,
    fugue.Router(decide, map[string]fugue.Agent{
        "code":    coder,
        "math":    fugue.Parallel(solver1, solver2),
        "writing": writer,
    }),
    formatter,
)
```

## AgentFunc — wrap a plain Go function as an Agent

For ad-hoc stages that don't need to be a named type:

```go
logging := fugue.AgentFunc(func(ctx context.Context, in []fugue.Message) ([]fugue.Message, error) {
    log.Printf("sending %d msgs to next stage", len(in))
    return nil, nil // emit nothing; the next stage sees the same messages
})

pipeline := fugue.Sequential(logging, claude)
```

Mirrors `http.HandlerFunc`. `Stream` lifts `Invoke` into a single `Done=true` frame (after a failure,
into one with `Done=false` for what it returned, if anything, then the error); implement the `Agent` interface
directly when you need real per-token streaming.

## Tools

Define a tool as a plain Go function with a struct input. fugue reflects the
struct into a JSON Schema and threads `(args → fn → result)` through the
provider's tool-use loop.

```go
type SearchIn struct {
    Query string `json:"query" fugue:"the search query"`
    Limit int    `json:"limit,omitempty" fugue:"max results, default 10"`
}
type SearchOut struct {
    Hits []string `json:"hits"`
}

func search(ctx context.Context, in SearchIn) (SearchOut, error) {
    // ...
    return SearchOut{Hits: []string{"first"}}, nil
}

agent := anthropic.New("claude-sonnet-4-6",
    anthropic.WithSystemPrompt("Answer with the search tool."),
    anthropic.WithTools(fugue.Tool("search", "Search the corpus", search)),
    anthropic.WithMaxSteps(8),
)

out, err := agent.Invoke(ctx, []fugue.Message{{
    Role: fugue.RoleUser, Content: []fugue.Part{fugue.Text{Text: "find: hello"}},
}})
```

`Invoke` returns the **full trace**: each assistant turn (including
`tool_use` blocks) and each `tool_result` in order, ending with the final
text turn. `Sequential` threads the trace into the next stage.

### Schema reflection

| Go type | JSON Schema |
|---|---|
| `string`, `bool` | `string`, `boolean` |
| `int*`, `uint*` | `integer` |
| `float32`, `float64` | `number` |
| `[]T`, `map[string]T` | `array` / `object` (`additionalProperties`) |
| nested struct | `object` |
| `*T` | same as `T`, not required |
| `json.RawMessage` | `{}` (any JSON) |
| `encoding.TextUnmarshaler` (`netip.Addr`, `uuid.UUID`, ...) | `string` |
| own `MarshalJSON` and `UnmarshalJSON` | `string` if its zero value is written as one (`slog.Level`), `{}` if not (`big.Int`) or if fugue can't tell: describe the format in the `fugue` tag |

A type with only an `UnmarshalJSON`, or one that reads `{}` but not what it writes
for its zero value, is described by its Go type; make sure it accepts that. So is
a tool's input type itself, always: if yours reads something else, as
`structpb.Struct` does, put it in a field or use `RawTool`.

Embedded structs are flattened into the parent, as `encoding/json` does. Don't embed
a type that has an `UnmarshalJSON` or `UnmarshalText`: Go would use it for the whole
struct, which can leave fields empty. Give the type a field with a name, or the struct an
`UnmarshalJSON` of its own.

Tags:
- `json:"name,omitempty"` — wire name; `omitempty`, `omitzero` or `*T` marks not-required.
- `fugue:"..."` — property description shown to the model.
- `fugueEnum:"a,b,c"` — string enum (only on `string` fields). Calls with another value are refused.

Unsupported types (channels, functions, `any`, `time.Time`, recursive structs,
non-string map keys) and structs with fields that would stay empty as just described panic at
`fugue.Tool(...)` construction with a message that names the field, or says what is
wrong with the input type — these are programming bugs, not runtime errors.

### Errors and the loop

- A tool fn returning `error` is *not* fatal. fugue feeds the error back to
  the model as `tool_result{is_error: true}` so it can retry, route, or
  apologize. Tool panics are recovered with the same treatment, and their stack
  is logged through `log/slog`.
- A call that lacks a required argument, however deep, is answered the same way,
  without running the tool. Null counts as lacking, also in a list or map, except
  where the schema is `{}`, and so does an empty string that the argument's enum
  does not list. An argument or map key given more than once is refused too. What
  is inside a type with its own `UnmarshalJSON` is left to that type, and a
  `RawTool` has to check its arguments itself.
- So is a call with a value that an enum in the tool's schema does not list,
  however deep in the arguments. An empty string passes this check. A string
  type with its own `UnmarshalText` or `UnmarshalJSON` decides for itself, and so
  does a `RawTool`.
- A reply cut off mid-call (by `max_tokens`, say) is an error, and its tools
  do not run: the arguments may be truncated.
- Programming-bug errors (e.g. an `Out` type that can't be JSON-marshaled)
  bubble out of `Invoke` as transport errors.
- If the model never stops requesting tools, the loop terminates with
  `*fugue.ToolLoopError{Steps: N}` after `WithMaxSteps` turns (default 8).

### Raw escape hatch

For recursive schemas, provider-specific JSON Schema features, or non-struct
outputs, use `fugue.RawTool(name, desc, schema, fn)` — same loop, you write
the schema yourself.

## Streaming

Every `Runnable` has a `Stream` method returning a Go 1.23 `iter.Seq2` of
`(Event[O], error)`. The simplest consumer is a `range` loop:

```go
for ev, err := range pipeline.Stream(ctx, in) {
    if err != nil {
        return err
    }
    if ev.Done {
        // ev.Delta is the cumulative final output.
        return commit(ev.Delta)
    }
    render(ev.Delta) // cumulative — replace, don't append
}
```

`Event.Delta` is **cumulative** for `[]Message`-shaped Runnables: each frame
holds the stage's complete output as of that frame, not a per-token diff. The
final frame has `Done == true`. When `err` is non-nil, ignore `Delta`.

[`anthropic/examples/streaming`](anthropic/examples/streaming/main.go) prints
only the new text of each frame.

For mid-stream cancel — e.g. abort as soon as a stop word appears — use
`iter.Pull2` to drive the iterator manually; calling the returned `stop` is
how you signal the producer to release its connection:

```go
next, stop := iter.Pull2(pipeline.Stream(ctx, in))
defer stop()
for {
    ev, err, ok := next()
    if !ok {
        return nil
    }
    if err != nil {
        return err
    }
    if shouldStop(ev.Delta) {
        return nil // defer stop() releases the upstream stream
    }
}
```

The combinators preserve streaming contracts in different ways:

- **Sequential** emits a frame for each frame of each stage. Every `Delta` holds
  what all stages produced so far, and only the very last frame of the final
  stage carries `Done=true`. That frame equals what `Invoke` returns.
- **Router** forwards the chosen agent's frames verbatim — full per-token
  streaming through the router. `decide` runs lazily on the consumer's first
  iteration.
- **Parallel** is buffered: it runs `Invoke` then emits one terminal frame, or
  after a failure one with what the agents returned, if anything, and then the error.
  Frames do not interleave (the order-preserving contract makes that
  impossible without per-frame agent identification). The exception is one
  agent: `Parallel(a)` works like `Sequential(a)`, so its frames pass through
  as they arrive.

## Running in production

- **Set a deadline.** Pass a `ctx` with a timeout. Without one, `Invoke` can wait 30 minutes per model
  turn, three attempts of 10 each, and `Stream` as long as the connection stays open. Both also wait
  as long as a `Retry-After` header asks, without a limit. The SDK retries rate limits, server errors,
  timeouts and dropped connections twice, but not a stream that has begun; change that on a client
  passed to `anthropic.WithClient`.
- **Store conversations as JSON.** `encoding/json` writes a `[]fugue.Message` and reads it back, so a
  chat can go on after a restart. A role or content type that this version doesn't know is an error.
  Tool arguments keep their meaning but not their spacing.
- **Know where the key comes from.** `anthropic.WithAPIKey` is used as given, even if it is empty.
  Without it, the SDK looks for `ANTHROPIC_API_KEY`, then other credentials in the environment, then a
  profile that `ant auth login` stored on the machine, which can also name another host.
- **Take care with a client of your own.** If you create one with a key for `anthropic.WithClient`, add
  `option.WithoutEnvironmentDefaults()`. Otherwise that profile's host can receive the key and the
  conversation, and an `ANTHROPIC_AUTH_TOKEN` can be sent along with the key. With that option, the
  client ignores `ANTHROPIC_BASE_URL` too: use `option.WithBaseURL` instead.
- **Track cost.** `anthropic.WithOnResponse` is called with every API response that arrived whole:
  each turn of a tool loop, refusals, and replies that hit a limit. Cached tokens are counted apart from `InputTokens`:

  ```go
  anthropic.WithOnResponse(func(ctx context.Context, r *sdk.Message) {
      slog.InfoContext(ctx, "claude", "id", r.ID, "stop", r.StopReason,
          "in", r.Usage.InputTokens, "out", r.Usage.OutputTokens,
          "cache_read", r.Usage.CacheReadInputTokens, "cache_write", r.Usage.CacheCreationInputTokens)
  })
  ```

- **Trace calls.** The Anthropic SDK records an OpenTelemetry span for each API call, through the
  tracer provider your program registers. Prompts and replies are left out unless you ask for them,
  with `ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE=content` in the environment or
  `option.WithOpenTelemetryTracesContentMode` on a client passed to `anthropic.WithClient`. Such a
  client also sends trace context and baggage to the API if your program registers a propagator,
  unless you add `option.WithOpenTelemetryPropagation(false)`; the agent's own client never does.
- **Cut-off replies are errors.** A reply that hit `WithMaxTokens` (default 16000, thinking included)
  or the end of the context window fails with `anthropic.ErrIncomplete`, so the next stage never
  works on half an answer. If part of an answer is of use to you, take it from the messages that
  `Invoke` returns along with the error. A cut-off reply with tool calls is not among them.
- **Keep what was done before a failure.** `Invoke` returns the messages produced before an error
  along with it, results of finished tools included. Store them before you retry, or a tool with
  effects may run twice. When streaming, they are in the last frame before the error, which can
  also end with a reply that was still arriving. Leave that reply out if it has tool calls, whose
  arguments may be cut off in the middle, or if the error is `anthropic.ErrRefusal`.
- **Cancelling stops a pipeline.** Once `ctx` is done, no further agent is started. One that is
  already running has to watch `ctx` itself, as the Claude agents do: they start no further tool, and
  return a result that says so for each call they did not run.
- **Refusals are errors.** If the model declines, the agent fails with `anthropic.ErrRefusal`, so a
  pipeline stops instead of passing nothing on. A stream cut off mid-reply fails for the same
  reason, with `io.ErrUnexpectedEOF` or the connection's own error.
- **Reach the rest of the API.** `anthropic.WithParams` edits the request directly, for thinking,
  effort, prompt caching and other request settings without an option here. Server tools such as
  web search don't work this way: the agent fails on reply blocks it has no type for.

  ```go
  anthropic.WithParams(func(p *sdk.MessageNewParams) {
      p.CacheControl = sdk.NewCacheControlEphemeralParam()
  })
  ```

- **Share agents freely.** Agents and combinators are safe for concurrent use as long as your own
  tools, hooks and functions are.
- **Know what each stage is sent.** In a `Sequential`, later stages receive a conversation that ends
  with another agent's reply, which current Claude models reject. The adapter therefore adds a short
  user message to the request (never to the transcript). Change it with
  `anthropic.WithHandoffPrompt`.

## Providers

| Module | Status |
|---|---|
| [`github.com/inancsege/fugue/anthropic`](./anthropic) | Messages API: text, image, tool_use, tool_result, thinking blocks. Real per-token streaming via SSE. |

The core module has zero LLM dependencies. Each provider is a nested module — depend only on
the providers you actually use.

## Errors

- **`*StageError`** for ordered-combinator failures (`Sequential`, `Parallel`). Carries the
  failing stage's index and the messages it was given.
- **`*RouteError`** for routing-layer failures (`Router` — `decide` errored, or returned an
  unknown key). Carries the failing key.
- **`*ToolLoopError`** when a tool-use loop exceeds its step budget. Carries the
  step count.
- **`anthropic.ErrRefusal`** when the model declines a request, and **`anthropic.ErrIncomplete`**
  when it stopped before its reply was complete, at a token limit for example. Match them with
  `errors.Is`.

The three typed errors work with `errors.As` to recover their values; `*StageError` and `*RouteError` also implement `Unwrap` (`*ToolLoopError` does not — there is no underlying cause).

## License

[MIT](LICENSE).
