# Changelog

Both modules, `fugue` and `fugue/anthropic`, are covered here. Until v1, minor
versions may contain breaking changes; they are listed first.

## Unreleased

### Changed behaviour

- `Sequential` nested in another combinator no longer repeats its input.
  `Sequential(x, Sequential(a, b))` used to return the input and `x` twice, and
  `Parallel` returned the input once for each `Sequential` in it.
- `Sequential.Stream` frames hold the whole transcript so far, so the terminal
  frame equals what `Invoke` returns. They used to hold only the current
  stage's output, and a stage after a nested `Sequential` missed part of it.
- `Sequential(a)` with one agent works like any other `Sequential`: it returns the
  input too, and errors arrive wrapped in `*StageError`. It used to be `a` itself.
- anthropic: a conversation that ends with an assistant message is sent with a
  short user message after it, because current models reject it otherwise. If
  you end a conversation that way to prefill the reply, which older models
  allow, turn this off with `WithHandoffPrompt("")`.
- anthropic: a refusal is now an error wrapping `ErrRefusal`, not a reply with
  empty content.
- anthropic: a stream that ends before the reply is complete is now an error
  wrapping `io.ErrUnexpectedEOF`. It used to pass for a finished reply.
- anthropic: a reply that was cut off with a tool call in it is now an error,
  and the tool is not run, since its arguments may be truncated. `Stream` frames
  may show `{}` as the arguments of such a call.
- anthropic: the default `WithMaxTokens` is 16000, up from 1024, which models
  that think before answering could use up without answering. For some model
  IDs of Claude Opus 4 and 4.1, set at most 8192 or use `Stream`: the SDK refuses
  more in `Invoke`.
- `Tool` answers a call that lacks a required top-level argument, or gives null
  for one that has a type or an empty string that its enum does not list, with an
  error the model can see. The function used to run with a zero value. An input
  type with its own `UnmarshalJSON` is exempt.
- `Tool` answers a call with a value that an enum in its schema does not list the
  same way, at any depth. The function used to run with it. An empty string
  passes this check, and a string type with its own `UnmarshalText` or
  `UnmarshalJSON` is exempt.
- `Message` has a JSON format of its own: lower-case names, roles by name, and a
  `type` on each part. What `encoding/json` used to write could not be read
  back. `Message.Content` is now a `Parts`, to which a `[]Part` can be assigned.
- anthropic: Go 1.24 is required, up from 1.23. The core still supports 1.23.
- anthropic: the SDK is v1.84.0, up from v1.38.0. Its
  [changelog](https://github.com/anthropics/anthropic-sdk-go/blob/main/CHANGELOG.md)
  lists what changed for code that uses its types, in `WithParams` for example:
  `Container` has another type, and the constants of some older models are gone.
- anthropic: the SDK now retries timeouts and replies whose connection drops
  midway, so an `Invoke` without a deadline can wait 30 minutes per model turn
  instead of 10, on top of any `Retry-After`.
- anthropic: the SDK records OpenTelemetry spans, without content, if your
  program registers a tracer provider.
- anthropic: `Stream` now fails if a proxy adds events of its own, other than
  `ping`, whose data is not JSON.
- anthropic: without `WithClient`, only the first credential found is sent.
  `ANTHROPIC_AUTH_TOKEN` used to go along with a key. `WithAPIKey("")` no longer
  falls back to the environment.
- anthropic: without `WithAPIKey` or credentials in the environment, the SDK now
  uses a profile that `ant auth login` stored on the machine, with the host it
  names. If there is none, `Invoke` fails without sending a request.
- anthropic: a client of your own for `WithClient` behaves differently too:
  - It gets the host of that profile even if you give it a key, unless you add
    `option.WithoutEnvironmentDefaults()`. That option also makes it ignore
    `ANTHROPIC_BASE_URL`, and `ANTHROPIC_AUTH_TOKEN`, which otherwise can still go
    along with your key.
  - Without that option it has connections of its own, so reuse it. It no longer
    uses `http.DefaultClient`, even one you set up earlier, nor changes made
    later to `http.DefaultTransport`.
  - It sends the API your trace context and baggage if your program registers an
    OpenTelemetry propagator, unless you add
    `option.WithOpenTelemetryPropagation(false)`.
- `Sequential`, `Parallel` and `Router` panic when built with a nil agent.
- `Tool` panics on an input type no call could fill: two fields that
  `encoding/json` ignores for sharing a name, a string field with the `string`
  tag option, a `json` name with characters such as quotes, or a struct that
  decodes from a string because it embeds `time.Time` or `netip.Addr`. It also
  panics on a `fugueEnum` tag on an embedded struct.

### Fixed

- anthropic: the module could not be built outside this repository, because its
  `go.mod` named a version of the core without typed tools.
- anthropic: every `Sequential` stage after the first failed on current models,
  which reject a conversation ending with an assistant message.
- anthropic: tool loops send the model's thinking blocks back, as the API
  requires for its reasoning to carry over between turns.
- anthropic: `RawTool` schemas are sent whole. Everything except `properties`
  and `required` used to be dropped, which broke `$defs`.
- anthropic: requests the API rejects are no longer built from empty tool
  results, blank text, reasoning-only turns or tool calls without arguments.
- anthropic: images in tool results are sent instead of being dropped.
- anthropic: `Stream` accepts tool calls whose events overlap.
- anthropic: a finished reply is delivered even if the connection then breaks or
  stays open.
- `Tool` schemas match `encoding/json` for embedded structs, text-encoded types
  such as `netip.Addr`, types with a JSON format of their own such as
  `slog.Level`, `omitzero` and the `string` tag option.
- `Router` copies its routes map, so changing the map later is safe.
- `RouteError.Error` no longer panics on a nil `Err`.

### Added

- A `[]Message` can be stored with `encoding/json` and read back.
- anthropic: `WithParams` for request fields without an option of their own.
- anthropic: `WithOnResponse` for token usage and response metadata.
- anthropic: `WithHandoffPrompt`.
- The stack of a panic recovered in `Parallel` or in a tool is logged through
  `log/slog`.
