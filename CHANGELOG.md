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
- anthropic: a conversation that ends with an assistant message is sent with a
  short user message after it, because current models reject it otherwise. If
  you end a conversation that way to prefill the reply, which older models
  allow, turn this off with `WithHandoffPrompt("")`.
- anthropic: a refusal is now an error wrapping `ErrRefusal`, not a reply with
  empty content.
- anthropic: a stream that ends before the reply is complete is now an error
  wrapping `io.ErrUnexpectedEOF`. It used to pass for a finished reply.
- anthropic: a reply that was cut off with a tool call in it is now an error,
  and the tool is not run, since its arguments may be truncated.
- anthropic: the default `WithMaxTokens` is 16000, up from 1024, which models
  that think before answering could use up without answering. For Claude Opus 4
  and dated Opus 4.1 models, set at most 8192 or use `Stream`: the SDK refuses
  more in `Invoke`.
- `Tool` answers a call that lacks a required top-level argument, or gives null
  for one that has a type, with an error the model can see. The function used to
  run with a zero value. An input type with its own `UnmarshalJSON` is exempt.
- `Sequential`, `Parallel` and `Router` panic when built with a nil agent.
- `Tool` panics on an input type no call could fill: two fields that
  `encoding/json` ignores for sharing a name, a string field with the `string`
  tag option, a `json` name with characters such as quotes, or a struct that
  decodes from a string because it embeds `time.Time` or `netip.Addr`.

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
- anthropic: a finished reply is delivered even if the connection then breaks or
  stays open.
- `Tool` schemas match `encoding/json` for embedded structs, text-encoded types
  such as `netip.Addr`, types with a JSON format of their own such as
  `slog.Level`, `omitzero` and the `string` tag option.
- `Router` copies its routes map, so changing the map later is safe.
- `RouteError.Error` no longer panics on a nil `Err`.

### Added

- anthropic: `WithParams` for request fields without an option of their own.
- anthropic: `WithOnResponse` for token usage and response metadata.
- anthropic: `WithHandoffPrompt`.
- The stack of a panic recovered in `Parallel` or in a tool is logged through
  `log/slog`.
