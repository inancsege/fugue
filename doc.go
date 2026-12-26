// Package fugue is a code-first multi-agent orchestration framework for Go.
//
// Agents and tools are defined in Go code rather than YAML or Markdown, trading
// declarative ergonomics for full Go tooling: type safety, refactoring, debugging,
// and testing. Multi-agent flows are composed with combinators (Sequential, Parallel,
// Router) rather than graph builders.
//
// The core has no dependencies outside the standard library. Models come from
// provider modules such as github.com/inancsege/fugue/anthropic; tools are plain
// Go functions wrapped with [Tool].
package fugue
