# Contributing

The repository holds two modules: the core at the root and the Anthropic
adapter in `anthropic/`. Go commands cover one module at a time, so run these
in both directories. CI runs the same checks on the latest Go release, and the
first two on the oldest one each module supports as well: Go 1.23 for the core,
1.24 for the adapter. It also checks that `Tool` doesn't make the linker keep
methods that a program never calls.

```sh
go vet ./...
go test -race ./...
gofmt -l .
go mod tidy -diff
go run honnef.co/go/tools/cmd/staticcheck@v0.8.2 ./...
go run golang.org/x/vuln/cmd/govulncheck@v1.11.0 ./...
```

Tests need no network and no API key.

## Changing both modules at once

Inside the repository, a `replace` directive builds the adapter against your
checkout of the core. Users don't get that directive: they build against the
core version that `anthropic/go.mod` requires. If the adapter needs something
new from the core, merge the core change first, then update the requirement:

```sh
cd anthropic
go mod edit -require=github.com/inancsege/fugue@<version>
```

The `published-adapter` CI job builds and tests the adapter against that
version. It catches an adapter that needs a newer core to compile or to pass its
own tests, but not a requirement that merely lacks the latest core fixes.

## Releasing

1. Move the `Unreleased` entries in `CHANGELOG.md` under the new version.
2. Tag the core and push the tag: `git tag v0.1.0 && git push origin v0.1.0`.
3. Require that version in `anthropic/go.mod`, and merge.
4. Tag the adapter, with its directory as prefix: `anthropic/v0.1.0`.
