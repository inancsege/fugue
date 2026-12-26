package fugue

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
)

// ToolDef is a tool definition bound to an agent at construction.
//
// Construct via [Tool] (typed function, schema reflected from In) or
// [RawTool] (raw JSON-in/JSON-out, schema hand-written). Providers translate
// ToolDef into their wire format via their adapter.
type ToolDef struct {
	name        string
	description string
	schema      json.RawMessage
	invoke      toolFunc
}

type toolFunc = func(context.Context, json.RawMessage) (out json.RawMessage, isError bool, transportErr error)

// recovering turns a panic in run into a model-visible error, logging its
// stack: the model is told, but the operator has to find out too.
func recovering(name string, run toolFunc) toolFunc {
	return func(ctx context.Context, args json.RawMessage) (out json.RawMessage, isError bool, transportErr error) {
		defer func() {
			if r := recover(); r != nil {
				logPanic(ctx, "tool "+name, r)
				out, isError, transportErr = json.RawMessage(fmt.Sprintf("tool panic: %v", r)), true, nil
			}
		}()
		return run(ctx, args)
	}
}

// Name returns the tool's name. Visible to the model.
func (t ToolDef) Name() string { return t.name }

// Description returns the tool's description. Visible to the model.
func (t ToolDef) Description() string { return t.description }

// Schema returns the tool's JSON Schema as raw JSON. Provider adapters
// translate this into their wire-format schema.
func (t ToolDef) Schema() json.RawMessage { return t.schema }

// Invoke runs the tool with the given JSON-encoded arguments.
//
// Return semantics:
//   - (out, false, nil)   — success; out is the JSON-encoded result that the
//     model will see as the tool_result body.
//   - (msg, true, nil)    — model-visible failure; msg becomes the
//     tool_result body with is_error=true. The model can retry, fall back,
//     or apologize. Used for: tool fn returned err, args failed to unmarshal,
//     tool panicked.
//   - (nil, _, err)       — transport error; bubbles out of the provider's
//     Invoke. Used for unrecoverable framework-internal failures (e.g.
//     json.Marshal of a non-marshalable Out type — a programming bug).
//
// Invoke must never panic; the typed constructors install recover guards.
func (t ToolDef) Invoke(ctx context.Context, args json.RawMessage) (json.RawMessage, bool, error) {
	return t.invoke(ctx, args)
}

// Tool wraps a typed Go function as a fugue tool.
//
// The In type is reflected into a JSON Schema (see reflectInputSchema for
// supported types and tag conventions). Out is JSON-marshaled when the tool
// returns. Both In and Out should be struct types — pass a json.RawMessage
// field or use RawTool for non-struct shapes, and for an In whose JSON format is
// not that of its Go fields.
//
// Semantics:
//   - args fail to unmarshal into In, or lack a required top-level property →
//     tool_result{is_error:true} saying what is wrong; fn does not run. Null
//     counts as lacking unless the property's schema is {}. An In with its own
//     UnmarshalJSON decides for itself what it requires.
//   - fn returns non-nil error → tool_result{is_error:true, content: err.Error()}
//   - fn panics → tool_result{is_error:true, content: "tool panic: ..."}, with
//     the stack logged through log/slog's default logger
//   - out fails to marshal → transport error (bubbles out of Invoke; this is a
//     programming bug — Out contains a chan, func, etc.)
//
// Tool panics at construction if In's schema cannot be reflected, if name or
// description is empty, or if fn is nil.
func Tool[In, Out any](
	name, description string,
	fn func(ctx context.Context, in In) (Out, error),
) ToolDef {
	if name == "" {
		panic("fugue.Tool: name must not be empty")
	}
	if description == "" {
		panic("fugue.Tool: description must not be empty")
	}
	if fn == nil {
		panic("fugue.Tool: fn must not be nil")
	}
	schema, err := reflectInputSchema(reflect.TypeFor[In]())
	if err != nil {
		// reflectInputSchema errors already include the "fugue.Tool:" prefix.
		panic(err.Error())
	}
	var spec argSpec
	if err := json.Unmarshal(schema, &spec); err != nil {
		panic("fugue.Tool: reflected schema is not valid JSON: " + err.Error())
	}
	if t := reflect.TypeFor[In](); t.Implements(jsonUnmarshalerType) || reflect.PointerTo(t).Implements(jsonUnmarshalerType) {
		spec.Required = nil // In decodes itself, and may fill in what is absent
	}

	return ToolDef{
		name:        name,
		description: description,
		schema:      schema,
		invoke: recovering(name, func(ctx context.Context, args json.RawMessage) (json.RawMessage, bool, error) {
			var in In
			if err := json.Unmarshal(args, &in); err != nil {
				return json.RawMessage(err.Error()), true, nil
			}
			if missing := spec.missing(args); len(missing) > 0 {
				return json.RawMessage("missing required arguments: " + strings.Join(missing, ", ")), true, nil
			}
			result, err := fn(ctx, in)
			if err != nil {
				return json.RawMessage(err.Error()), true, nil
			}
			outBytes, err := json.Marshal(result)
			if err != nil {
				return nil, false, fmt.Errorf("fugue.Tool %q: marshal output: %w", name, err)
			}
			return outBytes, false, nil
		}),
	}
}

// argSpec is the part of a tool's schema that says what a call must contain.
type argSpec struct {
	Properties map[string]struct{ Type string }
	Required   []string
}

// missing lists the required properties that args leaves out, or gives as null
// although they have a type. encoding/json leaves such a field at its zero
// value without complaint, which would let a tool run on input the model never
// gave. Names match in any case, as they do for encoding/json.
//
// ponytail: top level only; walk the schema if nested omissions turn up.
func (s argSpec) missing(args json.RawMessage) []string {
	var got map[string]json.RawMessage
	_ = json.Unmarshal(args, &got) // args already decoded into the tool's struct
	var missing []string
	for _, name := range s.Required {
		given := false
		for key, value := range got {
			_, exact := s.Properties[key] // then it is that property's, not name's
			if (key == name || strings.EqualFold(key, name) && !exact) && (string(value) != "null" || s.Properties[name].Type == "") {
				given = true
			}
		}
		if !given {
			missing = append(missing, name)
		}
	}
	return missing
}

// RawTool wraps a raw JSON-in/JSON-out function as a fugue tool.
//
// Use when [Tool]'s reflection cannot express the schema you need (recursive
// types, provider-specific JSON Schema features) or when the tool's output is
// not naturally a Go struct. The caller is responsible for the schema; this
// constructor does not validate it.
//
// fn errors become tool_result{is_error: true, content: err.Error()}; the
// model sees the failure and may retry.
//
// RawTool panics at construction if name, description, or fn is empty/nil —
// these are programming bugs.
func RawTool(
	name, description string,
	schema json.RawMessage,
	fn func(ctx context.Context, args json.RawMessage) (json.RawMessage, error),
) ToolDef {
	if name == "" {
		panic("fugue.RawTool: name must not be empty")
	}
	if description == "" {
		panic("fugue.RawTool: description must not be empty")
	}
	if fn == nil {
		panic("fugue.RawTool: fn must not be nil")
	}
	return ToolDef{
		name:        name,
		description: description,
		schema:      schema,
		invoke: recovering(name, func(ctx context.Context, args json.RawMessage) (json.RawMessage, bool, error) {
			result, err := fn(ctx, args)
			if err != nil {
				return json.RawMessage(err.Error()), true, nil
			}
			return result, false, nil
		}),
	}
}
