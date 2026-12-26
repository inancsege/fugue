package fugue

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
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
//     or apologize. Used for: tool fn returned err, args failed to unmarshal
//     or break the schema in a way that [Tool] checks, tool panicked.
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
// The In type is reflected into a JSON Schema. These field tags shape it:
//   - json:"name,omitempty": the property's name. omitempty, omitzero or a
//     pointer type makes it optional.
//   - fugue:"...": a description for the model.
//   - fugueEnum:"a,b,c": the values that a string may have.
//
// Out is JSON-marshaled when the tool returns. Both In and Out should be struct
// types — pass a json.RawMessage field or use RawTool for non-struct shapes, and
// for an In whose JSON format is not that of its Go fields.
//
// Semantics:
//   - args fail to unmarshal into In, or lack a required top-level property →
//     tool_result{is_error:true} saying what is wrong; fn does not run. Null
//     counts as lacking unless the property's schema is {}, and so does an empty
//     string that the property's enum does not list. An In with its own
//     UnmarshalJSON decides for itself what it requires.
//   - args give a string that an enum in the schema does not list, at any depth
//     → the same. An empty string passes this check. A string type with its own
//     UnmarshalText or UnmarshalJSON decides for itself.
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
	spec := newArgSpec(reflect.TypeFor[In](), schema)
	hasEnum := strings.Contains(string(schema), `"enum":[`)

	return ToolDef{
		name:        name,
		description: description,
		schema:      schema,
		invoke: recovering(name, func(ctx context.Context, args json.RawMessage) (json.RawMessage, bool, error) {
			var in In
			if err := json.Unmarshal(args, &in); err != nil {
				return json.RawMessage(err.Error()), true, nil
			}
			v := reflect.ValueOf(&in).Elem()
			if missing := spec.missing(args, v); len(missing) > 0 {
				return json.RawMessage("missing required arguments: " + strings.Join(missing, ", ")), true, nil
			}
			if hasEnum {
				if wrong := fieldsOutsideEnum("", v); len(wrong) > 0 {
					return json.RawMessage("invalid arguments: " + strings.Join(wrong, "; ")), true, nil
				}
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
	notEmpty   map[string][]int // the index of each field whose enum does not have ""
}

func newArgSpec(in reflect.Type, schema json.RawMessage) argSpec {
	var s argSpec
	if err := json.Unmarshal(schema, &s); err != nil {
		panic("fugue.Tool: reflected schema is not valid JSON: " + err.Error())
	}
	if in.Kind() == reflect.Pointer {
		in = in.Elem()
	}
	if reflect.PointerTo(in).Implements(jsonUnmarshalerType) {
		s.Required = nil // in decodes itself, and may fill in what is absent
		return s
	}
	s.notEmpty = map[string][]int{}
	props, _ := decodedProps(in, "", map[reflect.Type]bool{}) // the schema was built from the same
	for _, p := range props {
		enum := p.field.Tag.Get("fugueEnum")
		if enum != "" && !slices.Contains(enumValues(enum), "") && !decodesItself(p.field.Type) {
			s.notEmpty[p.name] = p.field.Index
		}
	}
	return s
}

// missing lists the required properties that args leaves out, or gives as null
// although they have a type, or that are "" in the decoded input although their
// enum has no such value. encoding/json leaves such a field at its zero value
// without complaint, which would let a tool run on input the model never gave.
// Names match in any case, as they do for encoding/json.
//
// ponytail: top level only; walk the schema if nested omissions turn up.
func (s argSpec) missing(args json.RawMessage, in reflect.Value) []string {
	var got map[string]json.RawMessage
	_ = json.Unmarshal(args, &got) // args already decoded into the tool's struct
	var missing []string
	for _, name := range s.Required {
		property, given := s.Properties[name], false
		for key, value := range got {
			_, exact := s.Properties[key] // then it is that property's, not name's
			if (key == name || strings.EqualFold(key, name) && !exact) && (string(value) != "null" || property.Type == "") {
				given = true
			}
		}
		if index, ok := s.notEmpty[name]; ok && given {
			given = reflect.Indirect(in).FieldByIndex(index).String() != ""
		}
		if !given {
			missing = append(missing, name)
		}
	}
	return missing
}

// outsideEnum describes each string in v, found at path, that the fugueEnum tag
// of its field does not list. It goes by the decoded value, because that is what
// the function gets, however the arguments spelled it. An empty string is left
// alone: it is what a field holds that was not given.
func outsideEnum(path string, v reflect.Value) (wrong []string) {
	t := v.Type()
	if ownFormat(t) != nil {
		return nil // not in the schema either, and it could contain itself
	}
	switch t.Kind() {
	case reflect.Pointer:
		if !v.IsNil() {
			return outsideEnum(path, v.Elem())
		}
	case reflect.Slice, reflect.Array:
		if k := t.Elem().Kind(); k < reflect.Array || k == reflect.String {
			return nil // nothing in there has a tag, and there may be a lot of it
		}
		for i := range v.Len() {
			wrong = append(wrong, outsideEnum(fmt.Sprintf("%s[%d]", path, i), v.Index(i))...)
		}
	case reflect.Map:
		keys := v.MapKeys()
		slices.SortFunc(keys, func(a, b reflect.Value) int { return strings.Compare(a.String(), b.String()) })
		for _, key := range keys {
			wrong = append(wrong, outsideEnum(path+"."+key.String(), v.MapIndex(key))...)
		}
	case reflect.Struct:
		return fieldsOutsideEnum(path, v)
	}
	return wrong
}

// fieldsOutsideEnum is outsideEnum for a struct, or a pointer to one, whose
// fields are in the schema even if it has a JSON format of its own. That goes
// for a tool's input and for an embedded struct.
//
// ponytail: also checks a promoted field whose name an outer one has taken. Only
// a hand-written UnmarshalJSON can fill it; use decodedProps if one turns up.
func fieldsOutsideEnum(path string, v reflect.Value) (wrong []string) {
	if v = reflect.Indirect(v); !v.IsValid() {
		return nil // a nil pointer
	}
	for i := range v.NumField() {
		f, field := v.Type().Field(i), v.Field(i)
		tag, promotes, ok := jsonField(f)
		if !ok {
			continue
		}
		if promotes {
			wrong = append(wrong, fieldsOutsideEnum(path, field)...)
			continue
		}
		at := strings.TrimPrefix(path+"."+tag.name, ".")
		enum := f.Tag.Get("fugueEnum")
		if enum == "" {
			wrong = append(wrong, outsideEnum(at, field)...)
			continue
		}
		field = reflect.Indirect(field)
		if !field.IsValid() || field.String() == "" || decodesItself(field.Type()) {
			continue
		}
		if allowed := enumValues(enum); !slices.Contains(allowed, field.String()) {
			wrong = append(wrong, fmt.Sprintf(`%s must be one of "%s", not %q`, at, strings.Join(allowed, `", "`), field.String()))
		}
	}
	return wrong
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
