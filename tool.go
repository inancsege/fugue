package fugue

import (
	"bytes"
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
// Out is JSON-marshaled when the tool returns, without the escaping of <, > and &
// that json.Marshal does for HTML (unless a MarshalJSON of your own does it). Both
// In and Out should be struct types — pass a json.RawMessage field or use RawTool
// for non-struct shapes, and for an In whose JSON format is not that of its Go
// fields.
//
// Semantics:
//   - args fail to unmarshal into In → tool_result{is_error:true} with the error
//     of encoding/json; fn does not run.
//   - args lack a required property, at any depth → the same, with a path such as
//     items[0].qty. A long list is cut short. Null counts as lacking unless the
//     schema at that place is {}, also in a list or map, and so does an empty
//     string that the property's enum does not list.
//   - args give a property, or a key of a map, more than once, at any depth → the
//     same. What is inside a type with its own UnmarshalJSON is left to that type,
//     here and in what it requires.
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
// description is empty, or if fn is nil. It also panics if a struct in In has
// fields that encoding/json would not fill, because the struct's UnmarshalJSON
// or UnmarshalText is that of a type embedded in it. (Go before 1.27 does fill
// them in some nested structs whose type has no name. Tool refuses those too.)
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
	spec := newArgSpec(reflect.TypeFor[In]())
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
			var found argMistakes
			spec.check("", args, &found)
			if len(found.repeated) > 0 {
				return json.RawMessage("arguments given more than once: " + firstOf(found.repeated, ", ")), true, nil
			}
			if len(found.missing) > 0 {
				return json.RawMessage("missing required arguments: " + firstOf(found.missing, ", ")), true, nil
			}
			if hasEnum {
				if wrong := fieldsOutsideEnum("", reflect.ValueOf(&in).Elem()); len(wrong) > 0 {
					return json.RawMessage("invalid arguments: " + firstOf(wrong, "; ")), true, nil
				}
			}
			result, err := fn(ctx, in)
			if err != nil {
				return json.RawMessage(err.Error()), true, nil
			}
			out, err := marshalPlain(result)
			if err != nil {
				return nil, false, fmt.Errorf("fugue.Tool %q: marshal output: %w", name, err)
			}
			return out, false, nil
		}),
	}
}

// firstOf joins the first 20 mistakes. The model has to read all of the error,
// and may have made the same mistake in each of a thousand items.
func firstOf(mistakes []string, sep string) string {
	if more := len(mistakes) - 20; more > 0 {
		mistakes = append(mistakes[:20], fmt.Sprintf("and %d more", more))
	}
	return strings.Join(mistakes, sep)
}

// argSpec says what a call must give for a value of one type.
type argSpec struct {
	props    []argProp // of a struct
	elem     *argSpec  // of a slice, an array or a map
	nullable bool      // null is as good as any other value
}

type argProp struct {
	argSpec
	name     string
	required bool
	quoted   bool // its value is inside a string, where null is null too
	notEmpty bool // it has an enum, and "" is not in it
}

// newArgSpec returns what the schema of a t requires.
func newArgSpec(t reflect.Type) (s argSpec) {
	// The tool's schema was built from the same, so there is no error. An empty path
	// would mean that t is the tool's input.
	schema, _ := typeToSchema(t, t.String(), map[reflect.Type]bool{})
	s.nullable = allowsNull(schema)
	if decodesItself(t) {
		return s // t may fill in what is absent
	}
	switch t.Kind() {
	case reflect.Pointer:
		return newArgSpec(t.Elem())
	case reflect.Slice, reflect.Array, reflect.Map:
		elem := newArgSpec(t.Elem())
		s.elem = &elem
	case reflect.Struct:
		props, _ := decodedProps(t, "", map[reflect.Type]bool{})
		for _, p := range props {
			enum, own := p.field.Tag.Get("fugueEnum"), decodesItself(p.field.Type)
			prop := argProp{
				argSpec:  newArgSpec(p.field.Type),
				name:     p.name,
				required: p.required,
				quoted:   parseJSONTag(p.field).quoted && !own,
				notEmpty: enum != "" && !slices.Contains(enumValues(enum), "") && !own,
			}
			prop.nullable = allowsNull(p.schema) // its json tag can give it a type
			s.props = append(s.props, prop)
		}
	}
	return s
}

// allowsNull reports whether schema is that of any JSON.
func allowsNull(schema json.RawMessage) bool {
	var s struct{ Type string }
	_ = json.Unmarshal(schema, &s)
	return s.Type == ""
}

// argMistakes are paths in a call's arguments. encoding/json has no complaint
// about either kind, and would let a tool run on input the model never gave.
type argMistakes struct {
	// missing has what is required but left out, or given as null although it has
	// a type, or as "" although its enum has no such value.
	missing []string
	// repeated has what is given more than once. encoding/json would put one value
	// on top of the other, and might leave some of the first.
	repeated []string
}

// keyPath is the path of what a map at path has under key. The model chose the
// key, and it may be as long as the call.
func keyPath(path, key string) string {
	if len(key) > 100 {
		key = key[:100] + "..."
	}
	// The cut might be inside a character, or a type's UnmarshalText made the key.
	return path + "." + strings.ToValidUTF8(key, "")
}

// check adds the mistakes in value, which is at path.
func (s argSpec) check(path string, value json.RawMessage, found *argMistakes) {
	if s.elem != nil {
		checkElem := func(path string, value json.RawMessage) {
			if string(value) == "null" && !s.elem.nullable {
				found.missing = append(found.missing, path)
			} else {
				s.elem.check(path, value, found)
			}
		}
		if value[0] == '[' {
			var items []json.RawMessage
			_ = json.Unmarshal(value, &items) // the arguments have been decoded before
			for i, item := range items {
				checkElem(fmt.Sprintf("%s[%d]", path, i), item)
			}
			return
		}
		given := map[string]bool{}
		for _, m := range membersOf(value) {
			at := keyPath(path, m.name)
			if given[m.name] {
				found.repeated = append(found.repeated, at)
			}
			given[m.name] = true
			checkElem(at, m.value)
		}
		return
	}
	if s.props == nil {
		return
	}
	at := func(p argProp) string { return strings.TrimPrefix(path+"."+p.name, ".") }
	values := make([]json.RawMessage, len(s.props))
	for _, m := range membersOf(value) {
		// As encoding/json does it: the property with that name, or else the first
		// that has it in another case.
		i := slices.IndexFunc(s.props, func(p argProp) bool { return p.name == m.name })
		if i < 0 {
			i = slices.IndexFunc(s.props, func(p argProp) bool { return strings.EqualFold(p.name, m.name) })
		}
		if i < 0 {
			continue
		}
		if values[i] != nil {
			found.repeated = append(found.repeated, at(s.props[i]))
		}
		values[i] = m.value
	}
	for i, p := range s.props {
		value := string(values[i])
		if value == "" || value == "null" && !p.nullable || value == `"null"` && p.quoted || value == `""` && p.notEmpty {
			if p.required {
				found.missing = append(found.missing, at(p))
			}
			continue
		}
		p.check(at(p), values[i], found)
	}
}

// member is a name in a JSON object with its value.
type member struct {
	name  string
	value json.RawMessage
}

// membersOf lists the members of a valid JSON object in order, including those
// that share a name. Null has none.
func membersOf(object json.RawMessage) (members []member) {
	dec := json.NewDecoder(bytes.NewReader(object))
	if start, _ := dec.Token(); start != json.Delim('{') {
		return nil
	}
	for dec.More() {
		name, _ := dec.Token()
		var value json.RawMessage
		if err := dec.Decode(&value); err != nil {
			return members
		}
		members = append(members, member{name.(string), value})
	}
	return members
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
			wrong = append(wrong, outsideEnum(keyPath(path, key.String()), v.MapIndex(key))...)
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
// not naturally a Go struct. The caller is responsible for the schema: this
// constructor does not validate it, and calls are not checked against it.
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
