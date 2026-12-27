package fugue

import (
	"encoding"
	"encoding/json"
	"fmt"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"time"
	"unicode"
)

var (
	timeTimeType        = reflect.TypeFor[time.Time]()
	jsonNumberType      = reflect.TypeFor[json.Number]()
	jsonMarshalerType   = reflect.TypeFor[json.Marshaler]()
	jsonUnmarshalerType = reflect.TypeFor[json.Unmarshaler]()
	textUnmarshalerType = reflect.TypeFor[encoding.TextUnmarshaler]()
)

// reflectInputSchema produces a JSON Schema Draft 7-ish object from a Go
// type. The top-level type must be a struct (or pointer to struct). The
// returned RawMessage encodes a JSON object with "type": "object",
// "properties", and "required" keys.
//
// Reflection is best-effort: see the package docs for the supported type
// list. Unsupported types return an error whose message includes the field
// path that failed; callers (typically the Tool[In, Out] constructor)
// should panic on this error since it represents a programming bug.
func reflectInputSchema(t reflect.Type) (json.RawMessage, error) {
	if t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t.Kind() != reflect.Struct {
		return nil, fmt.Errorf("fugue.Tool: input type must be a struct (or pointer to struct), got %s", t.Kind())
	}
	// Embedding time.Time or netip.Addr does this: the struct gets its methods.
	if string(ownFormat(t)) == stringJSON && !decodes(t, `{}`) {
		return nil, fmt.Errorf("fugue.Tool: input type %s has a method, perhaps from an embedded field, that decodes it from a JSON string; tool arguments are an object", t)
	}
	visited := map[reflect.Type]bool{}
	if err := checkDecoder(t, "", visited); err != nil {
		return nil, err
	}
	return structSchemaVisited(t, "", visited)
}

// prop is one JSON property of a struct.
type prop struct {
	name     string
	path     string // Go field path, for error messages
	schema   json.RawMessage
	err      error               // why there is no schema
	field    reflect.StructField // its Index leads there from the outermost struct
	required bool
	depth    int  // how many embedded structs it was promoted through
	tagged   bool // the name comes from the json tag
}

// beats reports whether encoding/json prefers p to q for the name they share:
// the least-embedded field wins, then the one named by its tag.
func (p prop) beats(q prop) bool {
	return p.depth < q.depth || p.depth == q.depth && p.tagged && !q.tagged
}

// structProps lists t's JSON properties in declaration order. Fields of an
// embedded struct without a json name are promoted, because that is where
// encoding/json looks for them.
func structProps(t reflect.Type, path string, depth int, visited map[reflect.Type]bool) ([]prop, error) {
	if visited[t] {
		return nil, fmt.Errorf("fugue.Tool: field %q is a recursive type %s; recursive types are not supported in v1 — use RawTool", path, t.String())
	}
	visited[t] = true
	defer delete(visited, t)

	var props []prop
	for i := 0; i < t.NumField(); i++ {
		f := t.Field(i)
		tag, promotes, ok := jsonField(f)
		if !ok {
			continue
		}
		fieldPath := path + "." + f.Name
		if path == "" {
			fieldPath = f.Name
		}
		if tag.invalid {
			return nil, fmt.Errorf("fugue.Tool: field %q: the json name %q has characters that encoding/json does not accept in a name", fieldPath, tag.name)
		}
		if promotes {
			if f.Tag.Get("fugueEnum") != "" {
				return nil, fmt.Errorf("fugue.Tool: field %q: fugueEnum is only valid on string fields, not on an embedded struct", fieldPath)
			}
			elem, isPtr := f.Type, f.Type.Kind() == reflect.Pointer
			if isPtr {
				elem = elem.Elem()
			}
			promoted, err := structProps(elem, fieldPath, depth+1, visited)
			if err != nil {
				return nil, err
			}
			for _, p := range promoted {
				p.required = p.required && !isPtr
				p.field.Index = append([]int{i}, p.field.Index...)
				props = append(props, p)
			}
			continue
		}

		schema, required, err := fieldSchemaVisited(f, tag, fieldPath, visited)
		props = append(props, prop{
			name:     tag.name,
			path:     fieldPath,
			schema:   schema,
			err:      err,
			field:    f,
			required: required && !tag.optional,
			depth:    depth,
			tagged:   tag.named,
		})
	}
	return props, nil
}

// decodedProps lists the properties of t that encoding/json fills: of fields
// that share a name, only one.
func decodedProps(t reflect.Type, path string, visited map[reflect.Type]bool) ([]prop, error) {
	all, err := structProps(t, path, 0, visited)
	if err != nil {
		return nil, err
	}
	winner := map[string]int{} // name → index into all
	for i, p := range all {
		if p.err != nil {
			return nil, p.err
		}
		if j, clash := winner[p.name]; !clash || p.beats(all[j]) {
			winner[p.name] = i
		}
	}
	var props []prop
	for i, p := range all {
		if winner[p.name] == i {
			props = append(props, p)
		} else if !all[winner[p.name]].beats(p) {
			return nil, fmt.Errorf("fugue.Tool: field %q: more than one field is named %q in JSON; encoding/json would ignore them all", p.path, p.name)
		}
	}
	return props, nil
}

// structSchemaVisited builds a JSON Schema object for a struct type. path is
// the dotted field path used for error messages (empty at the top level).
// visited tracks struct types currently on the recursion stack to detect
// recursive types; the defer-delete ensures sibling fields of the same type
// are not falsely flagged.
//
// Properties are emitted in struct-declaration order via a manual JSON
// build — encoding/json sorts map keys alphabetically, and we want stable,
// declaration-ordered output for readability.
func structSchemaVisited(t reflect.Type, path string, visited map[reflect.Type]bool) (json.RawMessage, error) {
	props, err := decodedProps(t, path, visited)
	if err != nil {
		return nil, err
	}
	var required []string
	for _, p := range props {
		if p.required {
			required = append(required, p.name)
		}
	}

	var b strings.Builder
	b.WriteString(`{"type":"object"`)
	if len(props) > 0 {
		b.WriteString(`,"properties":{`)
		for i, p := range props {
			if i > 0 {
				b.WriteByte(',')
			}
			b.WriteString(jsonQuote(p.name))
			b.WriteByte(':')
			b.Write(p.schema)
		}
		b.WriteByte('}')
	}
	if len(required) > 0 {
		b.WriteString(`,"required":[`)
		for i, name := range required {
			if i > 0 {
				b.WriteByte(',')
			}
			b.WriteString(jsonQuote(name))
		}
		b.WriteByte(']')
	}
	b.WriteByte('}')
	return json.RawMessage(b.String()), nil
}

// fieldSchemaVisited builds a JSON Schema for a single struct field, and
// reports whether the field is required before omitempty adjustment. Pointer
// fields are non-required (pointer semantics: nil means absent). Description
// from the `fugue:` tag and enum from the `fugueEnum:` tag are layered into
// the resulting schema.
func fieldSchemaVisited(f reflect.StructField, tag jsonTag, path string, visited map[reflect.Type]bool) (schema json.RawMessage, required bool, err error) {
	desc := f.Tag.Get("fugue")
	enumTag := f.Tag.Get("fugueEnum")
	fieldType := f.Type
	required = fieldType.Kind() != reflect.Pointer

	// fugueEnum is only valid on string fields (also on *string via pointer).
	checkType := fieldType
	if checkType.Kind() == reflect.Pointer {
		checkType = checkType.Elem()
	}
	if enumTag != "" && checkType.Kind() != reflect.String {
		return nil, false, fmt.Errorf("fugue.Tool: field %q: fugueEnum is only valid on string fields, got %s", path, checkType.Kind())
	}

	s, err := typeToSchema(fieldType, path, visited)
	if err != nil {
		return nil, false, err
	}
	if tag.quoted && checkType.Kind() == reflect.String && checkType != jsonNumberType {
		return nil, false, fmt.Errorf("fugue.Tool: field %q: the json option \"string\" on a string field makes encoding/json expect quotes inside the string, which no model sends — remove it", path)
	}
	if tag.quoted {
		s = json.RawMessage(stringJSON) // `json:",string"` numbers and booleans
	}
	if enumTag != "" {
		s = injectEnum(s, enumTag)
	}
	if desc != "" {
		s = injectDescription(s, desc)
	}
	return s, required, nil
}

const (
	anyJSON    = `{}` // allows every value
	stringJSON = `{"type":"string"}`
)

// decodesItself reports whether a t has a say in how encoding/json decodes it.
func decodesItself(t reflect.Type) bool {
	p := reflect.PointerTo(t)
	return p.Implements(jsonUnmarshalerType) || p.Implements(textUnmarshalerType)
}

// declares reports whether t has a method of this name that is not promoted from
// a type embedded in it. reflect does not tell, but the compiler writes a method
// for each promoted one, and says so in place of a file name. If that can't be
// told, the answer is yes.
func declares(t reflect.Type, method string) bool {
	// With a name that it can't tell, the linker would keep every exported method
	// in the program, which doubles the size of some.
	find := func(t reflect.Type) (reflect.Method, bool) {
		if method == "UnmarshalText" {
			return t.MethodByName("UnmarshalText")
		}
		return t.MethodByName("UnmarshalJSON")
	}
	// The value's method comes first: if a value has one, the compiler writes
	// the pointer's in any case.
	m, ok := find(t)
	if !ok {
		m, ok = find(reflect.PointerTo(t))
	}
	if !ok || !m.Func.IsValid() {
		return ok // an interface's method is never promoted
	}
	pc := m.Func.Pointer()
	fn := runtime.FuncForPC(pc)
	if fn == nil {
		return true
	}
	file, _ := fn.FileLine(pc)
	return file != "<autogenerated>"
}

// checkDecoder returns an error if t is a struct whose UnmarshalJSON, or else its
// UnmarshalText, is that of a type embedded in it, and it has properties that are
// not of that type. encoding/json would leave those to a method that knows nothing
// of them. The path is empty for a tool's input, and only for that. (Before
// Go 1.27 it does so for a struct type without a name only if that is behind a
// pointer. That is refused as well, or the tool would break with the next Go.)
func checkDecoder(t reflect.Type, path string, visited map[reflect.Type]bool) error {
	method := "UnmarshalJSON"
	if !reflect.PointerTo(t).Implements(jsonUnmarshalerType) {
		method = "UnmarshalText"
	}
	if t.Kind() != reflect.Struct || !decodesItself(t) || declares(t, method) {
		return nil
	}
	var from reflect.StructField // the least embedded one counts
	for _, f := range reflect.VisibleFields(t) {
		if f.Type.Kind() == reflect.Pointer {
			f.Type = f.Type.Elem()
		}
		if f.Anonymous && declares(f.Type, method) && (from.Index == nil || len(f.Index) < len(from.Index)) {
			from = f
		}
	}
	if from.Index == nil {
		return nil
	}
	props, err := structProps(t, path, 0, visited)
	if err != nil {
		return nil // whoever needs the properties reports the error
	}
	// The embedded type may be a property itself. Its method does not look for it
	// under that name, which matters unless the schema is of what the method reads.
	n := len(from.Index)
	schemaHasProps := path == "" || ownFormat(t) == nil
	for _, p := range props {
		if slices.ContainsFunc(props, func(q prop) bool { return q.name == p.name && q.path != p.path && !p.beats(q) }) {
			continue // encoding/json would not fill it in any case
		}
		if len(p.field.Index) < n || !slices.Equal(p.field.Index[:n], from.Index) || len(p.field.Index) == n && schemaHasProps {
			return fmt.Errorf("fugue.Tool: field %q would not be filled: its struct has the %s of the embedded %s, which knows nothing of the field — give %[3]s a field with a name instead of embedding it, give the struct an UnmarshalJSON of its own, or use RawTool", p.path, method, from.Type)
		}
	}
	return nil
}

// ownFormat returns the schema of a type that decodes itself, whatever it looks
// like in Go: a string for netip.Addr or slog.Level, any JSON where the format
// can't be told. It returns nil for a type that its Go type describes.
func ownFormat(t reflect.Type) json.RawMessage {
	p := reflect.PointerTo(t)
	if !p.Implements(jsonUnmarshalerType) {
		if p.Implements(textUnmarshalerType) {
			return json.RawMessage(stringJSON)
		}
		return nil
	}
	if !p.Implements(jsonMarshalerType) {
		return nil // most likely decodes the Go type and fills in defaults
	}
	zero := encodedZero(t)
	if zero == "" {
		return json.RawMessage(anyJSON)
	}
	if !decodes(t, zero) {
		// Either the zero value is not valid input, or the methods are not a pair:
		// one of them comes from an embedded field.
		if decodes(t, `{}`) {
			return nil
		}
		if t.Kind() == reflect.Struct {
			return json.RawMessage(anyJSON) // could be either
		}
	}
	if strings.HasPrefix(zero, `"`) {
		return json.RawMessage(stringJSON)
	}
	return json.RawMessage(anyJSON)
}

// encodedZero returns what encoding/json writes for a zero t, or "" if t's
// MarshalJSON can't cope with one.
func encodedZero(t reflect.Type) string {
	defer func() { _ = recover() }()
	b, _ := json.Marshal(reflect.New(t).Interface())
	return string(b)
}

// decodes reports whether encoding/json reads data into a t.
func decodes(t reflect.Type, data string) bool {
	defer func() { _ = recover() }()
	return json.Unmarshal([]byte(data), reflect.New(t).Interface()) == nil
}

// typeToSchema produces a JSON Schema fragment for a Go type. Container
// kinds (slice, map, pointer) recurse. Returns an error whose message
// includes the field path for unsupported types.
//
// json.RawMessage is special-cased to the "any JSON" empty-object schema
// so users can pass arbitrary JSON through. time.Time is explicitly rejected
// with a helpful message pointing to string/int alternatives.
func typeToSchema(t reflect.Type, path string, visited map[reflect.Type]bool) (json.RawMessage, error) {
	// json.RawMessage is []byte under the hood — match by exact type so
	// it doesn't fall into the generic slice path.
	if t == reflect.TypeOf(json.RawMessage(nil)) {
		return json.RawMessage(anyJSON), nil
	}
	// time.Time is a struct but its zero-value semantics aren't expressible
	// in JSON Schema, so reject explicitly and point users at RawTool.
	if t == timeTimeType {
		return nil, fmt.Errorf("fugue.Tool: field %q is time.Time; time.Time is not supported in v1 — use string (RFC3339) or int64 (unix), or use RawTool", path)
	}
	if err := checkDecoder(t, path, visited); err != nil {
		return nil, err
	}
	if own := ownFormat(t); own != nil {
		return own, nil
	}
	switch t.Kind() {
	case reflect.String:
		return json.RawMessage(stringJSON), nil
	case reflect.Bool:
		return json.RawMessage(`{"type":"boolean"}`), nil
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return json.RawMessage(`{"type":"integer"}`), nil
	case reflect.Float32, reflect.Float64:
		return json.RawMessage(`{"type":"number"}`), nil
	case reflect.Pointer:
		return typeToSchema(t.Elem(), path, visited)
	case reflect.Slice, reflect.Array:
		items, err := typeToSchema(t.Elem(), path+"[]", visited)
		if err != nil {
			return nil, err
		}
		return json.RawMessage(`{"type":"array","items":` + string(items) + `}`), nil
	case reflect.Map:
		if t.Key().Kind() != reflect.String {
			return nil, fmt.Errorf("fugue.Tool: field %q has map with non-string key %s; JSON object keys must be strings", path, t.Key().String())
		}
		val, err := typeToSchema(t.Elem(), path+"[v]", visited)
		if err != nil {
			return nil, err
		}
		return json.RawMessage(`{"type":"object","additionalProperties":` + string(val) + `}`), nil
	case reflect.Struct:
		return structSchemaVisited(t, path, visited)
	case reflect.Interface:
		return nil, fmt.Errorf("fugue.Tool: field %q has interface type; interface fields are ambiguous — use json.RawMessage for arbitrary JSON or a concrete struct", path)
	case reflect.Chan:
		return nil, fmt.Errorf("fugue.Tool: field %q has chan type; channels cannot be represented in JSON Schema — use RawTool", path)
	case reflect.Func:
		return nil, fmt.Errorf("fugue.Tool: field %q has func type; functions cannot be represented in JSON Schema — use RawTool", path)
	}
	return nil, fmt.Errorf("fugue.Tool: field %q has unsupported type %s", path, t.String())
}

// jsonTag is a field's `json:"..."` tag as encoding/json reads it.
type jsonTag struct {
	name     string // property name; the Go field name when the tag gives none
	named    bool   // the tag gave the name
	invalid  bool   // the name is one encoding/json reads differently, depending on the Go version
	skip     bool   // json:"-"
	optional bool   // omitempty or omitzero
	quoted   bool   // string, on a boolean, number or string or a pointer to one: the value is carried in a JSON string
}

// jsonField reads f's json tag. ok reports whether encoding/json fills f, and
// promotes whether it fills the fields of f, an embedded struct, as if they were
// its parent's.
func jsonField(f reflect.StructField) (tag jsonTag, promotes, ok bool) {
	elem, isPtr := f.Type, f.Type.Kind() == reflect.Pointer
	if isPtr {
		elem = elem.Elem()
	}
	embedded := f.Anonymous && elem.Kind() == reflect.Struct
	// It fills an unexported embedded struct, but cannot allocate one behind a
	// pointer.
	tag = parseJSONTag(f)
	ok = !tag.skip && (f.IsExported() || embedded && !isPtr)
	return tag, embedded && !tag.named, ok
}

func parseJSONTag(f reflect.StructField) jsonTag {
	tag := f.Tag.Get("json")
	if tag == "-" {
		return jsonTag{skip: true}
	}
	parts := strings.Split(tag, ",")
	out := jsonTag{name: parts[0], named: parts[0] != ""}
	out.invalid = strings.ContainsFunc(out.name, func(c rune) bool {
		return !unicode.IsLetter(c) && !unicode.IsDigit(c) && !strings.ContainsRune("!#$%&()*+-./:;<=>?@[]^_{|}~ ", c)
	})
	if !out.named {
		out.name = f.Name
	}
	for _, opt := range parts[1:] {
		switch opt {
		case "omitempty", "omitzero":
			out.optional = true
		case "string":
			t := f.Type
			if t.Kind() == reflect.Pointer {
				t = t.Elem()
			}
			out.quoted = t.Kind() >= reflect.Bool && t.Kind() <= reflect.Float64 || t.Kind() == reflect.String
		}
	}
	return out
}

// enumValues splits a fugueEnum tag, a comma-separated list, and trims each value.
func enumValues(tag string) []string {
	values := strings.Split(tag, ",")
	for i, v := range values {
		values[i] = strings.TrimSpace(v)
	}
	return values
}

// injectEnum inserts an "enum" key into a string schema. The values come from
// the fugueEnum tag, in its order.
func injectEnum(schema json.RawMessage, tag string) json.RawMessage {
	var enumJSON strings.Builder
	enumJSON.WriteString(`"enum":[`)
	for i, v := range enumValues(tag) {
		if i > 0 {
			enumJSON.WriteByte(',')
		}
		enumJSON.WriteString(jsonQuote(v))
	}
	enumJSON.WriteByte(']')

	s := string(schema)
	if !strings.HasPrefix(s, "{") {
		return schema
	}
	inner := s[1:]
	insert := enumJSON.String()
	if len(inner) > 1 {
		insert += ","
	}
	return json.RawMessage("{" + insert + inner)
}

// injectDescription returns schema with a "description" key inserted at the
// start. Caller guarantees schema is a JSON object; this function inserts
// after the opening "{" so the description appears first.
func injectDescription(schema json.RawMessage, desc string) json.RawMessage {
	s := string(schema)
	if !strings.HasPrefix(s, "{") {
		return schema
	}
	inner := s[1:]
	descPart := `"description":` + jsonQuote(desc)
	if len(inner) > 1 {
		descPart += ","
	}
	return json.RawMessage("{" + descPart + inner)
}

// jsonQuote returns a JSON-quoted string. Used in place of strconv.Quote
// since this package builds schema JSON manually for deterministic key order.
func jsonQuote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}
