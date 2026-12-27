package fugue

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"math/big"
	"net/netip"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"
)

// mustReflect runs reflectInputSchema on sample's type and returns the
// resulting JSON Schema RawMessage. Fails the test on error.
func mustReflect(t *testing.T, sample any) json.RawMessage {
	t.Helper()
	got, err := reflectInputSchema(reflect.TypeOf(sample))
	if err != nil {
		t.Fatalf("reflectInputSchema: %v", err)
	}
	return got
}

func TestReflect_StringField(t *testing.T) {
	type In struct {
		Q string `json:"q" fugue:"the search query"`
	}
	got := mustReflect(t, In{})
	want := `{"type":"object","properties":{"q":{"description":"the search query","type":"string"}},"required":["q"]}`
	if string(got) != want {
		t.Errorf("schema =\n%s\nwant\n%s", got, want)
	}
}

func TestReflect_BoolField(t *testing.T) {
	type In struct {
		Active bool `json:"active"`
	}
	got := mustReflect(t, In{})
	want := `{"type":"object","properties":{"active":{"type":"boolean"}},"required":["active"]}`
	if string(got) != want {
		t.Errorf("schema =\n%s\nwant\n%s", got, want)
	}
}

func TestReflect_IntegerFields(t *testing.T) {
	type In struct {
		A int   `json:"a"`
		B int8  `json:"b"`
		C int64 `json:"c"`
		D uint8 `json:"d"`
	}
	got := mustReflect(t, In{})
	if !strings.Contains(string(got), `"a":{"type":"integer"}`) ||
		!strings.Contains(string(got), `"b":{"type":"integer"}`) ||
		!strings.Contains(string(got), `"c":{"type":"integer"}`) ||
		!strings.Contains(string(got), `"d":{"type":"integer"}`) {
		t.Errorf("expected all integer types, got: %s", got)
	}
}

func TestReflect_FloatFields(t *testing.T) {
	type In struct {
		X float32 `json:"x"`
		Y float64 `json:"y"`
	}
	got := mustReflect(t, In{})
	if !strings.Contains(string(got), `"x":{"type":"number"}`) ||
		!strings.Contains(string(got), `"y":{"type":"number"}`) {
		t.Errorf("expected float types as number, got: %s", got)
	}
}

func TestReflect_BareUintField(t *testing.T) {
	type In struct {
		Count uint `json:"count"`
	}
	got := mustReflect(t, In{})
	if !strings.Contains(string(got), `"count":{"type":"integer"}`) {
		t.Errorf("expected count:{type:integer}, got: %s", got)
	}
}

func TestReflect_NonStructTopLevelRejected(t *testing.T) {
	_, err := reflectInputSchema(reflect.TypeOf("hello"))
	if err == nil {
		t.Fatal("expected error for non-struct top-level type")
	}
	if !strings.Contains(err.Error(), "struct") {
		t.Errorf("error should mention struct, got: %v", err)
	}
}

func TestReflect_SliceOfString(t *testing.T) {
	type In struct {
		Tags []string `json:"tags"`
	}
	got := mustReflect(t, In{})
	if !strings.Contains(string(got), `"tags":{"type":"array","items":{"type":"string"}}`) {
		t.Errorf("schema = %s", got)
	}
}

func TestReflect_MapStringToInt(t *testing.T) {
	type In struct {
		Counts map[string]int `json:"counts"`
	}
	got := mustReflect(t, In{})
	if !strings.Contains(string(got), `"counts":{"type":"object","additionalProperties":{"type":"integer"}}`) {
		t.Errorf("schema = %s", got)
	}
}

func TestReflect_PointerFieldNotRequired(t *testing.T) {
	type In struct {
		Optional *string `json:"opt"`
		Required string  `json:"req"`
	}
	got := mustReflect(t, In{})
	// "opt" should NOT appear in required; "req" should.
	if strings.Contains(string(got), `"required":["opt"`) || strings.Contains(string(got), `"opt","req"`) {
		t.Errorf("pointer field opt should not be required: %s", got)
	}
	if !strings.Contains(string(got), `"required":["req"]`) {
		t.Errorf("required should be [req], got: %s", got)
	}
	// "opt" should still be in properties with the underlying type schema.
	if !strings.Contains(string(got), `"opt":{"type":"string"}`) {
		t.Errorf("opt property missing or wrong: %s", got)
	}
}

func TestReflect_OmitemptyDropsRequired(t *testing.T) {
	type In struct {
		Limit int `json:"limit,omitempty"`
	}
	got := mustReflect(t, In{})
	if strings.Contains(string(got), `"required"`) {
		t.Errorf("omitempty field should not appear in required: %s", got)
	}
}

func TestReflect_JSONRawMessageIsAny(t *testing.T) {
	type In struct {
		Blob json.RawMessage `json:"blob"`
	}
	got := mustReflect(t, In{})
	if !strings.Contains(string(got), `"blob":{}`) {
		t.Errorf("expected blob:{}, got: %s", got)
	}
}

func TestReflect_NestedStruct(t *testing.T) {
	type Inner struct {
		X int `json:"x"`
	}
	type In struct {
		I Inner `json:"i"`
	}
	got := mustReflect(t, In{})
	if !strings.Contains(string(got), `"i":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}`) {
		t.Errorf("schema = %s", got)
	}
}

func TestReflect_FugueEnum(t *testing.T) {
	type In struct {
		Mode string `json:"mode" fugueEnum:"semantic,exact,fuzzy"`
	}
	got := mustReflect(t, In{})
	if !strings.Contains(string(got), `"mode":{"enum":["semantic","exact","fuzzy"],"type":"string"}`) {
		t.Errorf("schema = %s", got)
	}
}

func TestReflect_FugueEnumWithDescription(t *testing.T) {
	type In struct {
		Mode string `json:"mode" fugue:"search mode" fugueEnum:"a,b"`
	}
	got := mustReflect(t, In{})
	if !strings.Contains(string(got), `"description":"search mode"`) || !strings.Contains(string(got), `"enum":["a","b"]`) {
		t.Errorf("schema = %s", got)
	}
}

func TestReflect_FugueEnumOnNonStringPanics(t *testing.T) {
	type In struct {
		N int `json:"n" fugueEnum:"1,2,3"`
	}
	_, err := reflectInputSchema(reflect.TypeOf(In{}))
	if err == nil {
		t.Fatal("expected error for fugueEnum on non-string field")
	}
	if !strings.Contains(err.Error(), "fugueEnum") || !strings.Contains(err.Error(), "string") {
		t.Errorf("error should mention fugueEnum on non-string, got: %v", err)
	}
}

func TestReflect_FugueEnumOnEmbeddedStructPanics(t *testing.T) {
	type In struct {
		sorting `fugueEnum:"asc"`
	}
	expectReflectError(t, In{}, "fugueEnum is only valid on string fields")
}

func expectReflectError(t *testing.T, sample any, wantSubstr string) {
	t.Helper()
	_, err := reflectInputSchema(reflect.TypeOf(sample))
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	if !strings.Contains(err.Error(), wantSubstr) {
		t.Errorf("error %q does not contain %q", err.Error(), wantSubstr)
	}
}

func TestReflect_RejectChan(t *testing.T) {
	type In struct {
		Ch chan int `json:"ch"`
	}
	expectReflectError(t, In{}, "chan")
}

func TestReflect_RejectFunc(t *testing.T) {
	type In struct {
		Fn func() `json:"fn"`
	}
	expectReflectError(t, In{}, "func")
}

func TestReflect_RejectInterface(t *testing.T) {
	type In struct {
		Any any `json:"any"`
	}
	expectReflectError(t, In{}, "interface")
}

func TestReflect_RejectTimeTime(t *testing.T) {
	type In struct {
		At time.Time `json:"at"`
	}
	expectReflectError(t, In{}, "time.Time")
}

func TestReflect_RejectNonStringMapKey(t *testing.T) {
	type In struct {
		M map[int]string `json:"m"`
	}
	expectReflectError(t, In{}, "non-string key")
}

func TestReflect_RejectRecursiveType(t *testing.T) {
	type Node struct {
		Next *Node `json:"next"`
	}
	expectReflectError(t, Node{}, "recursive")
}

type schemaPage struct {
	Limit int    `json:"limit"`
	Name  string `json:"name"`
}

// encoding/json reads an embedded struct's fields from the parent object, so
// the schema has to advertise them there too.
func TestReflect_EmbeddedStructFieldsArePromoted(t *testing.T) {
	type In struct {
		schemaPage
		Name string `json:"name" fugue:"outer wins"`
	}
	want := `{"type":"object","properties":{"limit":{"type":"integer"},"name":{"description":"outer wins","type":"string"}},"required":["limit","name"]}`
	if got := string(mustReflect(t, In{})); got != want {
		t.Errorf("schema = %s\nwant     %s", got, want)
	}
}

func TestReflect_EmbeddedPointerFieldsAreOptional(t *testing.T) {
	type Page struct {
		Limit int `json:"limit"`
	}
	type In struct{ *Page }
	want := `{"type":"object","properties":{"limit":{"type":"integer"}}}`
	if got := string(mustReflect(t, In{})); got != want {
		t.Errorf("schema = %s\nwant     %s", got, want)
	}
}

func TestReflect_NamedEmbeddedStructStaysNested(t *testing.T) {
	type Page struct {
		Limit int `json:"limit"`
	}
	type In struct {
		Page `json:"page"`
	}
	want := `{"type":"object","properties":{"page":{"type":"object","properties":{"limit":{"type":"integer"}},"required":["limit"]}},"required":["page"]}`
	if got := string(mustReflect(t, In{})); got != want {
		t.Errorf("schema = %s\nwant     %s", got, want)
	}
}

func TestReflect_RejectDuplicatePropertyName(t *testing.T) {
	// Built by hand because go vet rejects the literal struct.
	str := reflect.TypeFor[string]()
	in := reflect.StructOf([]reflect.StructField{
		{Name: "A", Type: str, Tag: `json:"x"`},
		{Name: "B", Type: str, Tag: `json:"x"`},
	})
	if _, err := reflectInputSchema(in); err == nil || !strings.Contains(err.Error(), `"x"`) {
		t.Errorf("err = %v, want one naming the duplicate property", err)
	}
}

// Types that decode from text (netip.Addr, uuid.UUID, ...) arrive as strings.
func TestReflect_TextUnmarshalerIsString(t *testing.T) {
	type In struct {
		Addr netip.Addr `json:"addr"`
	}
	want := `{"type":"object","properties":{"addr":{"type":"string"}},"required":["addr"]}`
	if got := string(mustReflect(t, In{})); got != want {
		t.Errorf("schema = %s\nwant     %s", got, want)
	}
}

func TestReflect_JSONTagOptions(t *testing.T) {
	type In struct {
		ID   int64  `json:"id,string"`
		Note string `json:"note,omitzero"`
	}
	want := `{"type":"object","properties":{"id":{"type":"string"},"note":{"type":"string"}},"required":["id"]}`
	if got := string(mustReflect(t, In{})); got != want {
		t.Errorf("schema = %s\nwant     %s", got, want)
	}
}

// Types for the round trip below. Embedded fields have to be declared here,
// because their Go name is part of what is tested.
type (
	stamp    struct{ time.Time }
	page     struct{ Limit int }
	plainID  struct{ ID string }
	taggedID struct {
		Other string `json:"ID"`
	}
	color    string // writes and reads a JSON string of its own
	cents    int64  // writes and reads a JSON number of its own
	defaults struct{ Limit int }
	writes   struct{ N int } // has a MarshalJSON only, so it is read as an object
	fussy    struct{ s string }
	hidden   string
	event    struct { // has an UnmarshalJSON of its own, but time.Time's MarshalJSON
		time.Time `json:"-"`
		Name      string
	}
	namedEvent struct{ event } // the same, but rejects an event without a name
	level      int             // writes and reads a name; zero is not a level
	wrapped    struct{ level }
	shorthand  struct{ Name string } // writes its name, reads that or an object
	value      struct{ Kind any }    // any JSON; like structpb.Value, a zero one can't be written
	careless   struct{ s string }    // panics when it reads an empty string
)

func (c careless) MarshalJSON() ([]byte, error) { return json.Marshal(c.s) }
func (c *careless) UnmarshalJSON(b []byte) error {
	err := json.Unmarshal(b, &c.s)
	c.s = strings.ToUpper(c.s[:1]) + c.s[1:]
	return err
}

func (v value) MarshalJSON() ([]byte, error) {
	if v.Kind == nil {
		return nil, errors.New("no value")
	}
	return json.Marshal(v.Kind)
}
func (v *value) UnmarshalJSON(b []byte) error { return json.Unmarshal(b, &v.Kind) }

func (l level) MarshalJSON() ([]byte, error) { return json.Marshal(fmt.Sprintf("level %d", int(l))) }
func (l *level) UnmarshalJSON(b []byte) error {
	if _, err := fmt.Sscanf(string(b), `"level %d"`, (*int)(l)); err != nil || *l == 0 {
		return errors.New("not a level")
	}
	return nil
}

func (e *namedEvent) UnmarshalJSON(b []byte) error {
	if err := json.Unmarshal(b, &e.event); err != nil || e.Name == "" {
		return errors.New("not a named event")
	}
	return nil
}

func (s shorthand) MarshalJSON() ([]byte, error) { return json.Marshal(s.Name) }
func (s *shorthand) UnmarshalJSON(b []byte) error {
	type plain shorthand
	if json.Unmarshal(b, &s.Name) == nil {
		return nil
	}
	return json.Unmarshal(b, (*plain)(s))
}

func (c cents) MarshalJSON() ([]byte, error) { return fmt.Appendf(nil, "%.2f", float64(c)/100), nil }
func (c *cents) UnmarshalJSON(b []byte) error {
	f, err := strconv.ParseFloat(string(b), 64)
	*c = cents(math.Round(f * 100))
	return err
}

func (writes) MarshalJSON() ([]byte, error) { return []byte(`{"N":0,"extra":true}`), nil }

func (f fussy) MarshalJSON() ([]byte, error) {
	if f.s == "" {
		return nil, errors.New("no value")
	}
	return json.Marshal(f.s)
}
func (f *fussy) UnmarshalJSON(b []byte) error { return json.Unmarshal(b, &f.s) }

func (e *event) UnmarshalJSON(b []byte) error {
	var v struct{ Name string }
	err := json.Unmarshal(b, &v)
	e.Name = v.Name
	return err
}

func (c color) MarshalJSON() ([]byte, error) { return json.Marshal("color:" + string(c)) }
func (c *color) UnmarshalJSON(b []byte) error {
	var s string
	err := json.Unmarshal(b, &s)
	*c = color(strings.TrimPrefix(s, "color:"))
	return err
}

func (d *defaults) UnmarshalJSON(b []byte) error {
	type plain defaults
	*d = defaults{Limit: 10}
	return json.Unmarshal(b, (*plain)(d))
}

// roundTrip checks a tool's schema against encoding/json itself: whatever
// json.Marshal writes for in has to match the schema and to decode, as tool
// arguments, back into in. A property may go without a type only if its name
// begins with Any.
func roundTrip[In any](t *testing.T, name string, in In) {
	t.Run(name, func(t *testing.T) {
		var got In
		tool := Tool("f", "f", func(_ context.Context, in In) (struct{}, error) { got = in; return struct{}{}, nil })

		args, err := json.Marshal(in)
		if err != nil {
			t.Fatal(err)
		}
		var fields map[string]any
		var schema struct {
			Properties map[string]struct{ Type string }
			Required   []string
		}
		if err := json.Unmarshal(args, &fields); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(tool.Schema(), &schema); err != nil {
			t.Fatal(err)
		}
		if len(fields) != len(schema.Properties) {
			t.Errorf("encoding/json writes %s\nschema is           %s", args, tool.Schema())
		}
		for key, value := range fields {
			var is string
			switch value.(type) {
			case string:
				is = "string"
			case float64:
				is = "number"
			case bool:
				is = "boolean"
			case []any:
				is = "array"
			case map[string]any:
				is = "object"
			}
			p, ok := schema.Properties[key]
			if says := strings.Replace(p.Type, "integer", "number", 1); !ok || says != is && !(says == "" && strings.HasPrefix(key, "Any")) {
				t.Errorf("%s: encoding/json writes a %s, schema says %q", key, is, p.Type)
			}
		}

		if out, isErr, err := tool.Invoke(context.Background(), args); isErr || err != nil {
			t.Fatalf("the tool rejects %s: %s %v", args, out, err)
		}
		if want, back := args, mustMarshal(t, got); string(back) != string(want) {
			t.Errorf("tool got %s, want %s", back, want)
		}
	})
}

func mustMarshal(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestTool_SchemaAgreesWithEncodingJSON(t *testing.T) {
	at := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	roundTrip(t, "plain", struct {
		S string
		N int     `json:",string"`
		B bool    `json:",string"`
		F float64 `json:",string"`
		L []string
		M map[string]int
	}{"a", 1, true, 1.5, []string{"x"}, map[string]int{"k": 1}})
	roundTrip(t, "text encoded", struct{ Addr netip.Addr }{netip.MustParseAddr("::1")})
	roundTrip(t, "own string format", struct{ Level slog.Level }{slog.LevelWarn})
	roundTrip(t, "own string format, string kind", struct{ C color }{"red"})
	roundTrip(t, "own number format", struct {
		AnyInt   *big.Int
		AnyCents cents
	}{big.NewInt(7), 1234})
	roundTrip(t, "own format that a zero value lacks", struct{ AnyF fussy }{fussy{"x"}})
	roundTrip(t, "own format that rejects its zero value", struct {
		L          level
		AnyWrapped wrapped // nothing tells it from namedEvent
	}{1, wrapped{2}})
	roundTrip(t, "quoted json.Number", struct {
		N json.Number `json:",string"`
	}{"12"})
	n := new(int)
	roundTrip(t, "string option behind two pointers", struct {
		//lint:ignore SA5008 encoding/json does not heed the option here
		N **int `json:",string"`
	}{&n})
	roundTrip(t, "wraps time.Time", struct{ At stamp }{stamp{at}})
	roundTrip(t, "own decoder only", struct{ D defaults }{defaults{3}})
	roundTrip(t, "tagged name beats untagged", struct {
		plainID
		taggedID
	}{taggedID: taggedID{"x"}})
	roundTrip(t, "shallow name beats tagged", struct {
		ID int
		taggedID
	}{ID: 1})
	roundTrip(t, "unexported fields", struct {
		Q     string
		inner int
		hidden
	}{Q: "q"})
	roundTrip(t, "named unexported embedded struct", struct {
		Q    string
		page `json:"page"`
	}{"q", page{3}})
}

// MarshalJSON says how a type is read only if it is the counterpart of the
// type's own UnmarshalJSON. Otherwise the Go type is the better description.
func TestReflect_UnpairedMarshalJSONIsIgnored(t *testing.T) {
	type In struct {
		W writes
		E event
	}
	want := `{"type":"object","properties":{` +
		`"W":{"type":"object","properties":{"N":{"type":"integer"}},"required":["N"]},` +
		`"E":{"type":"object","properties":{"Name":{"type":"string"}},"required":["Name"]}},"required":["W","E"]}`
	if got := string(mustReflect(t, In{})); got != want {
		t.Errorf("schema = %s\nwant     %s", got, want)
	}
	// As a tool's input, a type that reads an object must not be refused either.
	mustReflect(t, event{})
	mustReflect(t, namedEvent{})
	mustReflect(t, shorthand{})
}

// These decode from something other than an object, or from strings no model
// would write, so the program has to be told when it starts.
func TestReflect_RejectsWhatNoCallCouldSatisfy(t *testing.T) {
	expectReflectError(t, struct {
		time.Time
		Q string
	}{}, "from a JSON string")
	expectReflectError(t, struct {
		netip.Addr
		Q string
	}{}, "from a JSON string")
	expectReflectError(t, struct {
		Name string `json:"name,string"`
	}{}, "on a string field")
	expectReflectError(t, struct {
		Name *string `json:"name,string"`
	}{}, "on a string field")
	expectReflectError(t, struct {
		//lint:ignore SA5008 the malformed tag is the point
		Name string `json:"na'me"`
	}{}, "na'me")
}

// A type's MarshalJSON may not cope with a zero value, or not be the counterpart
// of its UnmarshalJSON. Its format is then unknown, which must neither stop the
// program from starting nor be guessed at.
func TestReflect_OwnFormatUnknownIsAnyJSON(t *testing.T) {
	type In struct {
		At struct{ *time.Time } `json:"at"`
		C  careless             `json:"c"`
		E  namedEvent           `json:"e"`
		V  value                `json:"v"`
	}
	if got, want := string(mustReflect(t, In{})), `{"type":"object","properties":{"at":{},"c":{},"e":{},"v":{}},"required":["at","c","e","v"]}`; got != want {
		t.Errorf("schema = %s, want %s", got, want)
	}
}

// encoding/json skips an unexported field, whatever its tag says. (go vet
// refuses such a tag in source code.)
func TestReflect_UnexportedFieldMayHaveAnyTag(t *testing.T) {
	in := reflect.StructOf([]reflect.StructField{{Name: "inner", PkgPath: "p", Type: reflect.TypeFor[int](), Tag: `json:"it's"`}})
	if _, err := reflectInputSchema(in); err != nil {
		t.Error(err)
	}
}

// encoding/json cannot allocate an unexported struct behind a pointer, so its
// fields must not be offered.
func TestReflect_UnexportedEmbeddedPointerIsIgnored(t *testing.T) {
	type In struct {
		Q string
		*page
	}
	if got, want := string(mustReflect(t, In{})), `{"type":"object","properties":{"Q":{"type":"string"}},"required":["Q"]}`; got != want {
		t.Errorf("schema = %s, want %s", got, want)
	}
}
