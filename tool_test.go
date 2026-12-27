package fugue

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math/big"
	"net/netip"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

func TestRawTool_HappyPath(t *testing.T) {
	schema := json.RawMessage(`{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}`)
	tool := RawTool("search", "Search the corpus", schema, func(_ context.Context, args json.RawMessage) (json.RawMessage, error) {
		var in struct {
			Q string `json:"q"`
		}
		if err := json.Unmarshal(args, &in); err != nil {
			return nil, err
		}
		return json.RawMessage(`{"hits":["` + in.Q + `"]}`), nil
	})

	if tool.Name() != "search" {
		t.Errorf("Name = %q, want search", tool.Name())
	}
	if tool.Description() != "Search the corpus" {
		t.Errorf("Description = %q, want Search the corpus", tool.Description())
	}
	if string(tool.Schema()) != string(schema) {
		t.Errorf("Schema mismatch")
	}

	out, isErr, transportErr := tool.Invoke(context.Background(), json.RawMessage(`{"q":"hello"}`))
	if transportErr != nil {
		t.Fatalf("transportErr: %v", transportErr)
	}
	if isErr {
		t.Errorf("isErr = true, want false")
	}
	if string(out) != `{"hits":["hello"]}` {
		t.Errorf("out = %s, want hits[hello]", out)
	}
}

func TestRawTool_FnErrorBecomesIsError(t *testing.T) {
	tool := RawTool("boom", "always fails", json.RawMessage(`{"type":"object"}`),
		func(_ context.Context, _ json.RawMessage) (json.RawMessage, error) {
			return nil, errors.New("rate limited")
		})

	out, isErr, transportErr := tool.Invoke(context.Background(), json.RawMessage(`{}`))
	if transportErr != nil {
		t.Fatalf("transportErr: %v", transportErr)
	}
	if !isErr {
		t.Fatal("isErr = false, want true")
	}
	if string(out) != "rate limited" {
		t.Errorf("out = %q, want %q", out, "rate limited")
	}
}

func TestRawTool_PanicsOnEmptyName(t *testing.T) {
	defer func() {
		r := recover()
		if r == nil {
			t.Fatal("expected panic")
		}
		if !strings.Contains(r.(string), "name") {
			t.Errorf("panic should mention name, got: %v", r)
		}
	}()
	RawTool("", "desc", json.RawMessage(`{}`), func(_ context.Context, _ json.RawMessage) (json.RawMessage, error) { return nil, nil })
}

func TestRawTool_PanicsOnEmptyDescription(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected panic")
		}
	}()
	RawTool("name", "", json.RawMessage(`{}`), func(_ context.Context, _ json.RawMessage) (json.RawMessage, error) { return nil, nil })
}

func TestRawTool_PanicsOnNilFn(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected panic")
		}
	}()
	RawTool("name", "desc", json.RawMessage(`{}`), nil)
}

func TestToolDef_InvokeRecoversPanic(t *testing.T) {
	tool := RawTool("boom", "panics", json.RawMessage(`{}`),
		func(_ context.Context, _ json.RawMessage) (json.RawMessage, error) {
			panic("kaboom")
		})

	out, isErr, transportErr := tool.Invoke(context.Background(), json.RawMessage(`{}`))
	if transportErr != nil {
		t.Fatalf("transportErr should be nil after recovery, got %v", transportErr)
	}
	if !isErr {
		t.Fatal("isErr = false, want true after panic")
	}
	if !strings.Contains(string(out), "kaboom") {
		t.Errorf("recovered panic message should contain 'kaboom', got %q", out)
	}
}

type searchIn struct {
	Query string `json:"query" fugue:"the search query"`
	Limit int    `json:"limit,omitempty"`
}
type searchOut struct {
	Hits []string `json:"hits"`
}

func TestTool_HappyPath(t *testing.T) {
	tool := Tool("search", "search the corpus", func(_ context.Context, in searchIn) (searchOut, error) {
		return searchOut{Hits: []string{in.Query}}, nil
	})
	if tool.Name() != "search" {
		t.Errorf("Name = %q", tool.Name())
	}
	// Schema includes query and the description.
	if !strings.Contains(string(tool.Schema()), `"query":`) {
		t.Errorf("schema = %s", tool.Schema())
	}
	if !strings.Contains(string(tool.Schema()), `"description":"the search query"`) {
		t.Errorf("schema = %s", tool.Schema())
	}
	out, isErr, transportErr := tool.Invoke(context.Background(), json.RawMessage(`{"query":"hi"}`))
	if transportErr != nil {
		t.Fatalf("transportErr: %v", transportErr)
	}
	if isErr {
		t.Errorf("isErr = true, want false")
	}
	if string(out) != `{"hits":["hi"]}` {
		t.Errorf("out = %s", out)
	}
}

func TestTool_ArgsUnmarshalFailureBecomesIsError(t *testing.T) {
	tool := Tool("search", "search", func(_ context.Context, in searchIn) (searchOut, error) {
		return searchOut{}, nil
	})
	// "limit" is int; pass a string to force unmarshal failure.
	out, isErr, transportErr := tool.Invoke(context.Background(), json.RawMessage(`{"query":"q","limit":"oops"}`))
	if transportErr != nil {
		t.Fatalf("transportErr should be nil for args-unmarshal failure, got %v", transportErr)
	}
	if !isErr {
		t.Fatal("isErr = false, want true")
	}
	if !strings.Contains(string(out), "limit") {
		t.Errorf("out should mention the bad field, got %q", out)
	}
}

func TestTool_FnErrorBecomesIsError(t *testing.T) {
	tool := Tool("boom", "always fails", func(_ context.Context, _ searchIn) (searchOut, error) {
		return searchOut{}, errors.New("backend 503")
	})
	out, isErr, transportErr := tool.Invoke(context.Background(), json.RawMessage(`{"query":"x"}`))
	if transportErr != nil {
		t.Fatalf("transportErr: %v", transportErr)
	}
	if !isErr {
		t.Fatal("isErr = false, want true")
	}
	if string(out) != "backend 503" {
		t.Errorf("out = %q", out)
	}
}

func TestTool_OutMarshalFailureIsTransportErr(t *testing.T) {
	// Out with a chan field cannot be JSON-marshaled.
	type badOut struct {
		Ch chan int
	}
	tool := Tool("bad", "returns unmarshalable", func(_ context.Context, _ searchIn) (badOut, error) {
		return badOut{Ch: make(chan int)}, nil
	})
	_, _, transportErr := tool.Invoke(context.Background(), json.RawMessage(`{"query":"x"}`))
	if transportErr == nil {
		t.Fatal("expected transportErr from json.Marshal failure")
	}
}

func TestTool_PanicsOnNonStructIn(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected panic")
		}
	}()
	Tool("bad", "bad", func(_ context.Context, _ string) (searchOut, error) {
		return searchOut{}, nil
	})
}

// captureLogs redirects the default slog logger to a buffer for one test.
func captureLogs(t *testing.T) *bytes.Buffer {
	t.Helper()
	var buf bytes.Buffer
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })
	return &buf
}

func TestTool_LogsStackOfRecoveredPanic(t *testing.T) {
	logs := captureLogs(t)
	tool := Tool("explodes", "always panics", func(context.Context, struct{}) (struct{}, error) { panic("kaboom") })

	_, isErr, err := tool.Invoke(context.Background(), json.RawMessage(`{}`))
	if err != nil || !isErr {
		t.Fatalf("isErr = %v, err = %v; want a model-visible failure", isErr, err)
	}
	for _, want := range []string{"explodes", "kaboom", "tool_test.go"} {
		if !strings.Contains(logs.String(), want) {
			t.Errorf("log should contain %q, got: %s", want, logs)
		}
	}
}

// The model can omit a required argument. The tool must not then run on a
// silent zero value.
func TestTool_MissingRequiredArgIsReportedToModel(t *testing.T) {
	ran := false
	tool := Tool("search", "search", func(context.Context, searchIn) (searchOut, error) {
		ran = true
		return searchOut{}, nil
	})

	out, isErr, err := tool.Invoke(context.Background(), json.RawMessage(`{"limit":3}`))
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if !isErr || !strings.Contains(string(out), "query") {
		t.Errorf("isErr = %v, out = %q; want an error naming the missing argument", isErr, out)
	}
	if ran {
		t.Error("tool ran without its required argument")
	}
}

// The check must not refuse what encoding/json fills in, nor accept a null that
// leaves the field at zero.
func TestTool_RequiredArgsFollowEncodingJSON(t *testing.T) {
	type in struct {
		Query string          `json:"query"`
		Extra json.RawMessage `json:"extra" fugue:"anything"`
	}
	typed := Tool("f", "f", func(context.Context, in) (struct{}, error) { return struct{}{}, nil })
	twins := Tool("f", "f", func(context.Context, struct {
		A string `json:"ID"`
		B string `json:"id"`
	}) (struct{}, error) {
		return struct{}{}, nil
	})
	ownFormat := Tool("f", "f", func(context.Context, struct{ N big.Int }) (struct{}, error) { return struct{}{}, nil })
	asString := Tool("f", "f", func(context.Context, struct {
		Price whole `json:"price,string"`
	}) (struct{}, error) {
		return struct{}{}, nil
	})
	inQuotes := Tool("f", "f", func(context.Context, struct {
		N  int   `json:"n,string"`
		OK *bool `json:"ok,string"`
	}) (struct{}, error) {
		return struct{}{}, nil
	})
	nested := Tool("f", "f", func(context.Context, struct {
		In []struct {
			B bool    `json:"b,string"`
			F float64 `json:"f,string"`
			S string  `json:"s"`
			//lint:ignore SA5008 the option does nothing on this type, which is the point
			D []byte `json:"d,string"`
		}
	}) (struct{}, error) {
		return struct{}{}, nil
	})
	ownDecoderPtr := Tool("f", "f", func(context.Context, *defaults) (struct{}, error) { return struct{}{}, nil })
	ownDecoder := Tool("f", "f", func(context.Context, defaults) (struct{}, error) { return struct{}{}, nil })

	for _, tc := range []struct {
		name, args string
		tool       ToolDef
		want       string // the missing argument, if any
	}{
		{"another case", `{"QUERY":"x","extra":1}`, typed, ""},
		{"null for any JSON", `{"query":"x","extra":null}`, typed, ""},
		{"null for a string", `{"query":null,"extra":1}`, typed, "query"},
		{"null for a type that decodes itself", `{"N":null}`, ownFormat, ""},
		{"null for one that is sent as a string", `{"price":null}`, asString, "missing required arguments: price"},
		{"null in the string", `{"n":"null","ok":"null"}`, inQuotes, "missing required arguments: n"},
		{"null in the string, for a type that decodes itself", `{"price":"null"}`, asString, ""},
		{"null in the string, nested", `{"In":[{"b":"null","f":"null","s":"","d":""}]}`, nested, "missing required arguments: In[0].b, In[0].f"},
		{"null as a text and as base64", `{"In":[{"b":"true","f":"1","s":"null","d":"null"}]}`, nested, ""},
		{"a number in the string", `{"n":"0","ok":"null"}`, inQuotes, ""},
		{"absent any JSON", `{"query":"x"}`, typed, "extra"},
		{"input that sets its own defaults", `{}`, ownDecoder, ""},
		{"pointer to such an input", `{}`, ownDecoderPtr, ""},
		{"names that differ in case only", `{"id":"x"}`, twins, "ID"},
		{"both of them", `{"id":"x","ID":"y"}`, twins, ""},
		{"a name that neither of them has", `{"Id":"x"}`, twins, "id"}, // goes to the first
	} {
		t.Run(tc.name, func(t *testing.T) {
			out, isErr, err := tc.tool.Invoke(context.Background(), json.RawMessage(tc.args))
			if err != nil {
				t.Fatal(err)
			}
			if isErr != (tc.want != "") || !strings.Contains(string(out), tc.want) {
				t.Errorf("isErr = %v, out = %s; want missing argument %q", isErr, out, tc.want)
			}
		})
	}
}

// The schema requires these too, and a tool that ran without them would order
// zero of something.
func TestTool_MissingArgIsReportedAtAnyDepth(t *testing.T) {
	type place struct {
		City string `json:"city"`
	}
	type line struct {
		SKU  string `json:"sku"`
		Qty  int    `json:"qty"`
		Unit string `json:"unit" fugueEnum:",cm"`
	}
	type in struct {
		ID    string `json:"id"`
		Lines []line `json:"lines,omitempty"`
		Ship  *struct {
			place
			Note string `json:"note,omitempty"`
		} `json:"ship"`
		ByName  map[string]*filter `json:"by_name,omitempty"`
		Grid    [][1]place         `json:"grid,omitempty"`
		Any     *struct{ V json.RawMessage }
		Limits  []defaults        `json:"limits,omitempty"`
		Filters filters           `json:"filters,omitempty"`
		Tags    []string          `json:"tags,omitempty"`
		Env     map[string]int    `json:"env,omitempty"`
		Levels  []*severity       `json:"levels,omitempty"`
		Hosts   map[string]named  `json:"hosts,omitempty"`
		Raw     []json.RawMessage `json:"raw,omitempty"`
	}
	ran := false
	tool := Tool("t", "d", func(context.Context, *in) (string, error) { ran = true; return "", nil })
	for _, tc := range []struct{ args, want string }{
		{`{"id":"x"}`, ""},
		{`{"id":"x","lines":null,"ship":null,"by_name":null,"grid":null}`, ""},
		{`{"id":"x","lines":[],"by_name":{},"grid":[]}`, ""},
		{`{"id":"x","lines":[{"sku":"a","qty":0,"unit":""}],"ship":{"city":""},"by_name":{"a":{"op":"eq"}},"grid":[[{"city":"b"}]]}`, ""},
		{`{"id":"x","LINES":[{"Sku":"a","QTY":1,"unit":"cm"}]}`, ""},

		{`{"id":"x","lines":[{"sku":"a","qty":1,"unit":""},{"sku":"b","unit":""}]}`, "lines[1].qty"},
		{`{"id":"x","lines":[{"sku":null,"qty":1}]}`, "lines[0].sku, lines[0].unit"},
		{`{"id":"x","lines":[null]}`, "lines[0]"},
		{`{"id":"x","ship":{}}`, "ship.city"},
		{`{"id":"x","by_name":{"b":{"op":""},"a":{},"c":{"op":"ne"}}}`, "by_name.b.op, by_name.a.op"},
		{`{"id":"x","by_name":{"a":null}}`, "by_name.a"},
		{`{"id":"x","tags":["a",null],"env":{"HOME":null}}`, "tags[1], env.HOME"},
		{`{"id":"x","grid":[[{"city":"b"}],[{}]]}`, "grid[1][0].city"},
		{`{"lines":[{"sku":"a","unit":""}]}`, "id, lines[0].qty"},

		{`{"id":"x","levels":["WARN"],"hosts":{"a":"::1"}}`, ""},
		{`{"id":"x","levels":["WARN",null],"hosts":{"a":null}}`, "levels[1], hosts.a"},

		// Any JSON may be null, but not absent.
		{`{"id":"x","Any":{"V":null}}`, ""},
		{`{"id":"x","Any":{}}`, "Any.V"},
		{`{"id":"x","raw":[null]}`, ""},
		// Types that decode themselves decide.
		{`{"id":"x","limits":[{}],"filters":{}}`, ""},
	} {
		ran = false
		out, isError, err := tool.Invoke(context.Background(), json.RawMessage(tc.args))
		want := `""`
		if tc.want != "" {
			want = "missing required arguments: " + tc.want
		}
		if err != nil || isError != (tc.want != "") || ran == isError || string(out) != want {
			t.Errorf("%s: %s, isError %v, %v, ran %v; want %s", tc.args, out, isError, err, ran, want)
		}
	}
}

// encoding/json would fill a field twice, and leave some of the first value in
// it. Then a tool could run with a mix that the model never gave. In a map, it
// would drop the first value.
func TestTool_RefusesAnArgumentGivenTwice(t *testing.T) {
	type in struct {
		ID    string            `json:"id"`
		Ship  *filter           `json:"ship"`
		Items []*filter         `json:"items,omitempty"`
		Named map[string]filter `json:"named,omitempty"`
		Env   []map[string]int  `json:"env,omitempty"`
		Own   ownMap            `json:"own,omitempty"`
	}
	long := strings.Repeat("k", 200)
	tool := Tool("t", "d", func(context.Context, in) (string, error) { return "ran", nil })
	for args, want := range map[string]string{
		`{"id":"x","id":"x"}`:                                      "id",
		`{"id":"x","id":null}`:                                     "id",
		`{"id":null,"ID":"x"}`:                                     "id",
		`{"id":"x","ship":{"op":"eq"},"Ship":{}}`:                  "ship",
		`{"id":"x","items":[{"op":"eq"}],"items":[{}]}`:            "items",
		`{"id":"x","items":[{"op":"eq"},{"op":"eq","OP":"ne"}]}`:   "items[1].op",
		`{"id":"x","named":{"a":{"op":"eq","op":"ne"}}}`:           "named.a.op",
		`{"id":"x","named":{"a":{},"b":{"op":"eq"},"a":{}}}`:       "named.a",
		`{"id":"x","named":{"a":{"op":"eq"},"A":{"op":"eq"}}}`:     "", // two keys
		`{"id":"x","own":{"a":1,"a":2}}`:                           "", // it reads them itself
		`{"id":"x","env":[{"a":1,"a":2}]}`:                         "env[0].a",
		`{"id":"x","env":[{"` + long + `1":1,"` + long + `2":2}]}`: "",     // they look the same once cut
		`{"ship":{"op":"eq"},"ship":{"op":"eq"}}`:                  "ship", // before what is missing
		`{"id":"x","other":1,"other":2}`:                           "",     // nobody reads it
	} {
		out, isError, err := tool.Invoke(context.Background(), json.RawMessage(args))
		message := `"ran"`
		if want != "" {
			message = "arguments given more than once: " + want
		}
		if err != nil || isError != (want != "") || string(out) != message {
			t.Errorf("%s: %s, isError %v, %v; want %s", args, out, isError, err, message)
		}
	}
}

type ownMap map[string]int

func (*ownMap) UnmarshalJSON([]byte) error { return nil }

// The model reads all of the error, and someone pays for that.
func TestTool_LongListOfMistakesIsCutShort(t *testing.T) {
	type item struct {
		Op string `json:"op" fugueEnum:"eq,ne"`
	}
	tool := Tool("t", "d", func(context.Context, struct{ Items []item }) (string, error) { return "", nil })
	out, _, _ := tool.Invoke(context.Background(), json.RawMessage(`{"Items":[`+strings.Repeat(`{},`, 19)+`{}]}`))
	if !strings.HasSuffix(string(out), ", Items[19].op") {
		t.Errorf("20 mistakes: %s; want all of them and no more", out)
	}
	out, _, _ = tool.Invoke(context.Background(), json.RawMessage(`{"Items":[`+strings.Repeat(`{},`, 20)+`{}]}`))
	if !strings.HasSuffix(string(out), ", Items[19].op, and 1 more") {
		t.Errorf("21 mistakes: %s; want 20 of them and that there is 1 more", out)
	}
	for name, args := range map[string]string{
		"missing":      `{"Items":[` + strings.Repeat(`{},`, 5000) + `{}]}`,
		"outside enum": `{"Items":[` + strings.Repeat(`{"op":"x"},`, 5000) + `{"op":"x"}]}`,
		"repeated":     `{"Items":[` + strings.Repeat(`{"op":"eq","op":"eq"},`, 5000) + `{"op":"eq","op":"eq"}]}`,
	} {
		out, isErr, err := tool.Invoke(context.Background(), json.RawMessage(args))
		if err != nil || !isErr || len(out) > 2000 || !strings.Contains(string(out), "Items[0].op") || !strings.HasSuffix(string(out), " and 4981 more") {
			t.Errorf("%s: %.3000s (%d bytes), %v, %v; want the first mistakes and how many more there are", name, out, len(out), isErr, err)
		}
	}
}

// badKey is a map key that is not valid UTF-8 once decoded.
type badKey string

func (k *badKey) UnmarshalText(text []byte) error { *k = badKey("\xff" + string(text)); return nil }

func TestTool_KeyInAnError(t *testing.T) {
	tool := Tool("t", "d", func(context.Context, struct{ M map[badKey]filter }) (string, error) { return "", nil })
	long := strings.Repeat("k", 100)
	for args, want := range map[string]string{
		`{"M":{"a":{"op":"x"}}}`:          " M.a.op must be ",
		`{"M":{"` + long + `":{}}}`:       " M." + long + ".op",
		`{"M":{"` + long + `and on":{}}}`: " M." + long + "....op",
	} {
		if out, _, _ := tool.Invoke(context.Background(), json.RawMessage(args)); !strings.Contains(string(out), want) {
			t.Errorf("%s: got %q, want it to mention %q", args, out, want)
		}
	}
}

// A key in a map is the model's own, and part of the path of all that is in it.
// Paths with a long one took memory that grew with the square of the call.
func TestTool_LongKeyIsCutShort(t *testing.T) {
	tool := Tool("t", "d", func(context.Context, struct{ Named map[string][]filter }) (string, error) { return "", nil })
	key, cut := "x"+strings.Repeat("é", 20_000), "Named.x"+strings.Repeat("é", 49)+"..."
	for _, item := range []string{`{}`, `null`, `{"op":"eq","op":"eq"}`, `{"op":"x"}`, `{"op":"eq"}`} {
		args := `{"Named":{"` + key + `":[` + strings.Repeat(item+`,`, 10_000) + item + `]}}`
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		out, isErr, err := tool.Invoke(context.Background(), json.RawMessage(args))
		runtime.ReadMemStats(&after)
		if used := (after.TotalAlloc - before.TotalAlloc) >> 20; used > 100 {
			t.Errorf("%s: used %d MB for a call of %d KB", item, used, len(args)>>10)
		}
		if ok := item == `{"op":"eq"}`; err != nil || isErr == ok || len(out) > 5000 || !ok && !strings.Contains(string(out), cut) || !utf8.Valid(out) {
			t.Errorf("%s: %.200s (%d bytes), %v, %v; want a short error with the start of the key", item, out, len(out), isErr, err)
		}
	}
}

// paging fills in a default, for which it has a decoder of its own.
type paging struct {
	Limit int `json:"limit"`
}

func (p *paging) UnmarshalJSON(data []byte) error {
	type plain paging
	*p = paging{Limit: 10}
	return json.Unmarshal(data, (*plain)(p))
}

// Paging is the same with a MarshalJSON to go with it.
type Paging struct{ paging }

func (p Paging) MarshalJSON() ([]byte, error)     { return json.Marshal(map[string]int{"limit": p.Limit}) }
func (p *Paging) UnmarshalJSON(data []byte) error { return p.paging.UnmarshalJSON(data) }

type (
	deeper struct {
		paging
		Query string `json:"query,omitempty"`
	}
	ownDecoder struct {
		paging
		Query string `json:"query"`
	}
	ownValueDecoder struct {
		*Paging
		Query *string `json:"query"`
	}
	ownGenericDecoder[T any] struct {
		paging
		Query T `json:"query"`
	}
	holder struct {
		value
		Query string
	}
	limited struct {
		Limit int `json:"limit"`
	}
	limited2 struct{ limited }
	inner    struct{ paging }
)

// Endless would be refused as recursive if it did not decode itself.
type Endless struct{ *Endless }

func (*Endless) UnmarshalJSON([]byte) error   { return nil }
func (*Endless) MarshalJSON() ([]byte, error) { return []byte(`{}`), nil }

func (o *ownDecoder) UnmarshalJSON(data []byte) error {
	var rest struct{ Query string }
	if err := json.Unmarshal(data, &rest); err != nil {
		return err
	}
	o.Query = rest.Query
	return o.paging.UnmarshalJSON(data)
}

// A type may have its decoder on the value, if that holds pointers.
func (o ownValueDecoder) UnmarshalJSON([]byte) error { return nil }

func (o *ownGenericDecoder[T]) UnmarshalJSON([]byte) error { return nil }

// whole ignores null, as encoding/json advises.
type whole int

func (whole) MarshalJSON() ([]byte, error)  { return []byte("0"), nil }
func (*whole) UnmarshalJSON(_ []byte) error { return nil }

// Whole is the same, but exported, or its field would not be filled anyway.
type Whole int

func (*Whole) UnmarshalJSON([]byte) error { return nil }

// Both are a string in JSON, as slog.Level and netip.Addr are.
type (
	severity struct{ slog.Level }
	named    struct {
		netip.Addr `json:"addr"`
	}
)

type hostPort struct {
	netip.Addr
	Port int
}

func (h *hostPort) UnmarshalText([]byte) error { return nil }

// A struct has the UnmarshalJSON of a type embedded in it, which knows nothing
// of the struct's other fields. The tool would run without what the model gave.
func TestTool_PanicsOnTheDecoderOfAnEmbeddedField(t *testing.T) {
	for name, tc := range map[string]struct {
		build func()
		want  []string // in the message
	}{
		"value": {func() {
			accept[struct {
				paging
				Query string `json:"query"`
			}]()
		}, []string{`"Query"`, "fugue.paging", "RawTool"}},
		"pointer": {func() {
			accept[struct {
				Query string `json:"query"`
				*Paging
			}]()
		}, []string{`"Query"`, "fugue.Paging"}},
		"pointer to one that decodes as a value": {func() {
			accept[struct {
				ID string
				*ownValueDecoder
			}]()
		}, []string{`"ID"`, "fugue.ownValueDecoder"}},
		"deeper": {func() { accept[struct{ deeper }]() }, []string{`"deeper.Query"`, "fugue.paging"}},
		"next to deeper": {func() {
			accept[struct {
				ID string
				deeper
			}]()
		}, []string{`"ID"`, "fugue.paging"}},
		"next to a field that takes its name": {func() {
			accept[struct {
				paging
				Limit int `json:"limit"`
			}]()
		}, []string{`"Limit"`, "fugue.paging"}},
		"next to a named field with a decoder": {func() {
			accept[struct {
				Limits defaults
				deeper
			}]()
		}, []string{`"Limits"`, "fugue.paging"}},
		"with a json name": {func() {
			accept[struct {
				paging `json:"paging"`
			}]()
		}, []string{`"paging"`, "fugue.paging"}},
		"with a json name, nested": {func() {
			accept[struct {
				Page struct {
					paging `json:"paging"`
				}
			}]()
		}, []string{`"Page.paging"`, "fugue.paging"}},
		"with a json name, next to another field": {func() {
			accept[struct {
				Query  string
				paging `json:"paging"`
			}]()
		}, []string{`"Query"`, "fugue.paging"}},
		"with a json name, any JSON": {func() {
			accept[struct {
				Paging `json:"paging"`
			}]()
		}, []string{`"Paging"`, "fugue.Paging"}},
		"with a json name, of a deeper one": {func() {
			accept[struct {
				inner `json:"inner"`
			}]()
		}, []string{`"inner"`, "fugue.paging"}},
		"from a text": {func() {
			accept[struct {
				Hosts []struct {
					netip.Addr
					Port int
				}
			}]()
		}, []string{`"Hosts[].Port"`, "UnmarshalText", "netip.Addr"}},
		"nested": {func() {
			accept[struct {
				Filter []struct {
					paging
					Query string `json:"query"`
				}
			}]()
		}, []string{`"Filter[].Query"`, "fugue.paging"}},
		"nested, any JSON": {func() {
			accept[struct {
				Filter *struct {
					Paging
					Query string `json:"query"`
				}
			}]()
		}, []string{`"Filter.Query"`, "fugue.Paging"}},
		"next to a field of a type without a schema": {func() {
			accept[struct {
				When struct {
					time.Time
					Until any
				}
			}]()
		}, []string{`"When.Until"`, "time.Time"}},
		"next to a decoder of a type without a schema": {func() {
			accept[struct {
				When struct {
					value
					Query string
				}
			}]()
		}, []string{`"When.Query"`, "fugue.value"}},
		"of an interface": {func() {
			accept[struct {
				Query string
				json.Unmarshaler
			}]()
		}, []string{`"Query"`, "json.Unmarshaler"}},
		"the least embedded of two": {func() {
			accept[struct {
				holder
				Paging
			}]()
		}, []string{`"holder.`, "fugue.Paging"}},
		"not a struct": {func() {
			accept[struct {
				Query string
				quoted
			}]()
		}, []string{`"Query"`, "fugue.quoted"}},
		"not a struct, and alone": {func() {
			accept[struct{ Whole }]()
		}, []string{`"Whole"`, "fugue.Whole"}},
	} {
		t.Run(name, func(t *testing.T) {
			defer func() {
				message := fmt.Sprint(recover())
				for _, want := range tc.want {
					if !strings.Contains(message, want) {
						t.Errorf("panic = %q, want it to mention %s", message, want)
					}
				}
			}()
			tc.build()
		})
	}
}

// accept builds a tool with the given input.
func accept[In any]() ToolDef {
	return Tool("t", "d", func(_ context.Context, in In) (In, error) { return in, nil })
}

func TestTool_AcceptsADecoderThatKnowsAllFields(t *testing.T) {
	accept[ownDecoder]()
	accept[*ownDecoder]()
	accept[ownValueDecoder]()
	accept[ownGenericDecoder[string]]()
	accept[struct{ Host hostPort }]()
	accept[struct{ In []ownDecoder }]()
	accept[struct{ ownDecoder }]()
	accept[struct{ paging }]() // no other fields
	accept[struct{ When struct{ time.Time } }]()
	accept[struct{ Host struct{ netip.Addr } }]()
	accept[struct{ In struct{ Endless } }]()
	accept[struct {
		In   severity
		From named
	}]()
	// These have a limit too, which is not filled in any case: one that is less
	// embedded has the name, or another one just as much.
	accept[struct {
		paging
		limited2
	}]()
	accept[struct {
		In struct {
			Paging
			limited2
		}
	}]()
	accept[struct {
		paging
		skipped string
		Ignored string `json:"-"`
		_       struct{}
	}]()
	accept[both]() // two such types: encoding/json then uses neither's decoder
	accept[struct {
		netip.Addr   `json:"addr"`
		netip.Prefix `json:"prefix"`
	}]()
	accept[struct{ In struct{ value } }]() // cannot tell: value has a field that no schema describes
	accept[struct {
		Page  paging `json:"page"`
		Query string `json:"query"`
	}]()

	out, isErr, err := accept[ownDecoder]().Invoke(context.Background(), json.RawMessage(`{"query":"x"}`))
	if want := `{"limit":10,"query":"x"}`; isErr || err != nil || string(out) != want {
		t.Errorf("tool got %s, %v; want %s", out, err, want)
	}
}

// Models read the result as text, where \u003c is not "<".
func TestTool_ResultIsNotEscapedForHTML(t *testing.T) {
	message := Tool("ask", "asks another agent", func(context.Context, struct{}) (Message, error) {
		return msg(RoleAssistant, "a < b"), nil
	})
	if out, isErr, err := message.Invoke(context.Background(), json.RawMessage(`{}`)); isErr || err != nil || !strings.Contains(string(out), `"a < b"`) {
		t.Errorf("a message as the result = %s, %v, %v; want the text as it is", out, isErr, err)
	}

	tool := Tool("read", "reads a file", func(context.Context, struct{}) (struct{ Code json.RawMessage }, error) {
		return struct{ Code json.RawMessage }{json.RawMessage(`"if a < b && c > d {"`)}, nil
	})
	out, isErr, err := tool.Invoke(context.Background(), json.RawMessage(`{}`))
	if want := `{"Code":"if a < b && c > d {"}`; isErr || err != nil || string(out) != want {
		t.Errorf("result = %q, %v, %v; want %q", out, isErr, err, want)
	}
}

func TestTool_PanicsHelpfullyOnInterfaceIn(t *testing.T) {
	defer func() {
		if s, _ := recover().(string); !strings.Contains(s, "must be a struct") {
			t.Errorf("panic = %q, want it to say the input must be a struct", s)
		}
	}()
	Tool("t", "d", func(context.Context, any) (struct{}, error) { return struct{}{}, nil })
}

type sorting struct {
	Order string `json:"order,omitempty" fugueEnum:"asc"`
}

type Sorting struct{ sorting }

type filter struct {
	Op string `json:"op" fugueEnum:"eq, ne"`
}

// filters also accepts a single filter, as models like to send.
type filters []filter

func (fs *filters) UnmarshalJSON(data []byte) error {
	if data[0] == '{' {
		data = slices.Concat([]byte("["), data, []byte("]"))
	}
	return json.Unmarshal(data, (*[]filter)(fs))
}

// loose is a string in any case.
type loose string

func (l *loose) UnmarshalText(text []byte) error {
	*l = loose(strings.ToLower(string(text)))
	return nil
}

// quoted is a string with a JSON format of its own.
type quoted string

func (q *quoted) UnmarshalJSON(data []byte) error { *q = quoted(data); return nil }

// span is a string in JSON, so the model never hears of the enum in it.
type span struct {
	Unit string `fugueEnum:"s,m"`
}

func (s *span) UnmarshalText(text []byte) error { s.Unit = string(text); return nil }

// defaulted is a string for which "" means something.
type defaulted string

func (d *defaulted) UnmarshalText(text []byte) error {
	if *d = defaulted(text); *d == "" {
		*d = "low"
	}
	return nil
}

// both embeds two types with a JSON format of their own. Neither is that of
// both, which encoding/json therefore fills field by field.
type both struct {
	tidy
	signed
}

type signed struct {
	By string `json:"by,omitempty"`
}

func (signed) MarshalJSON() ([]byte, error)  { return []byte(`{}`), nil }
func (*signed) UnmarshalJSON(_ []byte) error { return nil }

// tidy is an input that puts itself in order.
type tidy struct {
	Mode string `json:"mode" fugueEnum:"read,write"`
}

func (in tidy) MarshalJSON() ([]byte, error) { return []byte(`{}`), nil }

func (in *tidy) UnmarshalJSON(data []byte) error {
	type plain tidy
	if err := json.Unmarshal(data, (*plain)(in)); err != nil {
		return err
	}
	if in.Mode = strings.ToLower(in.Mode); in.Mode == "" {
		in.Mode = "read"
	}
	return nil
}

func TestTool_EnumGoesByTheDecodedInput(t *testing.T) {
	own := Tool("t", "d", func(_ context.Context, in tidy) (string, error) { return in.Mode, nil })
	twins := Tool("t", "d", func(_ context.Context, in struct {
		A string `json:"ID,omitempty" fugueEnum:"x"`
		B string `json:"id"`
	}) (string, error) {
		return in.B, nil
	})
	blank := Tool("t", "d", func(_ context.Context, in struct {
		Unit string `json:"unit" fugueEnum:",cm"`
	}) (string, error) {
		return in.Unit, nil
	})
	leveled := Tool("t", "d", func(_ context.Context, in struct {
		Level defaulted `json:"level" fugueEnum:"low,high"`
	}) (string, error) {
		return string(in.Level), nil
	})
	relaxed := Tool("t", "d", func(_ context.Context, in struct {
		Level loose `json:"level" fugueEnum:"low,high"`
	}) (string, error) {
		return string(in.Level), nil
	})
	type embeds struct {
		Free string `json:"free,omitempty"`
		filter
	}
	pointer := Tool("t", "d", func(_ context.Context, in *embeds) (string, error) { return in.Op, nil })
	optional := Tool("t", "d", func(_ context.Context, in struct {
		*Sorting
		Mode string `json:"mode" fugueEnum:"a,b"`
	}) (string, error) {
		return in.Mode, nil
	})
	inner := Tool("t", "d", func(_ context.Context, in struct {
		Both both `json:"both"`
	}) (string, error) {
		return in.Both.Mode, nil
	})
	shadow := Tool("t", "d", func(_ context.Context, in struct {
		sorting
		Order string `json:"order" fugueEnum:"up,down"`
	}) (string, error) {
		return in.Order, nil
	})
	for _, tc := range []struct {
		tool       ToolDef
		args, want string
		isError    bool
	}{
		{own, `{"mode":"WRITE"}`, `"write"`, false},
		{own, `{"mode":""}`, `"read"`, false},
		{own, `{"mode":"DELETE"}`, `not "delete"`, true},
		{twins, `{"id":"free"}`, `"free"`, false},
		{blank, `{"unit":""}`, `""`, false},
		{blank, `{}`, `missing required arguments: unit`, true},
		{leveled, `{"level":""}`, `"low"`, false},
		{leveled, `{}`, `missing required arguments: level`, true},
		{relaxed, `{"level":""}`, `""`, false},
		{pointer, `{"op":"eq"}`, `"eq"`, false},
		{pointer, `{"op":"","free":"x"}`, `missing required arguments: op`, true},
		{pointer, `null`, `missing required arguments: op`, true},
		{optional, `{"mode":"a"}`, `"a"`, false},
		{inner, `{"both":{"mode":"read"}}`, `"read"`, false},
		{inner, `{"both":{"mode":"delete"}}`, `both.mode must be`, true},
		{shadow, `{"order":"up"}`, `"up"`, false},
		{shadow, `{"order":"asc"}`, `order must be one of "up", "down"`, true},
		{shadow, `{"order":"","ORDER":"up"}`, `arguments given more than once: order`, true},
	} {
		out, isError, err := tc.tool.Invoke(context.Background(), json.RawMessage(tc.args))
		if err != nil || isError != tc.isError || !strings.Contains(string(out), tc.want) {
			t.Errorf("%s: %s, isError %v, %v; want %s", tc.args, out, isError, err, tc.want)
		}
	}
}

// The schema tells the model which values are allowed, but nothing makes it
// obey. A function that switches on the value would fall through, or worse.
func TestTool_ValueOutsideEnumDoesNotRunTheTool(t *testing.T) {
	type in struct {
		sorting
		One     *filter           `json:"one"`
		Any     filters           `json:"any,omitempty"`
		Level   loose             `json:"level,omitempty" fugueEnum:"low,high"`
		Quoted  quoted            `json:"quoted,omitempty" fugueEnum:"a,b"`
		Span    span              `json:"span,omitempty"`
		Mode    string            `json:"mode" fugueEnum:"read,write"`
		Sort    *string           `json:"sort" fugueEnum:"asc,desc"`
		Filters []filter          `json:"filters,omitempty"`
		ByName  map[string]filter `json:"by_name,omitempty"`
		Free    string            `json:"free,omitempty"`

		Pointers []*filter           `json:"pointers,omitempty"`
		Lists    [][]filter          `json:"lists,omitempty"`
		Maps     []map[string]filter `json:"maps,omitempty"`
		Array    *[1]filter          `json:"array"`
		Arrays   [][1]filter         `json:"arrays,omitempty"`
	}
	runs := 0
	tool := Tool("t", "d", func(context.Context, in) (string, error) { runs++; return "ok", nil })
	for _, tc := range []struct{ args, want string }{
		{`{"mode":"read"}`, ""},
		{`{"mode":"write","sort":"asc","filters":[{"op":"eq"},{"op":"ne"}],"by_name":{"a":{"op":"eq"}},"free":"delete"}`, ""},
		{`{"mode":"read","sort":null,"filters":null,"by_name":null}`, ""},
		{`{"MODE":"read"}`, ""},
		{`{"mode":"delete"}`, `mode must be one of "read", "write", not "delete"`},
		{`{"mode":""}`, `missing required arguments: mode`},
		{`{"mode":"READ"}`, `mode must be`},
		{`{"mode":"read","order":"up"}`, `arguments: order must be one of "asc"`}, // embedded
		{`{"mode":"read","one":{"op":"like"},"one":{}}`, `given more than once: one`},
		{`{"mode":"read","filters":[{"op":null},{}],"one":{"op":""}}`, `missing required arguments: one.op, filters[0].op, filters[1].op`},
		// Types that decode themselves: what counts is what they make of it.
		{`{"mode":"read","level":"HIGH"}`, ""},
		{`{"mode":"read","level":"medium","quoted":"c","span":"weeks"}`, ""},
		{`{"mode":"read","any":{"op":"eq"}}`, ""},
		{`{"mode":"read","any":{"op":"like"}}`, `any[0].op must be`},
		{`{"Mode":"delete"}`, `mode must be`}, // encoding/json takes any case
		{`{"mode":"read","sort":"up"}`, `sort must be one of "asc", "desc", not "up"`},
		{`{"mode":"read","filters":[{"op":"eq"},{"op":"like"}]}`, `filters[1].op must be one of "eq", "ne", not "like"`},
		{`{"mode":"read","pointers":[{"op":"in"}]}`, `pointers[0].op must be`},
		{`{"mode":"read","lists":[[{"op":"in"}]]}`, `lists[0][0].op must be`},
		{`{"mode":"read","maps":[{"a":{"op":"in"}}]}`, `maps[0].a.op must be`},
		{`{"mode":"read","array":[{"op":"in"}]}`, `array[0].op must be`},
		{`{"mode":"read","arrays":[[{"op":"in"}]]}`, `arrays[0][0].op must be`},
		{`{"mode":"read","by_name":{"b":{"op":"in"},"a":{"op":"like"}}}`, `by_name.a.op must be one of "eq", "ne", not "like"; by_name.b.op must be`},
	} {
		runs = 0
		out, isError, err := tool.Invoke(context.Background(), json.RawMessage(tc.args))
		if err != nil {
			t.Fatal(err)
		}
		if ok := tc.want == ""; isError == ok || (runs == 1) != ok || !strings.Contains(string(out), tc.want) {
			t.Errorf("%s: ran %d times, isError %v, said %s; want %q", tc.args, runs, isError, out, tc.want)
		}
		if strings.Contains(string(out), "sorting") {
			t.Errorf("%s: said %s; the model does not know of the embedded struct", tc.args, out)
		}
	}
}

// A json.Number is a string in Go but usually a number in JSON.
func TestTool_EnumOfNumbers(t *testing.T) {
	type in struct {
		N json.Number `json:"n" fugueEnum:"1,2"`
	}
	tool := Tool("t", "d", func(_ context.Context, in in) (string, error) { return in.N.String(), nil })
	for args, wantErr := range map[string]bool{`{"n":1}`: false, `{"n":"2"}`: false, `{"n":3}`: true, `{"n":"3"}`: true} {
		if out, isError, _ := tool.Invoke(context.Background(), json.RawMessage(args)); isError != wantErr {
			t.Errorf("%s: isError = %v (%s), want %v", args, isError, out, wantErr)
		}
	}
}
