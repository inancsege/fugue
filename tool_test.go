package fugue

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"math/big"
	"slices"
	"strings"
	"testing"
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
		{"absent any JSON", `{"query":"x"}`, typed, "extra"},
		{"input that sets its own defaults", `{}`, ownDecoder, ""},
		{"pointer to such an input", `{}`, ownDecoderPtr, ""},
		{"names that differ in case only", `{"id":"x"}`, twins, "ID"},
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
		{inner, `{"both":{"mode":"read"}}`, `"read"`, false},
		{inner, `{"both":{"mode":"delete"}}`, `both.mode must be`, true},
		{shadow, `{"order":"up"}`, `"up"`, false},
		{shadow, `{"order":"asc"}`, `order must be one of "up", "down"`, true},
		{shadow, `{"order":"","ORDER":"up"}`, `"up"`, false}, // the last one counts
		{shadow, `{"order":"up","ORDER":""}`, `missing required arguments: order`, true},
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
		{`{"mode":"read","one":{"op":"like"},"one":{}}`, `one.op must be`},        // encoding/json merges these
		{`{"mode":"read","filters":[{"op":null},{}],"one":{"op":""}}`, ""},        // not given
		// Types that decode themselves: what counts is what they make of it.
		{`{"mode":"read","level":"HIGH"}`, ""},
		{`{"mode":"read","level":"medium","quoted":"c","span":"weeks"}`, ""},
		{`{"mode":"read","any":{"op":"eq"}}`, ""},
		{`{"mode":"read","any":{"op":"like"}}`, `any[0].op must be`},
		{`{"Mode":"delete"}`, `mode must be`}, // encoding/json takes any case
		{`{"mode":"read","sort":"up"}`, `sort must be one of "asc", "desc", not "up"`},
		{`{"mode":"read","filters":[{"op":"eq"},{"op":"like"}]}`, `filters[1].op must be one of "eq", "ne", not "like"`},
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
