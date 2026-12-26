package fugue

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

// A stored conversation has to come back as it was, or an application cannot
// continue it after a restart. The text is spelled out because it is a file
// format: changing it breaks what users have stored.
func TestMessage_JSON(t *testing.T) {
	for _, tc := range []struct {
		name string
		msg  Message
		want string
	}{
		{"text and image",
			Message{Role: RoleUser, Content: []Part{Text{Text: "hi <b>"}, Image{MIMEType: "image/png", Data: []byte{1, 2}}, Image{URL: "https://x/y"}}},
			`{"role":"user","content":[{"type":"text","text":"hi \u003cb\u003e"},{"type":"image","mime_type":"image/png","data":"AQI="},{"type":"image","url":"https://x/y"}]}`},
		{"reasoning and tool call",
			Message{Role: RoleAssistant, Name: "tool_use", Content: []Part{Reasoning{Text: "hm"}}, ToolCalls: []ToolCall{{ID: "u", Name: "f", Arguments: json.RawMessage(`{"a":1}`)}, {ID: "v", Name: "g"}}},
			`{"role":"assistant","content":[{"type":"reasoning","text":"hm"}],"tool_calls":[{"id":"u","name":"f","arguments":{"a":1}},{"id":"v","name":"g"}],"name":"tool_use"}`},
		{"failed tool result",
			Message{Role: RoleTool, ToolCallID: "u", IsError: true, Content: []Part{Text{}}},
			`{"role":"tool","content":[{"type":"text"}],"tool_call_id":"u","is_error":true}`},
		{"no content", Message{Role: RoleSystem}, `{"role":"system"}`},
		{"unset", Message{}, `{}`}, // a struct may hold one that it has no use for
		{"image with both sources", Message{Role: RoleUser, Content: []Part{Image{MIMEType: "a/b", Data: []byte{1}, URL: "u"}}},
			`{"role":"user","content":[{"type":"image","mime_type":"a/b","data":"AQ==","url":"u"}]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := json.Marshal(tc.msg)
			if err != nil || string(got) != tc.want {
				t.Fatalf("Marshal = %s, %v\nwant %s", got, err, tc.want)
			}
			back := Message{Content: []Part{Text{Text: "replaced"}}}
			if tc.msg.Content == nil {
				back.Content = nil
			}
			if err := json.Unmarshal(got, &back); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(back, tc.msg) {
				t.Errorf("came back as %#v\nwant %#v", back, tc.msg)
			}
		})
	}
}

// Anything that would lose part of a conversation is an error, not a gap.
func TestMessage_JSONRefusesWhatItCannotRepresent(t *testing.T) {
	for data, want := range map[string]string{
		`{"role":"user","content":[{"type":"video","text":"x"}]}`: `"video"`,
		`{"role":"user","content":[{"text":"x"}]}`:                `""`,
		`{"role":"user","content":[null]}`:                        `""`,
		`{"role":"critic"}`:                                       `"critic"`,
		`{"Role":1,"Content":[{"Text":"old format"}]}`:            "fugue", // which error comes first depends on the Go version
	} {
		var m Message
		if err := json.Unmarshal([]byte(data), &m); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("Unmarshal(%s) = %v, want an error naming %s", data, err, want)
		}
	}
	for name, m := range map[string]Message{
		"unknown role":      {Role: RoleTool + 1},
		"nil part":          {Role: RoleUser, Content: []Part{nil}},
		"cut-off arguments": {Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "u", Arguments: json.RawMessage(`{"a`)}}},
	} {
		if b, err := json.Marshal(m); err == nil {
			t.Errorf("%s: Marshal = %s, want an error", name, b)
		}
	}
	if b, err := json.Marshal(Role(0)); err == nil {
		t.Errorf("Marshal(Role(0)) = %s, want an error", b)
	}
}

// A struct of the application's own around a Message must keep its other fields.
func TestMessage_JSONWhenEmbedded(t *testing.T) {
	type stored struct {
		Message
		At int `json:"at"`
	}
	want := stored{Message{Role: RoleUser, Content: []Part{Text{Text: "hi"}}}, 7}
	data, err := json.Marshal(want)
	if err != nil {
		t.Fatal(err)
	}
	var got stored
	if err := json.Unmarshal(data, &got); err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("%s came back as %+v, %v; want %+v", data, got, err, want)
	}
}
