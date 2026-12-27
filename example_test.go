package fugue_test

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/inancsege/fugue"
)

// say stands in for a model: it answers with a fixed text.
func say(text string) fugue.Agent {
	return fugue.AgentFunc(func(context.Context, []fugue.Message) ([]fugue.Message, error) {
		return []fugue.Message{{Role: fugue.RoleAssistant, Content: []fugue.Part{fugue.Text{Text: text}}}}, nil
	})
}

func ask(text string) []fugue.Message {
	return []fugue.Message{{Role: fugue.RoleUser, Content: []fugue.Part{fugue.Text{Text: text}}}}
}

func show(messages []fugue.Message) {
	for _, m := range messages {
		fmt.Printf("%s: %v\n", m.Role, m.Content[0].(fugue.Text).Text)
	}
}

// Each agent sees the input and what the agents before it said. Like any agent,
// Sequential returns only what is new: append it to the input to go on.
func ExampleSequential() {
	out, err := fugue.Sequential(say("1. Measure. 2. Cut."), say("Done.")).Invoke(context.Background(), ask("Build a shelf"))
	if err != nil {
		panic(err)
	}
	show(out)
	// Output:
	// assistant: 1. Measure. 2. Cut.
	// assistant: Done.
}

// Parallel returns only what its agents said, in the order they were given.
func ExampleParallel() {
	out, err := fugue.Parallel(say("Oak"), say("Pine")).Invoke(context.Background(), ask("Which wood?"))
	if err != nil {
		panic(err)
	}
	show(out)
	// Output:
	// assistant: Oak
	// assistant: Pine
}

func ExampleRouter() {
	decide := func(_ context.Context, in []fugue.Message) (string, error) {
		if strings.Contains(in[0].Content[0].(fugue.Text).Text, "+") {
			return "math", nil
		}
		return "chat", nil
	}
	router := fugue.Router(decide, map[string]fugue.Agent{"math": say("4"), "chat": say("Hello!")})

	out, err := router.Invoke(context.Background(), ask("2+2"))
	if err != nil {
		panic(err)
	}
	show(out)
	// Output:
	// assistant: 4
}

// A tool's schema comes from its input struct. Calls that break it are answered
// with an error the model can read, and the function does not run.
func ExampleTool() {
	type In struct {
		City string `json:"city" fugue:"city name"`
		Unit string `json:"unit,omitempty" fugueEnum:"C,F"`
	}
	weather := fugue.Tool("weather", "Current temperature", func(_ context.Context, in In) (string, error) {
		return "21 in " + in.City, nil
	})
	fmt.Println(string(weather.Schema()))

	for _, args := range []string{`{"city":"Izmir"}`, `{"unit":"C"}`, `{"city":"Izmir","unit":"K"}`} {
		out, isError, _ := weather.Invoke(context.Background(), json.RawMessage(args))
		fmt.Println(isError, string(out))
	}
	// Output:
	// {"type":"object","properties":{"city":{"description":"city name","type":"string"},"unit":{"enum":["C","F"],"type":"string"}},"required":["city"]}
	// false "21 in Izmir"
	// true missing required arguments: city
	// true invalid arguments: unit must be one of "C", "F", not "K"
}

// A conversation can be stored as JSON and continued later.
func ExampleMessage() {
	stored, err := json.Marshal(ask("Remember the number 7"))
	if err != nil {
		panic(err)
	}
	fmt.Println(string(stored))

	var conversation []fugue.Message
	if err := json.Unmarshal(stored, &conversation); err != nil {
		panic(err)
	}
	show(conversation)
	// Output:
	// [{"role":"user","content":[{"type":"text","text":"Remember the number 7"}]}]
	// user: Remember the number 7
}
