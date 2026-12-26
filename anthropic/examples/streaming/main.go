// Command streaming prints Claude's answer as it arrives, with a tool call in
// the middle. Set ANTHROPIC_API_KEY and run:
//
//	go run ./examples/streaming
//
// From the anthropic/ directory. The last line reports how many pieces the text
// came in and when the first one arrived.
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"strings"
	"time"

	"github.com/inancsege/fugue"
	"github.com/inancsege/fugue/anthropic"
)

type WeatherIn struct {
	City string `json:"city" fugue:"city name"`
}
type WeatherOut struct {
	TempF       int    `json:"temp_f"`
	Description string `json:"description"`
}

func weather(_ context.Context, in WeatherIn) (WeatherOut, error) {
	fmt.Printf("\n[get_weather runs for %q]\n", in.City)
	return WeatherOut{TempF: 72, Description: "sunny"}, nil
}

// replyText joins the text of the model's messages.
func replyText(msgs []fugue.Message) string {
	var b strings.Builder
	for _, m := range msgs {
		if m.Role != fugue.RoleAssistant {
			continue
		}
		for _, p := range m.Content {
			if t, ok := p.(fugue.Text); ok && t.Text != "" {
				if b.Len() > 0 {
					b.WriteString("\n")
				}
				b.WriteString(t.Text)
			}
		}
	}
	return b.String()
}

func main() {
	if os.Getenv("ANTHROPIC_API_KEY") == "" {
		log.Fatal("ANTHROPIC_API_KEY is not set")
	}

	agent := anthropic.New("claude-sonnet-4-6",
		anthropic.WithSystemPrompt("Say in one short sentence what you will look up, then use the weather tool, then answer in about five sentences of plain text."),
		anthropic.WithTools(fugue.Tool("get_weather", "Get the current weather for a city.", weather)),
		anthropic.WithMaxSteps(4),
	)

	start := time.Now()
	var printed string
	var pieces int
	var first time.Duration
	for ev, err := range agent.Stream(context.Background(), []fugue.Message{{
		Role:    fugue.RoleUser,
		Content: []fugue.Part{fugue.Text{Text: "What's the weather in NYC, and what should I pack for a weekend there?"}},
	}}) {
		if err != nil {
			fmt.Println() // end the line that the text stopped in
			log.Fatalf("Stream: %v", err)
		}
		// Delta holds the whole reply so far, so print only what is new.
		text := replyText(ev.Delta)
		if added := strings.TrimPrefix(text, printed); added != "" {
			if pieces == 0 {
				first = time.Since(start)
			}
			pieces++
			fmt.Print(added)
			printed = text
		}
		if ev.Done {
			fmt.Printf("\n\n(%d pieces, first after %v, done after %v)\n",
				pieces, first.Round(time.Millisecond), time.Since(start).Round(time.Millisecond))
			// A reply that hit the token limit, for one, is not an error.
			if stop := ev.Delta[len(ev.Delta)-1].Name; stop != "end_turn" && stop != "stop_sequence" {
				log.Fatalf("the reply is incomplete: %s", stop)
			}
		}
	}
}
