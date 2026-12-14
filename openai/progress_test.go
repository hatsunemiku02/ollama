package openai

import (
	"encoding/json"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestChatProgressOptIn(t *testing.T) {
	for _, stream := range []bool{false, true} {
		request, err := FromChatRequest(ChatCompletionRequest{
			Model: "test", Stream: stream, IncludeProgress: true,
			Messages: []Message{{Role: "user", Content: "hello"}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if request.IncludeProgress != stream {
			t.Fatalf("non-stream request enabled progress: %+v", request)
		}
	}
}

func TestChatProgressDoesNotBecomeAssistantDelta(t *testing.T) {
	progress := &api.InferenceProgress{Phase: "reading_context", Processed: 512, Total: 2048}
	chunks := ToStreamChunks("test", api.ChatResponse{Model: "test", Progress: progress}, true)
	if len(chunks) != 1 || len(chunks[0].Choices) != 0 || chunks[0].Progress != progress {
		t.Fatalf("progress contaminated assistant delta: %+v", chunks)
	}
	data, err := json.Marshal(chunks[0])
	if err != nil {
		t.Fatal(err)
	}
	var roundTrip ChatCompletionChunk
	if err := json.Unmarshal(data, &roundTrip); err != nil || roundTrip.Progress.Total != 2048 {
		t.Fatalf("lost serialized progress: %s, %v", data, err)
	}
}
