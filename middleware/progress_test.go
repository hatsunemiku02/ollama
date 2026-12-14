package middleware

import (
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/openai"
)

func TestChatProgressPreservesFirstRoleAndUsage(t *testing.T) {
	recorder := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(recorder)
	writer := &ChatWriter{
		stream: true, streamOptions: &openai.StreamOptions{IncludeUsage: true},
		id: "test", BaseWriter: BaseWriter{ResponseWriter: c.Writer},
	}
	for _, response := range []api.ChatResponse{
		{Progress: &api.InferenceProgress{Phase: "preparing_model"}},
		{Progress: &api.InferenceProgress{Phase: "reading_context", Processed: 4, Total: 8}},
		{Message: api.Message{Role: "assistant", Thinking: "think"}},
		{Message: api.Message{Role: "assistant", Content: "answer"}},
		{Done: true, DoneReason: "stop", Metrics: api.Metrics{PromptEvalCount: 8, EvalCount: 2}},
	} {
		data, err := json.Marshal(response)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := writer.Write(data); err != nil {
			t.Fatal(err)
		}
	}
	var progress, roles, usage int
	for _, frame := range strings.Split(recorder.Body.String(), "\n\n") {
		if !strings.HasPrefix(frame, "data: ") || frame == "data: [DONE]" {
			continue
		}
		var chunk openai.ChatCompletionChunk
		if err := json.Unmarshal([]byte(strings.TrimPrefix(frame, "data: ")), &chunk); err != nil {
			t.Fatal(err)
		}
		if chunk.Progress != nil {
			progress++
			if len(chunk.Choices) != 0 {
				t.Fatal("progress consumed the first assistant delta")
			}
		}
		for _, choice := range chunk.Choices {
			if choice.Delta.Role == "assistant" {
				roles++
			}
		}
		if chunk.Usage != nil {
			usage++
			if chunk.Usage.PromptTokens != 8 || chunk.Usage.CompletionTokens != 2 {
				t.Fatalf("wrong usage: %+v", chunk.Usage)
			}
		}
	}
	if progress != 2 || roles != 1 || usage != 1 || !strings.Contains(recorder.Body.String(), "data: [DONE]") {
		t.Fatalf("progress=%d roles=%d usage=%d output=%s", progress, roles, usage, recorder.Body)
	}
}

func TestChatProgressThenErrorRemainsSSE(t *testing.T) {
	recorder := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(recorder)
	writer := &ChatWriter{stream: true, id: "test", BaseWriter: BaseWriter{ResponseWriter: c.Writer}}
	for _, data := range []string{
		`{"progress":{"phase":"preparing_model"}}`,
		`{"error":"model unavailable"}`,
	} {
		if _, err := writer.Write([]byte(data)); err != nil {
			t.Fatal(err)
		}
		writer.Flush()
	}
	if !strings.Contains(recorder.Body.String(), "model unavailable") ||
		!strings.Contains(recorder.Body.String(), "data: [DONE]") {
		t.Fatalf("invalid stream error: %s", recorder.Body)
	}
}
