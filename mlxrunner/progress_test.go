package mlxrunner

import (
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

func TestPromptProgressIncludesCachedPrefix(t *testing.T) {
	req := &batchRequest{
		request: request{Tokens: make([]int32, 100), CompletionRequest: CompletionRequest{IncludeProgress: true}},
		session: &cacheSession{remaining: make([]int32, 40)},
		prefill: &prefillCursor{processed: 10},
	}
	scheduler := &batchScheduler{}
	scheduler.promptProgress(req, false)
	scheduler.promptProgress(req, true)
	if len(req.responses) != 2 || req.responses[0].Progress.Processed != 70 ||
		req.responses[0].Progress.Total != 100 || req.responses[1].Progress.Processed != 100 ||
		req.responses[1].Progress.Phase != "generating" {
		t.Fatalf("invalid prefix progress: %+v", req.responses)
	}
	req.request.IncludeProgress = false
	scheduler.promptProgress(req, false)
	if len(req.responses) != 2 {
		t.Fatal("progress emitted without opt-in")
	}
}

func TestClientCompletionProgress(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req CompletionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil || !req.IncludeProgress {
			t.Errorf("request lost progress option: %+v, %v", req, err)
		}
		enc := json.NewEncoder(w)
		_ = enc.Encode(CompletionResponse{Progress: &api.InferenceProgress{
			Phase: "reading_context", Processed: 512, Total: 1024,
		}})
		_ = enc.Encode(CompletionResponse{Content: "done", Done: true, PromptEvalCount: 1024, EvalCount: 1})
	}))
	defer server.Close()
	client := &Client{port: server.Listener.Addr().(*net.TCPAddr).Port, client: server.Client()}
	var replies []llm.CompletionResponse
	if err := client.Completion(t.Context(), llm.CompletionRequest{IncludeProgress: true},
		func(reply llm.CompletionResponse) { replies = append(replies, reply) }); err != nil {
		t.Fatal(err)
	}
	if len(replies) != 2 || replies[0].Progress == nil ||
		replies[0].Progress.Processed != 512 || replies[0].Content != "" ||
		!replies[1].Done || replies[1].PromptEvalCount != 1024 {
		t.Fatalf("invalid progress round trip: %+v", replies)
	}
}
