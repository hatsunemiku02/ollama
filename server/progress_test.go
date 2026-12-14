package server

import (
	"encoding/json"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
)

func TestWriteChatProgressOptIn(t *testing.T) {
	for _, tc := range []struct {
		name    string
		enabled bool
		stream  bool
		want    bool
	}{
		{"stream opt-in", true, true, true},
		{"non-stream", true, false, false},
		{"default", false, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			recorder := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(recorder)
			writeChatProgress(c, api.ChatRequest{Model: "test", Stream: &tc.stream,
				IncludeProgress: tc.enabled}, "preparing_model")
			if (recorder.Body.Len() > 0) != tc.want {
				t.Fatalf("unexpected opt-in behavior: %s", recorder.Body)
			}
			if tc.want {
				var reply api.ChatResponse
				if err := json.Unmarshal(recorder.Body.Bytes(), &reply); err != nil ||
					reply.Progress == nil || reply.Progress.Phase != "preparing_model" || reply.Done {
					t.Fatalf("invalid progress frame: %s, %v", recorder.Body, err)
				}
			}
		})
	}
}
