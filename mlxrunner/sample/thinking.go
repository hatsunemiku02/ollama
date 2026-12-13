package sample

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// thinkingBudget belongs to one generation, never to the prompt or cached
// conversation. closed stays on the device so pipelined sampling need not
// synchronize each token with the host.
type thinkingBudget struct {
	limit, generated int
	closeToken       int32
	closing          []int32
	closed           *mlx.Array
}

func (s *Sampler) SetThinkingBudget(seqID, limit int, closeToken int32, closing []int32) {
	slot := s.mustSlot("SetThinkingBudget", seqID)
	s.clearThinking(slot)
	if limit < 0 {
		return
	}
	if len(closing) == 0 {
		panic("sample.Sampler.SetThinkingBudget: empty closing sequence")
	}
	slot.thinking = &thinkingBudget{
		limit: limit, closeToken: closeToken, closing: append([]int32(nil), closing...),
		closed: mlx.FromValue(0),
	}
	s.scope.Attach(slot.thinking.closed)
}

func (s *Sampler) clearThinking(slot *slotState) {
	if slot.thinking != nil {
		s.scope.Discard(slot.thinking.closed)
		slot.thinking = nil
	}
}

func (s *Sampler) advanceThinking(slot *slotState, token *mlx.Array) {
	b := slot.thinking
	if b.generated < b.limit {
		closed := token.Equal(mlx.FromValue(int(b.closeToken))).AsType(mlx.DTypeInt32).SumAxis(0, false)
		b.closed.Set(b.closed.Add(closed))
	}
	b.generated++
	if b.generated >= b.limit+len(b.closing) {
		// Finish the entire sequence, including separators after the close.
		// A natural close before the boundary bypasses the entire sequence.
		s.clearThinking(slot)
	}
}

// thinkingScores constrains the target distribution, including speculative
// verification. Each row sees only its draft prefix, so a natural close in
// that prefix before the boundary releases subsequent content rows. A draft
// that skips any forced token is rejected by ordinary acceptance/rollback.
func (s *Sampler) thinkingScores(slot *slotState, logits, drafts *mlx.Array) *mlx.Array {
	b := slot.thinking
	if b == nil {
		return logits
	}
	draftCount := 0
	if drafts != nil {
		draftCount = drafts.Dim(1)
	}
	if b.generated+draftCount < b.limit {
		return logits
	}
	rows, vocab := logits.Dim(0), logits.Dim(1)
	force := make([]*mlx.Array, rows)
	targets := make([]int32, rows)
	for i := range rows {
		prefix := max(0, draftCount-rows+1+i)
		offset := b.generated + prefix - b.limit
		if offset < 0 || offset >= len(b.closing) {
			force[i] = mlx.FromValue(false).Reshape(1, 1)
			continue
		}
		targets[i] = b.closing[offset]
		closed := b.closed
		// The marker inside the forced sequence is not a natural close:
		// trailing separators still have to reach the model and its cache.
		naturalPrefix := min(prefix, max(0, b.limit-b.generated))
		if naturalPrefix > 0 {
			matches := drafts.Slice(mlx.Slice(), mlx.Slice(0, naturalPrefix)).Equal(mlx.FromValue(int(b.closeToken)))
			closed = closed.Add(matches.AsType(mlx.DTypeInt32).SumAxis(1, false).Reshape())
		}
		force[i] = closed.Equal(mlx.FromValue(0)).Reshape(1, 1)
	}
	ids := mlx.Arange(0, float64(vocab), 1, mlx.DTypeInt32).Reshape(1, vocab)
	closing := mlx.Where(ids.Equal(mlx.FromValues(targets, rows, 1)), mlx.FromValue(float32(0)), mlx.FromValue(float32(math.Inf(-1))))
	return mlx.Where(mlx.Concatenate(force, 0), closing, logits)
}
