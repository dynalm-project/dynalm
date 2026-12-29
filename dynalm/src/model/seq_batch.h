#pragma once

// One sequence's slice of a batched forward pass. Shared by the scheduler, the
// execution planner and the model runtime.

#include <cstdint>
#include <span>

#include "model/media.h"
#include "tokenizer/tokenizer.h"
#include "common/core.h"

namespace dynalm {

// tokens[i] runs at position start_pos + i; K/V are written through
// `block_table`.
struct SeqBatch {
  std::span<const TokenId> tokens;
  int32_t start_pos = 0;
  std::span<const int32_t> block_table;
  bool want_logits = true;  // compute logits for this sequence's last token
  // With want_logits: logits for the last `logits_last` tokens (speculative
  // verification scores every drafted position in one pass).
  int32_t logits_last = 1;
  // Identifies the sequence across passes (non-zero; recurrent models keep
  // its DeltaNet state under it). 0: keyed by its first KV block instead.
  uint64_t seq_id = 0;
  // Recurrent models: also keep a copy of the state as it is after the
  // tokens before this position (start_pos < snapshot_at <= the pass's end),
  // taken inside the pass so the pass itself is unchanged; 0 = none. See
  // Transformer::save_recurrent_checkpoint.
  int32_t snapshot_at = 0;
  // Image rows of this sequence's prompt (they replace the token embeddings
  // at their positions, and set the M-RoPE positions); null = text only.
  const MediaInput* media = nullptr;
};

}  // namespace dynalm
