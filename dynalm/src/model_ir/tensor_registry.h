#pragma once

// TensorRegistry: model weights addressed by semantic role, not file names.
//
// Format loaders translate their naming scheme ("blk.3.attn_q.weight" in GGUF,
// "model.layers.3.self_attn.q_proj.weight" in HF SafeTensors) into
// (TensorRole, layer). Adapters and the runtime look weights up by role.
// Lookups happen at model build time, never per token.

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "dynacore/base/function_ref.h"
#include "dynacore/base/status.h"
#include "dynacore/tensor/tensor.h"
#include "common/core.h"

namespace dynalm {

enum class TensorRole : uint8_t {
  // Global
  kTokenEmbedding,
  kOutputNorm,
  kOutputNormBias,
  kOutput,  // lm_head (absent when embeddings are tied)
  kRopeFreqs,  // precomputed per-dim RoPE frequency factors (Llama3; LongRoPE short factors)
  kRopeFreqsLong,  // LongRoPE factors for contexts beyond rope.original_context (Phi-3)
  kDense2Out,      // Sentence-Transformers 2_Dense projection (EmbeddingGemma)
  kDense3Out,      // Sentence-Transformers 3_Dense projection (EmbeddingGemma)
  kClsDense,       // reranker pooler dense [hidden, hidden] (cls.weight), tanh after it
  kClsDenseBias,
  kClsOut,         // reranker classifier [labels, hidden] (cls.output.weight)
  kClsOutBias,
  kTokenTypes,     // token type (segment) embeddings (BERT / Nomic-BERT)
  kPositionEmbedding,  // learned position embeddings (BERT / BGE)
  kTokenEmbdNorm,      // LayerNorm after token (+ type) embedding (BERT / Nomic-BERT)
  kTokenEmbdNormBias,
  // Hyper-connection output head (qwen4exp): replaces output_norm.
  kHcHeadNorm,         // [hc * hidden]: per-stream RMSNorm gammas, already (1 + w)
  kHcHeadDown,         // [low_rank, hc * hidden]
  kHcHeadUp,           // [hc * hidden, low_rank]
  kPerLayerTokenEmbd,  // [rows, ple head_dim]: the PLE (engram) n-gram table (qwen4exp); Gemma 4 per-layer token embeddings
  kHcHeadRead,         // [streams]: NemoChonk's stream weights of the output read
  kPerLayerModelProj,  // [layers * dim, hidden]: Gemma 4, the embedding's projection to every layer's input
  kPerLayerProjNorm,   // [dim]: its norm

  // Per layer: attention
  kAttnNorm,
  kAttnNormBias,
  kAttnQ,
  kAttnK,
  kAttnV,
  kAttnQkv,  // fused Q|K|V (Phi-3)
  kAttnQBias,
  kAttnKBias,
  kAttnVBias,
  kAttnQkvBias,
  kAttnOutput,
  kAttnOutputBias,
  kAttnQNorm,
  kAttnKNorm,
  kPostAttnNorm,
  kAttnOutputNorm,      // post-attention LayerNorm(x + attn_out) (BERT / Nomic-BERT)
  kAttnOutputNormBias,
  kLayerOutputNorm,     // post-FFN LayerNorm(x + ffn_out) (BERT / Nomic-BERT)
  kLayerOutputNormBias,

  // Per layer: MLP
  kFfnNorm,
  kFfnNormBias,
  kFfnGate,
  kFfnUp,
  kFfnGateUp,  // fused gate|up (Phi-3)
  kFfnDown,
  kFfnUpBias,
  kFfnDownBias,
  kFfnGateBias,
  kPostFfnNorm,

  // Per layer: MoE (Phase 25). Expert tensors are 3-D [experts, rows, cols].
  kFfnRouter,         // [experts, hidden]
  kFfnGateExperts,    // [experts, expert_ff, hidden]
  kFfnUpExperts,      // [experts, expert_ff, hidden]
  kFfnDownExperts,    // [experts, hidden, expert_ff]
  kFfnSharedRouter,   // [hidden]: sigmoid gate of the shared expert (Qwen2-MoE)
  kFfnGateShared,     // [shared_ff, hidden]
  kFfnUpShared,       // [shared_ff, hidden]
  kFfnDownShared,     // [hidden, shared_ff]

  // Per layer: multi-head latent attention (DeepSeek-V2/V3).
  kAttnQA,        // [q_lora, hidden]
  kAttnQANorm,    // [q_lora]
  kAttnQB,        // [heads * (nope + rope), q_lora]
  kAttnKvA,       // [kv_lora + rope, hidden]: latent | RoPE key
  kAttnKvANorm,   // [kv_lora]
  kAttnKvB,       // [heads * (nope + v), kv_lora]: K and V up-projections (older GGUFs)
  kAttnKB,        // [heads, kv_lora, nope]: K up-projections, transposed (newer GGUFs)
  kAttnVB,        // [heads, v, kv_lora]: V up-projections (newer GGUFs)
  kFfnExpertBias, // [experts]: selection bias (DeepSeek-V3 e_score_correction_bias)

  // Per layer: Gated DeltaNet (Qwen3-Next recurrent layers).
  kSsmIn,         // [per K head: q | k | v | z, hidden] (older GGUFs; newer: kAttnQkv + kAttnGate)
  kAttnGate,      // [value_dim, hidden]: z, the output gate
  kSsmConv1d,     // [conv_channels, conv_kernel]
  kSsmDtBias,     // [v_heads]
  kSsmA,          // [v_heads]: -exp(A_log)
  kSsmBetaAlpha,  // [per K head: beta | alpha, hidden]
  kSsmNorm,       // [head_dim]
  kSsmOut,        // [hidden, value_dim]

  // Per layer: qwen4exp. The converter writes some pairs of projections that
  // read the same input as one merged weight; older files keep them apart.
  kAttnQkvGate,      // [conv_channels + value_dim, hidden]: [Q | K | V] then z (merged attn_qkv + attn_gate)
  kSsmBeta,          // [v_heads, hidden]
  kSsmAlpha,         // [v_heads, hidden]
  kSsmBetaAlphaCat,  // [2 * v_heads, hidden]: all beta rows, then all alpha rows (merged ssm_beta + ssm_alpha)
  // Hyper-connection mixers before the token mixer (attn) and the FFN.
  kHcAttnNorm,        // [hc * hidden]: per-stream RMSNorm gammas, already (1 + w)
  kHcAttnDown,        // [low_rank, hc * hidden]
  kHcAttnUp,          // [hc * hidden, low_rank]
  kHcAttnInject,      // [hc, hc * hidden]
  kHcAttnDownInject,  // [low_rank + hc, hc * hidden]: down rows, then inject rows (merged)
  kHcFfnNorm,
  kHcFfnDown,
  kHcFfnUp,
  kHcFfnInject,
  kHcFfnDownInject,
  // Per-layer embeddings (PLE / engram) block; recognized, not run yet.
  kPleKey,        // [hc * hidden, ple heads * head_dim]
  kPleValue,      // [hidden, ple heads * head_dim]
  kPleNormKey,    // [hc * hidden]
  kPleNormQuery,  // [hc * hidden]
  kPleNormConv,   // [hc * hidden]
  kPleConv1d,     // [hc * hidden, ple conv_kernel]
  // Sparse attention indexer (qwen4exp QSA) of a full-attention layer.
  kIdxQProj,  // [indexer heads * indexer head_dim, hidden]
  kIdxKProj,  // [indexer head_dim, hidden]
  kIdxQNorm,  // [indexer head_dim]
  kIdxKNorm,  // [indexer head_dim]
  // NemoChonk: static hyper-connections (read / write [streams], mix
  // [streams, streams]), the latent MoE and the lightning indexer's extras.
  kHcAttnRead,
  kHcAttnWrite,
  kHcAttnMix,
  kHcFfnRead,
  kHcFfnWrite,
  kHcFfnMix,
  kHcMoeRead,       // the stream read of the router and latent input
  kFfnPreExpNorm,   // [hidden]: RMSNorm gamma of that read
  kFfnLatentDown,   // [latent, hidden]
  kFfnLatentUp,     // [hidden, latent]
  kFfnRoutedNorm,   // [latent]: RMSNorm gamma of the expert sum
  kIdxProj,         // [indexer heads, hidden]: per-head score weights
  kIdxQNormBias,    // [hidden]: LayerNorm bias (the indexer's q norm is on the block input)
  kIdxKNormBias,    // [indexer head_dim]
  // Gemma 4 per-layer token embeddings (ModelConfig::per_layer_input_dim),
  // per layer: the gate, projection and norm.
  kPerLayerInpGate,    // [dim, hidden]
  kPerLayerProj,       // [hidden, dim]
  kPerLayerPostNorm,   // [hidden]
  kLayerOutScale,      // [1]: the layer's output is multiplied by it (Gemma 4)
  // Gemma 4 MoE (26B-A4B): every layer runs a dense FFN and routed experts
  // side by side, each with its own norms.
  kFfnGateUpExperts,   // [experts, 2 * expert_ff, hidden]: gate | up, split at load
  kFfnDownExpScale,    // [experts]: per-expert scale of the down projection output
  kFfnRouterScale,     // [hidden]: router input scale (after an unweighted RMSNorm)
  kFfnPreNorm2,        // [hidden]: RMSNorm gamma of the expert input
  kPostFfnNorm1,       // [hidden]: RMSNorm gamma of the dense FFN output
  kPostFfnNorm2,       // [hidden]: RMSNorm gamma of the expert sum

  kCount,
};

std::string_view tensor_role_name(TensorRole r);
bool tensor_role_is_per_layer(TensorRole r);

class TensorRegistry {
 public:
  explicit TensorRegistry(int num_layers = 0);

  int num_layers() const { return num_layers_; }

  // Fails on duplicates or out-of-range layers. layer = -1 for global roles.
  Status add(TensorRole role, int layer, Tensor tensor);

  const Tensor* find(TensorRole role, int layer = -1) const;
  // Removes and returns a tensor (adapters use this to reinterpret roles,
  // e.g. a fused gate|up stored under the "up" name).
  std::optional<Tensor> take(TensorRole role, int layer = -1);
  Result<Tensor> get(TensorRole role, int layer = -1) const;  // kNotFound if absent
  bool has(TensorRole role, int layer = -1) const { return find(role, layer) != nullptr; }

  size_t size() const { return count_; }
  int64_t total_bytes() const;
  void for_each(FunctionRef<void(const Tensor&)> fn) const;

 private:
  static constexpr size_t kRoles = static_cast<size_t>(TensorRole::kCount);
  using Slots = std::array<std::optional<Tensor>, kRoles>;

  std::optional<Tensor>* slot(TensorRole role, int layer);
  const std::optional<Tensor>* slot(TensorRole role, int layer) const;

  int num_layers_;
  Slots global_;
  std::vector<Slots> layers_;
  size_t count_ = 0;
};

}  // namespace dynalm
