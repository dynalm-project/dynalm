#pragma once

// Model IR: a format- and family-independent description of a decoder-only
// transformer. The runtime, scheduler, KV cache and memory planner consume
// only this, never GGUF keys or HF config.json fields.
//
// Filled in two steps:
//   1. The format loader copies raw hyperparameters (sizes, eps, rope base).
//   2. The ModelArchitecture adapter sets family semantics (RoPE style, norm,
//      activation, biases, soft-capping) and validates the result.

#include <cstdint>
#include <string>
#include <vector>

#include "dynacore/base/status.h"
#include "dynacore/device/ops.h"
#include "dynacore/tensor/dtype.h"
#include "common/core.h"

namespace dynalm {

enum class MlpType : uint8_t {
  kGated,  // down(act(gate(x)) * up(x))   — SwiGLU / GeGLU
  kPlain,  // down(act(up(x)))
};

// How an embedding model collapses token hidden states [seq_len, hidden] into
// one vector. Matches GGUF `<arch>.pooling_type` (llama.cpp convention).
enum class PoolingType : uint8_t {
  kNone = 0,  // generative decoder (no pooling)
  kMean = 1,  // average across tokens
  kCls = 2,   // first token
  kLast = 3,  // last token
  kRank = 4,  // reranker: the classification head on the first token (last when causal)
};

struct MoeConfig {
  int32_t num_experts = 0;  // 0 = dense model
  int32_t experts_per_token = 0;
  int32_t num_shared_experts = 0;
  int64_t expert_intermediate_size = 0;
  int64_t shared_intermediate_size = 0;  // shared expert FFN width (Qwen2-MoE)
  // Gating: softmax over all experts, keep the top `experts_per_token`; if
  // set, renormalize the kept weights to sum to 1 (Mixtral, Qwen3-MoE,
  // Granite-MoE) — Qwen2-MoE keeps the raw softmax weights.
  bool normalize_topk = true;
  // DeepSeek-V3: sigmoid scores instead of softmax; the experts are picked by
  // score + a per-expert bias (exp_probs_b), weighted by the unbiased score.
  bool sigmoid_gating = false;
  float weights_scale = 1.0f;  // routed weights times this (routed_scaling_factor)
  int32_t dense_layers = 0;    // the first layers have a dense FFN (leading_dense_block_count)
  // Gemma 4 (26B-A4B): every layer runs its dense FFN (intermediate_size) and
  // the routed experts side by side and adds the two (Transformer::Layer::dual_ffn).
  bool dual_ffn = false;
};

// Multi-head latent attention (DeepSeek-V2/V3, Kimi). K and V come from a
// compressed latent of kv_lora_rank values per token plus one shared RoPE key
// of qk_rope_dim. DynaLM runs the absorbed form: the KV cache holds the latent
// and the RoPE key (num_kv_heads = 1, head_dim = qk_rope_dim + kv_lora_rank,
// head_dim_v = kv_lora_rank), each head's Q no-RoPE part is multiplied by its
// K up-projection before attention and its output by its V up-projection after.
struct MlaConfig {
  int32_t q_lora_rank = 0;   // 0: Q is one projection (V2-Lite)
  int32_t kv_lora_rank = 0;  // 0: not MLA
  int32_t qk_nope_dim = 0;   // per-head Q/K dims without RoPE
  int32_t qk_rope_dim = 0;   // per-head Q/K dims with RoPE (shared K)
  int32_t v_head_dim = 0;    // per-head V dims after the up-projection
  float yarn_log_mul = 0.0f; // rope.scaling.yarn_log_multiplier (llama.cpp's convention, already / 0.1)
  bool enabled() const { return kv_lora_rank > 0; }
};

// Gated DeltaNet linear attention (Qwen3-Next). A recurrent layer keeps, per
// sequence, the last conv_kernel - 1 inputs of a causal depthwise convolution
// over [Q | K | V] and one [head_dim x head_dim] state per V head, updated
// token by token (the delta rule); it has no KV cache rows. V head h reads
// K/Q head h / (v_heads / k_heads), or h % k_heads with `tiled_heads`.
struct DeltaNetConfig {
  int32_t conv_kernel = 0;  // ssm.conv_kernel; 0 = no recurrent layers
  int32_t head_dim = 0;     // ssm.state_size: per-head Q, K and V dims
  int32_t k_heads = 0;      // ssm.group_count
  int32_t v_heads = 0;      // ssm.time_step_rank
  std::vector<bool> recurrent;  // per layer: DeltaNet (else full attention)
  // qwen4exp differences from Qwen3-Next (all false there):
  bool tiled_heads = false;   // V head h reads K/Q head h % k_heads (ggml_repeat), not h / (v_heads / k_heads)
  bool ba_concat = false;     // beta|alpha is [all beta | all alpha], not per K head [beta | alpha]
  bool gate_sigmoid = false;  // the output gate is sigmoid(z), not silu(z)
  // NemoChonk's gated delta product: each token runs `householder` delta-rule
  // steps, with that many keys and values of value_head_dim (< head_dim) per head.
  int32_t householder = 0;  // 0 = one step (Gated DeltaNet)
  int32_t value_head_dim = 0;
  bool enabled() const { return conv_kernel > 0; }
  bool is_recurrent(int layer) const { return enabled() && recurrent[static_cast<size_t>(layer)]; }
  int64_t key_dim() const { return static_cast<int64_t>(head_dim) * k_heads; }
  int64_t value_dim() const {
    return static_cast<int64_t>(householder > 0 ? value_head_dim : head_dim) * v_heads;
  }
  // [Q | K | V]: one Q, then `householder` K and V per head for the delta product.
  int64_t conv_channels() const {
    return householder > 0 ? key_dim() + householder * (key_dim() + value_dim()) : 2 * key_dim() + value_dim();
  }
};

// LFM2/LFM3 short convolutions: a recurrent layer is in_proj to [b | c | x],
// a causal depthwise convolution of b * x over `l_cache` tokens (the last
// l_cache - 1 inputs kept per sequence), times c, then out_proj.
struct ShortConvConfig {
  int32_t l_cache = 0;      // shortconv.l_cache; 0 = none
  std::vector<bool> layers;  // per layer: short convolution (attention.head_count_kv[l] == 0)
  bool enabled() const { return l_cache > 0; }
  bool on(int layer) const { return enabled() && layers[static_cast<size_t>(layer)]; }
};

// Hyper-connections (qwen4exp): the residual is `streams` parallel copies of
// the hidden state. Before each block a mixer RMS-normalizes every stream,
// reads one input as a sigmoid-gated mean of the streams (the gates from a
// rank-`low_rank` projection) and gives one inject weight per stream; the
// block output is added to stream s times 2 * sigmoid(inject_s / streams).
// A last mixer (no inject) replaces the output norm.
struct HyperConnConfig {
  int32_t streams = 0;   // hyper_connection.count; 0 = a plain residual
  int32_t low_rank = 0;  // hyper_connection.low_rank
  bool enabled() const { return streams > 0; }
};

// Per-layer n-gram hash embeddings (qwen4exp PLE / engram). Before layer
// `layers[i]`, each token gathers num_heads() rows of head_dim from one shared
// table: for n = 2..ngram_size, the n-gram ending at the token (an EOS before
// it, or the sequence start, cuts it: the missing tokens read as EOS) is
// hashed as XOR_j token[-j] * layer_multipliers[j] (uint64), and head h of
// that n takes row hash % head_vocab_sizes[h] + head_offsets[h]. The rows feed
// a gated block with a causal depthwise convolution over the last
// (conv_kernel - 1) * ngram_size tokens (dilation ngram_size).
struct PleConfig {
  std::vector<int32_t> layers;  // ple.layers; empty = none
  int32_t ngram_size = 0;
  int32_t heads_per_ngram = 0;
  int32_t conv_kernel = 0;
  int32_t head_dim = 0;  // embedding_length_per_layer_input
  int64_t eos_token = -1, image_token = -1;
  std::vector<int64_t> layer_multipliers, head_offsets, head_vocab_sizes;
  bool enabled() const { return !layers.empty(); }
  int32_t num_heads() const { return (ngram_size - 1) * heads_per_ngram; }
  int32_t conv_history() const { return (conv_kernel - 1) * ngram_size; }
};

// Sparse attention (qwen4exp QSA, a lightning-indexer variant). In each layer
// with layers[l], the keys of a sequence are grouped in blocks of `kpool`
// tokens from its first token. A block's key is the mean of its tokens'
// indexer keys (k_proj, kept rounded to fp16), RMS-normed and rotated to the
// block's first position. A query scores each complete block before it as
// sum_h relu(q_h . key) / sqrt(head_dim), q from q_proj (per-head RMS norm,
// RoPE), and attends to the tokens of the top_k / kpool best blocks plus its
// own incomplete block. Up to top_k + kpool - 1 tokens that is every earlier
// token: dense causal attention.
struct QsaConfig {
  std::vector<bool> layers;  // compress_ratios[l] > 0
  int32_t heads = 0;         // attention.indexer.head_count
  int32_t head_dim = 0;      // attention.indexer.key_length
  int32_t top_k = 0;         // attention.indexer.top_k (tokens)
  int32_t kpool = 0;         // the compress ratio
  bool enabled() const { return kpool > 0; }
  bool on(int32_t l) const { return enabled() && l >= 0 && static_cast<size_t>(l) < layers.size() && layers[static_cast<size_t>(l)]; }
  int32_t top_blocks() const { return top_k / kpool; }
};

// NemoChonk (Mistral 5 Nano, GGUF arch "nemochonk"), as llama.cpp's graph:
// `streams` static hyper-connections (each block reads a weighted sum of the
// streams, RMS-normed; its output is written back through a fixed stream mix),
// a gated delta product on the recurrent layers (DeltaNetConfig::householder),
// NoPE multi-query attention with a lightning indexer that keeps the top_k
// best earlier tokens once a sequence is longer than top_k, clamped squared
// ReLU FFNs, and a latent mixture of experts (the routed experts run in a
// `latent`-wide space between a down and an up projection).
struct NemoChonkConfig {
  int32_t streams = 0;         // hyper_connection.count; 0 = not NemoChonk
  int64_t latent = 0;          // moe_latent_size
  float relu_clamp = 16.0f;    // relu2(x) = relu(c * tanh(x / c))^2
  float layer_norm_eps = 1e-6f;  // the indexer's LayerNorms
  float decay_min = 0.0f;      // ssm.decay_min: < 0 clamps the decay exponent to [decay_min, 0]
  std::vector<int64_t> ffn;      // per layer: dense FFN width (0 = none)
  std::vector<int64_t> ffn_exp;  // per layer: expert width (0 = no MoE)
  int32_t idx_heads = 0, idx_dim = 0, idx_top_k = 0;  // attention.indexer.*
  bool enabled() const { return streams > 0; }
  bool has_ffn(int l) const { return ffn[static_cast<size_t>(l)] > 0 || ffn_exp[static_cast<size_t>(l)] > 0; }
  bool is_moe(int l) const { return ffn_exp[static_cast<size_t>(l)] > 0; }
};

// Precision is tracked per concept, never conflated. Weight dtypes are per
// tensor (see TensorRegistry); these are the runtime-chosen compute types.
struct PrecisionConfig {
  DType activation = DType::kF32;
  DType accumulator = DType::kF32;
  DType kv_cache = DType::kF16;
};

struct ModelConfig {
  std::string architecture;  // canonical family id: "llama", "qwen2", "gemma2", ...
  std::string name;

  int64_t vocab_size = 0;
  int64_t hidden_size = 0;
  int64_t intermediate_size = 0;
  int32_t num_layers = 0;
  int32_t num_heads = 0;
  int32_t num_kv_heads = 0;
  int32_t head_dim = 0;         // per-head Q/K dim
  int32_t head_dim_v = 0;       // per-head V dim (usually == head_dim)
  int64_t context_length = 0;   // trained maximum

  NormType norm = NormType::kRmsNorm;
  float norm_eps = 1e-5f;
  Activation activation = Activation::kSilu;
  MlpType mlp = MlpType::kGated;
  RopeConfig rope;
  // Sliding-window layers use `rope_local` when set (Gemma 3: base 10k local,
  // 1M global).
  bool has_rope_local = false;
  RopeConfig rope_local;
  // Weight-layout fact set by the loader: Q/K rows within each head are
  // permuted so RoPE rotates adjacent pairs (the llama.cpp GGUF convention
  // for Llama). Original Hugging Face weights rotate the two halves.
  bool qk_rows_interleaved = false;

  bool attn_qkv_bias = false;     // Qwen2
  bool attn_output_bias = false;
  bool attn_qk_norm = false;      // Qwen3 / Gemma3: RMSNorm on per-head Q and K
  bool post_attn_norm = false;    // Gemma2/3 sandwich norms
  bool post_ffn_norm = false;
  bool post_norm = false;         // BERT/Nomic-BERT: LayerNorm after residual add (no pre-norm)
  bool token_embd_norm = false;   // BERT/Nomic-BERT: LayerNorm after token (+ type) embedding
  bool tied_embeddings = false;   // lm_head shares token embedding
  // Embedding models (e.g. gemma-embedding): non-causal attention and pooled
  // output instead of lm_head logits.
  bool causal_attention = true;
  PoolingType pooling = PoolingType::kNone;
  int64_t embedding_out_dim = 0;  // 0 = hidden_size; set when dense projection heads change dim
  // Rerankers (PoolingType::kRank, llama.cpp's LLAMA_POOLING_TYPE_RANK): the classifier gives
  // `cls_out_count` scores (`<arch>.classifier.output_labels`); the first is the relevance score.
  // Qwen3 rerankers give [yes, no] and take a softmax over them.
  int32_t cls_out_count = 1;
  bool cls_softmax = false;
  bool is_embedding() const { return pooling != PoolingType::kNone; }
  bool is_rerank() const { return pooling == PoolingType::kRank; }
  int64_t embedding_dim() const {
    if (is_rerank()) return cls_out_count;
    return embedding_out_dim > 0 ? embedding_out_dim : hidden_size;
  }
  // Qwen3-Next: the Q projection gives [Q | gate] per head; the attention
  // output is multiplied by sigmoid(gate) before the output projection.
  bool attn_output_gate = false;
  // LFM3: attn_gate projects the block input to one gate per head; each head's
  // attention output is multiplied by sigmoid(gate) before the output projection.
  bool attn_head_gate = false;

  float embedding_scale = 1.0f;       // Gemma: sqrt(hidden_size); Granite: embedding_multiplier
  float residual_scale = 1.0f;        // Granite: each block's output is scaled before the residual add
  float logit_scale = 1.0f;           // Granite: logits are divided by this
  float attn_logit_softcap = 0.0f;    // 0 = off (Gemma2)
  float final_logit_softcap = 0.0f;   // 0 = off (Gemma2)
  float attn_scale = 0.0f;            // 0 = 1/sqrt(head_dim)
  bool attn_prescale_q = false;       // AttentionParams::prescale_q (Gemma)

  // Sliding-window attention. `sliding_window` = 0 means full attention on all
  // layers; otherwise `sliding_layers[i]` says whether layer i uses the window.
  int32_t sliding_window = 0;
  std::vector<bool> sliding_layers;

  MoeConfig moe;
  MlaConfig mla;
  DeltaNetConfig delta_net;
  ShortConvConfig shortconv;
  HyperConnConfig hyper;
  PleConfig ple;
  QsaConfig qsa;
  NemoChonkConfig nemochonk;
  // Gemma 4. head_dim_local: the per-head Q/K/V size of the sliding-window
  // layers (0 = head_dim). layer_ffn: the FFN width of each layer (empty =
  // intermediate_size, which is then their maximum). Layers from
  // kv_shared_from on keep no KV of their own and read that of the last
  // earlier layer of the same kind (sliding or global; 0 = none). v_norm: V
  // is RMS-normalized without a weight. rope_freqs_global_only: the
  // rope_freqs factors (proportional RoPE) apply to the global layers only.
  // per_layer_input_dim: per-layer token embeddings of that width (0 = none).
  int32_t head_dim_local = 0;
  std::vector<int64_t> layer_ffn;
  int32_t kv_shared_from = 0;
  bool v_norm = false;
  bool rope_freqs_global_only = false;
  int32_t per_layer_input_dim = 0;
  // Per-layer KV head counts (EmbeddingGemma-2: head_count_kv per layer);
  // empty = num_kv_heads, which is then their maximum.
  std::vector<int32_t> layer_kv_heads;
  int32_t layer_num_kv_heads(int layer) const {
    return layer_kv_heads.empty() ? num_kv_heads : layer_kv_heads[static_cast<size_t>(layer)];
  }
  // Per-layer inputs from the embedding's projection only (EmbeddingGemma-2:
  // no per_layer_token_embd table; RMS norm of proj(x) / sqrt(hidden)).
  bool per_layer_input_no_table = false;
  int32_t layer_head_dim(int layer) const {
    return head_dim_local > 0 && layer_uses_sliding_window(layer) ? head_dim_local : head_dim;
  }
  int64_t layer_intermediate(int layer) const {
    return layer_ffn.empty() ? intermediate_size : layer_ffn[static_cast<size_t>(layer)];
  }
  // The layer whose KV layer `layer` reads: itself, or (KV sharing) the last
  // layer before kv_shared_from with the same attention kind.
  int32_t kv_source(int layer) const {
    if (kv_shared_from <= 0 || layer < kv_shared_from) return layer;
    for (int s = kv_shared_from - 1; s >= 0; --s) {
      if (layer_uses_sliding_window(s) == layer_uses_sliding_window(layer)) return s;
    }
    return layer;
  }
  // Qwen3-VL deepstack: an image row is (1 + deepstack_layers) * hidden_size
  // values; slice i + 1 is added to the residual after layer i (i <
  // deepstack_layers). Text rows have zeros there. 0 = none.
  int32_t deepstack_layers = 0;
  // Width of one input embedding row (image rows from a vision encoder).
  int64_t input_embedding_width() const { return (1 + static_cast<int64_t>(deepstack_layers)) * hidden_size; }
  // Multi-token prediction layers stored after the trunk (nextn_predict_layers):
  // blk.<num_layers ...> in the file, not run.
  int32_t nextn_layers = 0;

  // Recurrent layers (Gated DeltaNet or short convolutions) keep a per-sequence state instead of KV.
  bool has_recurrent() const { return delta_net.enabled() || shortconv.enabled(); }
  bool is_recurrent_layer(int layer) const { return delta_net.is_recurrent(layer) || shortconv.on(layer); }

  int32_t gqa_group() const { return num_kv_heads > 0 ? num_heads / num_kv_heads : 0; }
  const RopeConfig& layer_rope(int layer) const {
    return has_rope_local && layer_uses_sliding_window(layer) ? rope_local : rope;
  }
  bool layer_uses_sliding_window(int layer) const {
    return sliding_window > 0 &&
           (sliding_layers.empty() || sliding_layers[static_cast<size_t>(layer)]);
  }

  // Bytes of K+V per token across all layers at the given KV dtype.
  int64_t kv_bytes_per_token(DType kv) const;
  // Layers with a KV cache: all but the recurrent (DeltaNet, short convolution) ones. The KV
  // pool holds only these; layer l's KV index counts them up to l.
  int32_t kv_layers() const;

  // Structural consistency (positive sizes, head divisibility, rope dim fits).
  Status validate() const;
  // Upper bounds on the dimensions that size allocations (untrusted metadata); also part of validate().
  Status check_limits() const;
};

// Rough resident-memory estimate for serving `context_tokens` total KV tokens.
struct MemoryEstimate {
  int64_t weight_bytes = 0;
  int64_t kv_bytes = 0;
  int64_t activation_bytes = 0;  // per-step scratch (logits + largest intermediates)
  int64_t total() const { return weight_bytes + kv_bytes + activation_bytes; }
};
MemoryEstimate estimate_memory(const ModelConfig& c, int64_t weight_bytes, int64_t context_tokens,
                               DType kv_dtype, int64_t max_batch_tokens = 512);

std::string_view norm_type_name(NormType n);
std::string_view activation_name(Activation a);
std::string_view rope_style_name(RopeStyle r);
std::string_view pooling_type_name(PoolingType p);

}  // namespace dynalm
