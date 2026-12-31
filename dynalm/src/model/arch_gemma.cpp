// Gemma family: Gemma 1, Gemma 2, Gemma 3 and Gemma 4 (text).
//
// GGUF conversion already folds Gemma's (1 + weight) RMSNorm scaling into the
// stored norm weights, so the standard RMSNorm applies.

#include <array>
#include <cmath>
#include <string>

#include "model/architectures.h"
#include "common/core.h"

namespace dynalm {
namespace {

// Layer l is sliding-window unless it is the last of each group of `pattern`
// layers (Gemma 2: pattern 2 → even layers local; Gemma 3: 5 local, 1 global).
std::vector<bool> swa_pattern(int32_t num_layers, int32_t pattern) {
  std::vector<bool> v(static_cast<size_t>(num_layers));
  for (int32_t l = 0; l < num_layers; ++l) v[static_cast<size_t>(l)] = (l % pattern) < pattern - 1;
  return v;
}

class GemmaArchitecture final : public ModelArchitecture {
 public:
  std::string_view name() const override { return "Gemma"; }

  std::span<const std::string_view> ids() const override {
    static constexpr std::array<std::string_view, 6> kIds = {"gemma", "gemma2", "gemma3", "gemma4",
                                                             "gemma-embedding", "gemma-embedding2"};
    return kIds;
  }

  Status configure(ModelConfig& c, const TensorRegistry& w) const override {
    const bool g2 = c.architecture == "gemma2";
    const bool g_emb = c.architecture == "gemma-embedding";
    const bool g3 = c.architecture == "gemma3" || g_emb;
    c.norm = NormType::kRmsNorm;
    c.activation = Activation::kGeluTanh;
    c.mlp = MlpType::kGated;
    c.rope.style = RopeStyle::kHalfSplit;
    c.embedding_scale = std::sqrt(static_cast<float>(c.hidden_size));
    c.tied_embeddings = !w.has(TensorRole::kOutput);
    c.post_attn_norm = g2 || g3;
    c.post_ffn_norm = g2 || g3;
    c.attn_qk_norm = g3;

    // Query scaling: 1/sqrt(head_dim), except the 27B models which scale by
    // 1/sqrt(hidden / heads) (query_pre_attn_scalar in the HF config).
    const bool is_27b = (g2 && c.num_layers == 46) || (g3 && c.num_layers == 62);
    c.attn_scale = is_27b ? 1.0f / std::sqrt(static_cast<float>(c.hidden_size / c.num_heads))
                          : 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    // llama.cpp scales Q in its own op for Gemma 1-3 (Qcur = ggml_scale, then
    // attention with scale 1); ggml-cpu rounds differently otherwise.
    c.attn_prescale_q = true;

    if (g2) {
      if (c.sliding_window > 0) c.sliding_layers = swa_pattern(c.num_layers, 2);
      // Soft-caps come from metadata (attn 50, final 30 on released models).
    }
    if (g3) {
      if (c.sliding_window > 0) c.sliding_layers = swa_pattern(c.num_layers, 6);
      // Local layers: RoPE base 10k without scaling; global layers keep the
      // metadata base (1M) and any linear scaling.
      c.has_rope_local = true;
      c.rope_local = c.rope;
      c.rope_local.freq_base = 10000.0f;
      c.rope_local.scaling = RopeScaling::kNone;
      c.rope_local.scaling_factor = 1.0f;
      c.attn_logit_softcap = 0.0f;
      c.final_logit_softcap = 0.0f;
    }
    if (g_emb) {
      // EmbeddingGemma is a bidirectional Gemma-3 encoder with mean pooling
      // and optional Sentence-Transformers dense projection heads.
      c.causal_attention = false;
      if (c.pooling == PoolingType::kNone) c.pooling = PoolingType::kMean;
      c.tied_embeddings = true;
      const Tensor* d2 = w.find(TensorRole::kDense2Out);
      const Tensor* d3 = w.find(TensorRole::kDense3Out);
      if (d3 != nullptr && d2 == nullptr) {
        return InvalidArgument("gemma-embedding: dense_3_out requires dense_2_out");
      }
      if (d2 != nullptr) {
        if (d2->shape().rank() != 2 || d2->shape()[1] != c.hidden_size) {
          return InvalidArgument("gemma-embedding: dense_2_out has shape " + d2->shape().to_string() +
                                 ", expected [mid, " + std::to_string(c.hidden_size) + "]");
        }
        c.embedding_out_dim = d2->shape()[0];
        if (d3 != nullptr) {
          if (d3->shape().rank() != 2 || d3->shape()[1] != d2->shape()[0]) {
            return InvalidArgument("gemma-embedding: dense_3_out has shape " + d3->shape().to_string() +
                                   ", expected [out, " + std::to_string(d2->shape()[0]) + "]");
          }
          c.embedding_out_dim = d3->shape()[0];
        }
      }
    }
    const bool g_emb2 = c.architecture == "gemma-embedding2";
    if (c.architecture == "gemma4" || g_emb2) {
      // The loader set the sliding layers, the local RoPE, KV sharing and the
      // per-layer inputs. Attention scale 1 (no query pre-scaling), V
      // RMS-normed without a weight, rope_freqs (proportional RoPE) on the
      // global layers only; logit soft-cap from metadata.
      c.post_attn_norm = c.post_ffn_norm = true;
      c.attn_qk_norm = true;
      c.attn_scale = 1.0f;
      c.attn_prescale_q = false;
      c.v_norm = true;
      c.rope_freqs_global_only = true;
      c.attn_logit_softcap = 0.0f;
      // 26B-A4B: routed experts beside the dense FFN in every layer (softmax
      // over all experts, the top k renormalized, GELU-tanh experts).
      if (c.moe.num_experts > 0) {
        if (g_emb2) return Unsupported("gemma-embedding2 with experts");
        if (c.moe.sigmoid_gating || c.moe.dense_layers != 0 || c.moe.num_shared_experts != 0 ||
            c.moe.weights_scale != 1.0f) {
          return Unsupported("gemma4: expert routing other than softmax top-k");
        }
        c.moe.dual_ffn = true;
        c.moe.normalize_topk = true;
      }
      if (c.per_layer_input_dim > 0) {
        for (TensorRole r : {TensorRole::kPerLayerTokenEmbd, TensorRole::kPerLayerModelProj, TensorRole::kPerLayerProjNorm}) {
          if (g_emb2 && r == TensorRole::kPerLayerTokenEmbd) continue;
          if (!w.has(r, -1)) return InvalidArgument(c.architecture + ": missing " + std::string(tensor_role_name(r)));
        }
      }
    }
    if (g_emb2) {
      // EmbeddingGemma-2: a bidirectional Gemma 4 encoder with per-layer
      // inputs from the embedding's projection only, mean pooling, and
      // `output` projecting to the embedding width (applied after pooling:
      // the same, as it is linear). llama.cpp's symmetric window keeps
      // |query - key| <= n_swa / 2, i.e. DynaCore's |d| < n_swa / 2 + 1.
      c.causal_attention = false;
      if (c.pooling == PoolingType::kNone) c.pooling = PoolingType::kMean;
      c.per_layer_input_no_table = true;
      c.tied_embeddings = true;
      if (c.sliding_window > 0) c.sliding_window = c.sliding_window / 2 + 1;
      const Tensor* out = w.find(TensorRole::kOutput);
      if (out == nullptr || out->shape().rank() != 2 || out->shape()[1] != c.hidden_size) {
        return InvalidArgument("gemma-embedding2: output.weight must be [out, hidden]");
      }
      c.embedding_out_dim = out->shape()[0];
    }
    if (c.rope.scaling == RopeScaling::kYarn) return Unsupported("Gemma with YaRN RoPE scaling");
    return Status::Ok();
  }

  // EmbeddingGemma-2's `output` is its dense projection head. Gemma 4 MoE:
  // the merged expert gate|up [experts, 2 * ff, hidden] becomes the two
  // expert tensors (zero-copy views, gate first, as llama.cpp splits it).
  Status prepare_weights(const ModelConfig& c, TensorRegistry& w) const override {
    for (int l = 0; l < c.num_layers; ++l) {
      const Tensor* gu = w.find(TensorRole::kFfnGateUpExperts, l);
      if (gu == nullptr) continue;
      if (gu->shape().rank() != 3 || gu->shape()[1] % 2 != 0 || w.has(TensorRole::kFfnGateExperts, l) ||
          w.has(TensorRole::kFfnUpExperts, l)) {
        return InvalidArgument("layer " + std::to_string(l) + ": malformed ffn_gate_up_exps " + gu->shape().to_string());
      }
      const int64_t f = gu->shape()[1] / 2;
      ENGINE_ASSIGN_OR_RETURN(Tensor gate, gu->slice(1, 0, f));
      ENGINE_ASSIGN_OR_RETURN(Tensor up, gu->slice(1, f, f));
      w.take(TensorRole::kFfnGateUpExperts, l);
      ENGINE_RETURN_IF_ERROR(w.add(TensorRole::kFfnGateExperts, l, std::move(gate)));
      ENGINE_RETURN_IF_ERROR(w.add(TensorRole::kFfnUpExperts, l, std::move(up)));
    }
    if (c.architecture != "gemma-embedding2") return Status::Ok();
    auto out = w.take(TensorRole::kOutput);
    if (!out.has_value()) return InvalidArgument("gemma-embedding2: missing output.weight");
    return w.add(TensorRole::kDense2Out, -1, std::move(*out));
  }
};

}  // namespace

const ModelArchitecture& gemma_architecture() {
  static const GemmaArchitecture a;
  return a;
}

}  // namespace dynalm
