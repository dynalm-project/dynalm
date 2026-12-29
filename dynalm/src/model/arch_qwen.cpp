// Qwen family: Qwen2 / Qwen2.5 (QKV biases), Qwen3 (QK-norm), and their MoE
// variants Qwen2-MoE / Qwen1.5-MoE (shared expert with a sigmoid gate, raw
// top-k softmax weights) and Qwen3-MoE (renormalized top-k, no shared expert).
// Also runs DeepSeek-R1-Distill-Qwen and other qwen2-architecture GGUFs, and
// the text model of Qwen3-VL (qwen3vl / qwen3vlmoe: Qwen3 with interleaved
// M-RoPE and deepstack image rows, read by the GGUF loader).

#include <array>

#include "model/architectures.h"
#include "common/core.h"

namespace dynalm {
namespace {

class QwenArchitecture final : public ModelArchitecture {
 public:
  std::string_view name() const override { return "Qwen"; }

  std::span<const std::string_view> ids() const override {
    static constexpr std::array<std::string_view, 6> kIds = {"qwen2",    "qwen3",   "qwen2moe",
                                                             "qwen3moe", "qwen3vl", "qwen3vlmoe"};
    return kIds;
  }

  Status configure(ModelConfig& c, const TensorRegistry& w) const override {
    c.norm = NormType::kRmsNorm;
    c.activation = Activation::kSilu;
    c.mlp = MlpType::kGated;
    c.rope.style = RopeStyle::kHalfSplit;
    c.attn_qkv_bias = w.has(TensorRole::kAttnQBias, 0);  // Qwen2 yes, Qwen3 no
    c.attn_qk_norm = c.architecture == "qwen3" || c.architecture == "qwen3moe" || c.architecture == "qwen3vl" ||
                     c.architecture == "qwen3vlmoe";
    // Qwen2-MoE: norm_topk_prob = false
    c.moe.normalize_topk = c.architecture == "qwen3moe" || c.architecture == "qwen3vlmoe";
    c.tied_embeddings = !w.has(TensorRole::kOutput);
    // YaRN (e.g. DeepSeek-R1-0528-Qwen3-8B: factor 4 over 32768) runs on the
    // generic RoPE: the CPU kernel and the GPU graph both implement ggml's rope_yarn.
    return Status::Ok();
  }
};

}  // namespace

const ModelArchitecture& qwen_architecture() {
  static const QwenArchitecture a;
  return a;
}

}  // namespace dynalm
