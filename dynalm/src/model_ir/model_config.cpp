#include "model_ir/model_config.h"

#include <algorithm>
#include <string>
#include "common/core.h"

namespace dynalm {

int64_t ModelConfig::kv_bytes_per_token(DType kv) const {
  if (head_dim_local > 0 || kv_shared_from > 0 || !layer_kv_heads.empty()) {
    int64_t elems = 0;
    for (int l = 0; l < num_layers; ++l) {
      if (kv_source(l) == l && !is_recurrent_layer(l)) elems += 2 * static_cast<int64_t>(layer_num_kv_heads(l)) * layer_head_dim(l);
    }
    return elems * dtype_block_bytes(kv) / dtype_block_elems(kv);
  }
  const int64_t per_layer = static_cast<int64_t>(num_kv_heads) * (head_dim + head_dim_v);
  return per_layer * kv_layers() * dtype_block_bytes(kv) / dtype_block_elems(kv);
}

int32_t ModelConfig::kv_layers() const {
  if (!has_recurrent() && kv_shared_from <= 0) return num_layers;
  int32_t n = 0;
  for (int l = 0; l < num_layers; ++l) n += is_recurrent_layer(l) || kv_source(l) != l ? 0 : 1;
  return n;
}

Status ModelConfig::check_limits() const {
  auto bad = [](const std::string& m) { return InvalidArgument("model config: " + m); };
  // Upper bounds: these values come from untrusted model files and size the
  // runtime's allocations (per-layer state, scratch, KV), so implausible ones
  // are refused before anything is allocated (docs/security.md, S10). Each
  // bound is far above any published model.
  struct Limit {
    const char* name;
    int64_t value, max;
  };
  const Limit limits[] = {
      {"num_layers", num_layers, 1024},          {"hidden_size", hidden_size, int64_t{1} << 17},
      {"intermediate_size", intermediate_size, int64_t{1} << 19}, {"num_heads", num_heads, 1024},
      {"num_kv_heads", num_kv_heads, 1024},      {"head_dim", head_dim, 4096},
      {"head_dim_v", head_dim_v, 4096},          {"vocab_size", vocab_size, int64_t{1} << 24},
      {"context_length", context_length, int64_t{1} << 24}, {"num_experts", moe.num_experts, 4096},
      {"ssm.state_size", delta_net.head_dim, 1024}, {"ssm.group_count", delta_net.k_heads, 1024},
      {"ssm.time_step_rank", delta_net.v_heads, 1024}, {"ssm.conv_kernel", delta_net.conv_kernel, 16},
      {"shortconv.l_cache", shortconv.l_cache, 64},
      {"hyper_connection.count", hyper.streams, 64}, {"hyper_connection.low_rank", hyper.low_rank, int64_t{1} << 16},
  };
  for (const Limit& l : limits) {
    if (l.value > l.max) {
      return bad(std::string(l.name) + " " + std::to_string(l.value) + " exceeds the supported maximum " +
                 std::to_string(l.max));
    }
  }
  if (delta_net.enabled() &&
      (delta_net.head_dim <= 0 || delta_net.k_heads <= 0 || delta_net.v_heads % std::max(1, delta_net.k_heads) != 0 ||
       delta_net.recurrent.size() != static_cast<size_t>(num_layers))) {
    return bad("invalid DeltaNet dimensions");
  }
  if (shortconv.enabled() &&
      (shortconv.l_cache < 2 || delta_net.enabled() || shortconv.layers.size() != static_cast<size_t>(num_layers))) {
    return bad("invalid short convolution layers");
  }
  if (hyper.enabled() && (hyper.streams < 2 || hyper.low_rank <= 0)) return bad("invalid hyper-connection dimensions");
  if (delta_net.householder < 0 || delta_net.householder > 8 ||
      (delta_net.householder > 0 && (delta_net.value_head_dim <= 0 || delta_net.value_head_dim > delta_net.head_dim))) {
    return bad("invalid delta product dimensions");
  }
  if (nemochonk.enabled()) {
    const NemoChonkConfig& n = nemochonk;
    if (n.streams < 2 || n.streams > 64 || n.latent <= 0 || n.latent > (int64_t{1} << 17) ||
        n.ffn.size() != static_cast<size_t>(num_layers) || n.ffn_exp.size() != static_cast<size_t>(num_layers) ||
        n.idx_heads <= 0 || n.idx_heads > 1024 || n.idx_dim <= 0 || n.idx_dim > 4096 || n.idx_top_k <= 0) {
      return bad("invalid NemoChonk dimensions");
    }
    for (int l = 0; l < num_layers; ++l) {
      const int64_t f = n.ffn[static_cast<size_t>(l)], fe = n.ffn_exp[static_cast<size_t>(l)];
      if (f < 0 || fe < 0 || f > (int64_t{1} << 19) || fe > (int64_t{1} << 19) || (f > 0 && fe > 0)) {
        return bad("invalid NemoChonk FFN width in layer " + std::to_string(l));
      }
    }
  }
  return Status::Ok();
}

Status ModelConfig::validate() const {
  auto bad = [](const std::string& m) { return InvalidArgument("model config: " + m); };
  if (architecture.empty()) return bad("architecture not set");
  if (vocab_size <= 0) return bad("vocab_size must be > 0");
  if (hidden_size <= 0) return bad("hidden_size must be > 0");
  if (intermediate_size <= 0 && moe.num_experts == 0) return bad("intermediate_size must be > 0");
  if (num_layers <= 0) return bad("num_layers must be > 0");
  if (num_heads <= 0) return bad("num_heads must be > 0");
  if (num_kv_heads <= 0) return bad("num_kv_heads must be > 0");
  if (num_heads % num_kv_heads != 0) {
    return bad("num_heads (" + std::to_string(num_heads) + ") not divisible by num_kv_heads (" +
               std::to_string(num_kv_heads) + ")");
  }
  if (head_dim <= 0 || head_dim_v <= 0) return bad("head_dim must be > 0");
  if (rope.style != RopeStyle::kNone) {
    if (rope.dim <= 0 || rope.dim > head_dim || rope.dim % 2 != 0) {
      return bad("rope dim " + std::to_string(rope.dim) + " invalid for head_dim " +
                 std::to_string(head_dim));
    }
    if (rope.freq_base <= 0) return bad("rope freq_base must be > 0");
  }
  if (!(norm_eps > 0)) return bad("norm_eps must be > 0");
  if (context_length <= 0) return bad("context_length must be > 0");
  if (!sliding_layers.empty() && sliding_layers.size() != static_cast<size_t>(num_layers)) {
    return bad("sliding_layers size != num_layers");
  }
  if (moe.num_experts > 0 &&
      (moe.experts_per_token <= 0 || moe.experts_per_token > moe.num_experts)) {
    return bad("invalid MoE experts_per_token");
  }
  return check_limits();

}

MemoryEstimate estimate_memory(const ModelConfig& c, int64_t weight_bytes, int64_t context_tokens,
                               DType kv_dtype, int64_t max_batch_tokens) {
  MemoryEstimate m;
  m.weight_bytes = weight_bytes;
  m.kv_bytes = c.kv_bytes_per_token(kv_dtype) * context_tokens;
  // fp32 activations for one step: residual + attention/MLP intermediates for
  // the batch, plus logits for up to one row per sequence (bounded by batch).
  const int64_t widest = std::max<int64_t>(
      {c.hidden_size, c.intermediate_size * 2, static_cast<int64_t>(c.num_heads) * c.head_dim * 3});
  m.activation_bytes = max_batch_tokens * (c.hidden_size * 2 + widest) * 4 +
                       std::min<int64_t>(max_batch_tokens, 64) * c.vocab_size * 4;
  return m;
}

std::string_view norm_type_name(NormType n) {
  return n == NormType::kRmsNorm ? "rmsnorm" : "layernorm";
}

std::string_view activation_name(Activation a) {
  switch (a) {
    case Activation::kSilu: return "silu";
    case Activation::kGelu: return "gelu";
    case Activation::kGeluTanh: return "gelu_tanh";
  }
  return "?";
}

std::string_view rope_style_name(RopeStyle r) {
  switch (r) {
    case RopeStyle::kNone: return "none";
    case RopeStyle::kInterleaved: return "interleaved";
    case RopeStyle::kHalfSplit: return "half-split";
  }
  return "?";
}

std::string_view pooling_type_name(PoolingType p) {
  switch (p) {
    case PoolingType::kNone: return "none";
    case PoolingType::kMean: return "mean";
    case PoolingType::kCls: return "cls";
    case PoolingType::kLast: return "last";
    case PoolingType::kRank: return "rank";
  }
  return "?";
}

}  // namespace dynalm
