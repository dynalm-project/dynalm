#include "model_ir/tensor_registry.h"

#include <utility>
#include "common/core.h"

namespace dynalm {

std::string_view tensor_role_name(TensorRole r) {
  static constexpr std::string_view kNames[] = {
      "token_embedding", "output_norm", "output_norm_bias", "output", "rope_freqs", "rope_freqs_long",
      "dense_2_out", "dense_3_out", "cls_dense", "cls_dense_bias", "cls_out", "cls_out_bias",
      "token_types", "position_embedding", "token_embd_norm", "token_embd_norm_bias",
      "hc_head_norm", "hc_head_down", "hc_head_up", "per_layer_token_embd", "hc_head_read",
      "per_layer_model_proj", "per_layer_proj_norm",
      "attn_norm", "attn_norm_bias", "attn_q", "attn_k", "attn_v", "attn_qkv",
      "attn_q_bias", "attn_k_bias", "attn_v_bias", "attn_qkv_bias", "attn_output",
      "attn_output_bias", "attn_q_norm", "attn_k_norm", "post_attn_norm",
      "attn_output_norm", "attn_output_norm_bias", "layer_output_norm", "layer_output_norm_bias",
      "ffn_norm", "ffn_norm_bias", "ffn_gate", "ffn_up", "ffn_gate_up", "ffn_down",
      "ffn_up_bias", "ffn_down_bias", "ffn_gate_bias", "post_ffn_norm",
      "ffn_router", "ffn_gate_experts", "ffn_up_experts", "ffn_down_experts",
      "ffn_shared_router", "ffn_gate_shared", "ffn_up_shared", "ffn_down_shared",
      "attn_q_a", "attn_q_a_norm", "attn_q_b", "attn_kv_a", "attn_kv_a_norm", "attn_kv_b", "attn_k_b", "attn_v_b",
      "ffn_expert_bias",
      "ssm_in", "attn_gate", "ssm_conv1d", "ssm_dt_bias", "ssm_a", "ssm_beta_alpha", "ssm_norm", "ssm_out",
      "attn_qkv_gate", "ssm_beta", "ssm_alpha", "ssm_beta_alpha_cat",
      "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject", "hc_attn_down_inject",
      "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject", "hc_ffn_down_inject",
      "ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d",
      "indexer_q_proj", "indexer_k_proj", "indexer_q_norm", "indexer_k_norm",
      "hc_attn_read", "hc_attn_write", "hc_attn_mix", "hc_ffn_read", "hc_ffn_write", "hc_ffn_mix", "hc_moe_read",
      "ffn_pre_exp_norm", "ffn_latent_down", "ffn_latent_up", "ffn_routed_norm",
      "indexer_proj", "indexer_q_norm_bias", "indexer_k_norm_bias",
      "per_layer_inp_gate", "per_layer_proj", "per_layer_post_norm",
      "layer_out_scale",
      "ffn_gate_up_experts", "ffn_down_exp_scale", "ffn_router_scale", "ffn_pre_norm_2", "post_ffn_norm_1",
      "post_ffn_norm_2",
  };
  static_assert(std::size(kNames) == static_cast<size_t>(TensorRole::kCount));
  return kNames[static_cast<size_t>(r)];
}

bool tensor_role_is_per_layer(TensorRole r) {
  return static_cast<int>(r) >= static_cast<int>(TensorRole::kAttnNorm);
}

TensorRegistry::TensorRegistry(int num_layers)
    : num_layers_(num_layers), layers_(static_cast<size_t>(num_layers)) {}

std::optional<Tensor>* TensorRegistry::slot(TensorRole role, int layer) {
  return const_cast<std::optional<Tensor>*>(std::as_const(*this).slot(role, layer));
}

const std::optional<Tensor>* TensorRegistry::slot(TensorRole role, int layer) const {
  const auto idx = static_cast<size_t>(role);
  if (idx >= kRoles) return nullptr;
  if (!tensor_role_is_per_layer(role)) return layer == -1 ? &global_[idx] : nullptr;
  if (layer < 0 || layer >= num_layers_) return nullptr;
  return &layers_[static_cast<size_t>(layer)][idx];
}

Status TensorRegistry::add(TensorRole role, int layer, Tensor tensor) {
  std::optional<Tensor>* s = slot(role, layer);
  if (!s) {
    return InvalidArgument("tensor role " + std::string(tensor_role_name(role)) + " with layer " +
                           std::to_string(layer) + " is out of range");
  }
  if (s->has_value()) {
    return Status(StatusCode::kAlreadyExists, "duplicate tensor for role " +
                                                  std::string(tensor_role_name(role)) + " layer " +
                                                  std::to_string(layer));
  }
  *s = std::move(tensor);
  ++count_;
  return Status::Ok();
}

const Tensor* TensorRegistry::find(TensorRole role, int layer) const {
  const std::optional<Tensor>* s = slot(role, layer);
  return (s && s->has_value()) ? &**s : nullptr;
}

std::optional<Tensor> TensorRegistry::take(TensorRole role, int layer) {
  std::optional<Tensor>* s = slot(role, layer);
  if (!s || !s->has_value()) return std::nullopt;
  std::optional<Tensor> out = std::move(*s);
  s->reset();
  --count_;
  return out;
}

Result<Tensor> TensorRegistry::get(TensorRole role, int layer) const {
  if (const Tensor* t = find(role, layer)) return *t;
  std::string where = layer >= 0 ? " (layer " + std::to_string(layer) + ")" : "";
  return NotFound("missing tensor: " + std::string(tensor_role_name(role)) + where);
}

void TensorRegistry::for_each(FunctionRef<void(const Tensor&)> fn) const {
  for (const auto& s : global_) {
    if (s) fn(*s);
  }
  for (const auto& l : layers_) {
    for (const auto& s : l) {
      if (s) fn(*s);
    }
  }
}

int64_t TensorRegistry::total_bytes() const {
  int64_t total = 0;
  auto add_slots = [&](const Slots& slots) {
    for (const auto& s : slots) {
      if (s) total += s->view().span_bytes();
    }
  };
  add_slots(global_);
  for (const auto& l : layers_) add_slots(l);
  return total;
}

}  // namespace dynalm
