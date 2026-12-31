#include "loader/gguf/gguf_model.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <string>
#include "common/core.h"

namespace dynalm::gguf {
namespace {

// Reads `<arch>.<suffix>` as an integer; rejects per-layer arrays, which the
// engine does not support yet (e.g. variable head counts per layer).
Result<int64_t> arch_int(const GgufFile& f, const std::string& arch, std::string_view suffix) {
  const std::string key = arch + "." + std::string(suffix);
  if (const Value* v = f.find(key); v && v->type == ValueType::kArray) {
    return Unsupported("per-layer '" + key + "' is not supported");
  }
  return f.get_int(key);
}

// Optional integer: default if missing, error if present but malformed.
Result<int64_t> arch_int_or(const GgufFile& f, const std::string& arch, std::string_view suffix,
                            int64_t fallback) {
  auto r = arch_int(f, arch, suffix);
  if (!r.ok() && r.status().code() == StatusCode::kNotFound) return fallback;
  return r;
}

Result<double> arch_float_or(const GgufFile& f, const std::string& arch, std::string_view suffix,
                             double fallback) {
  auto r = f.get_float(arch + "." + std::string(suffix));
  if (!r.ok() && r.status().code() == StatusCode::kNotFound) return fallback;
  return r;
}

// Optional integer array: empty if missing, error if present but not integers.
Result<std::vector<int64_t>> arch_ints_or_empty(const GgufFile& f, const std::string& arch, std::string_view suffix) {
  auto a = f.get_array(arch + "." + std::string(suffix));
  if (!a.ok()) {
    if (a.status().code() == StatusCode::kNotFound) return std::vector<int64_t>{};
    return a.status();
  }
  return GgufFile::array_ints(*a);
}

// qwen4exp: hyper-connections, PLE metadata (stored, not run yet) and the
// multi-token prediction layers after the trunk.
Status read_qwen4exp(const GgufFile& f, const std::string& arch, ModelConfig& c) {
  ENGINE_ASSIGN_OR_RETURN(int64_t nextn, arch_int_or(f, arch, "nextn_predict_layers", 0));
  if (nextn < 0 || nextn >= c.num_layers) return Corrupt("qwen4exp: invalid nextn_predict_layers");
  c.nextn_layers = static_cast<int32_t>(nextn);
  c.num_layers -= c.nextn_layers;

  ENGINE_ASSIGN_OR_RETURN(int64_t hc, arch_int_or(f, arch, "hyper_connection.count", 0));
  ENGINE_ASSIGN_OR_RETURN(int64_t hc_rank, arch_int_or(f, arch, "hyper_connection.low_rank", 0));
  if (hc <= 1 || hc > 64 || hc_rank <= 0 || hc_rank > (int64_t{1} << 16)) {
    return Corrupt("qwen4exp: hyper_connection.count must be > 1 and low_rank > 0");
  }
  c.hyper.streams = static_cast<int32_t>(hc);
  c.hyper.low_rank = static_cast<int32_t>(hc_rank);

  // Text positions are (p, p, p, 0): interleaved M-RoPE is NeoX RoPE when every
  // rotary pair falls in a t / h / w section (ggml's imrope sector rule).
  ENGINE_ASSIGN_OR_RETURN(std::vector<int64_t> sec, arch_ints_or_empty(f, arch, "rope.dimension_sections"));
  if (!sec.empty()) {
    sec.resize(std::max<size_t>(sec.size(), 4), 0);
    int64_t total = 0;
    for (size_t i = 0; i < 4; ++i) {
      if (sec[i] < 0) return Corrupt("qwen4exp: negative rope.dimension_sections");
      total += sec[i];
    }
    for (int64_t j = 0; total > 0 && j < c.rope.dim / 2; ++j) {
      const int64_t s = j % total;
      const bool text = (s % 3 == 0 && s < 3 * sec[0]) || (s % 3 == 1 && s < 3 * sec[1]) || (s % 3 == 2 && s < 3 * sec[2]);
      if (!text) return Unsupported("qwen4exp: rope.dimension_sections with a fourth (vision) section");
    }
    // Image rows (vision input) take distinct (t, h, w) positions: interleaved M-RoPE.
    for (size_t i = 0; total > 0 && i < 4; ++i) c.rope.mrope_sections[i] = static_cast<int32_t>(sec[i]);
    c.rope.mrope_interleaved = total > 0;
  }

  ENGINE_ASSIGN_OR_RETURN(std::vector<int64_t> ple_layers, arch_ints_or_empty(f, arch, "ple.layers"));
  PleConfig& p = c.ple;
  for (int64_t l : ple_layers) {
    if (l < 0 || l >= c.num_layers) return Corrupt("qwen4exp: PLE layer " + std::to_string(l) + " is out of range");
    p.layers.push_back(static_cast<int32_t>(l));
  }
  if (p.enabled()) {
    ENGINE_ASSIGN_OR_RETURN(int64_t ngram, arch_int(f, arch, "ple.ngram_size"));
    ENGINE_ASSIGN_OR_RETURN(int64_t per_ngram, arch_int(f, arch, "ple.heads_per_ngram"));
    ENGINE_ASSIGN_OR_RETURN(int64_t kernel, arch_int(f, arch, "ple.conv_kernel"));
    ENGINE_ASSIGN_OR_RETURN(int64_t head_dim, arch_int(f, arch, "embedding_length_per_layer_input"));
    ENGINE_ASSIGN_OR_RETURN(p.eos_token, arch_int(f, arch, "ple.eos_token_id"));
    ENGINE_ASSIGN_OR_RETURN(p.image_token, arch_int_or(f, arch, "ple.image_token_id", p.eos_token));
    ENGINE_ASSIGN_OR_RETURN(p.layer_multipliers, arch_ints_or_empty(f, arch, "ple.layer_multipliers"));
    ENGINE_ASSIGN_OR_RETURN(p.head_offsets, arch_ints_or_empty(f, arch, "ple.head_offsets"));
    ENGINE_ASSIGN_OR_RETURN(p.head_vocab_sizes, arch_ints_or_empty(f, arch, "ple.head_vocab_sizes"));
    if (ngram < 2 || ngram > 16 || per_ngram <= 0 || per_ngram > 256 || kernel <= 0 || kernel > 16 || head_dim <= 0 ||
        head_dim > 4096) {
      return Corrupt("qwen4exp: invalid ple.* hyperparameters");
    }
    const auto heads = static_cast<size_t>((ngram - 1) * per_ngram);
    if (p.layer_multipliers.size() < static_cast<size_t>(ngram) || p.head_offsets.size() < heads ||
        p.head_vocab_sizes.size() < heads) {
      return Corrupt("qwen4exp: ple.* arrays are shorter than the n-gram heads");
    }
    p.ngram_size = static_cast<int32_t>(ngram);
    p.heads_per_ngram = static_cast<int32_t>(per_ngram);
    p.conv_kernel = static_cast<int32_t>(kernel);
    p.head_dim = static_cast<int32_t>(head_dim);
  }

  // Sparse attention (QSA): one compress ratio for all its layers.
  ENGINE_ASSIGN_OR_RETURN(int64_t ix_heads, arch_int_or(f, arch, "attention.indexer.head_count", 0));
  if (ix_heads > 0) {
    QsaConfig& q = c.qsa;
    ENGINE_ASSIGN_OR_RETURN(int64_t ix_dim, arch_int(f, arch, "attention.indexer.key_length"));
    ENGINE_ASSIGN_OR_RETURN(int64_t top_k, arch_int(f, arch, "attention.indexer.top_k"));
    ENGINE_ASSIGN_OR_RETURN(std::vector<int64_t> ratios, arch_ints_or_empty(f, arch, "attention.compress_ratios"));
    if (ix_heads > 256 || ix_dim <= 0 || ix_dim > 4096 || ix_dim % 2 != 0 || top_k <= 0 || top_k > (int64_t{1} << 30)) {
      return Corrupt("qwen4exp: invalid attention.indexer.* hyperparameters");
    }
    int64_t kpool = 0;
    q.layers.assign(static_cast<size_t>(c.num_layers), false);
    for (int32_t l = 0; l < c.num_layers && static_cast<size_t>(l) < ratios.size(); ++l) {
      const int64_t r = ratios[static_cast<size_t>(l)];
      if (r <= 0) continue;
      if (kpool != 0 && r != kpool) return Corrupt("qwen4exp: the sparse attention layers must share one compress ratio");
      kpool = r;
      q.layers[static_cast<size_t>(l)] = true;
    }
    if (kpool == 1 || kpool > 64 || (kpool > 0 && top_k % kpool != 0)) {
      return Corrupt("qwen4exp: the compress ratio must be above 1 and divide attention.indexer.top_k");
    }
    q.heads = static_cast<int32_t>(ix_heads);
    q.head_dim = static_cast<int32_t>(ix_dim);
    q.top_k = static_cast<int32_t>(top_k);
    q.kpool = static_cast<int32_t>(kpool);
    if (kpool == 0) q = QsaConfig{};
  }
  return Status::Ok();
}

// NemoChonk: per-layer head_count_kv (1 on attention layers, 0 on recurrent
// ones), feed_forward_length (dense FFN) and expert_feed_forward_length (MoE),
// static hyper-connections, the gated delta product and the indexer. The
// values llama.cpp fixes in code (and checks) are checked here too.
Status read_nemochonk(const GgufFile& f, const std::string& arch, ModelConfig& c) {
  ENGINE_ASSIGN_OR_RETURN(int64_t nextn, arch_int_or(f, arch, "nextn_predict_layers", 0));
  if (nextn < 0 || nextn > 1 || nextn >= c.num_layers) return Corrupt("nemochonk: invalid nextn_predict_layers");
  c.nextn_layers = static_cast<int32_t>(nextn);
  c.num_layers -= c.nextn_layers;
  const auto n = static_cast<size_t>(c.num_layers);
  auto per_layer = [&](std::string_view key, std::vector<int64_t>& out) -> Status {
    const std::string full = arch + "." + std::string(key);
    if (const Value* v = f.find(full); v != nullptr && v->type != ValueType::kArray) {
      ENGINE_ASSIGN_OR_RETURN(int64_t one, f.get_int(full));
      out.assign(n, one);
      return Status::Ok();
    }
    ENGINE_ASSIGN_OR_RETURN(out, arch_ints_or_empty(f, arch, key));
    if (out.size() < n) return Corrupt("nemochonk: " + full + " has fewer entries than layers");
    out.resize(n);
    return Status::Ok();
  };
  std::vector<int64_t> kv, ffn, ffn_exp;
  ENGINE_RETURN_IF_ERROR(per_layer("attention.head_count_kv", kv));
  ENGINE_RETURN_IF_ERROR(per_layer("feed_forward_length", ffn));
  ENGINE_RETURN_IF_ERROR(per_layer("expert_feed_forward_length", ffn_exp));
  NemoChonkConfig& nc = c.nemochonk;
  DeltaNetConfig& d = c.delta_net;
  d.recurrent.assign(n, false);
  for (size_t l = 0; l < n; ++l) {
    if (kv[l] != 0 && kv[l] != 1) return Corrupt("nemochonk: head_count_kv must be 0 or 1 per layer");
    d.recurrent[l] = kv[l] == 0;
  }
  nc.ffn = ffn;
  nc.ffn_exp = ffn_exp;
  c.num_kv_heads = 1;
  c.intermediate_size = std::max<int64_t>(1, *std::max_element(ffn.begin(), ffn.end()));
  c.moe.expert_intermediate_size = *std::max_element(ffn_exp.begin(), ffn_exp.end());
  c.moe.shared_intermediate_size = c.moe.expert_intermediate_size;

  ENGINE_ASSIGN_OR_RETURN(int64_t hc, arch_int(f, arch, "hyper_connection.count"));
  ENGINE_ASSIGN_OR_RETURN(nc.latent, arch_int(f, arch, "moe_latent_size"));
  ENGINE_ASSIGN_OR_RETURN(int64_t conv_k, arch_int(f, arch, "ssm.conv_kernel"));
  ENGINE_ASSIGN_OR_RETURN(int64_t state, arch_int(f, arch, "ssm.state_size"));
  ENGINE_ASSIGN_OR_RETURN(int64_t groups, arch_int(f, arch, "ssm.group_count"));
  ENGINE_ASSIGN_OR_RETURN(int64_t dt_rank, arch_int(f, arch, "ssm.time_step_rank"));
  ENGINE_ASSIGN_OR_RETURN(int64_t inner, arch_int(f, arch, "ssm.inner_size"));
  ENGINE_ASSIGN_OR_RETURN(double decay_min, arch_float_or(f, arch, "ssm.decay_min", 0.0));
  ENGINE_ASSIGN_OR_RETURN(int64_t ix_heads, arch_int(f, arch, "attention.indexer.head_count"));
  ENGINE_ASSIGN_OR_RETURN(int64_t ix_dim, arch_int(f, arch, "attention.indexer.key_length"));
  ENGINE_ASSIGN_OR_RETURN(int64_t top_k, arch_int(f, arch, "attention.indexer.top_k"));
  ENGINE_ASSIGN_OR_RETURN(double ln_eps, arch_float_or(f, arch, "attention.layer_norm_epsilon", 1e-6));
  ENGINE_ASSIGN_OR_RETURN(std::string_view bias_space, f.get_string(arch + ".router_bias_space"));
  // llama.cpp refuses anything else (llama_model_nemochonk::load_arch_hparams).
  if (state != 128 || dt_rank != groups || groups <= 0 || groups > 256 || inner != 64 * groups || conv_k != 4 ||
      hc != 3 || c.moe.num_shared_experts != 1 || !c.moe.sigmoid_gating || top_k <= 0 || ix_heads <= 0 ||
      ix_heads > 256 || ix_dim <= 0 || ix_dim > 4096 || nc.latent <= 0) {
    return Unsupported("nemochonk: unsupported configuration");
  }
  if (bias_space != "score") return Unsupported("nemochonk: router_bias_space '" + std::string(bias_space) + "'");
  nc.streams = static_cast<int32_t>(hc);
  nc.layer_norm_eps = static_cast<float>(ln_eps);
  nc.decay_min = static_cast<float>(decay_min);
  nc.idx_heads = static_cast<int32_t>(ix_heads);
  nc.idx_dim = static_cast<int32_t>(ix_dim);
  nc.idx_top_k = static_cast<int32_t>(top_k);
  d.conv_kernel = static_cast<int32_t>(conv_k);
  d.head_dim = static_cast<int32_t>(state);
  d.k_heads = static_cast<int32_t>(groups);
  d.v_heads = static_cast<int32_t>(groups);
  d.householder = 3;
  d.value_head_dim = static_cast<int32_t>(inner / groups);
  d.tiled_heads = true;  // one K/Q head per V head
  return Status::Ok();
}

}  // namespace

Result<ModelConfig> read_model_config(const GgufFile& f) {
  ModelConfig c;
  ENGINE_ASSIGN_OR_RETURN(std::string_view arch_sv, f.get_string("general.architecture"));
  const std::string arch(arch_sv);
  c.architecture = arch;
  // llama.cpp's converter permutes Llama-derived Q/K rows for interleaved RoPE.
  c.qk_rows_interleaved = arch == "llama" || arch == "granite" || arch == "granitemoe";
  if (auto name = f.get_string("general.name"); name.ok()) c.name = std::string(*name);

  ENGINE_ASSIGN_OR_RETURN(int64_t hidden, arch_int(f, arch, "embedding_length"));
  ENGINE_ASSIGN_OR_RETURN(int64_t layers, arch_int(f, arch, "block_count"));
  ENGINE_ASSIGN_OR_RETURN(int64_t heads, arch_int(f, arch, "attention.head_count"));
  // NemoChonk keeps these per layer (read_nemochonk).
  const bool nemochonk = arch == "nemochonk";
  // head_count_kv: one value, or one per layer (EmbeddingGemma-2; LFM2/LFM3,
  // where 0 marks a short convolution layer, which has no KV).
  // feed_forward_length: one value, or one per layer (Gemma 4 E2B / E4B).
  int64_t kv_heads = nemochonk ? 1 : heads;
  int64_t ffn = 0;
  std::vector<int64_t> layer_kv;
  std::vector<int64_t> layer_ffn;
  if (!nemochonk) {
    if (const Value* v = f.find(arch + ".attention.head_count_kv"); v != nullptr && v->type == ValueType::kArray) {
      ENGINE_ASSIGN_OR_RETURN(layer_kv, arch_ints_or_empty(f, arch, "attention.head_count_kv"));
      if (static_cast<int64_t>(layer_kv.size()) != layers) return Corrupt("head_count_kv: one value per layer expected");
      kv_heads = 0;
      for (int64_t x : layer_kv) {
        if (x < 0 || (x > 0 && heads % x != 0)) return Corrupt("head_count_kv: values must divide head_count");
        kv_heads = std::max(kv_heads, x);
      }
      if (kv_heads == 0) return Corrupt("head_count_kv: every layer is 0");
    } else {
      ENGINE_ASSIGN_OR_RETURN(kv_heads, arch_int_or(f, arch, "attention.head_count_kv", heads));
    }
    if (const Value* v = f.find(arch + ".feed_forward_length"); v != nullptr && v->type == ValueType::kArray) {
      ENGINE_ASSIGN_OR_RETURN(layer_ffn, arch_ints_or_empty(f, arch, "feed_forward_length"));
      if (static_cast<int64_t>(layer_ffn.size()) != layers) return Corrupt("feed_forward_length: one value per layer expected");
      for (int64_t x : layer_ffn) {
        if (x <= 0) return Corrupt("feed_forward_length: values must be > 0");
        ffn = std::max(ffn, x);
      }
    } else {
      ENGINE_ASSIGN_OR_RETURN(ffn, arch_int_or(f, arch, "feed_forward_length", 0));
    }
  }
  ENGINE_ASSIGN_OR_RETURN(int64_t ctx, arch_int_or(f, arch, "context_length", 2048));
  if (heads <= 0) return Corrupt("attention.head_count must be > 0");
  // Without attention.key_length the head size defaults to hidden / heads. Some
  // older conversions (early Mistral-Nemo files: hidden 5120, 32 heads, head size
  // 128) omit the key although that default is wrong, so take it from the rows of
  // blk.0.attn_q when they do not match.
  int64_t default_head_dim = hidden / heads;
  if (const TensorInfo* q = f.find_tensor("blk.0.attn_q.weight");
      q != nullptr && q->shape.rank() == 2 && q->shape[0] % heads == 0) {
    default_head_dim = q->shape[0] / heads;
  }
  ENGINE_ASSIGN_OR_RETURN(int64_t head_dim, arch_int_or(f, arch, "attention.key_length", default_head_dim));
  ENGINE_ASSIGN_OR_RETURN(int64_t head_dim_v, arch_int_or(f, arch, "attention.value_length", head_dim));

  c.hidden_size = hidden;
  c.num_layers = static_cast<int32_t>(layers);
  c.num_heads = static_cast<int32_t>(heads);
  c.num_kv_heads = static_cast<int32_t>(kv_heads);
  c.intermediate_size = ffn;
  c.layer_ffn = std::move(layer_ffn);
  // Short convolution layers (0) have no KV: the attention layers then share num_kv_heads.
  if (std::find(layer_kv.begin(), layer_kv.end(), 0) == layer_kv.end()) {
    c.layer_kv_heads.assign(layer_kv.begin(), layer_kv.end());
  } else {
    for (int64_t x : layer_kv) {
      if (x != 0 && x != kv_heads) return Unsupported("head_count_kv: short convolution layers with varying KV heads");
    }
  }
  c.context_length = ctx;
  c.head_dim = static_cast<int32_t>(head_dim);
  c.head_dim_v = static_cast<int32_t>(head_dim_v);

  // Norm epsilon: RMSNorm and LayerNorm models use different keys.
  if (auto e = f.get_float(arch + ".attention.layer_norm_rms_epsilon"); e.ok()) {
    c.norm = NormType::kRmsNorm;
    c.norm_eps = static_cast<float>(*e);
  } else if (auto e2 = f.get_float(arch + ".attention.layer_norm_epsilon"); e2.ok()) {
    c.norm = NormType::kLayerNorm;
    c.norm_eps = static_cast<float>(*e2);
  }

  // Vocab size: explicit key, else the tokenizer vocab, else the embedding rows.
  if (auto v = arch_int(f, arch, "vocab_size"); v.ok()) {
    c.vocab_size = *v;
  } else if (auto toks = f.get_array("tokenizer.ggml.tokens"); toks.ok()) {
    c.vocab_size = static_cast<int64_t>(toks->count);
  } else if (const TensorInfo* emb = f.find_tensor("token_embd.weight")) {
    c.vocab_size = emb->shape[0];
  }

  // RoPE (style is chosen by the adapter).
  ENGINE_ASSIGN_OR_RETURN(int64_t rope_dim, arch_int_or(f, arch, "rope.dimension_count", head_dim));
  // The same old conversions write rope.dimension_count = hidden / heads; RoPE
  // never rotates more than one head.
  rope_dim = std::min(rope_dim, head_dim);
  ENGINE_ASSIGN_OR_RETURN(double base, arch_float_or(f, arch, "rope.freq_base", 10000.0));
  c.rope.dim = static_cast<int32_t>(rope_dim);
  c.rope.freq_base = static_cast<float>(base);
  if (auto st = f.get_string(arch + ".rope.scaling.type"); st.ok()) {
    if (*st == "linear") c.rope.scaling = RopeScaling::kLinear;
    else if (*st == "yarn") c.rope.scaling = RopeScaling::kYarn;
    else if (*st != "none") return Unsupported("rope scaling type '" + std::string(*st) + "'");
  }
  ENGINE_ASSIGN_OR_RETURN(double sf, arch_float_or(f, arch, "rope.scaling.factor", 1.0));
  c.rope.scaling_factor = static_cast<float>(sf);
  // Older files express linear scaling only as rope.scale_linear.
  if (auto lin = f.get_float(arch + ".rope.scale_linear"); lin.ok() && *lin != 1.0) {
    c.rope.scaling = RopeScaling::kLinear;
    c.rope.scaling_factor = static_cast<float>(*lin);
  }
  ENGINE_ASSIGN_OR_RETURN(c.rope.original_context,
                          arch_int_or(f, arch, "rope.scaling.original_context_length", 0));

  ENGINE_ASSIGN_OR_RETURN(int64_t window, arch_int_or(f, arch, "attention.sliding_window", 0));
  c.sliding_window = static_cast<int32_t>(window);
  // An explicit per-layer pattern (true: sliding window), and its RoPE base.
  ENGINE_ASSIGN_OR_RETURN(std::vector<int64_t> swa_pattern, arch_ints_or_empty(f, arch, "attention.sliding_window_pattern"));
  if (window > 0 && !swa_pattern.empty()) {
    if (swa_pattern.size() < static_cast<size_t>(c.num_layers)) return Corrupt("attention.sliding_window_pattern is too short");
    c.sliding_layers.assign(static_cast<size_t>(c.num_layers), false);
    for (int32_t l = 0; l < c.num_layers; ++l) c.sliding_layers[static_cast<size_t>(l)] = swa_pattern[static_cast<size_t>(l)] != 0;
  }
  if (auto swa_base = f.get_float(arch + ".rope.freq_base_swa"); swa_base.ok() && window > 0) {
    c.has_rope_local = true;
    c.rope_local = c.rope;
    c.rope_local.freq_base = static_cast<float>(*swa_base);
  }
  ENGINE_ASSIGN_OR_RETURN(double attn_cap, arch_float_or(f, arch, "attn_logit_softcapping", 0.0));
  ENGINE_ASSIGN_OR_RETURN(double final_cap, arch_float_or(f, arch, "final_logit_softcapping", 0.0));
  c.attn_logit_softcap = static_cast<float>(attn_cap);
  c.final_logit_softcap = static_cast<float>(final_cap);

  ENGINE_ASSIGN_OR_RETURN(int64_t n_exp, arch_int_or(f, arch, "expert_count", 0));
  ENGINE_ASSIGN_OR_RETURN(int64_t n_used, arch_int_or(f, arch, "expert_used_count", 0));
  ENGINE_ASSIGN_OR_RETURN(int64_t n_shared, arch_int_or(f, arch, "expert_shared_count", 0));
  int64_t exp_ffn = 0;
  if (!nemochonk) {
    ENGINE_ASSIGN_OR_RETURN(exp_ffn, arch_int_or(f, arch, "expert_feed_forward_length", 0));
  }
  ENGINE_ASSIGN_OR_RETURN(int64_t shared_ffn, arch_int_or(f, arch, "expert_shared_feed_forward_length", 0));
  c.moe.num_experts = static_cast<int32_t>(n_exp);
  c.moe.experts_per_token = static_cast<int32_t>(n_used);
  c.moe.num_shared_experts = static_cast<int32_t>(n_shared);
  // Mixtral / Granite-MoE store the expert width as feed_forward_length.
  c.moe.expert_intermediate_size = exp_ffn > 0 ? exp_ffn : (n_exp > 0 ? ffn : 0);
  c.moe.shared_intermediate_size = shared_ffn;
  if (auto norm = f.get_bool(arch + ".expert_weights_norm"); norm.ok()) {
    c.moe.normalize_topk = *norm;
  } else if (arch == "deepseek2") {
    c.moe.normalize_topk = false;  // llama.cpp's default: DeepSeek-V2 GGUFs omit the key and do not normalize
  }
  ENGINE_ASSIGN_OR_RETURN(double w_scale, arch_float_or(f, arch, "expert_weights_scale", 1.0));
  c.moe.weights_scale = w_scale > 0 ? static_cast<float>(w_scale) : 1.0f;
  ENGINE_ASSIGN_OR_RETURN(int64_t gating, arch_int_or(f, arch, "expert_gating_func", 1));  // 1 softmax, 2 sigmoid
  if (gating != 1 && gating != 2) return Unsupported("expert gating function " + std::to_string(gating));
  c.moe.sigmoid_gating = gating == 2;
  ENGINE_ASSIGN_OR_RETURN(int64_t dense_lead, arch_int_or(f, arch, "leading_dense_block_count", 0));
  c.moe.dense_layers = static_cast<int32_t>(dense_lead);
  if (auto groups = arch_int_or(f, arch, "expert_group_count", 0); groups.ok() && *groups > 1) {
    return Unsupported("group-limited expert routing (expert_group_count " + std::to_string(*groups) + ")");
  }

  // Multi-head latent attention (DeepSeek-V2/V3). key_length / value_length are
  // the per-head dims before absorption unless the *_mla keys say otherwise.
  ENGINE_ASSIGN_OR_RETURN(int64_t kv_lora, arch_int_or(f, arch, "attention.kv_lora_rank", 0));
  if (kv_lora > 0) {
    ENGINE_ASSIGN_OR_RETURN(int64_t q_lora, arch_int_or(f, arch, "attention.q_lora_rank", 0));
    ENGINE_ASSIGN_OR_RETURN(int64_t k_mla, arch_int_or(f, arch, "attention.key_length_mla", head_dim));
    ENGINE_ASSIGN_OR_RETURN(int64_t v_mla, arch_int_or(f, arch, "attention.value_length_mla", head_dim_v));
    ENGINE_ASSIGN_OR_RETURN(double log_mul, arch_float_or(f, arch, "rope.scaling.yarn_log_multiplier", 0.0));
    c.mla.kv_lora_rank = static_cast<int32_t>(kv_lora);
    c.mla.q_lora_rank = static_cast<int32_t>(q_lora);
    c.mla.qk_rope_dim = static_cast<int32_t>(rope_dim);
    c.mla.qk_nope_dim = static_cast<int32_t>(k_mla - rope_dim);
    c.mla.v_head_dim = static_cast<int32_t>(v_mla);
    c.mla.yarn_log_mul = static_cast<float>(log_mul / 0.1);  // llama.cpp: cancels the converter's 0.1
  }

  const bool qwen4exp = arch == "qwen4exp";
  if (qwen4exp) ENGINE_RETURN_IF_ERROR(read_qwen4exp(f, arch, c));
  if (nemochonk) ENGINE_RETURN_IF_ERROR(read_nemochonk(f, arch, c));

  // Gemma 4: sliding-window layers with their own head size, RoPE dims and
  // base; KV shared by the last layers; per-layer token embeddings.
  if (arch == "gemma4" || arch == "gemma-embedding2") {
    ENGINE_ASSIGN_OR_RETURN(std::vector<int64_t> pat, arch_ints_or_empty(f, arch, "attention.sliding_window_pattern"));
    if (static_cast<int64_t>(pat.size()) != c.num_layers) return Corrupt("gemma4: sliding_window_pattern needs one value per layer");
    c.sliding_layers.assign(pat.begin(), pat.end());
    ENGINE_ASSIGN_OR_RETURN(int64_t hd_swa, arch_int_or(f, arch, "attention.key_length_swa", c.head_dim));
    ENGINE_ASSIGN_OR_RETURN(int64_t hdv_swa, arch_int_or(f, arch, "attention.value_length_swa", hd_swa));
    if (hd_swa <= 0 || hd_swa > 4096 || hdv_swa != hd_swa || c.head_dim != c.head_dim_v) {
      return Unsupported("gemma4: K and V head sizes must match");
    }
    c.head_dim_local = static_cast<int32_t>(hd_swa);
    ENGINE_ASSIGN_OR_RETURN(int64_t rot_swa, arch_int_or(f, arch, "rope.dimension_count_swa", hd_swa));
    ENGINE_ASSIGN_OR_RETURN(double base_swa, arch_float_or(f, arch, "rope.freq_base_swa", 10000.0));
    c.has_rope_local = true;
    c.rope_local = c.rope;
    c.rope_local.dim = static_cast<int32_t>(std::min(rot_swa, hd_swa));
    c.rope_local.freq_base = static_cast<float>(base_swa);
    ENGINE_ASSIGN_OR_RETURN(int64_t shared, arch_int_or(f, arch, "attention.shared_kv_layers", 0));
    if (shared < 0 || shared > c.num_layers - 2) return Corrupt("gemma4: invalid shared_kv_layers");
    c.kv_shared_from = shared > 0 ? static_cast<int32_t>(c.num_layers - shared) : 0;
    ENGINE_ASSIGN_OR_RETURN(int64_t ple, arch_int_or(f, arch, "embedding_length_per_layer_input", 0));
    if (ple < 0 || ple > 65536) return Corrupt("gemma4: invalid embedding_length_per_layer_input");
    c.per_layer_input_dim = static_cast<int32_t>(ple);
  }

  // Qwen3-VL: interleaved M-RoPE over (t, h, w, e) sections, and image rows
  // that carry the deepstack features of n_deepstack_layers vision layers.
  if (arch == "qwen3vl" || arch == "qwen3vlmoe") {
    ENGINE_ASSIGN_OR_RETURN(std::vector<int64_t> sec, arch_ints_or_empty(f, arch, "rope.dimension_sections"));
    if (sec.empty() || sec.size() > 4) return Corrupt(arch + ": rope.dimension_sections needs 1 to 4 values");
    int64_t total = 0;
    for (size_t i = 0; i < sec.size(); ++i) {
      if (sec[i] < 0 || sec[i] > c.rope.dim) return Corrupt(arch + ": invalid rope.dimension_sections");
      c.rope.mrope_sections[i] = static_cast<int32_t>(sec[i]);
      total += sec[i];
    }
    if (total <= 0) return Corrupt(arch + ": rope.dimension_sections are all zero");
    c.rope.mrope_interleaved = true;
    ENGINE_ASSIGN_OR_RETURN(int64_t ds, arch_int_or(f, arch, "n_deepstack_layers", 0));
    if (ds < 0 || ds >= c.num_layers) return Corrupt(arch + ": invalid n_deepstack_layers");
    c.deepstack_layers = static_cast<int32_t>(ds);
  }

  // Gated DeltaNet (Qwen3-Next, qwen4exp): recurrent layers, every
  // full_attention_interval-th layer is full attention (llama.cpp's default
  // interval: 4), or (qwen4exp) the explicit attention.recurrent_layers list.
  ENGINE_ASSIGN_OR_RETURN(int64_t conv_k, arch_int_or(f, arch, "ssm.conv_kernel", 0));
  if (conv_k > 0 && (arch == "qwen3next" || qwen4exp)) {
    if (!qwen4exp && f.find(arch + ".attention.recurrent_layers") != nullptr) {
      return Unsupported("attention.recurrent_layers (an explicit recurrent layer list) is not supported yet");
    }
    ENGINE_ASSIGN_OR_RETURN(int64_t state, arch_int_or(f, arch, "ssm.state_size", 0));
    ENGINE_ASSIGN_OR_RETURN(int64_t groups, arch_int_or(f, arch, "ssm.group_count", 0));
    ENGINE_ASSIGN_OR_RETURN(int64_t dt_rank, arch_int_or(f, arch, "ssm.time_step_rank", 0));
    ENGINE_ASSIGN_OR_RETURN(int64_t inner, arch_int_or(f, arch, "ssm.inner_size", 0));
    ENGINE_ASSIGN_OR_RETURN(int64_t interval, arch_int_or(f, arch, "full_attention_interval", 4));
    if (state <= 0 || groups <= 0 || dt_rank <= 0 || dt_rank % groups != 0 || inner != state * dt_rank ||
        interval <= 0 || conv_k > 16) {
      return Corrupt("qwen3next: invalid ssm.* hyperparameters");
    }
    DeltaNetConfig& d = c.delta_net;
    d.conv_kernel = static_cast<int32_t>(conv_k);
    d.head_dim = static_cast<int32_t>(state);
    d.k_heads = static_cast<int32_t>(groups);
    d.v_heads = static_cast<int32_t>(dt_rank);
    d.recurrent.resize(static_cast<size_t>(c.num_layers));
    for (int32_t l = 0; l < c.num_layers; ++l) d.recurrent[static_cast<size_t>(l)] = (l + 1) % interval != 0;
    if (qwen4exp) {
      // One entry per stored layer (the MTP layers included); the trunk's come first.
      ENGINE_ASSIGN_OR_RETURN(std::vector<int64_t> rec, arch_ints_or_empty(f, arch, "attention.recurrent_layers"));
      if (!rec.empty()) {
        if (rec.size() < static_cast<size_t>(c.num_layers)) {
          return Corrupt("qwen4exp: attention.recurrent_layers has " + std::to_string(rec.size()) + " entries for " +
                         std::to_string(c.num_layers) + " layers");
        }
        for (int32_t l = 0; l < c.num_layers; ++l) d.recurrent[static_cast<size_t>(l)] = rec[static_cast<size_t>(l)] != 0;
      }
      d.tiled_heads = true;
      d.ba_concat = true;
      d.gate_sigmoid = true;
    }
  }

  // LFM2/LFM3 short convolutions: the layers without KV heads.
  if (std::find(layer_kv.begin(), layer_kv.end(), 0) != layer_kv.end()) {
    ENGINE_ASSIGN_OR_RETURN(int64_t l_cache, arch_int_or(f, arch, "shortconv.l_cache", 0));
    if (l_cache < 2 || l_cache > 64) return Corrupt(arch + ": invalid shortconv.l_cache");
    c.shortconv.l_cache = static_cast<int32_t>(l_cache);
    c.shortconv.layers.resize(static_cast<size_t>(c.num_layers));
    for (int32_t l = 0; l < c.num_layers; ++l) c.shortconv.layers[static_cast<size_t>(l)] = layer_kv[static_cast<size_t>(l)] == 0;
  }

  // Granite multipliers (absent elsewhere: identity).
  ENGINE_ASSIGN_OR_RETURN(double emb_scale, arch_float_or(f, arch, "embedding_scale", 1.0));
  ENGINE_ASSIGN_OR_RETURN(double res_scale, arch_float_or(f, arch, "residual_scale", 1.0));
  ENGINE_ASSIGN_OR_RETURN(double att_scale, arch_float_or(f, arch, "attention.scale", 0.0));
  ENGINE_ASSIGN_OR_RETURN(double logit_scale, arch_float_or(f, arch, "logit_scale", 1.0));
  c.embedding_scale = static_cast<float>(emb_scale);
  c.residual_scale = static_cast<float>(res_scale);
  c.attn_scale = static_cast<float>(att_scale);
  // LongRoPE (Phi-3/4): cos and sin scaled by this factor (llama.cpp
  // rope_attn_factor), i.e. only the rotated dims of a partial RoPE.
  ENGINE_ASSIGN_OR_RETURN(double rope_attn, arch_float_or(f, arch, "rope.scaling.attn_factor", 1.0));
  c.rope.attn_factor = static_cast<float>(rope_attn);
  c.logit_scale = static_cast<float>(logit_scale);

  // Tied embeddings: no separate output projection.
  c.tied_embeddings = f.find_tensor("output.weight") == nullptr;

  // Embedding models: attention causality and pooling type.
  if (auto causal = f.get_bool(arch + ".attention.causal"); causal.ok()) {
    c.causal_attention = *causal;
  }
  ENGINE_ASSIGN_OR_RETURN(int64_t pool, arch_int_or(f, arch, "pooling_type", 0));
  if (pool < 0 || pool > 4) {
    return Unsupported("pooling_type " + std::to_string(pool) + " is not supported");
  }
  // A cross-encoder converted without pooling_type (e.g. ms-marco-MiniLM) is still a reranker:
  // llama.cpp runs it with --pooling rank; here its classifier head decides.
  if (pool == 0 && f.find_tensor("cls.output.weight") != nullptr) pool = 4;
  c.pooling = static_cast<PoolingType>(pool);
  if (c.is_rerank()) {
    if (auto labels = f.get_array(arch + ".classifier.output_labels"); labels.ok() && labels->count > 0) {
      c.cls_out_count = static_cast<int32_t>(labels->count);
    }
    if (auto act = f.get_string(arch + ".classifier.activation"); act.ok() && *act != "tanh") {
      return Unsupported("classifier activation '" + std::string(*act) + "' is not supported");
    }
    ENGINE_ASSIGN_OR_RETURN(int64_t cls_pool, arch_int_or(f, arch, "classifier.pooling_type", -1));
    if (cls_pool != -1 && cls_pool != 2) {
      return Unsupported("classifier pooling_type " + std::to_string(cls_pool) + " is not supported");
    }
    if (f.find_tensor("cls.norm.weight") != nullptr) return Unsupported("classifier head norm (cls.norm) is not supported");
    c.cls_softmax = arch == "qwen3";
  }
  return c;
}

// ---------------------------------------------------------------------------

namespace {

struct NameRole {
  std::string_view suffix;
  TensorRole role;
};

constexpr NameRole kGlobal[] = {
    {"token_embd.weight", TensorRole::kTokenEmbedding},
    {"output_norm.weight", TensorRole::kOutputNorm},
    {"output_norm.bias", TensorRole::kOutputNormBias},
    {"output.weight", TensorRole::kOutput},
    {"rope_freqs.weight", TensorRole::kRopeFreqs},
    // Phi-3 LongRoPE: short factors up to the original context, long beyond it.
    {"rope_factors_short.weight", TensorRole::kRopeFreqs},
    {"rope_factors_long.weight", TensorRole::kRopeFreqsLong},
    // EmbeddingGemma dense projection heads (Sentence-Transformers modules).
    {"dense_2.weight", TensorRole::kDense2Out},
    {"dense_3.weight", TensorRole::kDense3Out},
    // Reranker classification head: optional pooler dense (+ tanh), then the output projection.
    {"cls.weight", TensorRole::kClsDense},
    {"cls.bias", TensorRole::kClsDenseBias},
    {"cls.output.weight", TensorRole::kClsOut},
    {"cls.output.bias", TensorRole::kClsOutBias},
    // BERT / Nomic-BERT embedding additions and norm.
    {"token_types.weight", TensorRole::kTokenTypes},
    {"position_embd.weight", TensorRole::kPositionEmbedding},
    {"token_embd_norm.weight", TensorRole::kTokenEmbdNorm},
    {"token_embd_norm.bias", TensorRole::kTokenEmbdNormBias},
    // qwen4exp: the hyper-connection output head and the PLE table.
    {"output_hc_norm.weight", TensorRole::kHcHeadNorm},
    {"output_hc_down.weight", TensorRole::kHcHeadDown},
    {"output_hc_up.weight", TensorRole::kHcHeadUp},
    {"per_layer_token_embd.weight", TensorRole::kPerLayerTokenEmbd},
    // NemoChonk: the stream weights of the output read.
    {"hc_head_read.weight", TensorRole::kHcHeadRead},
    // Gemma 4 per-layer inputs.
    {"per_layer_model_proj.weight", TensorRole::kPerLayerModelProj},
    {"per_layer_proj_norm.weight", TensorRole::kPerLayerProjNorm},
};

constexpr NameRole kLayer[] = {
    {"attn_norm.weight", TensorRole::kAttnNorm},
    {"attn_norm.bias", TensorRole::kAttnNormBias},
    {"attn_q.weight", TensorRole::kAttnQ},
    {"attn_k.weight", TensorRole::kAttnK},
    {"attn_v.weight", TensorRole::kAttnV},
    {"attn_qkv.weight", TensorRole::kAttnQkv},
    {"attn_q.bias", TensorRole::kAttnQBias},
    {"attn_k.bias", TensorRole::kAttnKBias},
    {"attn_v.bias", TensorRole::kAttnVBias},
    {"attn_qkv.bias", TensorRole::kAttnQkvBias},
    {"attn_output.weight", TensorRole::kAttnOutput},
    {"attn_output.bias", TensorRole::kAttnOutputBias},
    {"attn_q_norm.weight", TensorRole::kAttnQNorm},
    {"attn_k_norm.weight", TensorRole::kAttnKNorm},
    {"post_attention_norm.weight", TensorRole::kPostAttnNorm},
    {"attn_output_norm.weight", TensorRole::kAttnOutputNorm},
    {"attn_output_norm.bias", TensorRole::kAttnOutputNormBias},
    {"layer_output_norm.weight", TensorRole::kLayerOutputNorm},
    {"layer_output_norm.bias", TensorRole::kLayerOutputNormBias},
    {"ffn_norm.weight", TensorRole::kFfnNorm},
    {"ffn_norm.bias", TensorRole::kFfnNormBias},
    {"ffn_gate.weight", TensorRole::kFfnGate},
    {"ffn_up.weight", TensorRole::kFfnUp},
    {"ffn_down.weight", TensorRole::kFfnDown},
    {"ffn_up.bias", TensorRole::kFfnUpBias},
    {"ffn_down.bias", TensorRole::kFfnDownBias},
    {"ffn_gate.bias", TensorRole::kFfnGateBias},
    {"post_ffw_norm.weight", TensorRole::kPostFfnNorm},
    {"ffn_gate_inp.weight", TensorRole::kFfnRouter},
    {"ffn_gate_exps.weight", TensorRole::kFfnGateExperts},
    {"ffn_up_exps.weight", TensorRole::kFfnUpExperts},
    {"ffn_down_exps.weight", TensorRole::kFfnDownExperts},
    {"ffn_gate_inp_shexp.weight", TensorRole::kFfnSharedRouter},
    {"ffn_gate_shexp.weight", TensorRole::kFfnGateShared},
    {"ffn_up_shexp.weight", TensorRole::kFfnUpShared},
    {"ffn_down_shexp.weight", TensorRole::kFfnDownShared},
    {"attn_q_a.weight", TensorRole::kAttnQA},
    {"attn_q_a_norm.weight", TensorRole::kAttnQANorm},
    {"attn_q_b.weight", TensorRole::kAttnQB},
    {"attn_kv_a_mqa.weight", TensorRole::kAttnKvA},
    {"attn_kv_a_norm.weight", TensorRole::kAttnKvANorm},
    {"attn_kv_b.weight", TensorRole::kAttnKvB},
    {"attn_k_b.weight", TensorRole::kAttnKB},
    {"attn_v_b.weight", TensorRole::kAttnVB},
    {"exp_probs_b.bias", TensorRole::kFfnExpertBias},
    {"ssm_in.weight", TensorRole::kSsmIn},
    {"attn_gate.weight", TensorRole::kAttnGate},
    {"ssm_conv1d.weight", TensorRole::kSsmConv1d},
    {"ssm_dt.bias", TensorRole::kSsmDtBias},
    {"ssm_a", TensorRole::kSsmA},
    {"ssm_ba.weight", TensorRole::kSsmBetaAlpha},
    {"ssm_norm.weight", TensorRole::kSsmNorm},
    {"ssm_out.weight", TensorRole::kSsmOut},
    // qwen4exp: merged projections (newer converters) or the separate ones.
    {"attn_qkv_gate.weight", TensorRole::kAttnQkvGate},
    {"ssm_beta.weight", TensorRole::kSsmBeta},
    {"ssm_alpha.weight", TensorRole::kSsmAlpha},
    {"ssm_beta_alpha.weight", TensorRole::kSsmBetaAlphaCat},
    // LFM2/LFM3 short convolutions use the recurrent-layer roles.
    {"shortconv.in_proj.weight", TensorRole::kSsmIn},
    {"shortconv.conv.weight", TensorRole::kSsmConv1d},
    {"shortconv.out_proj.weight", TensorRole::kSsmOut},
    {"hc_attn_norm.weight", TensorRole::kHcAttnNorm},
    {"hc_attn_down.weight", TensorRole::kHcAttnDown},
    {"hc_attn_up.weight", TensorRole::kHcAttnUp},
    {"hc_attn_inject.weight", TensorRole::kHcAttnInject},
    {"hc_attn_down_inject.weight", TensorRole::kHcAttnDownInject},
    {"hc_ffn_norm.weight", TensorRole::kHcFfnNorm},
    {"hc_ffn_down.weight", TensorRole::kHcFfnDown},
    {"hc_ffn_up.weight", TensorRole::kHcFfnUp},
    {"hc_ffn_inject.weight", TensorRole::kHcFfnInject},
    {"hc_ffn_down_inject.weight", TensorRole::kHcFfnDownInject},
    {"ple_key.weight", TensorRole::kPleKey},
    {"ple_value.weight", TensorRole::kPleValue},
    {"ple_norm_key.weight", TensorRole::kPleNormKey},
    {"ple_norm_query.weight", TensorRole::kPleNormQuery},
    {"ple_norm_conv.weight", TensorRole::kPleNormConv},
    {"ple_conv1d.weight", TensorRole::kPleConv1d},
    {"indexer.q_proj.weight", TensorRole::kIdxQProj},
    {"indexer.k_proj.weight", TensorRole::kIdxKProj},
    {"indexer.q_norm.weight", TensorRole::kIdxQNorm},
    {"indexer.k_norm.weight", TensorRole::kIdxKNorm},
    // NemoChonk.
    {"ssm_a.weight", TensorRole::kSsmA},
    {"hc_attn_read.weight", TensorRole::kHcAttnRead},
    {"hc_attn_write.weight", TensorRole::kHcAttnWrite},
    {"hc_attn_mix.weight", TensorRole::kHcAttnMix},
    {"hc_ffn_read.weight", TensorRole::kHcFfnRead},
    {"hc_ffn_write.weight", TensorRole::kHcFfnWrite},
    {"hc_ffn_mix.weight", TensorRole::kHcFfnMix},
    {"hc_moe_read.weight", TensorRole::kHcMoeRead},
    {"ffn_pre_exp_norm.weight", TensorRole::kFfnPreExpNorm},
    {"ffn_latent_down.weight", TensorRole::kFfnLatentDown},
    {"ffn_latent_up.weight", TensorRole::kFfnLatentUp},
    {"ffn_routed_norm.weight", TensorRole::kFfnRoutedNorm},
    {"indexer.attn_q_b.weight", TensorRole::kIdxQProj},
    {"indexer.attn_k.weight", TensorRole::kIdxKProj},
    {"indexer.proj.weight", TensorRole::kIdxProj},
    {"indexer.q_norm.bias", TensorRole::kIdxQNormBias},
    {"indexer.k_norm.bias", TensorRole::kIdxKNormBias},
    // Gemma 4.
    {"inp_gate.weight", TensorRole::kPerLayerInpGate},
    {"proj.weight", TensorRole::kPerLayerProj},
    {"post_norm.weight", TensorRole::kPerLayerPostNorm},
    {"layer_output_scale.weight", TensorRole::kLayerOutScale},
    {"ffn_gate_up_exps.weight", TensorRole::kFfnGateUpExperts},
    {"ffn_down_exps.scale", TensorRole::kFfnDownExpScale},
    {"ffn_gate_inp.scale", TensorRole::kFfnRouterScale},
    {"pre_ffw_norm_2.weight", TensorRole::kFfnPreNorm2},
    {"post_ffw_norm_1.weight", TensorRole::kPostFfnNorm1},
    {"post_ffw_norm_2.weight", TensorRole::kPostFfnNorm2},
};

}  // namespace

std::string_view file_type_name(uint32_t ft) {
  switch (ft) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 3: return "Q4_1";
    case 7: return "Q8_0";
    case 8: return "Q5_0";
    case 9: return "Q5_1";
    case 10: return "Q2_K";
    case 11: return "Q3_K_S";
    case 12: return "Q3_K_M";
    case 13: return "Q3_K_L";
    case 14: return "Q4_K_S";
    case 15: return "Q4_K_M";
    case 16: return "Q5_K_S";
    case 17: return "Q5_K_M";
    case 18: return "Q6_K";
    case 19: return "IQ2_XXS";
    case 20: return "IQ2_XS";
    case 21: return "Q2_K_S";
    case 22: return "IQ3_XS";
    case 23: return "IQ3_XXS";
    case 24: return "IQ1_S";
    case 25: return "IQ4_NL";
    case 26: return "IQ3_S";
    case 27: return "IQ3_M";
    case 28: return "IQ2_S";
    case 29: return "IQ2_M";
    case 30: return "IQ4_XS";
    case 31: return "IQ1_M";
    case 32: return "BF16";
    case 36: return "TQ1_0";
    case 37: return "TQ2_0";
    case 38: return "MXFP4_MOE";
    default: return "unknown";
  }
}

namespace {

// The layer of a "blk.<n>.<rest>" name.
bool parse_layer_index(std::string_view name, int& layer) {
  constexpr std::string_view kBlk = "blk.";
  if (!name.starts_with(kBlk)) return false;
  name.remove_prefix(kBlk.size());
  const auto dot = name.find('.');
  if (dot == std::string_view::npos || dot == 0) return false;
  int l = 0;
  const auto [ptr, ec] = std::from_chars(name.data(), name.data() + dot, l);
  if (ec != std::errc() || ptr != name.data() + dot || l < 0) return false;
  layer = l;
  return true;
}

}  // namespace

bool parse_tensor_name(std::string_view name, TensorRole& role, int& layer) {
  for (const auto& e : kGlobal) {
    if (name == e.suffix) {
      role = e.role;
      layer = -1;
      return true;
    }
  }
  constexpr std::string_view kBlk = "blk.";
  if (!name.starts_with(kBlk)) return false;
  name.remove_prefix(kBlk.size());
  const auto dot = name.find('.');
  if (dot == std::string_view::npos || dot == 0) return false;
  int l = 0;
  const auto [ptr, ec] = std::from_chars(name.data(), name.data() + dot, l);
  if (ec != std::errc() || ptr != name.data() + dot || l < 0) return false;
  const std::string_view rest = name.substr(dot + 1);
  for (const auto& e : kLayer) {
    if (rest == e.suffix) {
      role = e.role;
      layer = l;
      return true;
    }
  }
  return false;
}

Result<TensorMapping> map_tensors(const GgufFile& f, int num_layers, int extra_layers) {
  const GgufFile* one[] = {&f};
  return map_tensors(one, num_layers, extra_layers);
}

Result<TensorMapping> map_tensors(std::span<const GgufFile* const> parts, int num_layers, int extra_layers) {
  TensorMapping m{TensorRegistry(num_layers), {}};
  for (const GgufFile* f : parts) {
    for (const TensorInfo& info : f->tensors()) {
      TensorRole role;
      int layer;
      // Tensors of the layers stored after the trunk (multi-token prediction)
      // are not run: unmapped, whatever their names.
      const bool extra = parse_layer_index(info.name, layer) && layer >= num_layers && layer < num_layers + extra_layers;
      if (extra || !parse_tensor_name(info.name, role, layer)) {
        m.unmapped.emplace_back(info.name);
        continue;
      }
      if (layer >= num_layers) {
        return Corrupt("tensor '" + std::string(info.name) + "' refers to layer " + std::to_string(layer) +
                       " but the model has " + std::to_string(num_layers));
      }
      ENGINE_ASSIGN_OR_RETURN(Tensor t, f->load_tensor(info));
      ENGINE_RETURN_IF_ERROR(m.registry.add(role, layer, std::move(t)));
    }
  }
  return m;
}

Result<std::vector<std::unique_ptr<GgufFile>>> open_parts(const std::string& path) {
  std::vector<std::unique_ptr<GgufFile>> parts;
  ENGINE_ASSIGN_OR_RETURN(auto first, GgufFile::open(path));
  const auto count = first->get_uint("split.count");
  if (!count.ok() || *count <= 1) {
    parts.push_back(std::move(first));
    return parts;
  }
  if (*count > 512) return Corrupt("GGUF: split.count " + std::to_string(*count) + " is out of range");
  if (auto no = first->get_uint("split.no"); !no.ok() || *no != 0) {
    return InvalidArgument("'" + path + "' is part " + std::to_string(no.ok() ? *no + 1 : 0) + " of a split model; open "
                           "the first part (...-00001-of-" + std::to_string(*count) + ".gguf)");
  }
  // NAME-00001-of-0000N.gguf -> NAME-0000k-of-0000N.gguf (llama.cpp's naming).
  char tail[32];
  std::snprintf(tail, sizeof(tail), "-%05d-of-%05d.gguf", 1, static_cast<int>(*count));
  if (path.size() < std::strlen(tail) || path.compare(path.size() - std::strlen(tail), std::string::npos, tail) != 0) {
    return InvalidArgument("split model '" + path + "': expected a name ending in " + tail);
  }
  const std::string prefix = path.substr(0, path.size() - std::strlen(tail));
  uint64_t tensors = first->tensors().size();
  parts.push_back(std::move(first));
  for (uint64_t i = 1; i < *count; ++i) {
    std::snprintf(tail, sizeof(tail), "-%05d-of-%05d.gguf", static_cast<int>(i + 1), static_cast<int>(*count));
    const std::string p = prefix + tail;
    auto part = GgufFile::open(p);
    if (!part.ok()) return Status(part.status().code(), "split model: part " + std::to_string(i + 1) + ": " + part.status().message());
    const auto no = (*part)->get_uint("split.no"), n = (*part)->get_uint("split.count");
    if (!no.ok() || *no != i || !n.ok() || *n != *count) {
      return Corrupt("split model: '" + p + "' is not part " + std::to_string(i + 1) + " of " + std::to_string(*count));
    }
    tensors += (*part)->tensors().size();
    parts.push_back(std::move(*part));
  }
  if (auto want = parts[0]->get_uint("split.tensors.count"); want.ok() && *want != tensors) {
    return Corrupt("split model: the parts hold " + std::to_string(tensors) + " tensors, the first part lists " +
                   std::to_string(*want));
  }
  return parts;
}

}  // namespace dynalm::gguf
