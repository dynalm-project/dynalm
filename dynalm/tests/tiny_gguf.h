#pragma once

// A tiny synthetic GGUF model for model-free tests: a 2-layer qwen2-style
// decoder (hidden 128, 4 query heads / 2 KV heads of 32, FFN 256, Q/K/V
// biases, tied embeddings) with deterministic random Q8_0 matrices and f32
// norms, and a GPT-2 byte-level BPE tokenizer (256 byte tokens plus ChatML
// specials, no merges) with a ChatML chat template. Its outputs are
// meaningless text; what matters is that every runtime path (loader,
// tokenizer, chat template, Transformer, KV cache, scheduler, engine, server,
// CPU and GPU devices) runs on real GGUF bytes without a downloaded model.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace dynalm::test {

struct TinyModelSpec {
  int32_t layers = 2, hidden = 128, heads = 4, kv_heads = 2, ffn = 256, context = 1024;
  uint32_t seed = 7;
  bool qwen3 = false;  // qwen3: per-head Q/K norm, no QKV bias
  // One fused Q|K|V weight (and bias) per layer, as Phi-3 stores it; the same
  // values as the separate tensors of a spec that differs only here.
  bool fused_qkv = false;
  // tokenizer.ggml.pre, and tokenizer.ggml.add_bos_token: 0 false, 1 true,
  // -1 absent (the loader's default applies). With BOS: <|endoftext|>.
  std::string pre = "qwen2";
  int add_bos = 0;
  // Routed mixture of experts (qwen3moe, implies qwen3): `experts` experts of
  // FFN `expert_ffn` per layer, `experts_used` per token, no dense FFN.
  int32_t experts = 0, experts_used = 2, expert_ffn = 64;
  // Per-head Q/K/V size; 0: hidden / heads. key_length: 1 writes
  // attention.key_length/value_length, 0 omits them and writes
  // rope.dimension_count = hidden / heads, as early Mistral-Nemo conversions do.
  int32_t head_dim = 0;
  int key_length = 1;
  // tokenizer.chat_template; empty: plain ChatML. think_tokens: "<think>" and
  // "</think>" as control tokens before the other specials (as Qwen4 has them).
  std::string chat_template;
  bool think_tokens = false;
  // qwen3vl (implies qwen3): interleaved M-RoPE over rope_sections, image
  // rows with `deepstack` deepstack slices, and the vision tokens
  // <|vision_start|> <|vision_end|> <|image_pad|> after the other specials.
  bool qwen3vl = false;
  std::vector<int32_t> rope_sections = {6, 5, 5, 0};
  int32_t deepstack = 1;
};

class GgufWriter {
 public:
  // GGUF value types.
  enum : uint32_t { kU16 = 2, kU32 = 4, kI32 = 5, kF32 = 6, kBool = 7, kStr = 8, kArr = 9, kU64 = 10 };

  void kv_u16(const std::string& k, uint16_t v) { key(k, kU16); put(v); ++n_kv_; }
  void kv_i32(const std::string& k, int32_t v) { key(k, kI32); put(v); ++n_kv_; }

  void kv_u32(const std::string& k, uint32_t v) { key(k, kU32); put(v); ++n_kv_; }
  void kv_f32(const std::string& k, float v) { key(k, kF32); put(v); ++n_kv_; }
  void kv_bool(const std::string& k, bool v) { key(k, kBool); put(static_cast<uint8_t>(v)); ++n_kv_; }
  void kv_str(const std::string& k, const std::string& v) { key(k, kStr); str(meta_, v); ++n_kv_; }
  void kv_strs(const std::string& k, const std::vector<std::string>& v) {
    key(k, kArr);
    put(kStr);
    put(static_cast<uint64_t>(v.size()));
    for (const auto& s : v) str(meta_, s);
    ++n_kv_;
  }
  void kv_i32s(const std::string& k, const std::vector<int32_t>& v) {
    key(k, kArr);
    put(kI32);
    put(static_cast<uint64_t>(v.size()));
    for (int32_t x : v) put(x);
    ++n_kv_;
  }
  void kv_u64s(const std::string& k, const std::vector<uint64_t>& v) {
    key(k, kArr);
    put(kU64);
    put(static_cast<uint64_t>(v.size()));
    for (uint64_t x : v) put(x);
    ++n_kv_;
  }
  void kv_f32s(const std::string& k, const std::vector<float>& v) {
    key(k, kArr);
    put(kF32);
    put(static_cast<uint64_t>(v.size()));
    for (float x : v) put(x);
    ++n_kv_;
  }
  void kv_bools(const std::string& k, const std::vector<bool>& v) {
    key(k, kArr);
    put(kBool);
    put(static_cast<uint64_t>(v.size()));
    for (bool x : v) put(static_cast<uint8_t>(x));
    ++n_kv_;
  }
  // ggml type ids: 0 = f32, 1 = f16, 8 = q8_0. dims innermost first.
  void tensor(const std::string& name, uint32_t type, std::vector<uint64_t> dims, const std::vector<uint8_t>& data) {
    tensors_.push_back({name, type, std::move(dims), data});
  }

  // The model as llama.cpp's gguf-split writes it: `parts` files, the first
  // with all metadata, each with split.no / split.count /
  // split.tensors.count and its share of the tensors (in order).
  std::vector<std::vector<uint8_t>> split(int parts) const {
    std::vector<std::vector<uint8_t>> out;
    const size_t per = (tensors_.size() + static_cast<size_t>(parts) - 1) / static_cast<size_t>(parts);
    for (int p = 0; p < parts; ++p) {
      GgufWriter w;
      if (p == 0) {
        w.meta_ = meta_;
        w.n_kv_ = n_kv_;
      }
      w.kv_u16("split.no", static_cast<uint16_t>(p));
      w.kv_u16("split.count", static_cast<uint16_t>(parts));
      w.kv_i32("split.tensors.count", static_cast<int32_t>(tensors_.size()));
      const size_t b = static_cast<size_t>(p) * per, e = std::min(tensors_.size(), b + per);
      for (size_t i = b; i < e; ++i) w.tensors_.push_back(tensors_[i]);
      out.push_back(w.bytes());
    }
    return out;
  }

  std::vector<uint8_t> bytes() const {
    std::vector<uint8_t> out;
    auto w = [&](const void* p, size_t n) { out.insert(out.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); };
    w("GGUF", 4);
    const uint32_t version = 3;
    w(&version, 4);
    const uint64_t nt = tensors_.size(), nkv = n_kv_;
    w(&nt, 8);
    w(&nkv, 8);
    out.insert(out.end(), meta_.begin(), meta_.end());
    uint64_t offset = 0;
    for (const auto& t : tensors_) {
      std::vector<uint8_t> info;
      str(info, t.name);
      out.insert(out.end(), info.begin(), info.end());
      const auto nd = static_cast<uint32_t>(t.dims.size());
      w(&nd, 4);
      for (uint64_t d : t.dims) w(&d, 8);
      w(&t.type, 4);
      w(&offset, 8);
      offset += (t.data.size() + 31) / 32 * 32;
    }
    out.resize((out.size() + 31) / 32 * 32, 0);
    for (const auto& t : tensors_) {
      out.insert(out.end(), t.data.begin(), t.data.end());
      out.resize((out.size() + 31) / 32 * 32, 0);
    }
    return out;
  }

 private:
  struct T {
    std::string name;
    uint32_t type;
    std::vector<uint64_t> dims;
    std::vector<uint8_t> data;
  };
  template <class V>
  void put(V v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    meta_.insert(meta_.end(), p, p + sizeof(V));
  }
  static void str(std::vector<uint8_t>& o, const std::string& s) {
    const uint64_t n = s.size();
    const auto* p = reinterpret_cast<const uint8_t*>(&n);
    o.insert(o.end(), p, p + 8);
    o.insert(o.end(), s.begin(), s.end());
  }
  void key(const std::string& k, uint32_t type) {
    str(meta_, k);
    put(type);
  }
  std::vector<uint8_t> meta_;
  uint64_t n_kv_ = 0;
  std::vector<T> tensors_;
};

// IEEE half from float (round to nearest even; finite inputs).
inline uint16_t to_half(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xff) - 127 + 15;
  uint32_t mant = x & 0x7fffff;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00);
  uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
  if ((mant & 0x1fff) > 0x1000 || ((mant & 0x1fff) == 0x1000 && (h & 1))) ++h;
  return static_cast<uint16_t>(h);
}

struct Rng {
  uint64_t s;
  float next() {  // uniform [-1, 1)
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<float>((s >> 40) & 0xffffff) / 8388608.0f - 1.0f;
  }
};

inline std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
  std::vector<uint8_t> o(v.size() * 4);
  std::memcpy(o.data(), v.data(), o.size());
  return o;
}

// Q8_0 rows: blocks of 32 values, fp16 scale + 32 int8.
inline std::vector<uint8_t> q8_0_bytes(const std::vector<float>& v) {
  std::vector<uint8_t> o;
  for (size_t b = 0; b < v.size(); b += 32) {
    float amax = 0;
    for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[b + i]));
    const float d = amax / 127.0f, id = d > 0 ? 1.0f / d : 0.0f;
    const uint16_t h = to_half(d);
    o.push_back(static_cast<uint8_t>(h & 0xff));
    o.push_back(static_cast<uint8_t>(h >> 8));
    for (size_t i = 0; i < 32; ++i) o.push_back(static_cast<uint8_t>(static_cast<int8_t>(std::lround(v[b + i] * id))));
  }
  return o;
}

// GPT-2 bytes_to_unicode as UTF-8 strings, in byte order.
inline std::vector<std::string> byte_tokens() {
  std::vector<int> cps(256, -1);
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    cps[static_cast<size_t>(b)] = printable ? b : 256 + n++;
  }
  std::vector<std::string> out;
  for (int cp : cps) {
    std::string s;
    if (cp < 0x80) {
      s += static_cast<char>(cp);
    } else {
      s += static_cast<char>(0xC0 | (cp >> 6));
      s += static_cast<char>(0x80 | (cp & 0x3F));
    }
    out.push_back(s);
  }
  return out;
}

inline GgufWriter tiny_model_writer(const TinyModelSpec& m = {}) {
  GgufWriter w;
  const bool moe = m.experts > 0;
  const std::string a = moe ? "qwen3moe" : m.qwen3vl ? "qwen3vl" : m.qwen3 ? "qwen3" : "qwen2";
  w.kv_str("general.architecture", a);
  w.kv_str("general.name", "dynalm-tiny-test");
  w.kv_u32(a + ".block_count", static_cast<uint32_t>(m.layers));
  w.kv_u32(a + ".context_length", static_cast<uint32_t>(m.context));
  w.kv_u32(a + ".embedding_length", static_cast<uint32_t>(m.hidden));
  w.kv_u32(a + ".feed_forward_length", static_cast<uint32_t>(m.ffn));
  w.kv_u32(a + ".attention.head_count", static_cast<uint32_t>(m.heads));
  w.kv_u32(a + ".attention.head_count_kv", static_cast<uint32_t>(m.kv_heads));
  w.kv_f32(a + ".rope.freq_base", 10000.0f);
  w.kv_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
  if (m.head_dim > 0 && m.key_length == 1) {
    w.kv_u32(a + ".attention.key_length", static_cast<uint32_t>(m.head_dim));
    w.kv_u32(a + ".attention.value_length", static_cast<uint32_t>(m.head_dim));
  } else if (m.head_dim > 0) {
    w.kv_u32(a + ".rope.dimension_count", static_cast<uint32_t>(m.hidden / m.heads));
  }
  if (m.qwen3vl) {
    w.kv_i32s(a + ".rope.dimension_sections", m.rope_sections);
    w.kv_u32(a + ".n_deepstack_layers", static_cast<uint32_t>(m.deepstack));
  }
  if (moe) {
    w.kv_u32(a + ".expert_count", static_cast<uint32_t>(m.experts));
    w.kv_u32(a + ".expert_used_count", static_cast<uint32_t>(m.experts_used));
    w.kv_u32(a + ".expert_feed_forward_length", static_cast<uint32_t>(m.expert_ffn));
  }
  std::vector<std::string> toks = byte_tokens();
  std::vector<int32_t> types(toks.size(), 1);
  if (m.think_tokens) {
    for (const char* special : {"<think>", "</think>"}) {
      toks.emplace_back(special);
      types.push_back(3);
    }
  }
  if (m.qwen3vl) {
    for (const char* special : {"<|vision_start|>", "<|vision_end|>", "<|image_pad|>"}) {
      toks.emplace_back(special);
      types.push_back(3);
    }
  }
  for (const char* special : {"<|endoftext|>", "<|im_start|>", "<|im_end|>"}) {
    toks.emplace_back(special);
    types.push_back(3);
  }
  const auto vocab = static_cast<int32_t>(toks.size());
  w.kv_str("tokenizer.ggml.model", "gpt2");
  w.kv_str("tokenizer.ggml.pre", m.pre);
  w.kv_strs("tokenizer.ggml.tokens", toks);
  w.kv_i32s("tokenizer.ggml.token_type", types);
  w.kv_strs("tokenizer.ggml.merges", {});
  w.kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(vocab - 1));  // <|im_end|>
  w.kv_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(vocab - 3));
  if (m.add_bos >= 0) w.kv_bool("tokenizer.ggml.add_bos_token", m.add_bos == 1);
  if (m.add_bos != 0) w.kv_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(vocab - 3));
  w.kv_str("tokenizer.chat_template",
           !m.chat_template.empty() ? m.chat_template :
           "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + "
           "'<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}");

  Rng rng{m.seed};
  auto rnd = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto ones = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * rng.next();
    return v;
  };
  const auto H = static_cast<uint64_t>(m.hidden), F = static_cast<uint64_t>(m.ffn);
  const uint64_t hd = m.head_dim > 0 ? static_cast<uint64_t>(m.head_dim) : H / static_cast<uint64_t>(m.heads);
  const uint64_t Q = hd * static_cast<uint64_t>(m.heads), kvd = hd * static_cast<uint64_t>(m.kv_heads);
  w.tensor("token_embd.weight", 8, {H, static_cast<uint64_t>(vocab)}, q8_0_bytes(rnd(H * static_cast<uint64_t>(vocab), 1.0f)));
  w.tensor("output_norm.weight", 0, {H}, f32_bytes(ones(H)));
  for (int l = 0; l < m.layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    w.tensor(p + "attn_norm.weight", 0, {H}, f32_bytes(ones(H)));
    std::vector<float> wq = rnd(H * Q, 0.15f), wk = rnd(H * kvd, 0.15f), wv = rnd(H * kvd, 0.15f);
    if (m.fused_qkv) {
      std::vector<float> qkv = wq;
      qkv.insert(qkv.end(), wk.begin(), wk.end());
      qkv.insert(qkv.end(), wv.begin(), wv.end());
      w.tensor(p + "attn_qkv.weight", 8, {H, Q + 2 * kvd}, q8_0_bytes(qkv));
    } else {
      w.tensor(p + "attn_q.weight", 8, {H, Q}, q8_0_bytes(wq));
      w.tensor(p + "attn_k.weight", 8, {H, kvd}, q8_0_bytes(wk));
      w.tensor(p + "attn_v.weight", 8, {H, kvd}, q8_0_bytes(wv));
    }
    if (m.qwen3 || m.qwen3vl || moe) {
      w.tensor(p + "attn_q_norm.weight", 0, {hd}, f32_bytes(ones(hd)));
      w.tensor(p + "attn_k_norm.weight", 0, {hd}, f32_bytes(ones(hd)));
    } else {
      std::vector<float> bq = rnd(Q, 0.05f), bk = rnd(kvd, 0.05f), bv = rnd(kvd, 0.05f);
      if (m.fused_qkv) {
        bq.insert(bq.end(), bk.begin(), bk.end());
        bq.insert(bq.end(), bv.begin(), bv.end());
        w.tensor(p + "attn_qkv.bias", 0, {Q + 2 * kvd}, f32_bytes(bq));
      } else {
        w.tensor(p + "attn_q.bias", 0, {Q}, f32_bytes(bq));
        w.tensor(p + "attn_k.bias", 0, {kvd}, f32_bytes(bk));
        w.tensor(p + "attn_v.bias", 0, {kvd}, f32_bytes(bv));
      }
    }
    w.tensor(p + "attn_output.weight", 8, {Q, H}, q8_0_bytes(rnd(Q * H, 0.1f)));
    w.tensor(p + "ffn_norm.weight", 0, {H}, f32_bytes(ones(H)));
    if (moe) {
      const auto E = static_cast<uint64_t>(m.experts), EF = static_cast<uint64_t>(m.expert_ffn);
      w.tensor(p + "ffn_gate_inp.weight", 0, {H, E}, f32_bytes(rnd(H * E, 0.5f)));
      w.tensor(p + "ffn_gate_exps.weight", 8, {H, EF, E}, q8_0_bytes(rnd(H * EF * E, 0.12f)));
      w.tensor(p + "ffn_up_exps.weight", 8, {H, EF, E}, q8_0_bytes(rnd(H * EF * E, 0.12f)));
      w.tensor(p + "ffn_down_exps.weight", 8, {EF, H, E}, q8_0_bytes(rnd(EF * H * E, 0.08f)));
      continue;
    }
    w.tensor(p + "ffn_gate.weight", 8, {H, F}, q8_0_bytes(rnd(H * F, 0.12f)));
    w.tensor(p + "ffn_up.weight", 8, {H, F}, q8_0_bytes(rnd(H * F, 0.12f)));
    w.tensor(p + "ffn_down.weight", 8, {F, H}, q8_0_bytes(rnd(F * H, 0.08f)));
  }
  return w;
}

inline std::vector<uint8_t> tiny_model_gguf(const TinyModelSpec& m = {}) { return tiny_model_writer(m).bytes(); }

// A tiny Gemma 4 (arch gemma4): 4 layers, hidden 64, 2 query heads / 1 KV
// head, sliding layers 0 and 2 (head size 16, RoPE dim 16, base 10k, window
// 8) and global layers 1 and 3 (head size 32, proportional RoPE through
// rope_freqs, base 1M); layers 2 and 3 share the KV of layers 0 and 1; FFN
// widths 64 / 96 / 64 / 96; per-layer inputs of 8; layer output scales; final
// soft-cap 30. Tokenizer: gemma4 (SentencePiece-style BPE): the 256 <0xXX>
// byte tokens, U+2581, "a" "b" "c", merges "a b", "▁ ab", and "\n\n" whole;
// the image markers <|image> <image|> <|image|>; `with_audio`: the audio
// markers <|audio> <audio|> <|audio|> appended (the default vocabulary, and so
// the default model's weights, are unchanged).
inline std::vector<std::string> tiny_gemma4_tokens(bool with_audio = false) {
  std::vector<std::string> toks = {"<pad>", "<eos>", "<bos>", "<unk>", "<|turn>", "<turn|>", "<|image>", "<image|>",
                                   "<|image|>"};
  for (int b = 0; b < 256; ++b) {
    char name[8];
    std::snprintf(name, sizeof(name), "<0x%02X>", b);
    toks.emplace_back(name);
  }
  for (const char* s : {"\xE2\x96\x81", "a", "b", "c", "ab", "\xE2\x96\x81" "ab", "\n", "\n\n", "x", "y", "z"}) toks.emplace_back(s);
  if (with_audio) {
    for (const char* s : {"<|audio>", "<audio|>", "<|audio|>"}) toks.emplace_back(s);
  }
  return toks;
}
// embedding2: the EmbeddingGemma-2 variant (gemma-embedding2): bidirectional,
// mean pooling, KV heads 2 on the sliding layers and 1 on the global ones, no
// KV sharing, per-layer inputs without a token table, `output` [48, hidden].
// with_audio: the audio markers in the vocabulary (see tiny_gemma4_tokens).
// moe: the 26B-A4B layout: in every layer 8 routed experts (2 used) of 32
// beside the dense FFN, a merged expert gate|up, per-expert output scales,
// the router input scale and the extra FFN norms (pre_ffw_norm_2,
// post_ffw_norm_1 / _2); f32 expert tensors, from their own random stream
// (the other tensors are unchanged).
inline std::vector<uint8_t> tiny_gemma4_gguf(uint32_t seed = 31, bool embedding2 = false, bool with_audio = false,
                                             bool moe = false) {
  GgufWriter w;
  constexpr uint64_t NE = 8, NU = 2, EF = 32;
  const std::string a = embedding2 ? "gemma-embedding2" : "gemma4";
  constexpr uint64_t L = 4, H = 64, NH = 2, NKV = 1, HDG = 32, HDL = 16, PD = 8;
  const std::vector<uint64_t> ffn = {64, 96, 64, 96};
  w.kv_str("general.architecture", a);
  w.kv_str("general.name", "dynalm-tiny-gemma4");
  w.kv_u32(a + ".block_count", L);
  w.kv_u32(a + ".context_length", 512);
  w.kv_u32(a + ".embedding_length", H);
  w.kv_i32s(a + ".feed_forward_length", {64, 96, 64, 96});
  w.kv_u32(a + ".attention.head_count", NH);
  if (embedding2) {
    w.kv_i32s(a + ".attention.head_count_kv", {2, 1, 2, 1});
    w.kv_bool(a + ".attention.causal", false);
    w.kv_u32(a + ".pooling_type", 1);
  } else {
    w.kv_u32(a + ".attention.head_count_kv", NKV);
  }
  w.kv_f32(a + ".rope.freq_base", 1000000.0f);
  w.kv_f32(a + ".rope.freq_base_swa", 10000.0f);
  w.kv_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
  w.kv_u32(a + ".attention.key_length", HDG);
  w.kv_u32(a + ".attention.value_length", HDG);
  w.kv_u32(a + ".attention.key_length_swa", HDL);
  w.kv_u32(a + ".attention.value_length_swa", HDL);
  w.kv_u32(a + ".rope.dimension_count", HDG);
  w.kv_u32(a + ".rope.dimension_count_swa", HDL);
  w.kv_f32(a + ".final_logit_softcapping", 30.0f);
  w.kv_u32(a + ".attention.sliding_window", 8);
  w.kv_u32(a + ".attention.shared_kv_layers", embedding2 ? 0 : 2);
  w.kv_u32(a + ".embedding_length_per_layer_input", PD);
  w.kv_bools(a + ".attention.sliding_window_pattern", {true, false, true, false});
  if (moe) {
    w.kv_u32(a + ".expert_count", NE);
    w.kv_u32(a + ".expert_used_count", NU);
    w.kv_u32(a + ".expert_feed_forward_length", EF);
  }
  const std::vector<std::string> toks = tiny_gemma4_tokens(with_audio);
  std::vector<int32_t> types(toks.size(), 1);
  for (size_t i = 0; i < 9; ++i) types[i] = 3;
  for (size_t i = 9; i < 9 + 256; ++i) types[i] = 6;  // byte tokens
  if (with_audio) {
    for (size_t i = toks.size() - 3; i < toks.size(); ++i) types[i] = 3;  // the audio markers: control tokens
  }
  w.kv_str("tokenizer.ggml.model", "gemma4");
  w.kv_strs("tokenizer.ggml.tokens", toks);
  w.kv_i32s("tokenizer.ggml.token_type", types);
  w.kv_strs("tokenizer.ggml.merges", {"a b", "\xE2\x96\x81 ab"});
  w.kv_u32("tokenizer.ggml.bos_token_id", 2);
  w.kv_u32("tokenizer.ggml.eos_token_id", 1);
  w.kv_u32("tokenizer.ggml.padding_token_id", 0);
  w.kv_bool("tokenizer.ggml.add_bos_token", false);  // as llama.cpp, DynaLM adds BOS anyway
  w.kv_str("tokenizer.chat_template", "{{ '<|turn>' + role + '\\n' }}{{ '<turn|>' }}");
  const auto V = static_cast<uint64_t>(toks.size());
  Rng rng{seed};
  auto rnd = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto ones = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * rng.next();
    return v;
  };
  w.tensor("token_embd.weight", 8, {H, V}, q8_0_bytes(rnd(H * V, 0.5f)));
  w.tensor("output_norm.weight", 0, {H}, f32_bytes(ones(H)));
  std::vector<float> rf(HDG / 2);
  for (size_t i = 0; i < rf.size(); ++i) rf[i] = i < 4 ? 1.0f : 1e30f;  // proportional RoPE: only the first pairs turn
  w.tensor("rope_freqs.weight", 0, {HDG / 2}, f32_bytes(rf));
  if (!embedding2) w.tensor("per_layer_token_embd.weight", 8, {PD * L, V}, q8_0_bytes(rnd(PD * L * V, 0.5f)));
  if (embedding2) w.tensor("output.weight", 0, {H, 48}, f32_bytes(rnd(H * 48, 0.2f)));
  w.tensor("per_layer_model_proj.weight", 0, {H, PD * L}, f32_bytes(rnd(H * PD * L, 0.1f)));
  w.tensor("per_layer_proj_norm.weight", 0, {PD}, f32_bytes(ones(PD)));
  Rng erng{seed + 1000};
  auto ernd = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = erng.next() * scale;
    return v;
  };
  auto eones = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * erng.next();
    return v;
  };
  for (uint64_t l = 0; l < L; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const bool swa = l % 2 == 0, own = embedding2 || l < 2;
    const uint64_t hd = swa ? HDL : HDG, F = ffn[l];
    const uint64_t nkv = embedding2 ? (swa ? 2 : 1) : NKV;
    w.tensor(p + "attn_norm.weight", 0, {H}, f32_bytes(ones(H)));
    w.tensor(p + "attn_q.weight", 0, {H, NH * hd}, f32_bytes(rnd(H * NH * hd, 0.2f)));
    if (own) {
      w.tensor(p + "attn_k.weight", 0, {H, nkv * hd}, f32_bytes(rnd(H * nkv * hd, 0.2f)));
      if (l == 0 || embedding2) w.tensor(p + "attn_v.weight", 0, {H, nkv * hd}, f32_bytes(rnd(H * nkv * hd, 0.2f)));  // layer 1: V = K
      w.tensor(p + "attn_k_norm.weight", 0, {hd}, f32_bytes(ones(hd)));
    }
    w.tensor(p + "attn_q_norm.weight", 0, {hd}, f32_bytes(ones(hd)));
    w.tensor(p + "attn_output.weight", 0, {NH * hd, H}, f32_bytes(rnd(NH * hd * H, 0.15f)));
    w.tensor(p + "post_attention_norm.weight", 0, {H}, f32_bytes(ones(H)));
    w.tensor(p + "ffn_norm.weight", 0, {H}, f32_bytes(ones(H)));
    w.tensor(p + "ffn_gate.weight", 0, {H, F}, f32_bytes(rnd(H * F, 0.15f)));
    w.tensor(p + "ffn_up.weight", 0, {H, F}, f32_bytes(rnd(H * F, 0.15f)));
    w.tensor(p + "ffn_down.weight", 0, {F, H}, f32_bytes(rnd(F * H, 0.1f)));
    w.tensor(p + "post_ffw_norm.weight", 0, {H}, f32_bytes(ones(H)));
    w.tensor(p + "inp_gate.weight", 0, {H, PD}, f32_bytes(rnd(H * PD, 0.2f)));
    w.tensor(p + "proj.weight", 0, {PD, H}, f32_bytes(rnd(PD * H, 0.2f)));
    w.tensor(p + "post_norm.weight", 0, {H}, f32_bytes(ones(H)));
    w.tensor(p + "layer_output_scale.weight", 0, {1}, f32_bytes({0.5f + 0.1f * static_cast<float>(l)}));
    if (moe) {
      w.tensor(p + "ffn_gate_inp.weight", 0, {H, NE}, f32_bytes(ernd(H * NE, 0.5f)));
      w.tensor(p + "ffn_gate_inp.scale", 0, {H}, f32_bytes(eones(H)));
      w.tensor(p + "ffn_gate_up_exps.weight", 0, {H, 2 * EF, NE}, f32_bytes(ernd(H * 2 * EF * NE, 0.15f)));
      w.tensor(p + "ffn_down_exps.weight", 0, {EF, H, NE}, f32_bytes(ernd(EF * H * NE, 0.1f)));
      w.tensor(p + "ffn_down_exps.scale", 0, {NE}, f32_bytes(eones(NE)));
      w.tensor(p + "pre_ffw_norm_2.weight", 0, {H}, f32_bytes(eones(H)));
      w.tensor(p + "post_ffw_norm_1.weight", 0, {H}, f32_bytes(eones(H)));
      w.tensor(p + "post_ffw_norm_2.weight", 0, {H}, f32_bytes(eones(H)));
    }
  }
  return w.bytes();
}

// A tiny gemma4v mmproj for tiny_gemma4_gguf (projection to 64): patch 4,
// width 32 (2 heads of 16), FFN 64, 2 layers, 3 x 3 pooling, x / y position
// tables of 32; attn_q of layer 0 and the projection carry clamps.
// `with_audio`: a gemma4a audio encoder too (16 mels, conv channels 4 and 4,
// width 32 in 2 heads of 16, FFN 64, 2 layers, depthwise kernel 5, projection
// to 64; clamps on attn_q of layer 0, conv_pw1 of layer 1 and the input
// projection), from its own random stream (the vision tensors are unchanged).
// with_std: the pooled-row standardization v.std_bias / v.std_scale of the
// 26B-A4B mmproj, from its own random stream (the other tensors unchanged).
inline std::vector<uint8_t> tiny_gemma4v_mmproj_gguf(uint32_t seed = 37, bool with_audio = false, bool with_std = false) {
  GgufWriter w;
  constexpr uint64_t E = 32, F = 64, PS = 4, SIDE = 32, P = 64, HD = 16;
  w.kv_str("general.architecture", "clip");
  w.kv_str("clip.vision.projector_type", "gemma4v");
  w.kv_bool("clip.has_vision_encoder", true);
  w.kv_bool("clip.use_gelu", true);
  w.kv_u32("clip.vision.image_size", static_cast<uint32_t>(PS * SIDE));
  w.kv_u32("clip.vision.patch_size", static_cast<uint32_t>(PS));
  w.kv_u32("clip.vision.embedding_length", static_cast<uint32_t>(E));
  w.kv_u32("clip.vision.feed_forward_length", static_cast<uint32_t>(F));
  w.kv_u32("clip.vision.block_count", 2);
  w.kv_u32("clip.vision.attention.head_count", 2);
  w.kv_u32("clip.vision.projection_dim", static_cast<uint32_t>(P));
  w.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
  w.kv_f32s("clip.vision.image_mean", {0.0f, 0.0f, 0.0f});
  w.kv_f32s("clip.vision.image_std", {1.0f, 1.0f, 1.0f});
  Rng rng{seed};
  auto rnd = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto ones = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * rng.next();
    return v;
  };
  w.tensor("v.patch_embd.weight", 0, {PS, PS, 3, E}, f32_bytes(rnd(PS * PS * 3 * E, 0.2f)));
  w.tensor("v.position_embd.weight", 0, {E, SIDE, 2}, f32_bytes(rnd(E * SIDE * 2, 0.1f)));
  if (with_std) {
    Rng srng{seed + 500};
    std::vector<float> bias(E), scale(E);
    for (float& x : bias) x = 0.5f * srng.next();
    for (float& x : scale) x = 1.0f + 0.5f * srng.next();
    w.tensor("v.std_bias", 0, {E}, f32_bytes(bias));
    w.tensor("v.std_scale", 0, {E}, f32_bytes(scale));
  }
  for (int l = 0; l < 2; ++l) {
    const std::string p = "v.blk." + std::to_string(l) + ".";
    for (const char* n : {"ln1", "ln2", "attn_post_norm", "ffn_post_norm"}) w.tensor(p + n + ".weight", 0, {E}, f32_bytes(ones(E)));
    w.tensor(p + "attn_q_norm.weight", 0, {HD}, f32_bytes(ones(HD)));
    w.tensor(p + "attn_k_norm.weight", 0, {HD}, f32_bytes(ones(HD)));
    for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_out"}) w.tensor(p + n + ".weight", 8, {E, E}, q8_0_bytes(rnd(E * E, 0.2f)));
    w.tensor(p + "ffn_gate.weight", 8, {E, F}, q8_0_bytes(rnd(E * F, 0.2f)));
    w.tensor(p + "ffn_up.weight", 8, {E, F}, q8_0_bytes(rnd(E * F, 0.2f)));
    w.tensor(p + "ffn_down.weight", 8, {F, E}, q8_0_bytes(rnd(F * E, 0.15f)));
  }
  w.tensor("v.blk.0.attn_q.input_min", 0, {1}, f32_bytes({-0.5f}));
  w.tensor("v.blk.0.attn_q.input_max", 0, {1}, f32_bytes({0.5f}));
  w.tensor("mm.input_projection.weight", 8, {E, P}, q8_0_bytes(rnd(E * P, 0.2f)));
  w.tensor("mm.input_projection.output_min", 0, {1}, f32_bytes({-0.3f}));
  w.tensor("mm.input_projection.output_max", 0, {1}, f32_bytes({0.3f}));
  if (with_audio) {
    constexpr uint64_t M = 16, C0 = 4, C1 = 4, AH = 32, AF = 64, AHD = 16, K = 5;
    w.kv_bool("clip.has_audio_encoder", true);
    w.kv_str("clip.audio.projector_type", "gemma4a");
    w.kv_u32("clip.audio.num_mel_bins", static_cast<uint32_t>(M));
    w.kv_u32("clip.audio.embedding_length", static_cast<uint32_t>(AH));
    w.kv_u32("clip.audio.feed_forward_length", static_cast<uint32_t>(AF));
    w.kv_u32("clip.audio.block_count", 2);
    w.kv_u32("clip.audio.attention.head_count", 2);
    w.kv_u32("clip.audio.projection_dim", static_cast<uint32_t>(P));
    Rng ar{seed + 1000};
    auto arnd = [&](size_t n, float scale) {
      std::vector<float> v(n);
      for (float& x : v) x = ar.next() * scale;
      return v;
    };
    auto aones = [&](size_t n) {
      std::vector<float> v(n);
      for (float& x : v) x = 1.0f + 0.1f * ar.next();
      return v;
    };
    w.tensor("a.conv1d.0.weight", 0, {3, 3, 1, C0}, f32_bytes(arnd(9 * C0, 0.4f)));
    w.tensor("a.conv1d.0.norm.weight", 0, {C0}, f32_bytes(aones(C0)));
    w.tensor("a.conv1d.1.weight", 0, {3, 3, C0, C1}, f32_bytes(arnd(9 * C0 * C1, 0.3f)));
    w.tensor("a.conv1d.1.norm.weight", 0, {C1}, f32_bytes(aones(C1)));
    w.tensor("a.input_projection.weight", 0, {C1 * (M / 4), AH}, f32_bytes(arnd(C1 * (M / 4) * AH, 0.3f)));
    for (int l = 0; l < 2; ++l) {
      const std::string p = "a.blk." + std::to_string(l) + ".";
      for (const char* n : {"ffn_norm", "ffn_post_norm", "ffn_norm_1", "ffn_post_norm_1", "attn_pre_norm", "attn_post_norm",
                            "conv_norm", "norm_conv", "ln2"}) {
        w.tensor(p + n + ".weight", 0, {AH}, f32_bytes(aones(AH)));
      }
      w.tensor(p + "per_dim_scale.weight", 0, {AHD}, f32_bytes(aones(AHD)));
      for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_out", "attn_k_rel", "conv_pw2"}) {
        w.tensor(p + n + ".weight", 8, {AH, AH}, q8_0_bytes(arnd(AH * AH, 0.25f)));
      }
      w.tensor(p + "conv_pw1.weight", 8, {AH, 2 * AH}, q8_0_bytes(arnd(AH * 2 * AH, 0.25f)));
      w.tensor(p + "conv_dw.weight", 0, {K, AH}, f32_bytes(arnd(K * AH, 0.4f)));
      for (const char* sfx : {"", "_1"}) {
        w.tensor(p + "ffn_up" + sfx + ".weight", 8, {AH, AF}, q8_0_bytes(arnd(AH * AF, 0.25f)));
        w.tensor(p + "ffn_down" + sfx + ".weight", 8, {AF, AH}, q8_0_bytes(arnd(AF * AH, 0.2f)));
      }
    }
    w.tensor("a.blk.0.attn_q.input_min", 0, {1}, f32_bytes({-1.0f}));
    w.tensor("a.blk.0.attn_q.input_max", 0, {1}, f32_bytes({1.0f}));
    w.tensor("a.blk.1.conv_pw1.output_min", 0, {1}, f32_bytes({-0.8f}));
    w.tensor("a.blk.1.conv_pw1.output_max", 0, {1}, f32_bytes({0.8f}));
    w.tensor("a.pre_encode.out.weight", 8, {AH, P}, q8_0_bytes(arnd(AH * P, 0.25f)));
    w.tensor("a.pre_encode.out.bias", 0, {P}, f32_bytes(arnd(P, 0.1f)));
    w.tensor("mm.a.input_projection.weight", 8, {P, P}, q8_0_bytes(arnd(P * P, 0.2f)));
    w.tensor("mm.a.input_projection.input_min", 0, {1}, f32_bytes({-2.0f}));
    w.tensor("mm.a.input_projection.input_max", 0, {1}, f32_bytes({2.0f}));
  }
  return w.bytes();
}

// A tiny gemma4uv mmproj ("unified" Gemma 4 12B embedder) for
// tiny_gemma4_gguf: base patch 4 with 3 x 3 merging (12-pixel patches of 432
// values), width 64, x / y position tables of 32, projection to 64, no ViT
// layers. The patch linear is fp32 with a bias, the projection Q8_0.
inline std::vector<uint8_t> tiny_gemma4uv_mmproj_gguf(uint32_t seed = 41) {
  GgufWriter w;
  constexpr uint64_t E = 64, PS = 4, K = 3 * (PS * 3) * (PS * 3), SIDE = 32, P = 64;
  w.kv_str("general.architecture", "clip");
  w.kv_str("clip.vision.projector_type", "gemma4uv");
  w.kv_bool("clip.has_vision_encoder", true);
  w.kv_bool("clip.use_gelu", true);
  w.kv_u32("clip.vision.image_size", static_cast<uint32_t>(PS * SIDE));
  w.kv_u32("clip.vision.patch_size", static_cast<uint32_t>(PS));
  w.kv_u32("clip.vision.embedding_length", static_cast<uint32_t>(E));
  w.kv_u32("clip.vision.feed_forward_length", 0);
  w.kv_u32("clip.vision.block_count", 0);
  w.kv_u32("clip.vision.attention.head_count", 0);
  w.kv_u32("clip.vision.projection_dim", static_cast<uint32_t>(P));
  w.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
  w.kv_f32s("clip.vision.image_mean", {0.0f, 0.0f, 0.0f});
  w.kv_f32s("clip.vision.image_std", {1.0f, 1.0f, 1.0f});
  Rng rng{seed};
  auto rnd = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto ones = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * rng.next();
    return v;
  };
  w.tensor("v.patch_norm.1.weight", 0, {K}, f32_bytes(ones(K)));
  w.tensor("v.patch_norm.1.bias", 0, {K}, f32_bytes(rnd(K, 0.1f)));
  w.tensor("v.patch_embd.weight", 0, {K, E}, f32_bytes(rnd(K * E, 0.1f)));
  w.tensor("v.patch_embd.bias", 0, {E}, f32_bytes(rnd(E, 0.1f)));
  w.tensor("v.patch_norm.2.weight", 0, {E}, f32_bytes(ones(E)));
  w.tensor("v.patch_norm.2.bias", 0, {E}, f32_bytes(rnd(E, 0.1f)));
  w.tensor("v.position_embd.weight", 0, {E, SIDE, 2}, f32_bytes(rnd(E * SIDE * 2, 0.5f)));
  w.tensor("v.patch_norm.3.weight", 0, {E}, f32_bytes(ones(E)));
  w.tensor("v.patch_norm.3.bias", 0, {E}, f32_bytes(rnd(E, 0.1f)));
  w.tensor("mm.input_projection.weight", 8, {E, P}, q8_0_bytes(rnd(E * P, 0.2f)));
  return w.bytes();
}

// A tiny qwen3vl_merger mmproj (clip) for the qwen3vl TinyModelSpec: patch 4,
// a 16 x 16 learned position grid (64-pixel images), 2 layers of width 32
// (2 heads of 16), FFN 64; layer 0 feeds a deepstack merger. Output rows:
// (1 + 1) * proj_dim values (proj_dim = the text model's hidden size).
inline std::vector<uint8_t> tiny_qwen3vl_mmproj_gguf(int32_t proj_dim = 128, uint32_t seed = 29) {
  GgufWriter w;
  constexpr uint64_t E = 32, F = 64, PS = 4, SIDE = 16, M = 4 * E;
  const auto P = static_cast<uint64_t>(proj_dim);
  w.kv_str("general.architecture", "clip");
  w.kv_str("clip.projector_type", "qwen3vl_merger");
  w.kv_bool("clip.has_vision_encoder", true);
  w.kv_bool("clip.use_gelu", true);
  w.kv_u32("clip.vision.image_size", static_cast<uint32_t>(PS * SIDE));
  w.kv_u32("clip.vision.patch_size", static_cast<uint32_t>(PS));
  w.kv_u32("clip.vision.embedding_length", static_cast<uint32_t>(E));
  w.kv_u32("clip.vision.feed_forward_length", static_cast<uint32_t>(F));
  w.kv_u32("clip.vision.block_count", 2);
  w.kv_u32("clip.vision.attention.head_count", 2);
  w.kv_u32("clip.vision.projection_dim", static_cast<uint32_t>(P));
  w.kv_u32("clip.vision.spatial_merge_size", 2);
  w.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
  w.kv_f32s("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
  w.kv_f32s("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
  w.kv_bools("clip.vision.is_deepstack_layers", {true, false});
  Rng rng{seed};
  auto rnd = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto ones = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * rng.next();
    return v;
  };
  w.tensor("v.patch_embd.weight", 0, {PS, PS, 3, E}, f32_bytes(rnd(PS * PS * 3 * E, 0.2f)));
  w.tensor("v.patch_embd.weight.1", 0, {PS, PS, 3, E}, f32_bytes(rnd(PS * PS * 3 * E, 0.2f)));
  w.tensor("v.patch_embd.bias", 0, {E}, f32_bytes(rnd(E, 0.05f)));
  w.tensor("v.position_embd.weight", 0, {E, SIDE * SIDE}, f32_bytes(rnd(E * SIDE * SIDE, 0.1f)));
  for (int l = 0; l < 2; ++l) {
    const std::string p = "v.blk." + std::to_string(l) + ".";
    w.tensor(p + "ln1.weight", 0, {E}, f32_bytes(ones(E)));
    w.tensor(p + "ln1.bias", 0, {E}, f32_bytes(rnd(E, 0.02f)));
    w.tensor(p + "attn_qkv.weight", 8, {E, 3 * E}, q8_0_bytes(rnd(E * 3 * E, 0.2f)));
    w.tensor(p + "attn_qkv.bias", 0, {3 * E}, f32_bytes(rnd(3 * E, 0.02f)));
    w.tensor(p + "attn_out.weight", 8, {E, E}, q8_0_bytes(rnd(E * E, 0.2f)));
    w.tensor(p + "attn_out.bias", 0, {E}, f32_bytes(rnd(E, 0.02f)));
    w.tensor(p + "ln2.weight", 0, {E}, f32_bytes(ones(E)));
    w.tensor(p + "ln2.bias", 0, {E}, f32_bytes(rnd(E, 0.02f)));
    w.tensor(p + "ffn_up.weight", 8, {E, F}, q8_0_bytes(rnd(E * F, 0.2f)));
    w.tensor(p + "ffn_up.bias", 0, {F}, f32_bytes(rnd(F, 0.02f)));
    w.tensor(p + "ffn_down.weight", 8, {F, E}, q8_0_bytes(rnd(F * E, 0.15f)));
    w.tensor(p + "ffn_down.bias", 0, {E}, f32_bytes(rnd(E, 0.02f)));
  }
  w.tensor("v.post_ln.weight", 0, {E}, f32_bytes(ones(E)));
  w.tensor("v.post_ln.bias", 0, {E}, f32_bytes(rnd(E, 0.02f)));
  w.tensor("v.deepstack.0.norm.weight", 0, {M}, f32_bytes(ones(M)));
  w.tensor("v.deepstack.0.norm.bias", 0, {M}, f32_bytes(rnd(M, 0.02f)));
  for (const std::string p : {"v.deepstack.0.fc", "mm."}) {
    const bool ds = p == "v.deepstack.0.fc";
    w.tensor(p + (ds ? "1" : "0") + ".weight", 8, {M, M}, q8_0_bytes(rnd(M * M, 0.1f)));
    w.tensor(p + (ds ? "1" : "0") + ".bias", 0, {M}, f32_bytes(rnd(M, 0.02f)));
    w.tensor(p + "2.weight", 8, {M, P}, q8_0_bytes(rnd(M * P, 0.1f)));
    w.tensor(p + "2.bias", 0, {P}, f32_bytes(rnd(P, 0.02f)));
  }
  return w.bytes();
}

// An uncompressed 24-bit BMP of an RGB image (row-major, top row first).
inline std::vector<uint8_t> bmp_bytes(int32_t width, int32_t height, const std::vector<uint8_t>& rgb) {
  const int32_t row = (width * 3 + 3) / 4 * 4;
  const auto size = static_cast<uint32_t>(54 + row * height);
  std::vector<uint8_t> b(size, 0);
  auto u32 = [&](size_t at, uint32_t v) { for (int i = 0; i < 4; ++i) b[at + i] = static_cast<uint8_t>(v >> (8 * i)); };
  auto u16 = [&](size_t at, uint16_t v) { b[at] = static_cast<uint8_t>(v); b[at + 1] = static_cast<uint8_t>(v >> 8); };
  b[0] = 'B';
  b[1] = 'M';
  u32(2, size);
  u32(10, 54);
  u32(14, 40);
  u32(18, static_cast<uint32_t>(width));
  u32(22, static_cast<uint32_t>(height));
  u16(26, 1);
  u16(28, 24);
  for (int32_t y = 0; y < height; ++y) {  // bottom-up rows, BGR
    uint8_t* dst = b.data() + 54 + static_cast<size_t>(height - 1 - y) * static_cast<size_t>(row);
    for (int32_t x = 0; x < width; ++x) {
      const uint8_t* s = rgb.data() + (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3;
      dst[x * 3 + 0] = s[2];
      dst[x * 3 + 1] = s[1];
      dst[x * 3 + 2] = s[0];
    }
  }
  return b;
}

// A tiny synthetic EmbeddingGemma GGUF (arch gemma-embedding): 2 layers,
// hidden 128, 4 query heads / 2 KV heads of 32, FFN 256, non-causal attention,
// mean pooling, sandwich norms, QK-norm, and two dense projection heads
// (128 -> 256 -> 64) for testing pooled embeddings and /v1/embeddings offline.
inline std::vector<uint8_t> tiny_gemma_embedding_gguf(bool with_dense = true, uint32_t seed = 13) {
  GgufWriter w;
  const std::string a = "gemma-embedding";
  constexpr int32_t kLayers = 2, kHidden = 128, kHeads = 4, kKvHeads = 2, kFfn = 256, kMid = 256, kOut = 64;
  constexpr int32_t kHd = kHidden / kHeads, kKvd = kHd * kKvHeads;
  w.kv_str("general.architecture", a);
  w.kv_str("general.name", "dynalm-tiny-gemma-embedding");
  w.kv_u32(a + ".block_count", kLayers);
  w.kv_u32(a + ".context_length", 1024);
  w.kv_u32(a + ".embedding_length", kHidden);
  w.kv_u32(a + ".feed_forward_length", kFfn);
  w.kv_u32(a + ".attention.head_count", kHeads);
  w.kv_u32(a + ".attention.head_count_kv", kKvHeads);
  w.kv_u32(a + ".attention.sliding_window", 64);
  w.kv_f32(a + ".rope.freq_base", 1000000.0f);
  w.kv_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
  w.kv_bool(a + ".attention.causal", false);
  w.kv_u32(a + ".pooling_type", 1);  // mean pooling
  std::vector<std::string> toks = byte_tokens();
  std::vector<int32_t> types(toks.size(), 1);
  for (const char* special : {"<|endoftext|>", "<|im_start|>", "<|im_end|>"}) {
    toks.emplace_back(special);
    types.push_back(3);
  }
  const auto vocab = static_cast<uint64_t>(toks.size());
  w.kv_str("tokenizer.ggml.model", "gpt2");
  w.kv_str("tokenizer.ggml.pre", "qwen2");
  w.kv_strs("tokenizer.ggml.tokens", toks);
  w.kv_i32s("tokenizer.ggml.token_type", types);
  w.kv_strs("tokenizer.ggml.merges", {});
  w.kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(vocab - 1));
  w.kv_bool("tokenizer.ggml.add_bos_token", false);

  Rng rng{seed};
  auto rnd = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto ones = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * rng.next();
    return v;
  };
  w.tensor("token_embd.weight", 8, {kHidden, vocab}, q8_0_bytes(rnd(kHidden * vocab, 0.5f)));
  w.tensor("output_norm.weight", 0, {kHidden}, f32_bytes(ones(kHidden)));
  if (with_dense) {
    w.tensor("dense_2.weight", 8, {kHidden, kMid}, q8_0_bytes(rnd(kHidden * kMid, 0.1f)));
    w.tensor("dense_3.weight", 8, {kMid, kOut}, q8_0_bytes(rnd(kMid * kOut, 0.1f)));
  }
  for (int l = 0; l < kLayers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    w.tensor(p + "attn_norm.weight", 0, {kHidden}, f32_bytes(ones(kHidden)));
    w.tensor(p + "attn_q.weight", 8, {kHidden, kHidden}, q8_0_bytes(rnd(kHidden * kHidden, 0.15f)));
    w.tensor(p + "attn_k.weight", 8, {kHidden, kKvd}, q8_0_bytes(rnd(kHidden * kKvd, 0.15f)));
    w.tensor(p + "attn_v.weight", 8, {kHidden, kKvd}, q8_0_bytes(rnd(kHidden * kKvd, 0.15f)));
    w.tensor(p + "attn_q_norm.weight", 0, {kHd}, f32_bytes(ones(kHd)));
    w.tensor(p + "attn_k_norm.weight", 0, {kHd}, f32_bytes(ones(kHd)));
    w.tensor(p + "attn_output.weight", 8, {kHidden, kHidden}, q8_0_bytes(rnd(kHidden * kHidden, 0.1f)));
    w.tensor(p + "post_attention_norm.weight", 0, {kHidden}, f32_bytes(ones(kHidden)));
    w.tensor(p + "ffn_norm.weight", 0, {kHidden}, f32_bytes(ones(kHidden)));
    w.tensor(p + "ffn_gate.weight", 8, {kHidden, kFfn}, q8_0_bytes(rnd(kHidden * kFfn, 0.12f)));
    w.tensor(p + "ffn_up.weight", 8, {kHidden, kFfn}, q8_0_bytes(rnd(kHidden * kFfn, 0.12f)));
    w.tensor(p + "ffn_down.weight", 8, {kFfn, kHidden}, q8_0_bytes(rnd(kFfn * kHidden, 0.08f)));
    w.tensor(p + "post_ffw_norm.weight", 0, {kHidden}, f32_bytes(ones(kHidden)));
  }
  return w.bytes();
}

// A tiny synthetic Nomic-BERT GGUF (arch nomic-bert): 2 layers, hidden 128,
// 4 heads of 32, FFN 256, BERT WordPiece tokenizer ('▁' word-start prefix),
// token_types, token_embd_norm, fused Q|K|V, post-LayerNorm, RoPE, SwiGLU FFN,
// non-causal attention, and mean pooling.
inline std::vector<uint8_t> tiny_nomic_bert_gguf(uint32_t seed = 17) {
  GgufWriter w;
  const std::string a = "nomic-bert";
  constexpr int32_t kLayers = 2, kHidden = 128, kHeads = 4, kFfn = 256;
  w.kv_str("general.architecture", a);
  w.kv_str("general.name", "dynalm-tiny-nomic-bert");
  w.kv_u32(a + ".block_count", kLayers);
  w.kv_u32(a + ".context_length", 1024);
  w.kv_u32(a + ".embedding_length", kHidden);
  w.kv_u32(a + ".feed_forward_length", kFfn);
  w.kv_u32(a + ".attention.head_count", kHeads);
  w.kv_f32(a + ".rope.freq_base", 1000.0f);
  w.kv_f32(a + ".attention.layer_norm_epsilon", 1e-12f);
  w.kv_bool(a + ".attention.causal", false);
  w.kv_u32(a + ".pooling_type", 1);  // mean pooling

  const std::string P = "\xE2\x96\x81";
  std::vector<std::string> toks = {"[PAD]", "[UNK]", "[CLS]", "[SEP]",
                                   P + "hello", P + "world", P + "bak", "e", P + "?", P + "!",
                                   P + "\xCF\x89" "cole"};  // "▁ωcole"
  std::vector<int32_t> types = {3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1};
  const auto vocab = static_cast<uint64_t>(toks.size());
  w.kv_str("tokenizer.ggml.model", "bert");
  w.kv_strs("tokenizer.ggml.tokens", toks);
  w.kv_i32s("tokenizer.ggml.token_type", types);
  w.kv_u32("tokenizer.ggml.padding_token_id", 0);
  w.kv_u32("tokenizer.ggml.unknown_token_id", 1);
  w.kv_u32("tokenizer.ggml.bos_token_id", 2);
  w.kv_u32("tokenizer.ggml.eos_token_id", 3);

  Rng rng{seed};
  auto rnd = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto ones = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * rng.next();
    return v;
  };
  auto zeros = [&](size_t n) { return std::vector<float>(n, 0.0f); };

  w.tensor("token_embd.weight", 8, {kHidden, vocab}, q8_0_bytes(rnd(kHidden * vocab, 0.5f)));
  w.tensor("token_types.weight", 0, {kHidden, 2}, f32_bytes(rnd(kHidden * 2, 0.1f)));
  w.tensor("token_embd_norm.weight", 0, {kHidden}, f32_bytes(ones(kHidden)));
  w.tensor("token_embd_norm.bias", 0, {kHidden}, f32_bytes(zeros(kHidden)));
  for (int l = 0; l < kLayers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    w.tensor(p + "attn_qkv.weight", 8, {kHidden, 3 * kHidden}, q8_0_bytes(rnd(kHidden * 3 * kHidden, 0.12f)));
    w.tensor(p + "attn_output.weight", 8, {kHidden, kHidden}, q8_0_bytes(rnd(kHidden * kHidden, 0.1f)));
    w.tensor(p + "attn_output_norm.weight", 0, {kHidden}, f32_bytes(ones(kHidden)));
    w.tensor(p + "attn_output_norm.bias", 0, {kHidden}, f32_bytes(zeros(kHidden)));
    w.tensor(p + "ffn_gate.weight", 8, {kHidden, kFfn}, q8_0_bytes(rnd(kHidden * kFfn, 0.12f)));
    w.tensor(p + "ffn_up.weight", 8, {kHidden, kFfn}, q8_0_bytes(rnd(kHidden * kFfn, 0.12f)));
    w.tensor(p + "ffn_down.weight", 8, {kFfn, kHidden}, q8_0_bytes(rnd(kFfn * kHidden, 0.08f)));
    w.tensor(p + "layer_output_norm.weight", 0, {kHidden}, f32_bytes(ones(kHidden)));
    w.tensor(p + "layer_output_norm.bias", 0, {kHidden}, f32_bytes(zeros(kHidden)));
  }
  return w.bytes();
}

// A tiny synthetic BERT / BGE GGUF (arch bert): 2 layers, hidden 128, 4 heads
// of 32, FFN 256, learned position embeddings, no RoPE, separate Q/K/V with
// biases, plain GELU MLP with biases, post-LayerNorm, CLS pooling, and no
// explicit bos/eos keys (relies on [CLS] and `seperator_token_id` fallback).
// `cross_encoder`: a BERT reranker as ms-marco-MiniLM converts: no pooling_type, a pooler
// (cls.weight / cls.bias, tanh) and a one-label classifier stored as [hidden], EOS between
// and after the pair, and token types used for the document.
// `pos_rows`: rows of the position table (context_length is always 128).
inline std::vector<uint8_t> tiny_bert_bge_gguf(uint32_t seed = 23, bool cross_encoder = false,
                                               uint64_t pos_rows = 128) {
  GgufWriter w;
  const std::string a = "bert";
  constexpr int32_t kLayers = 2, kHidden = 128, kHeads = 4, kFfn = 256, kCtx = 128;
  w.kv_str("general.architecture", a);
  w.kv_str("general.name", "dynalm-tiny-bge");
  w.kv_u32(a + ".block_count", kLayers);
  w.kv_u32(a + ".context_length", kCtx);
  w.kv_u32(a + ".embedding_length", kHidden);
  w.kv_u32(a + ".feed_forward_length", kFfn);
  w.kv_u32(a + ".attention.head_count", kHeads);
  w.kv_f32(a + ".attention.layer_norm_epsilon", 1e-12f);
  w.kv_bool(a + ".attention.causal", false);
  if (cross_encoder) {
    w.kv_strs(a + ".classifier.output_labels", {"LABEL_0"});
    w.kv_bool("tokenizer.ggml.add_eos_token", true);
    w.kv_bool("tokenizer.ggml.add_sep_token", false);
  } else {
    w.kv_u32(a + ".pooling_type", 2);  // CLS pooling
  }

  const std::string P = "\xE2\x96\x81";
  std::vector<std::string> toks = {"[PAD]", "[UNK]", "[CLS]", "[SEP]",
                                   P + "hello", P + "world", P + "bak", "e", P + "?"};
  std::vector<int32_t> types = {3, 3, 3, 3, 1, 1, 1, 1, 1};
  const auto vocab = static_cast<uint64_t>(toks.size());
  w.kv_str("tokenizer.ggml.model", "bert");
  w.kv_strs("tokenizer.ggml.tokens", toks);
  w.kv_i32s("tokenizer.ggml.token_type", types);
  w.kv_u32("tokenizer.ggml.padding_token_id", 0);
  w.kv_u32("tokenizer.ggml.unknown_token_id", 1);
  w.kv_u32("tokenizer.ggml.seperator_token_id", 3);  // llama.cpp spelling

  Rng rng{seed};
  auto rnd = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto ones = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * rng.next();
    return v;
  };
  auto zeros = [&](size_t n) { return std::vector<float>(n, 0.0f); };

  w.tensor("token_embd.weight", 8, {kHidden, vocab}, q8_0_bytes(rnd(kHidden * vocab, 0.5f)));
  w.tensor("token_types.weight", 0, {kHidden, 2}, f32_bytes(rnd(kHidden * 2, 0.1f)));
  w.tensor("position_embd.weight", 0, {kHidden, pos_rows},
           f32_bytes(rnd(kHidden * pos_rows, 0.05f)));
  w.tensor("token_embd_norm.weight", 0, {kHidden}, f32_bytes(ones(kHidden)));
  w.tensor("token_embd_norm.bias", 0, {kHidden}, f32_bytes(zeros(kHidden)));
  for (int l = 0; l < kLayers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    w.tensor(p + "attn_q.weight", 8, {kHidden, kHidden}, q8_0_bytes(rnd(kHidden * kHidden, 0.12f)));
    w.tensor(p + "attn_k.weight", 8, {kHidden, kHidden}, q8_0_bytes(rnd(kHidden * kHidden, 0.12f)));
    w.tensor(p + "attn_v.weight", 8, {kHidden, kHidden}, q8_0_bytes(rnd(kHidden * kHidden, 0.12f)));
    w.tensor(p + "attn_q.bias", 0, {kHidden}, f32_bytes(zeros(kHidden)));
    w.tensor(p + "attn_k.bias", 0, {kHidden}, f32_bytes(zeros(kHidden)));
    w.tensor(p + "attn_v.bias", 0, {kHidden}, f32_bytes(zeros(kHidden)));
    w.tensor(p + "attn_output.weight", 8, {kHidden, kHidden}, q8_0_bytes(rnd(kHidden * kHidden, 0.1f)));
    w.tensor(p + "attn_output.bias", 0, {kHidden}, f32_bytes(zeros(kHidden)));
    w.tensor(p + "attn_output_norm.weight", 0, {kHidden}, f32_bytes(ones(kHidden)));
    w.tensor(p + "attn_output_norm.bias", 0, {kHidden}, f32_bytes(zeros(kHidden)));
    w.tensor(p + "ffn_up.weight", 8, {kHidden, kFfn}, q8_0_bytes(rnd(kHidden * kFfn, 0.12f)));
    w.tensor(p + "ffn_up.bias", 0, {kFfn}, f32_bytes(zeros(kFfn)));
    w.tensor(p + "ffn_down.weight", 8, {kFfn, kHidden}, q8_0_bytes(rnd(kFfn * kHidden, 0.08f)));
    w.tensor(p + "ffn_down.bias", 0, {kHidden}, f32_bytes(zeros(kHidden)));
    w.tensor(p + "layer_output_norm.weight", 0, {kHidden}, f32_bytes(ones(kHidden)));
    w.tensor(p + "layer_output_norm.bias", 0, {kHidden}, f32_bytes(zeros(kHidden)));
  }
  if (cross_encoder) {
    w.tensor("cls.weight", 0, {kHidden, kHidden}, f32_bytes(rnd(kHidden * kHidden, 0.2f)));
    w.tensor("cls.bias", 0, {kHidden}, f32_bytes(rnd(kHidden, 0.1f)));
    w.tensor("cls.output.weight", 0, {kHidden}, f32_bytes(rnd(kHidden, 0.5f)));
    w.tensor("cls.output.bias", 0, {1}, f32_bytes({0.25f}));
  }
  return w.bytes();
}

// A tiny synthetic DeepSeek-V2/V3 GGUF (arch deepseek2): 3 layers, hidden 128,
// 4 heads, multi-head latent attention (q_lora 64, kv_lora 64, nope 32, rope 16,
// v 32), YaRN (factor 4), one dense layer, then 8 routed experts (2 used) and
// one shared expert. Q8_0 matrices, f32 norms and router, the byte vocabulary
// with the DeepSeek-V3 pre-tokenizer. The same seed gives the same weights for
// every variant, so `split_kv_b` and the legacy layout must give the same text.
// Teacher-forced on wikitext (2026-11-06), DynaLM's CPU path differed from
// llama.cpp b11695 on these files less than llama.cpp's own MLA and non-MLA
// paths differ from each other.
struct TinyDeepSeekSpec {
  bool sigmoid = true;      // V3 routing: sigmoid, selection bias, normalized, x2.5
  bool split_kv_b = false;  // attn_k_b / attn_v_b (new GGUFs), else attn_kv_b
  uint32_t seed = 11;
};

inline std::vector<uint8_t> tiny_deepseek_gguf(const TinyDeepSeekSpec& m = {}) {
  constexpr uint64_t L = 3, H = 128, NH = 4, QL = 64, KVL = 64, NOPE = 32, ROPE = 16, VD = 32;
  constexpr uint64_t FFN = 256, NE = 8, NU = 2, EF = 64;
  GgufWriter w;
  const std::string a = "deepseek2";
  w.kv_str("general.architecture", a);
  w.kv_str("general.name", "dynalm-tiny-deepseek-test");
  w.kv_u32(a + ".block_count", L);
  w.kv_u32(a + ".context_length", 4096);
  w.kv_u32(a + ".embedding_length", H);
  w.kv_u32(a + ".feed_forward_length", FFN);
  w.kv_u32(a + ".attention.head_count", NH);
  w.kv_f32(a + ".rope.freq_base", 10000.0f);
  w.kv_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
  w.kv_u32(a + ".rope.dimension_count", ROPE);
  if (m.split_kv_b) {  // the absorbed geometry, as llama.cpp's converter now writes it
    w.kv_u32(a + ".attention.head_count_kv", 1);
    w.kv_u32(a + ".attention.key_length", KVL + ROPE);
    w.kv_u32(a + ".attention.value_length", KVL);
    w.kv_u32(a + ".attention.key_length_mla", NOPE + ROPE);
    w.kv_u32(a + ".attention.value_length_mla", VD);
  } else {
    w.kv_u32(a + ".attention.head_count_kv", NH);
    w.kv_u32(a + ".attention.key_length", NOPE + ROPE);
    w.kv_u32(a + ".attention.value_length", VD);
  }
  w.kv_u32(a + ".attention.q_lora_rank", QL);
  w.kv_u32(a + ".attention.kv_lora_rank", KVL);
  w.kv_u32(a + ".leading_dense_block_count", 1);
  w.kv_u32(a + ".expert_count", NE);
  w.kv_u32(a + ".expert_used_count", NU);
  w.kv_u32(a + ".expert_shared_count", 1);
  w.kv_u32(a + ".expert_feed_forward_length", EF);
  if (m.sigmoid) {
    w.kv_f32(a + ".expert_weights_scale", 2.5f);
    w.kv_bool(a + ".expert_weights_norm", true);
    w.kv_u32(a + ".expert_gating_func", 2);
  }
  w.kv_str(a + ".rope.scaling.type", "yarn");
  w.kv_f32(a + ".rope.scaling.factor", 4.0f);
  w.kv_u32(a + ".rope.scaling.original_context_length", 1024);
  w.kv_f32(a + ".rope.scaling.yarn_log_multiplier", 0.1f);
  std::vector<std::string> toks = byte_tokens();
  std::vector<int32_t> types(toks.size(), 1);
  for (const char* special : {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"}) {
    toks.emplace_back(special);
    types.push_back(3);
  }
  const auto V = static_cast<uint64_t>(toks.size());
  w.kv_str("tokenizer.ggml.model", "gpt2");
  w.kv_str("tokenizer.ggml.pre", "deepseek-v3");
  w.kv_strs("tokenizer.ggml.tokens", toks);
  w.kv_i32s("tokenizer.ggml.token_type", types);
  w.kv_strs("tokenizer.ggml.merges", {});
  w.kv_u32("tokenizer.ggml.bos_token_id", 256);
  w.kv_u32("tokenizer.ggml.eos_token_id", 257);
  w.kv_bool("tokenizer.ggml.add_bos_token", true);

  Rng rng{m.seed};
  auto rnd = [&](uint64_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto ones = [&](uint64_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * rng.next();
    return v;
  };
  // Q8_0 rounds the values; the split layout stores what the legacy one decodes to.
  auto q8_values = [](const std::vector<float>& v) {
    const std::vector<uint8_t> q = q8_0_bytes(v);
    std::vector<float> o(v.size());
    for (size_t b = 0; b < v.size() / 32; ++b) {
      const uint8_t* blk = q.data() + b * 34;
      const uint16_t h = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
      const uint32_t e = (h >> 10) & 0x1f, mant = h & 0x3ff;
      const float d = e == 0 ? std::ldexp(static_cast<float>(mant), -24)
                             : std::ldexp(static_cast<float>(mant | 0x400), static_cast<int>(e) - 25);
      for (size_t i = 0; i < 32; ++i) o[b * 32 + i] = d * static_cast<float>(static_cast<int8_t>(blk[2 + i]));
    }
    return o;
  };
  w.tensor("token_embd.weight", 8, {H, V}, q8_0_bytes(rnd(H * V, 1.0f)));
  w.tensor("output_norm.weight", 0, {H}, f32_bytes(ones(H)));
  w.tensor("output.weight", 8, {H, V}, q8_0_bytes(rnd(H * V, 0.2f)));
  for (uint64_t l = 0; l < L; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    w.tensor(p + "attn_norm.weight", 0, {H}, f32_bytes(ones(H)));
    w.tensor(p + "attn_q_a.weight", 8, {H, QL}, q8_0_bytes(rnd(H * QL, 0.15f)));
    w.tensor(p + "attn_q_a_norm.weight", 0, {QL}, f32_bytes(ones(QL)));
    w.tensor(p + "attn_q_b.weight", 8, {QL, NH * (NOPE + ROPE)}, q8_0_bytes(rnd(QL * NH * (NOPE + ROPE), 0.2f)));
    w.tensor(p + "attn_kv_a_mqa.weight", 8, {H, KVL + ROPE}, q8_0_bytes(rnd(H * (KVL + ROPE), 0.15f)));
    w.tensor(p + "attn_kv_a_norm.weight", 0, {KVL}, f32_bytes(ones(KVL)));
    // attn_kv_b rows, per head: NOPE key rows then VD value rows, KVL wide.
    const std::vector<float> kvb = rnd(NH * (NOPE + VD) * KVL, 0.2f);
    if (m.split_kv_b) {
      const std::vector<float> dq = q8_values(kvb);
      std::vector<uint8_t> kb;
      std::vector<float> vb;
      for (uint64_t h = 0; h < NH; ++h) {
        const uint64_t base = h * (NOPE + VD) * KVL;
        for (uint64_t j = 0; j < KVL; ++j) {
          for (uint64_t i = 0; i < NOPE; ++i) {
            const uint16_t x = to_half(dq[base + i * KVL + j]);
            kb.push_back(static_cast<uint8_t>(x & 0xff));
            kb.push_back(static_cast<uint8_t>(x >> 8));
          }
        }
        vb.insert(vb.end(), kvb.begin() + static_cast<std::ptrdiff_t>(base + NOPE * KVL),
                  kvb.begin() + static_cast<std::ptrdiff_t>(base + (NOPE + VD) * KVL));
      }
      w.tensor(p + "attn_k_b.weight", 1, {NOPE, KVL, NH}, kb);
      w.tensor(p + "attn_v_b.weight", 8, {KVL, VD, NH}, q8_0_bytes(vb));
    } else {
      w.tensor(p + "attn_kv_b.weight", 8, {KVL, NH * (NOPE + VD)}, q8_0_bytes(kvb));
    }
    w.tensor(p + "attn_output.weight", 8, {NH * VD, H}, q8_0_bytes(rnd(NH * VD * H, 0.15f)));
    w.tensor(p + "ffn_norm.weight", 0, {H}, f32_bytes(ones(H)));
    if (l == 0) {
      w.tensor(p + "ffn_gate.weight", 8, {H, FFN}, q8_0_bytes(rnd(H * FFN, 0.12f)));
      w.tensor(p + "ffn_up.weight", 8, {H, FFN}, q8_0_bytes(rnd(H * FFN, 0.12f)));
      w.tensor(p + "ffn_down.weight", 8, {FFN, H}, q8_0_bytes(rnd(FFN * H, 0.08f)));
      continue;
    }
    w.tensor(p + "ffn_gate_inp.weight", 0, {H, NE}, f32_bytes(rnd(H * NE, 0.5f)));
    if (m.sigmoid) w.tensor(p + "exp_probs_b.bias", 0, {NE}, f32_bytes(rnd(NE, 0.3f)));
    w.tensor(p + "ffn_gate_exps.weight", 8, {H, EF, NE}, q8_0_bytes(rnd(H * EF * NE, 0.12f)));
    w.tensor(p + "ffn_up_exps.weight", 8, {H, EF, NE}, q8_0_bytes(rnd(H * EF * NE, 0.12f)));
    w.tensor(p + "ffn_down_exps.weight", 8, {EF, H, NE}, q8_0_bytes(rnd(EF * H * NE, 0.08f)));
    w.tensor(p + "ffn_gate_shexp.weight", 8, {H, EF}, q8_0_bytes(rnd(H * EF, 0.12f)));
    w.tensor(p + "ffn_up_shexp.weight", 8, {H, EF}, q8_0_bytes(rnd(H * EF, 0.12f)));
    w.tensor(p + "ffn_down_shexp.weight", 8, {EF, H}, q8_0_bytes(rnd(EF * H, 0.08f)));
  }
  return w.bytes();
}

// A tiny synthetic LFM3 GGUF (arch lfm3): 4 layers (short convolution,
// sliding-window attention, short convolution, full attention), hidden 128,
// 4 query heads / 2 KV heads of 32, short convolution l_cache 4, window 8
// (RoPE base 10k; full layers: base 1e6 times rope_freqs), per-head output
// gates, sandwich norms, FFN 192, tied output. `f32_weights`: every matrix f32,
// else Q8_0. The byte vocabulary with ChatML (`with_audio`: and <|audio|>, for
// tiny_lfm3a_mmproj_gguf). tools/ref_lfm3.py runs it in fp64.
inline std::vector<uint8_t> tiny_lfm3_gguf(uint32_t seed = 11, bool f32_weights = true, bool with_audio = false) {
  constexpr uint64_t L = 4, H = 128, NH = 4, NKV = 2, HD = 32, FF = 192, LC = 4;
  GgufWriter w;
  const std::string a = "lfm3";
  w.kv_str("general.architecture", a);
  w.kv_str("general.name", "dynalm-tiny-lfm3-test");
  w.kv_u32(a + ".block_count", L);
  w.kv_u32(a + ".context_length", 4096);
  w.kv_u32(a + ".embedding_length", H);
  w.kv_u32(a + ".feed_forward_length", FF);
  w.kv_u32(a + ".attention.head_count", NH);
  w.kv_i32s(a + ".attention.head_count_kv", {0, static_cast<int32_t>(NKV), 0, static_cast<int32_t>(NKV)});
  w.kv_u32(a + ".attention.key_length", HD);
  w.kv_u32(a + ".attention.value_length", HD);
  w.kv_u32(a + ".attention.sliding_window", 8);
  w.kv_bools(a + ".attention.sliding_window_pattern", {false, true, false, false});
  w.kv_f32(a + ".rope.freq_base", 1000000.0f);
  w.kv_f32(a + ".rope.freq_base_swa", 10000.0f);
  w.kv_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
  w.kv_u32(a + ".shortconv.l_cache", LC);
  std::vector<std::string> toks = byte_tokens();
  std::vector<int32_t> types(toks.size(), 1);
  if (with_audio) {
    toks.emplace_back("<|audio|>");
    types.push_back(3);
  }
  for (const char* special : {"<|startoftext|>", "<|im_start|>", "<|im_end|>"}) {
    toks.emplace_back(special);
    types.push_back(3);
  }
  const auto V = static_cast<uint64_t>(toks.size());
  w.kv_str("tokenizer.ggml.model", "gpt2");
  w.kv_str("tokenizer.ggml.pre", "lfm2");
  w.kv_strs("tokenizer.ggml.tokens", toks);
  w.kv_i32s("tokenizer.ggml.token_type", types);
  w.kv_strs("tokenizer.ggml.merges", {});
  w.kv_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(V - 3));
  w.kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(V - 1));
  w.kv_bool("tokenizer.ggml.add_bos_token", false);
  w.kv_str("tokenizer.chat_template",
           "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + "
           "'<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}");

  Rng rng{seed};
  const uint32_t mt = f32_weights ? 0 : 8;
  auto mat = [&](const std::vector<float>& v) { return f32_weights ? f32_bytes(v) : q8_0_bytes(v); };
  auto rnd = [&](uint64_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto ones = [&](uint64_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * rng.next();
    return v;
  };
  w.tensor("token_embd.weight", mt, {H, V}, mat(rnd(H * V, 1.0f)));
  w.tensor("output_norm.weight", 0, {H}, f32_bytes(ones(H)));
  std::vector<float> freqs(HD / 2);
  for (float& x : freqs) x = 2.0f + 1.5f * rng.next();
  w.tensor("rope_freqs.weight", 0, {HD / 2}, f32_bytes(freqs));
  for (uint64_t l = 0; l < L; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    w.tensor(p + "attn_norm.weight", 0, {H}, f32_bytes(ones(H)));
    if (l % 2 == 0) {
      w.tensor(p + "shortconv.in_proj.weight", mt, {H, 3 * H}, mat(rnd(3 * H * H, 0.15f)));
      w.tensor(p + "shortconv.conv.weight", 0, {LC, H}, f32_bytes(rnd(LC * H, 0.5f)));
      w.tensor(p + "shortconv.out_proj.weight", mt, {H, H}, mat(rnd(H * H, 0.15f)));
    } else {
      w.tensor(p + "attn_q.weight", mt, {H, NH * HD}, mat(rnd(NH * HD * H, 0.15f)));
      w.tensor(p + "attn_k.weight", mt, {H, NKV * HD}, mat(rnd(NKV * HD * H, 0.15f)));
      w.tensor(p + "attn_v.weight", mt, {H, NKV * HD}, mat(rnd(NKV * HD * H, 0.15f)));
      w.tensor(p + "attn_output.weight", mt, {NH * HD, H}, mat(rnd(NH * HD * H, 0.1f)));
      w.tensor(p + "attn_q_norm.weight", 0, {HD}, f32_bytes(ones(HD)));
      w.tensor(p + "attn_k_norm.weight", 0, {HD}, f32_bytes(ones(HD)));
      w.tensor(p + "attn_gate.weight", mt, {H, NH}, mat(rnd(NH * H, 0.3f)));
    }
    w.tensor(p + "post_attention_norm.weight", 0, {H}, f32_bytes(ones(H)));
    w.tensor(p + "ffn_norm.weight", 0, {H}, f32_bytes(ones(H)));
    w.tensor(p + "ffn_gate.weight", mt, {H, FF}, mat(rnd(FF * H, 0.12f)));
    w.tensor(p + "ffn_up.weight", mt, {H, FF}, mat(rnd(FF * H, 0.12f)));
    w.tensor(p + "ffn_down.weight", mt, {FF, H}, mat(rnd(H * FF, 0.08f)));
    w.tensor(p + "post_ffw_norm.weight", 0, {H}, f32_bytes(ones(H)));
  }
  return w.bytes();
}

// A tiny synthetic LFM3-Audio mmproj (clip.audio.projector_type lfm3a) for
// tiny_lfm3_gguf: 16 mels, 4 convolution channels, an encoder of hidden 32
// (blocks: short convolution, attention, short convolution; 4 heads / 2 KV
// heads of 8, window 4, FFN 48), rows of 128. f32 tensors. tools/ref_lfm3a.py
// runs it in fp64.
inline std::vector<uint8_t> tiny_lfm3a_mmproj_gguf(uint32_t seed = 21) {
  constexpr uint64_t MEL = 16, C = 4, H = 32, NH = 4, NKV = 2, HD = 8, FF = 48, P = 128, K = 3;
  GgufWriter w;
  w.kv_str("general.architecture", "clip");
  w.kv_str("general.type", "mmproj");
  w.kv_bool("clip.has_vision_encoder", false);
  w.kv_bool("clip.has_audio_encoder", true);
  w.kv_str("clip.audio.projector_type", "lfm3a");
  w.kv_u32("clip.audio.num_mel_bins", MEL);
  w.kv_u32("clip.audio.embedding_length", H);
  w.kv_u32("clip.audio.feed_forward_length", FF);
  w.kv_u32("clip.audio.block_count", 3);
  w.kv_u32("clip.audio.attention.head_count", NH);
  w.kv_u32("clip.audio.attention.head_count_kv", NKV);
  w.kv_f32("clip.audio.attention.layer_norm_epsilon", 1e-5f);
  w.kv_u32("clip.audio.window_size", 4);
  w.kv_u32("clip.audio.projection_dim", P);
  Rng rng{seed};
  auto rnd = [&](uint64_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto ones = [&](uint64_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * rng.next();
    return v;
  };
  w.tensor("a.conv1d.0.weight", 0, {3, 3, 1, C}, f32_bytes(rnd(9 * C, 0.5f)));
  w.tensor("a.conv1d.0.bias", 0, {1, 1, C}, f32_bytes(rnd(C, 0.1f)));
  for (int dw : {2, 5}) {
    w.tensor("a.conv1d." + std::to_string(dw) + ".weight", 0, {3, 3, 1, C}, f32_bytes(rnd(9 * C, 0.5f)));
    w.tensor("a.conv1d." + std::to_string(dw) + ".bias", 0, {1, 1, C}, f32_bytes(rnd(C, 0.1f)));
    w.tensor("a.conv1d." + std::to_string(dw + 1) + ".weight", 0, {1, 1, C, C}, f32_bytes(rnd(C * C, 0.5f)));
    w.tensor("a.conv1d." + std::to_string(dw + 1) + ".bias", 0, {1, 1, C}, f32_bytes(rnd(C, 0.1f)));
  }
  w.tensor("a.pre_encode.out.weight", 0, {C * MEL / 8, H}, f32_bytes(rnd(C * MEL / 8 * H, 0.3f)));
  w.tensor("a.pre_encode.out.bias", 0, {H}, f32_bytes(rnd(H, 0.1f)));
  for (uint64_t l = 0; l < 3; ++l) {
    const std::string p = "a.blk." + std::to_string(l) + ".";
    w.tensor(p + "ln1.weight", 0, {H}, f32_bytes(ones(H)));
    w.tensor(p + "ln2.weight", 0, {H}, f32_bytes(ones(H)));
    if (l != 1) {
      w.tensor(p + "conv_dw.weight", 0, {K, H}, f32_bytes(rnd(K * H, 0.5f)));
      w.tensor(p + "conv_pw1.weight", 0, {H, 3 * H}, f32_bytes(rnd(3 * H * H, 0.2f)));
      w.tensor(p + "conv_pw2.weight", 0, {H, H}, f32_bytes(rnd(H * H, 0.2f)));
    } else {
      w.tensor(p + "attn_q.weight", 0, {H, H}, f32_bytes(rnd(H * H, 0.2f)));
      w.tensor(p + "attn_k.weight", 0, {H, NKV * HD}, f32_bytes(rnd(NKV * HD * H, 0.2f)));
      w.tensor(p + "attn_v.weight", 0, {H, NKV * HD}, f32_bytes(rnd(NKV * HD * H, 0.2f)));
      w.tensor(p + "attn_out.weight", 0, {H, H}, f32_bytes(rnd(H * H, 0.2f)));
      w.tensor(p + "attn_q_norm.weight", 0, {HD}, f32_bytes(ones(HD)));
      w.tensor(p + "attn_k_norm.weight", 0, {HD}, f32_bytes(ones(HD)));
    }
    w.tensor(p + "ffn_gate.weight", 0, {H, FF}, f32_bytes(rnd(FF * H, 0.2f)));
    w.tensor(p + "ffn_up.weight", 0, {H, FF}, f32_bytes(rnd(FF * H, 0.2f)));
    w.tensor(p + "ffn_down.weight", 0, {FF, H}, f32_bytes(rnd(H * FF, 0.15f)));
  }
  w.tensor("a.post_ln.weight", 0, {H}, f32_bytes(ones(H)));
  w.tensor("mm.a.mlp.0.weight", 0, {H}, f32_bytes(ones(H)));
  w.tensor("mm.a.mlp.0.bias", 0, {H}, f32_bytes(rnd(H, 0.1f)));
  w.tensor("mm.a.mlp.1.weight", 0, {H, P}, f32_bytes(rnd(P * H, 0.2f)));
  w.tensor("mm.a.mlp.1.bias", 0, {P}, f32_bytes(rnd(P, 0.1f)));
  w.tensor("mm.a.mlp.3.weight", 0, {P, P}, f32_bytes(rnd(P * P, 0.1f)));
  w.tensor("mm.a.mlp.3.bias", 0, {P}, f32_bytes(rnd(P, 0.1f)));
  return w.bytes();
}

// A tiny synthetic Qwen3-Next GGUF (arch qwen3next): 4 layers (3 Gated
// DeltaNet, then 1 gated full attention), hidden 128, 4 query heads / 2 KV
// heads of 64 (RoPE 16), DeltaNet heads of 32 (2 Q/K heads, 4 V heads, conv
// kernel 4), 8 routed experts (2 used) of 64 plus a sigmoid-gated shared
// expert of 64 in every layer. Q8_0 matrices, f32 vectors, the byte
// vocabulary with ChatML. `split_qkv`: the newer attn_qkv + attn_gate
// projection instead of ssm_in, holding the same values (same text).
struct TinyQwen3NextSpec {
  bool split_qkv = false;
  bool f32_weights = false;  // every matrix f32 (comparisons without quantized activations)
  uint32_t seed = 5;
};

inline std::vector<uint8_t> tiny_qwen3next_gguf(const TinyQwen3NextSpec& m = {}) {
  constexpr uint64_t L = 4, H = 128, NH = 4, NKV = 2, HD = 64, ROPE = 16, SH = 32, NK = 2, NV = 4, CK = 4;
  constexpr uint64_t NE = 8, NU = 2, EF = 64, SF = 64, REP = NV / NK, KD = SH * NK, VD = SH * NV, CC = 2 * KD + VD;
  GgufWriter w;
  const std::string a = "qwen3next";
  w.kv_str("general.architecture", a);
  w.kv_str("general.name", "dynalm-tiny-qwen3next-test");
  w.kv_u32(a + ".block_count", L);
  w.kv_u32(a + ".context_length", 4096);
  w.kv_u32(a + ".embedding_length", H);
  w.kv_u32(a + ".feed_forward_length", 256);
  w.kv_u32(a + ".attention.head_count", NH);
  w.kv_u32(a + ".attention.head_count_kv", NKV);
  w.kv_u32(a + ".attention.key_length", HD);
  w.kv_u32(a + ".attention.value_length", HD);
  w.kv_f32(a + ".rope.freq_base", 10000.0f);
  w.kv_u32(a + ".rope.dimension_count", ROPE);
  w.kv_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
  w.kv_u32(a + ".expert_count", NE);
  w.kv_u32(a + ".expert_used_count", NU);
  w.kv_u32(a + ".expert_feed_forward_length", EF);
  w.kv_u32(a + ".expert_shared_feed_forward_length", SF);
  w.kv_u32(a + ".ssm.conv_kernel", CK);
  w.kv_u32(a + ".ssm.state_size", SH);
  w.kv_u32(a + ".ssm.group_count", NK);
  w.kv_u32(a + ".ssm.time_step_rank", NV);
  w.kv_u32(a + ".ssm.inner_size", VD);
  std::vector<std::string> toks = byte_tokens();
  std::vector<int32_t> types(toks.size(), 1);
  for (const char* special : {"<|endoftext|>", "<|im_start|>", "<|im_end|>"}) {
    toks.emplace_back(special);
    types.push_back(3);
  }
  const auto V = static_cast<uint64_t>(toks.size());
  w.kv_str("tokenizer.ggml.model", "gpt2");
  w.kv_str("tokenizer.ggml.pre", "qwen2");
  w.kv_strs("tokenizer.ggml.tokens", toks);
  w.kv_i32s("tokenizer.ggml.token_type", types);
  w.kv_strs("tokenizer.ggml.merges", {});
  w.kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(V - 1));
  w.kv_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(V - 3));
  w.kv_bool("tokenizer.ggml.add_bos_token", false);
  w.kv_str("tokenizer.chat_template",
           "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + "
           "'<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}");

  Rng rng{m.seed};
  const uint32_t mt = m.f32_weights ? 0 : 8;
  auto mat = [&](const std::vector<float>& v) { return m.f32_weights ? f32_bytes(v) : q8_0_bytes(v); };
  auto rnd = [&](uint64_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto ones = [&](uint64_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * rng.next();
    return v;
  };
  w.tensor("token_embd.weight", mt, {H, V}, mat(rnd(H * V, 1.0f)));
  w.tensor("output_norm.weight", 0, {H}, f32_bytes(ones(H)));
  w.tensor("output.weight", mt, {H, V}, mat(rnd(H * V, 0.2f)));
  for (uint64_t l = 0; l < L; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    w.tensor(p + "attn_norm.weight", 0, {H}, f32_bytes(ones(H)));
    if ((l + 1) % 4 != 0) {
      // ssm_in rows, per K head: q (SH) | k (SH) | v (REP x SH) | z (REP x SH), each H wide.
      const uint64_t gw = 2 * SH + 2 * REP * SH;
      const std::vector<float> in = rnd(NK * gw * H, 0.15f);
      if (m.split_qkv) {
        std::vector<float> qkv, z;
        auto rows = [&](std::vector<float>& dst, uint64_t g, uint64_t r0, uint64_t n) {
          dst.insert(dst.end(), in.begin() + static_cast<std::ptrdiff_t>((g * gw + r0) * H),
                     in.begin() + static_cast<std::ptrdiff_t>((g * gw + r0 + n) * H));
        };
        for (uint64_t g = 0; g < NK; ++g) rows(qkv, g, 0, SH);
        for (uint64_t g = 0; g < NK; ++g) rows(qkv, g, SH, SH);
        for (uint64_t g = 0; g < NK; ++g) rows(qkv, g, 2 * SH, REP * SH);
        for (uint64_t g = 0; g < NK; ++g) rows(z, g, 2 * SH + REP * SH, REP * SH);
        w.tensor(p + "attn_qkv.weight", mt, {H, CC}, mat(qkv));
        w.tensor(p + "attn_gate.weight", mt, {H, VD}, mat(z));
      } else {
        w.tensor(p + "ssm_in.weight", mt, {H, NK * gw}, mat(in));
      }
      std::vector<float> conv = rnd(CC * CK, 0.5f), dt = rnd(NV, 0.5f), A(NV);
      for (float& x : A) x = -std::exp(rng.next());
      w.tensor(p + "ssm_conv1d.weight", 0, {CK, CC}, f32_bytes(conv));
      w.tensor(p + "ssm_dt.bias", 0, {NV}, f32_bytes(dt));
      w.tensor(p + "ssm_a", 0, {NV}, f32_bytes(A));
      w.tensor(p + "ssm_ba.weight", mt, {H, 2 * NV}, mat(rnd(2 * NV * H, 0.3f)));
      w.tensor(p + "ssm_norm.weight", 0, {SH}, f32_bytes(ones(SH)));
      w.tensor(p + "ssm_out.weight", mt, {VD, H}, mat(rnd(VD * H, 0.15f)));
    } else {
      w.tensor(p + "attn_q.weight", mt, {H, 2 * NH * HD}, mat(rnd(2 * NH * HD * H, 0.15f)));
      w.tensor(p + "attn_k.weight", mt, {H, NKV * HD}, mat(rnd(NKV * HD * H, 0.15f)));
      w.tensor(p + "attn_v.weight", mt, {H, NKV * HD}, mat(rnd(NKV * HD * H, 0.15f)));
      w.tensor(p + "attn_output.weight", mt, {NH * HD, H}, mat(rnd(NH * HD * H, 0.1f)));
      w.tensor(p + "attn_q_norm.weight", 0, {HD}, f32_bytes(ones(HD)));
      w.tensor(p + "attn_k_norm.weight", 0, {HD}, f32_bytes(ones(HD)));
    }
    w.tensor(p + "post_attention_norm.weight", 0, {H}, f32_bytes(ones(H)));
    w.tensor(p + "ffn_gate_inp.weight", 0, {H, NE}, f32_bytes(rnd(H * NE, 0.5f)));
    w.tensor(p + "ffn_gate_exps.weight", mt, {H, EF, NE}, mat(rnd(H * EF * NE, 0.12f)));
    w.tensor(p + "ffn_up_exps.weight", mt, {H, EF, NE}, mat(rnd(H * EF * NE, 0.12f)));
    w.tensor(p + "ffn_down_exps.weight", mt, {EF, H, NE}, mat(rnd(EF * H * NE, 0.08f)));
    w.tensor(p + "ffn_gate_inp_shexp.weight", 0, {H}, f32_bytes(rnd(H, 0.3f)));
    w.tensor(p + "ffn_gate_shexp.weight", mt, {H, SF}, mat(rnd(H * SF, 0.12f)));
    w.tensor(p + "ffn_up_shexp.weight", mt, {H, SF}, mat(rnd(H * SF, 0.12f)));
    w.tensor(p + "ffn_down_shexp.weight", mt, {SF, H}, mat(rnd(SF * H, 0.08f)));
  }
  return w.bytes();
}

// A tiny synthetic qwen4exp GGUF (Qwen4-35B-A3B's layout): 4 trunk layers
// (3 Gated DeltaNet, then 1 gated full attention) plus one multi-token
// prediction layer (blk.4, with nextn.* tensors, which the loader skips),
// hidden 64 in 4 hyper-connection streams (low rank 32), 4 query heads / 2 KV
// heads of 32 (RoPE 8, interleaved M-RoPE sections that equal NeoX for text),
// DeltaNet heads of 16 (2 Q/K heads, 4 V heads tiled over them, conv kernel
// 4), 8 routed experts (2 used) of 32 plus a sigmoid-gated shared expert of
// 32, and attention indexer tensors (unused below 2052 tokens). The byte
// vocabulary with ChatML. `split`: the separate attn_qkv + attn_gate,
// ssm_beta + ssm_alpha and hc_*_down + hc_*_inject weights instead of the
// merged ones, holding the same values (same logits). `ple`: per-layer n-gram
// embeddings before layer 1 (3-grams, 2 heads per n-gram of 16, a 70-row
// table, 45-bit multipliers as uint64 arrays, EOS <|im_end|>), the table in
// the model file or (`ple_sidecar`) only in tiny_qwen4exp_engram_gguf().
struct TinyQwen4ExpSpec {
  bool split = false;
  bool f32_weights = false;  // every matrix f32 (comparisons with a reference without quantized activations)
  bool ple = false;
  bool ple_sidecar = false;
  uint32_t seed = 11;
};

// The PLE table [70 rows of 16], the same values in either layout.
inline std::vector<float> tiny_qwen4exp_ple_table() {
  Rng rng{1234};
  std::vector<float> v(16 * 70);
  for (float& x : v) x = rng.next() * 0.5f;
  return v;
}

// The PLE table alone, as unsloth's separate engram files store it (split.*
// keys copied from the whole model, which a reader must ignore).
inline std::vector<uint8_t> tiny_qwen4exp_engram_gguf() {
  GgufWriter w;
  w.kv_str("general.architecture", "qwen4exp");
  w.kv_u16("split.no", 0);
  w.kv_u16("split.count", 1);
  w.kv_i32("split.tensors.count", 882);
  w.tensor("per_layer_token_embd.weight", 0, {16, 70}, f32_bytes(tiny_qwen4exp_ple_table()));
  return w.bytes();
}

inline std::vector<uint8_t> tiny_qwen4exp_gguf(const TinyQwen4ExpSpec& m = {}) {
  constexpr uint64_t L = 4, H = 64, HC = 4, D = HC * H, R = 32, NH = 4, NKV = 2, HD = 32, ROPE = 8;
  constexpr uint64_t SH = 16, NK = 2, NV = 4, CK = 4, KD = SH * NK, VD = SH * NV, CC = 2 * KD + VD;
  constexpr uint64_t NE = 8, NU = 2, EF = 32, SF = 32, IXH = 2, IXD = 32;
  GgufWriter w;
  const std::string a = "qwen4exp";
  w.kv_str("general.architecture", a);
  w.kv_str("general.name", "dynalm-tiny-qwen4exp-test");
  w.kv_u32(a + ".block_count", L + 1);
  w.kv_u32(a + ".nextn_predict_layers", 1);
  w.kv_u32(a + ".context_length", 4096);
  w.kv_u32(a + ".embedding_length", H);
  w.kv_u32(a + ".feed_forward_length", 128);
  w.kv_u32(a + ".attention.head_count", NH);
  w.kv_u32(a + ".attention.head_count_kv", NKV);
  w.kv_u32(a + ".attention.key_length", HD);
  w.kv_u32(a + ".attention.value_length", HD);
  w.kv_f32(a + ".rope.freq_base", 10000.0f);
  w.kv_u32(a + ".rope.dimension_count", ROPE);
  w.kv_i32s(a + ".rope.dimension_sections", {2, 1, 1, 0});
  w.kv_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
  w.kv_bools(a + ".attention.recurrent_layers", {true, true, true, false, false});
  w.kv_u32(a + ".full_attention_interval", 4);
  w.kv_u32(a + ".attention.indexer.head_count", IXH);
  w.kv_u32(a + ".attention.indexer.key_length", IXD);
  w.kv_u32(a + ".attention.indexer.top_k", 8);
  w.kv_i32s(a + ".attention.compress_ratios", {0, 0, 0, 4, 4});
  w.kv_u32(a + ".hyper_connection.count", HC);
  w.kv_u32(a + ".hyper_connection.low_rank", R);
  w.kv_u32(a + ".expert_count", NE);
  w.kv_u32(a + ".expert_used_count", NU);
  w.kv_u32(a + ".expert_feed_forward_length", EF);
  w.kv_u32(a + ".expert_shared_feed_forward_length", SF);
  w.kv_u32(a + ".ssm.conv_kernel", CK);
  w.kv_u32(a + ".ssm.state_size", SH);
  w.kv_u32(a + ".ssm.group_count", NK);
  w.kv_u32(a + ".ssm.time_step_rank", NV);
  w.kv_u32(a + ".ssm.inner_size", VD);
  if (m.ple) {
    w.kv_i32s(a + ".ple.layers", {1});
    w.kv_u32(a + ".ple.ngram_size", 3);
    w.kv_u32(a + ".ple.heads_per_ngram", 2);
    w.kv_u32(a + ".ple.conv_kernel", 4);
    w.kv_u32(a + ".ple.eos_token_id", 258);
    w.kv_u32(a + ".embedding_length_per_layer_input", 16);
    w.kv_u64s(a + ".ple.layer_multipliers", {35184372088891ull, 28147497671065ull, 31525197391593ull});
    w.kv_u64s(a + ".ple.head_offsets", {0, 13, 30, 49});
    w.kv_u64s(a + ".ple.head_vocab_sizes", {13, 17, 19, 15});
  }
  std::vector<std::string> toks = byte_tokens();
  std::vector<int32_t> types(toks.size(), 1);
  for (const char* special : {"<|endoftext|>", "<|im_start|>", "<|im_end|>"}) {
    toks.emplace_back(special);
    types.push_back(3);
  }
  const auto V = static_cast<uint64_t>(toks.size());
  w.kv_str("tokenizer.ggml.model", "gpt2");
  w.kv_str("tokenizer.ggml.pre", "qwen2");
  w.kv_strs("tokenizer.ggml.tokens", toks);
  w.kv_i32s("tokenizer.ggml.token_type", types);
  w.kv_strs("tokenizer.ggml.merges", {});
  w.kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(V - 1));
  w.kv_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(V - 3));
  w.kv_bool("tokenizer.ggml.add_bos_token", false);
  w.kv_str("tokenizer.chat_template",
           "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + "
           "'<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}");

  Rng rng{m.seed};
  const uint32_t mt = m.f32_weights ? 0 : 8;
  auto mat = [&](const std::vector<float>& v) { return m.f32_weights ? f32_bytes(v) : q8_0_bytes(v); };
  auto rnd = [&](uint64_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto ones = [&](uint64_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = 1.0f + 0.1f * rng.next();
    return v;
  };
  auto cat = [](std::vector<float> x, const std::vector<float>& y) {
    x.insert(x.end(), y.begin(), y.end());
    return x;
  };
  // A mixer: gammas, down and inject rows (merged or separate), up.
  auto mixer = [&](const std::string& p, bool inject) {
    w.tensor(p + "_norm.weight", 0, {D}, f32_bytes(ones(D)));
    const std::vector<float> down = rnd(R * D, 0.1f), inj = inject ? rnd(HC * D, 0.1f) : std::vector<float>{};
    if (!inject) {
      w.tensor(p + "_down.weight", mt, {D, R}, mat(down));
    } else if (m.split) {
      w.tensor(p + "_down.weight", mt, {D, R}, mat(down));
      w.tensor(p + "_inject.weight", mt, {D, HC}, mat(inj));
    } else {
      w.tensor(p + "_down_inject.weight", mt, {D, R + HC}, mat(cat(down, inj)));
    }
    w.tensor(p + "_up.weight", mt, {R, D}, mat(rnd(D * R, 0.3f)));
  };
  w.tensor("token_embd.weight", mt, {H, V}, mat(rnd(H * V, 1.0f)));
  mixer("output_hc", false);
  w.tensor("output.weight", mt, {H, V}, mat(rnd(H * V, 0.2f)));
  if (m.ple && !m.ple_sidecar) w.tensor("per_layer_token_embd.weight", 0, {16, 70}, f32_bytes(tiny_qwen4exp_ple_table()));
  for (uint64_t l = 0; l <= L; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    mixer(p + "hc_attn", true);
    if (l < 3) {
      const std::vector<float> qkv = rnd(CC * H, 0.15f), z = rnd(VD * H, 0.15f);
      if (m.split) {
        w.tensor(p + "attn_qkv.weight", mt, {H, CC}, mat(qkv));
        w.tensor(p + "attn_gate.weight", mt, {H, VD}, mat(z));
      } else {
        w.tensor(p + "attn_qkv_gate.weight", mt, {H, CC + VD}, mat(cat(qkv, z)));
      }
      std::vector<float> conv = rnd(CC * CK, 0.5f), dt = rnd(NV, 0.5f), A(NV);
      for (float& x : A) x = -std::exp(rng.next());
      w.tensor(p + "ssm_conv1d.weight", 0, {CK, CC}, f32_bytes(conv));
      w.tensor(p + "ssm_dt.bias", 0, {NV}, f32_bytes(dt));
      w.tensor(p + "ssm_a", 0, {NV}, f32_bytes(A));
      const std::vector<float> beta = rnd(NV * H, 0.3f), alpha = rnd(NV * H, 0.3f);
      if (m.split) {
        w.tensor(p + "ssm_beta.weight", mt, {H, NV}, mat(beta));
        w.tensor(p + "ssm_alpha.weight", mt, {H, NV}, mat(alpha));
      } else {
        w.tensor(p + "ssm_beta_alpha.weight", mt, {H, 2 * NV}, mat(cat(beta, alpha)));
      }
      w.tensor(p + "ssm_norm.weight", 0, {SH}, f32_bytes(ones(SH)));
      w.tensor(p + "ssm_out.weight", mt, {VD, H}, mat(rnd(VD * H, 0.15f)));
      if (m.ple && l == 1) {
        // Gammas already 1 + w (as the converter writes them); the conv kernel in f16.
        w.tensor(p + "ple_key.weight", mt, {H, D}, mat(rnd(H * D, 0.15f)));
        w.tensor(p + "ple_value.weight", mt, {H, H}, mat(rnd(H * H, 0.3f)));
        w.tensor(p + "ple_norm_key.weight", 0, {D}, f32_bytes(ones(D)));
        w.tensor(p + "ple_norm_query.weight", 0, {D}, f32_bytes(ones(D)));
        w.tensor(p + "ple_norm_conv.weight", 0, {D}, f32_bytes(ones(D)));
        std::vector<uint8_t> conv;
        for (float x : rnd(4 * D, 0.4f)) {
          const uint16_t h = to_half(x);
          conv.push_back(static_cast<uint8_t>(h & 0xff));
          conv.push_back(static_cast<uint8_t>(h >> 8));
        }
        w.tensor(p + "ple_conv1d.weight", 1, {4, D}, conv);
      }
    } else {
      w.tensor(p + "attn_q.weight", mt, {H, 2 * NH * HD}, mat(rnd(2 * NH * HD * H, 0.15f)));
      w.tensor(p + "attn_k.weight", mt, {H, NKV * HD}, mat(rnd(NKV * HD * H, 0.15f)));
      w.tensor(p + "attn_v.weight", mt, {H, NKV * HD}, mat(rnd(NKV * HD * H, 0.15f)));
      w.tensor(p + "attn_output.weight", mt, {NH * HD, H}, mat(rnd(NH * HD * H, 0.1f)));
      w.tensor(p + "attn_q_norm.weight", 0, {HD}, f32_bytes(ones(HD)));
      w.tensor(p + "attn_k_norm.weight", 0, {HD}, f32_bytes(ones(HD)));
      w.tensor(p + "indexer.q_proj.weight", 0, {H, IXH * IXD}, f32_bytes(rnd(IXH * IXD * H, 0.15f)));
      w.tensor(p + "indexer.k_proj.weight", 0, {H, IXD}, f32_bytes(rnd(IXD * H, 0.15f)));
      w.tensor(p + "indexer.q_norm.weight", 0, {IXD}, f32_bytes(ones(IXD)));
      w.tensor(p + "indexer.k_norm.weight", 0, {IXD}, f32_bytes(ones(IXD)));
    }
    mixer(p + "hc_ffn", true);
    w.tensor(p + "ffn_gate_inp.weight", 0, {H, NE}, f32_bytes(rnd(H * NE, 0.5f)));
    w.tensor(p + "ffn_gate_exps.weight", mt, {H, EF, NE}, mat(rnd(H * EF * NE, 0.12f)));
    w.tensor(p + "ffn_up_exps.weight", mt, {H, EF, NE}, mat(rnd(H * EF * NE, 0.12f)));
    w.tensor(p + "ffn_down_exps.weight", mt, {EF, H, NE}, mat(rnd(EF * H * NE, 0.08f)));
    w.tensor(p + "ffn_gate_inp_shexp.weight", 0, {H}, f32_bytes(rnd(H, 0.3f)));
    w.tensor(p + "ffn_gate_shexp.weight", mt, {H, SF}, mat(rnd(H * SF, 0.12f)));
    w.tensor(p + "ffn_up_shexp.weight", mt, {H, SF}, mat(rnd(H * SF, 0.12f)));
    w.tensor(p + "ffn_down_shexp.weight", mt, {SF, H}, mat(rnd(SF * H, 0.08f)));
    if (l == L) {
      // The multi-token prediction head (not run by DynaLM).
      w.tensor(p + "nextn.eh_proj.weight", mt, {2 * H, H}, mat(rnd(2 * H * H, 0.1f)));
      w.tensor(p + "nextn.enorm.weight", 0, {H}, f32_bytes(ones(H)));
      w.tensor(p + "nextn.hnorm.weight", 0, {D}, f32_bytes(ones(D)));
      mixer(p + "nextn.hc_head", false);
    }
  }
  return w.bytes();
}

// A unique suffix for per-test temporary directories (portable: no getpid).
inline std::string unique_suffix() {
  std::random_device rd;
  const auto t = std::chrono::steady_clock::now().time_since_epoch().count();
  return std::to_string(rd()) + "-" + std::to_string(t);
}

// A tiny synthetic NemoChonk GGUF (arch nemochonk), f32 weights, within
// llama.cpp's fixed values (ssm.state_size 128, 64 value dims per group, conv 4,
// 3 streams, one shared expert, sigmoid routing): hidden 64, 4 layers
//   0: delta product + dense relu2 FFN (96)    1: delta product, no FFN
//   2: attention + latent MoE                  3: delta product + latent MoE
// 2 query heads of 32 (one KV head), 2 delta product groups, 8 experts (2
// used) of 32 in a 16-wide latent, an indexer of 2 heads x 32 with top_k 8
// (so it selects past 8 tokens). Vocab: the 256 GPT-2 byte tokens and
// <unk> <s> </s>; pre-tokenizer tekken-num3.
inline std::vector<uint8_t> tiny_nemochonk_gguf(uint32_t seed = 29) {
  constexpr uint64_t L = 4, H = 64, S = 3, NH = 2, HD = 32, G = 2, D = 128, V = 64, R = 3, CK = 4;
  constexpr uint64_t KD = G * D, VD = G * V, CC = KD + R * (KD + VD);
  constexpr uint64_t NE = 8, NU = 2, LAT = 16, EF = 32, FF = 96, IXH = 2, IXD = 32, TOPK = 8;
  GgufWriter w;
  const std::string a = "nemochonk";
  w.kv_str("general.architecture", a);
  w.kv_str("general.name", "dynalm-tiny-nemochonk-test");
  w.kv_u32(a + ".block_count", L);
  w.kv_u32(a + ".context_length", 4096);
  w.kv_u32(a + ".embedding_length", H);
  w.kv_i32s(a + ".feed_forward_length", {static_cast<int32_t>(FF), 0, 0, 0});
  w.kv_i32s(a + ".expert_feed_forward_length", {0, 0, static_cast<int32_t>(EF), static_cast<int32_t>(EF)});
  w.kv_u32(a + ".attention.head_count", NH);
  w.kv_i32s(a + ".attention.head_count_kv", {0, 0, 1, 0});
  w.kv_u32(a + ".attention.key_length", HD);
  w.kv_u32(a + ".attention.value_length", HD);
  w.kv_f32(a + ".rope.freq_base", 10000.0f);
  w.kv_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
  w.kv_f32(a + ".attention.layer_norm_epsilon", 1e-6f);
  w.kv_u32(a + ".expert_count", NE);
  w.kv_u32(a + ".expert_used_count", NU);
  w.kv_u32(a + ".expert_shared_count", 1);
  w.kv_f32(a + ".expert_weights_scale", 2.5f);
  w.kv_bool(a + ".expert_weights_norm", true);
  w.kv_u32(a + ".expert_gating_func", 2);
  w.kv_u32(a + ".moe_latent_size", LAT);
  w.kv_u32(a + ".attention.indexer.head_count", IXH);
  w.kv_u32(a + ".attention.indexer.key_length", IXD);
  w.kv_u32(a + ".attention.indexer.top_k", TOPK);
  w.kv_u32(a + ".ssm.conv_kernel", CK);
  w.kv_u32(a + ".ssm.group_count", G);
  w.kv_u32(a + ".ssm.state_size", D);
  w.kv_u32(a + ".ssm.time_step_rank", G);
  w.kv_u32(a + ".ssm.inner_size", VD);
  w.kv_str(a + ".router_bias_space", "score");
  w.kv_u32(a + ".hyper_connection.count", S);
  std::vector<std::string> toks = byte_tokens();
  std::vector<int32_t> types(toks.size(), 1);
  for (const char* special : {"<unk>", "<s>", "</s>"}) {
    toks.emplace_back(special);
    types.push_back(3);
  }
  const auto vocab = static_cast<uint64_t>(toks.size());
  w.kv_str("tokenizer.ggml.model", "gpt2");
  w.kv_str("tokenizer.ggml.pre", "tekken-num3");
  w.kv_strs("tokenizer.ggml.tokens", toks);
  w.kv_i32s("tokenizer.ggml.token_type", types);
  w.kv_strs("tokenizer.ggml.merges", {});
  w.kv_u32("tokenizer.ggml.unknown_token_id", static_cast<uint32_t>(vocab - 3));
  w.kv_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(vocab - 2));
  w.kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(vocab - 1));
  w.kv_bool("tokenizer.ggml.add_bos_token", true);
  w.kv_bool("tokenizer.ggml.add_eos_token", false);

  Rng rng{seed};
  auto rnd = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.next() * scale;
    return v;
  };
  auto around = [&](size_t n, float center, float spread) {
    std::vector<float> v(n);
    for (float& x : v) x = center + spread * rng.next();
    return v;
  };
  auto f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& v) {
    w.tensor(name, 0, std::move(dims), f32_bytes(v));
  };
  // Stream mixes near the identity, reads near the mean, writes near 1.
  auto mix = [&]() {
    std::vector<float> m = rnd(S * S, 0.05f);
    for (uint64_t i = 0; i < S; ++i) m[i * S + i] += 0.9f;
    return m;
  };
  f32("token_embd.weight", {H, vocab}, rnd(H * vocab, 1.0f));
  f32("output.weight", {H, vocab}, rnd(H * vocab, 0.3f));
  f32("output_norm.weight", {H}, around(H, 1.0f, 0.1f));
  f32("hc_head_read.weight", {S}, around(S, 0.4f, 0.1f));
  for (uint64_t l = 0; l < L; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const bool attn = l == 2, moe = l >= 2, ffn = l != 1;
    f32(p + "attn_norm.weight", {H}, around(H, 1.0f, 0.1f));
    f32(p + "hc_attn_read.weight", {S}, around(S, 0.4f, 0.1f));
    f32(p + "hc_attn_write.weight", {S}, around(S, 1.0f, 0.2f));
    f32(p + "hc_attn_mix.weight", {S, S}, mix());
    if (attn) {
      f32(p + "attn_q.weight", {H, NH * HD}, rnd(H * NH * HD, 0.25f));
      f32(p + "attn_k.weight", {H, HD}, rnd(H * HD, 0.25f));
      f32(p + "attn_v.weight", {H, HD}, rnd(H * HD, 0.25f));
      f32(p + "attn_output.weight", {NH * HD, H}, rnd(NH * HD * H, 0.15f));
      f32(p + "indexer.attn_q_b.weight", {H, IXH * IXD}, rnd(H * IXH * IXD, 0.25f));
      f32(p + "indexer.attn_k.weight", {H, IXD}, rnd(H * IXD, 0.25f));
      f32(p + "indexer.proj.weight", {H, IXH}, rnd(H * IXH, 0.5f));
      f32(p + "indexer.q_norm.weight", {H}, around(H, 1.0f, 0.1f));
      f32(p + "indexer.q_norm.bias", {H}, rnd(H, 0.05f));
      f32(p + "indexer.k_norm.weight", {IXD}, around(IXD, 1.0f, 0.1f));
      f32(p + "indexer.k_norm.bias", {IXD}, rnd(IXD, 0.05f));
    } else {
      f32(p + "attn_q.weight", {H, KD}, rnd(H * KD, 0.25f));
      f32(p + "attn_k.weight", {H, KD * R}, rnd(H * KD * R, 0.25f));
      f32(p + "attn_v.weight", {H, VD * R}, rnd(H * VD * R, 0.25f));
      f32(p + "attn_gate.weight", {H, VD}, rnd(H * VD, 0.25f));
      f32(p + "attn_output.weight", {VD, H}, rnd(VD * H, 0.15f));
      f32(p + "ssm_conv1d.weight", {CK, CC}, rnd(CK * CC, 0.5f));
      f32(p + "ssm_alpha.weight", {H, G}, rnd(H * G, 0.2f));
      f32(p + "ssm_beta.weight", {H, G * R}, rnd(H * G * R, 0.3f));
      f32(p + "ssm_a.weight", {G}, around(G, -1.0f, 0.5f));
      f32(p + "ssm_dt.bias", {G}, rnd(G, 0.5f));
      f32(p + "ssm_norm.weight", {VD}, around(VD, 1.0f, 0.1f));
    }
    if (!ffn) continue;
    f32(p + "ffn_norm.weight", {H}, around(H, 1.0f, 0.1f));
    f32(p + "hc_ffn_read.weight", {S}, around(S, 0.4f, 0.1f));
    f32(p + "hc_ffn_write.weight", {S}, around(S, 1.0f, 0.2f));
    f32(p + "hc_ffn_mix.weight", {S, S}, mix());
    if (!moe) {
      f32(p + "ffn_up.weight", {H, FF}, rnd(H * FF, 0.3f));
      f32(p + "ffn_down.weight", {FF, H}, rnd(FF * H, 0.1f));
      continue;
    }
    f32(p + "hc_moe_read.weight", {S}, around(S, 0.4f, 0.1f));
    f32(p + "ffn_pre_exp_norm.weight", {H}, around(H, 1.0f, 0.1f));
    f32(p + "ffn_gate_inp.weight", {H, NE}, rnd(H * NE, 0.5f));
    f32(p + "exp_probs_b.bias", {NE}, rnd(NE, 0.1f));
    f32(p + "ffn_latent_down.weight", {H, LAT}, rnd(H * LAT, 0.3f));
    f32(p + "ffn_latent_up.weight", {LAT, H}, rnd(LAT * H, 0.3f));
    f32(p + "ffn_routed_norm.weight", {LAT}, around(LAT, 1.0f, 0.1f));
    f32(p + "ffn_up_exps.weight", {LAT, EF, NE}, rnd(LAT * EF * NE, 0.4f));
    f32(p + "ffn_down_exps.weight", {EF, LAT, NE}, rnd(EF * LAT * NE, 0.2f));
    f32(p + "ffn_up_shexp.weight", {H, EF}, rnd(H * EF, 0.3f));
    f32(p + "ffn_down_shexp.weight", {EF, H}, rnd(EF * H, 0.1f));
  }
  return w.bytes();
}

// Writes the tiny model to `path`; false on I/O failure.
inline bool write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) return false;
  const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
  return std::fclose(f) == 0 && ok;
}

}  // namespace dynalm::test
