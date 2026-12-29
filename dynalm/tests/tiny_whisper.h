#pragma once

// A tiny synthetic Whisper model in whisper.cpp's ggml file format (random
// weights; conv f16, matrices q8_0), for tests without a download. The values
// the engine sees (after quantization) are kept for reference checks.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "dynacore/tensor/fp16.h"

namespace dynalm::test {

inline void wput16(std::vector<uint8_t>& b, uint16_t v) {
  b.push_back(static_cast<uint8_t>(v));
  b.push_back(static_cast<uint8_t>(v >> 8));
}
inline void wput32(std::vector<uint8_t>& b, uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

struct TinyWhisper {
  int n_vocab = 51864, n_ctx = 16, d = 32, heads = 2, n_text_ctx = 8, n_mels = 4, enc_layers = 2, dec_layers = 2;
  std::map<std::string, std::vector<double>> w;  // the values as the engine sees them (after quantization)
  std::map<std::string, std::vector<int64_t>> dims;  // outermost first
};

inline uint16_t f16(float v) { return dynacore::fp32_to_fp16(v); }

// Writes `name` as type 0 (f32), 1 (f16) or 8 (q8_0) and records the dequantized values.
inline void put_tensor(std::vector<uint8_t>& b, TinyWhisper& m, const std::string& name, std::vector<int64_t> dims, int type,
                std::mt19937& rng, float scale, float mean = 0.0f) {
  int64_t n = 1;
  for (int64_t x : dims) n *= x;
  std::normal_distribution<float> nd(mean, scale);
  std::vector<float> v(static_cast<size_t>(n));
  for (float& x : v) x = nd(rng);
  wput32(b, static_cast<uint32_t>(dims.size()));
  wput32(b, static_cast<uint32_t>(name.size()));
  wput32(b, static_cast<uint32_t>(type));
  for (auto it = dims.rbegin(); it != dims.rend(); ++it) wput32(b, static_cast<uint32_t>(*it));
  b.insert(b.end(), name.begin(), name.end());
  std::vector<double>& out = m.w[name];
  out.resize(v.size());
  if (type == 0) {
    for (size_t i = 0; i < v.size(); ++i) {
      uint32_t u;
      std::memcpy(&u, &v[i], 4);
      wput32(b, u);
      out[i] = v[i];
    }
  } else if (type == 1) {
    for (size_t i = 0; i < v.size(); ++i) {
      const uint16_t h = f16(v[i]);
      wput16(b, h);
      out[i] = dynacore::fp16_to_fp32(h);
    }
  } else {
    for (size_t blk = 0; blk < v.size() / 32; ++blk) {
      float amax = 0;
      for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[blk * 32 + i]));
      const float dq = amax / 127.0f;
      const uint16_t h = f16(dq);
      const float dd = dynacore::fp16_to_fp32(h);
      wput16(b, h);
      for (int i = 0; i < 32; ++i) {
        const auto q = static_cast<int8_t>(dq == 0 ? 0 : std::lround(v[blk * 32 + i] / dq));
        b.push_back(static_cast<uint8_t>(q));
        out[blk * 32 + i] = q * static_cast<double>(dd);
      }
    }
  }
  m.dims[name] = std::move(dims);
}

inline std::vector<uint8_t> tiny_whisper(TinyWhisper& m) {
  std::mt19937 rng(1234);
  std::vector<uint8_t> b;
  wput32(b, 0x67676d6c);
  for (int v : {m.n_vocab, m.n_ctx, m.d, m.heads, m.enc_layers, m.n_text_ctx, m.d, m.heads, m.dec_layers, m.n_mels, 8}) {
    wput32(b, static_cast<uint32_t>(v));
  }
  wput32(b, static_cast<uint32_t>(m.n_mels));
  wput32(b, 201);
  for (int i = 0; i < m.n_mels * 201; ++i) {
    const float f = (i % 201) < 20 ? 0.05f : 0.0f;
    uint32_t u;
    std::memcpy(&u, &f, 4);
    wput32(b, u);
  }
  wput32(b, 300);  // vocabulary entries in the file (the rest are special)
  for (int i = 0; i < 300; ++i) {
    const std::string s = "t" + std::to_string(i);
    wput32(b, static_cast<uint32_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
  }
  const int64_t d = m.d;
  put_tensor(b, m, "encoder.positional_embedding", {m.n_ctx, d}, 0, rng, 0.5f);
  put_tensor(b, m, "encoder.conv1.weight", {d, m.n_mels, 3}, 1, rng, 0.4f);
  put_tensor(b, m, "encoder.conv1.bias", {d, 1}, 0, rng, 0.1f);
  put_tensor(b, m, "encoder.conv2.weight", {d, d, 3}, 1, rng, 0.1f);
  put_tensor(b, m, "encoder.conv2.bias", {d, 1}, 0, rng, 0.1f);
  auto block = [&](const std::string& p, bool cross) {
    for (const char* a : cross ? std::vector<const char*>{"attn", "cross_attn"} : std::vector<const char*>{"attn"}) {
      const std::string s = p + a;
      put_tensor(b, m, s + "_ln.weight", {d}, 0, rng, 0.1f, 1.0f);
      put_tensor(b, m, s + "_ln.bias", {d}, 0, rng, 0.1f);
      put_tensor(b, m, s + ".query.weight", {d, d}, 8, rng, 0.2f);
      put_tensor(b, m, s + ".query.bias", {d}, 0, rng, 0.1f);
      put_tensor(b, m, s + ".key.weight", {d, d}, 8, rng, 0.2f);
      put_tensor(b, m, s + ".value.weight", {d, d}, 8, rng, 0.2f);
      put_tensor(b, m, s + ".value.bias", {d}, 0, rng, 0.1f);
      put_tensor(b, m, s + ".out.weight", {d, d}, 8, rng, 0.2f);
      put_tensor(b, m, s + ".out.bias", {d}, 0, rng, 0.1f);
    }
    put_tensor(b, m, p + "mlp_ln.weight", {d}, 0, rng, 0.1f, 1.0f);
    put_tensor(b, m, p + "mlp_ln.bias", {d}, 0, rng, 0.1f);
    put_tensor(b, m, p + "mlp.0.weight", {4 * d, d}, 8, rng, 0.2f);
    put_tensor(b, m, p + "mlp.0.bias", {4 * d}, 0, rng, 0.1f);
    put_tensor(b, m, p + "mlp.2.weight", {d, 4 * d}, 8, rng, 0.1f);
    put_tensor(b, m, p + "mlp.2.bias", {d}, 0, rng, 0.1f);
  };
  for (int i = 0; i < m.enc_layers; ++i) block("encoder.blocks." + std::to_string(i) + ".", false);
  put_tensor(b, m, "encoder.ln_post.weight", {d}, 0, rng, 0.1f, 1.0f);
  put_tensor(b, m, "encoder.ln_post.bias", {d}, 0, rng, 0.1f);
  put_tensor(b, m, "decoder.positional_embedding", {m.n_text_ctx, d}, 0, rng, 0.5f);
  put_tensor(b, m, "decoder.token_embedding.weight", {m.n_vocab, d}, 8, rng, 0.5f);
  for (int i = 0; i < m.dec_layers; ++i) block("decoder.blocks." + std::to_string(i) + ".", true);
  put_tensor(b, m, "decoder.ln.weight", {d}, 0, rng, 0.1f, 1.0f);
  put_tensor(b, m, "decoder.ln.bias", {d}, 0, rng, 0.1f);
  return b;
}

}  // namespace dynalm::test
