#pragma once

// A tiny synthetic Parakeet TDT folder (config.json, generation_config.json,
// tokenizer.json, model.safetensors with random f32 weights) for tests
// without a download. The weights are kept for reference checks.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace dynalm::test {

struct TinyParakeet {
  int d = 16, layers = 2, heads = 2, ff = 32, kernel = 3, sub_ch = 4, mels = 16, dh = 8, vocab = 12;
  std::vector<int> durations = {0, 1, 2};
  std::map<std::string, std::vector<float>> w;
  std::map<std::string, std::vector<int64_t>> shape;

  int blank() const { return vocab - 1; }

  void add(const std::string& name, std::vector<int64_t> dims, std::mt19937& rng, float scale, float mean = 0.0f) {
    int64_t n = 1;
    for (int64_t x : dims) n *= x;
    std::normal_distribution<float> nd(mean, scale);
    std::vector<float>& v = w[name];
    v.resize(static_cast<size_t>(n));
    for (float& x : v) x = nd(rng);
    shape[name] = std::move(dims);
  }

  // Writes the folder; returns false on an I/O error.
  bool write(const std::filesystem::path& dir) {
    std::mt19937 rng(42);
    const int hd = d / heads;
    add("encoder.subsampling.layers.0.weight", {sub_ch, 1, 3, 3}, rng, 0.3f);
    add("encoder.subsampling.layers.0.bias", {sub_ch}, rng, 0.1f);
    for (int li : {2, 5}) {
      add("encoder.subsampling.layers." + std::to_string(li) + ".weight", {sub_ch, 1, 3, 3}, rng, 0.3f);
      add("encoder.subsampling.layers." + std::to_string(li) + ".bias", {sub_ch}, rng, 0.1f);
      add("encoder.subsampling.layers." + std::to_string(li + 1) + ".weight", {sub_ch, sub_ch, 1, 1}, rng, 0.4f);
      add("encoder.subsampling.layers." + std::to_string(li + 1) + ".bias", {sub_ch}, rng, 0.1f);
    }
    add("encoder.subsampling.linear.weight", {d, sub_ch * (mels / 8)}, rng, 0.3f);
    add("encoder.subsampling.linear.bias", {d}, rng, 0.1f);
    for (int l = 0; l < layers; ++l) {
      const std::string p = "encoder.layers." + std::to_string(l) + ".";
      for (const char* n : {"norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"}) {
        add(p + n + ".weight", {d}, rng, 0.1f, 1.0f);
        add(p + n + ".bias", {d}, rng, 0.1f);
      }
      for (const char* f : {"feed_forward1", "feed_forward2"}) {
        add(p + f + ".linear1.weight", {ff, d}, rng, 0.25f);
        add(p + f + ".linear2.weight", {d, ff}, rng, 0.2f);
      }
      for (const char* a : {"q_proj", "k_proj", "v_proj", "o_proj", "relative_k_proj"}) {
        add(p + "self_attn." + a + ".weight", {d, d}, rng, 0.25f);
      }
      add(p + "self_attn.bias_u", {heads, hd}, rng, 0.2f);
      add(p + "self_attn.bias_v", {heads, hd}, rng, 0.2f);
      add(p + "conv.pointwise_conv1.weight", {2 * d, d, 1}, rng, 0.25f);
      add(p + "conv.pointwise_conv2.weight", {d, d, 1}, rng, 0.25f);
      add(p + "conv.depthwise_conv.weight", {d, 1, kernel}, rng, 0.4f);
      add(p + "conv.norm.running_mean", {d}, rng, 0.1f);
      add(p + "conv.norm.running_var", {d}, rng, 0.1f, 1.0f);
      add(p + "conv.norm.weight", {d}, rng, 0.1f, 1.0f);
      add(p + "conv.norm.bias", {d}, rng, 0.1f);
    }
    add("encoder_projector.weight", {dh, d}, rng, 0.3f);
    add("encoder_projector.bias", {dh}, rng, 0.1f);
    add("decoder.embedding.weight", {vocab, dh}, rng, 0.5f);
    for (int l = 0; l < 2; ++l) {
      const std::string s = std::to_string(l);
      add("decoder.lstm.weight_ih_l" + s, {4 * dh, dh}, rng, 0.3f);
      add("decoder.lstm.weight_hh_l" + s, {4 * dh, dh}, rng, 0.3f);
      add("decoder.lstm.bias_ih_l" + s, {4 * dh}, rng, 0.1f);
      add("decoder.lstm.bias_hh_l" + s, {4 * dh}, rng, 0.1f);
    }
    add("decoder.decoder_projector.weight", {dh, dh}, rng, 0.3f);
    add("decoder.decoder_projector.bias", {dh}, rng, 0.1f);
    add("joint.head.weight", {vocab + static_cast<int>(durations.size()), dh}, rng, 0.5f);
    add("joint.head.bias", {vocab + static_cast<int>(durations.size())}, rng, 0.1f);
    // Running variances must be positive.
    for (auto& [name, v] : w) {
      if (name.find("running_var") != std::string::npos) {
        for (float& x : v) x = std::fabs(x) + 0.1f;
      }
    }

    std::filesystem::create_directories(dir);
    std::string durs;
    for (size_t i = 0; i < durations.size(); ++i) durs += (i ? "," : "") + std::to_string(durations[i]);
    const std::string cfg =
        "{\"model_type\":\"parakeet_tdt\",\"blank_token_id\":" + std::to_string(blank()) +
        ",\"decoder_hidden_size\":" + std::to_string(dh) + ",\"durations\":[" + durs +
        "],\"hidden_act\":\"relu\",\"num_decoder_layers\":2,\"vocab_size\":" + std::to_string(vocab) +
        ",\"encoder_config\":{\"hidden_size\":" + std::to_string(d) + ",\"num_hidden_layers\":" + std::to_string(layers) +
        ",\"num_attention_heads\":" + std::to_string(heads) + ",\"num_key_value_heads\":" + std::to_string(heads) +
        ",\"intermediate_size\":" + std::to_string(ff) + ",\"conv_kernel_size\":" + std::to_string(kernel) +
        ",\"subsampling_conv_channels\":" + std::to_string(sub_ch) + ",\"subsampling_factor\":8,\"num_mel_bins\":" +
        std::to_string(mels) +
        ",\"hidden_act\":\"silu\",\"scale_input\":false,\"attention_bias\":false,\"convolution_bias\":false}}";
    std::string vocab_json = "{";
    for (int i = 0; i < vocab - 1; ++i) {
      std::string piece = i == 0 ? "<unk>" : i == 1 ? "<pad>" : "\xE2\x96\x81w" + std::to_string(i);
      vocab_json += (i ? "," : "") + std::string("\"") + piece + "\":" + std::to_string(i);
    }
    vocab_json += "}";
    const std::string tok = "{\"model\":{\"type\":\"BPE\",\"vocab\":" + vocab_json +
                            "},\"added_tokens\":[{\"id\":0,\"content\":\"<unk>\",\"special\":true},{\"id\":" +
                            std::to_string(blank()) + ",\"content\":\"<blank>\",\"special\":true}]}";
    // safetensors: u64 header length, JSON header, then the tensors back to back.
    std::string header = "{";
    uint64_t off = 0;
    bool first = true;
    for (const auto& [name, v] : w) {
      std::string dims;
      for (size_t i = 0; i < shape[name].size(); ++i) dims += (i ? "," : "") + std::to_string(shape[name][i]);
      header += (first ? "" : ",") + std::string("\"") + name + "\":{\"dtype\":\"F32\",\"shape\":[" + dims +
                "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + v.size() * 4) + "]}";
      off += v.size() * 4;
      first = false;
    }
    header += "}";
    while (header.size() % 8 != 0) header += ' ';
    std::ofstream st(dir / "model.safetensors", std::ios::binary);
    const uint64_t hl = header.size();
    st.write(reinterpret_cast<const char*>(&hl), 8);
    st.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& [name, v] : w) st.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
    std::ofstream(dir / "config.json") << cfg;
    std::ofstream(dir / "generation_config.json") << "{\"eos_token_id\":3}";
    std::ofstream(dir / "tokenizer.json") << tok;
    return static_cast<bool>(st);
  }
};

}  // namespace dynalm::test
