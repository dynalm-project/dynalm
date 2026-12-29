#pragma once

// A tiny synthetic Cohere Transcribe folder (config.json, generation_config.json,
// processor_config.json, tokenizer.json, model.safetensors in bf16 with random
// weights, NeMo checkpoint names) for tests without a download. The weights
// are kept as the engine sees them (rounded to bf16) for reference checks.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "dynacore/tensor/fp16.h"

namespace dynalm::test {

struct TinyCohere {
  int d = 16, layers = 2, heads = 2, ff = 24, kernel = 3, sub_ch = 4, mels = 16;
  int dd = 16, dlayers = 2, dheads = 2, dkv = 1, dhd = 8, dff = 24, vocab = 24;
  std::map<std::string, std::vector<float>> w;  // bf16-rounded values
  std::map<std::string, std::vector<int64_t>> shape;

  void add(const std::string& name, std::vector<int64_t> dims, std::mt19937& rng, float scale, float mean = 0.0f) {
    int64_t n = 1;
    for (int64_t x : dims) n *= x;
    std::normal_distribution<float> nd(mean, scale);
    std::vector<float>& v = w[name];
    v.resize(static_cast<size_t>(n));
    for (float& x : v) x = dynacore::bf16_to_fp32(dynacore::fp32_to_bf16(nd(rng)));
    shape[name] = std::move(dims);
  }

  bool write(const std::filesystem::path& dir) {
    std::mt19937 rng(7);
    const int ehd = d / heads;
    add("encoder.pre_encode.conv.0.weight", {sub_ch, 1, 3, 3}, rng, 0.3f);
    add("encoder.pre_encode.conv.0.bias", {sub_ch}, rng, 0.1f);
    for (int li : {2, 5}) {
      add("encoder.pre_encode.conv." + std::to_string(li) + ".weight", {sub_ch, 1, 3, 3}, rng, 0.3f);
      add("encoder.pre_encode.conv." + std::to_string(li) + ".bias", {sub_ch}, rng, 0.1f);
      add("encoder.pre_encode.conv." + std::to_string(li + 1) + ".weight", {sub_ch, sub_ch, 1, 1}, rng, 0.4f);
      add("encoder.pre_encode.conv." + std::to_string(li + 1) + ".bias", {sub_ch}, rng, 0.1f);
    }
    add("encoder.pre_encode.out.weight", {d, sub_ch * (mels / 8)}, rng, 0.3f);
    add("encoder.pre_encode.out.bias", {d}, rng, 0.1f);
    for (int l = 0; l < layers; ++l) {
      const std::string p = "encoder.layers." + std::to_string(l) + ".";
      for (const char* n : {"norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"}) {
        add(p + n + ".weight", {d}, rng, 0.1f, 1.0f);
      }
      for (const char* f : {"feed_forward1", "feed_forward2"}) {
        add(p + f + ".gate_proj.weight", {ff, d}, rng, 0.25f);
        add(p + f + ".gate_proj.bias", {ff}, rng, 0.1f);
        add(p + f + ".up_proj.weight", {ff, d}, rng, 0.25f);
        add(p + f + ".up_proj.bias", {ff}, rng, 0.1f);
        add(p + f + ".down_proj.weight", {d, ff}, rng, 0.2f);
        add(p + f + ".down_proj.bias", {d}, rng, 0.1f);
      }
      for (const char* a : {"linear_q", "linear_k", "linear_v", "linear_out"}) add(p + "self_attn." + a + ".weight", {d, d}, rng, 0.25f);
      add(p + "self_attn.linear_out.bias", {d}, rng, 0.1f);
      add(p + "self_attn.q_norm.weight", {ehd}, rng, 0.1f, 1.0f);
      add(p + "self_attn.k_norm.weight", {ehd}, rng, 0.1f, 1.0f);
      add(p + "conv.pointwise_conv1.weight", {2 * d, d, 1}, rng, 0.25f);
      add(p + "conv.pointwise_conv1.bias", {2 * d}, rng, 0.1f);
      add(p + "conv.pointwise_conv2.weight", {d, d, 1}, rng, 0.25f);
      add(p + "conv.pointwise_conv2.bias", {d}, rng, 0.1f);
      add(p + "conv.depthwise_conv.weight", {d, 1, kernel}, rng, 0.4f);
      add(p + "conv.depthwise_conv.bias", {d}, rng, 0.1f);
      add(p + "conv.batch_norm.running_mean", {d}, rng, 0.1f);
      add(p + "conv.batch_norm.running_var", {d}, rng, 0.1f, 1.0f);
      add(p + "conv.batch_norm.weight", {d}, rng, 0.1f, 1.0f);
      add(p + "conv.batch_norm.bias", {d}, rng, 0.1f);
    }
    add("encoder.final_norm.weight", {d}, rng, 0.1f, 1.0f);
    const std::string dp = "transf_decoder._decoder.";
    add(dp + "embedding.token_embedding.weight", {vocab, dd}, rng, 0.5f);
    add(dp + "encoder_bridge.weight", {dd, d}, rng, 0.3f);
    add(dp + "final_norm.weight", {dd}, rng, 0.1f, 1.0f);
    for (int l = 0; l < dlayers; ++l) {
      const std::string p = dp + "layers." + std::to_string(l) + ".";
      for (const char* n : {"self_norm", "cross_norm", "ffn_norm"}) add(p + n + ".weight", {dd}, rng, 0.1f, 1.0f);
      for (const char* a : {"self_attention", "cross_attention"}) {
        add(p + a + ".q_norm.weight", {dhd}, rng, 0.1f, 1.0f);
        add(p + a + ".k_norm.weight", {dhd}, rng, 0.1f, 1.0f);
        add(p + a + ".q_proj.weight", {dheads * dhd, dd}, rng, 0.3f);
        add(p + a + ".o_proj.weight", {dd, dheads * dhd}, rng, 0.3f);
      }
      add(p + "self_attention.k_proj.weight", {dkv * dhd, dd}, rng, 0.3f);
      add(p + "self_attention.v_proj.weight", {dkv * dhd, dd}, rng, 0.3f);
      add(p + "cross_attention.k_proj.weight", {dheads * dhd, dd}, rng, 0.3f);
      add(p + "cross_attention.v_proj.weight", {dheads * dhd, dd}, rng, 0.3f);
      add(p + "ffn.gate_proj.weight", {dff, dd}, rng, 0.3f);
      add(p + "ffn.up_proj.weight", {dff, dd}, rng, 0.3f);
      add(p + "ffn.down_proj.weight", {dd, dff}, rng, 0.3f);
    }
    for (auto& [name, v] : w) {
      if (name.find("running_var") != std::string::npos) {
        for (float& x : v) x = dynacore::bf16_to_fp32(dynacore::fp32_to_bf16(std::fabs(x) + 0.1f));
      }
    }

    std::filesystem::create_directories(dir);
    const std::string cfg =
        "{\"model_type\":\"cohere_asr_v2\",\"vocab_size\":" + std::to_string(vocab) +
        ",\"encoder_config\":{\"hidden_size\":" + std::to_string(d) + ",\"num_hidden_layers\":" + std::to_string(layers) +
        ",\"num_attention_heads\":" + std::to_string(heads) + ",\"intermediate_size\":" + std::to_string(ff) +
        ",\"conv_kernel_size\":" + std::to_string(kernel) + ",\"subsampling_conv_channels\":" + std::to_string(sub_ch) +
        ",\"subsampling_factor\":8,\"num_mel_bins\":" + std::to_string(mels) +
        ",\"rms_norm_eps\":1e-6,\"rope_parameters\":{\"rope_theta\":10000.0}},\"decoder_config\":{\"hidden_size\":" +
        std::to_string(dd) + ",\"num_hidden_layers\":" + std::to_string(dlayers) + ",\"num_attention_heads\":" +
        std::to_string(dheads) + ",\"num_key_value_heads\":" + std::to_string(dkv) + ",\"head_dim\":" + std::to_string(dhd) +
        ",\"intermediate_size\":" + std::to_string(dff) + ",\"vocab_size\":" + std::to_string(vocab) +
        ",\"rms_norm_eps\":1e-6,\"rope_parameters\":{\"rope_theta\":10000.0}}}";
    const char* special[] = {"<unk>", "<|nospeech|>", "<pad>", "<|endoftext|>", "<|startoftranscript|>", "<|pnc|>",
                             "<|startofcontext|>", "<|verbatim|>", "<|unklang|>", "<|en|>"};
    std::string vocab_json = "{", added = "[";
    for (int i = 0; i < vocab; ++i) {
      std::string piece = i < 10 ? special[i] : i == 10 ? "\xE2\x96\x81" : i == 11 ? "<0x41>" : "\xE2\x96\x81t" + std::to_string(i);
      vocab_json += (i ? "," : "") + std::string("\"") + piece + "\":" + std::to_string(i);
      if (i < 10) added += (i ? "," : "") + std::string("{\"id\":") + std::to_string(i) + ",\"content\":\"" + piece + "\",\"special\":true}";
    }
    vocab_json += "}";
    added += "]";
    std::string header = "{";
    uint64_t off = 0;
    bool first = true;
    for (const auto& [name, v] : w) {
      std::string dims;
      for (size_t i = 0; i < shape[name].size(); ++i) dims += (i ? "," : "") + std::to_string(shape[name][i]);
      header += (first ? "" : ",") + std::string("\"") + name + "\":{\"dtype\":\"BF16\",\"shape\":[" + dims +
                "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + v.size() * 2) + "]}";
      off += v.size() * 2;
      first = false;
    }
    header += "}";
    while (header.size() % 8 != 0) header += ' ';
    std::ofstream st(dir / "model.safetensors", std::ios::binary);
    const uint64_t hl = header.size();
    st.write(reinterpret_cast<const char*>(&hl), 8);
    st.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& [name, v] : w) {
      for (float x : v) {
        const uint16_t h = dynacore::fp32_to_bf16(x);
        st.write(reinterpret_cast<const char*>(&h), 2);
      }
    }
    std::ofstream(dir / "config.json") << cfg;
    std::ofstream(dir / "generation_config.json") << "{\"eos_token_id\":3,\"max_length\":24}";
    std::ofstream(dir / "processor_config.json")
        << "{\"feature_extractor\":{\"dither\":1e-05,\"max_audio_clip_s\":35,\"overlap_chunk_second\":5}}";
    std::ofstream(dir / "tokenizer.json") << "{\"model\":{\"type\":\"BPE\",\"vocab\":" << vocab_json
                                          << "},\"added_tokens\":" << added << "}";
    return static_cast<bool>(st);
  }
};

}  // namespace dynalm::test
