// Text-to-speech building blocks without a model download: the PyTorch
// checkpoint reader (and its refusal to run code from a file), the English G2P
// against misaki on a tiny lexicon, WAV encoding, and, when DYNALM_KOKORO_DIR
// names a Kokoro-82M folder, the real model's durations for a fixed sentence; a tiny
// synthetic Qwen3-TTS folder end to end, and with DYNALM_QWEN3_TTS_DIR its tokenizer.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "audio/g2p_en.h"
#include "audio/kokoro.h"
#include "audio/qwen3_tts.h"
#include "audio/tts_model.h"
#include "audio/wav.h"
#include "loader/torch/torch_file.h"
#include "tests/tiny_gguf.h"
#include "tests/tts_fixtures.h"

using namespace dynalm;

namespace {

int failures = 0;
int checks = 0;

void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}

std::string write_bytes(const std::filesystem::path& dir, const char* name, const unsigned char* data, size_t n) {
  const std::string p = (dir / name).string();
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
  return p;
}

void test_torch_file(const std::filesystem::path& dir) {
  auto tf = read_torch_file(write_bytes(dir, "tiny.pth", kTorchCheckpoint, sizeof(kTorchCheckpoint)));
  check(tf.ok(), "read a torch.save checkpoint: " + (tf.ok() ? std::string() : tf.status().to_string()));
  if (!tf.ok()) return;
  auto get = [&](const std::string& name) -> const TorchTensor* {
    auto it = tf->tensors.find(name);
    return it == tf->tensors.end() ? nullptr : &it->second;
  };
  const TorchTensor* w = get("enc.w");
  check(w != nullptr && w->shape == std::vector<int64_t>{2, 3}, "nested dict key enc.w, shape [2, 3]");
  if (w != nullptr) {
    bool ok = true;
    for (int i = 0; i < 6; ++i) ok &= w->data[i] == static_cast<float>(i);
    check(ok, "contiguous fp32 values");
  }
  const TorchTensor* wt = get("enc.wt");
  check(wt != nullptr && wt->shape == std::vector<int64_t>{3, 2}, "transposed view, shape [3, 2]");
  if (wt != nullptr) {
    // arange(6).view(2, 3).t() == [[0, 3], [1, 4], [2, 5]]
    const float want[6] = {0, 3, 1, 4, 2, 5};
    bool ok = true;
    for (int i = 0; i < 6; ++i) ok &= wt->data[i] == want[i];
    check(ok, "a non-contiguous view is copied in row-major order");
  }
  const TorchTensor* h = get("half");
  check(h != nullptr && h->numel() == 3 && h->data[0] == 0.5f && h->data[1] == -1.25f && h->data[2] == 3.0f,
        "fp16 storage converted to fp32");
  const TorchTensor* bf = get("bf");
  check(bf != nullptr && bf->numel() == 2 && bf->data[0] == 1.5f && bf->data[1] == -2.0f, "bf16 storage converted to fp32");
  const TorchTensor* p = get("p");
  check(p != nullptr && p->shape == std::vector<int64_t>{1, 1} && p->data[0] == 7.0f, "nn.Parameter unwrapped");
  check(tf->tensors.size() == 5, "only tensors are listed (metadata dicts skipped)");

  auto evil = read_torch_file(write_bytes(dir, "evil.pth", kEvilCheckpoint, sizeof(kEvilCheckpoint)));
  check(!evil.ok() && evil.status().message().find("refusing global") != std::string::npos,
        "a pickle naming os.system is refused: " + (evil.ok() ? std::string("loaded") : evil.status().message()));
  const unsigned char junk[] = {'n', 'o', 't', ' ', 'a', ' ', 'z', 'i', 'p', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  check(!read_torch_file(write_bytes(dir, "junk.pth", junk, sizeof(junk))).ok(), "a non-zip file is refused");
  std::printf("  torch checkpoint reader: fp32/fp16/bf16, views, parameters, nested dicts; refuses other globals\n");
}

void test_g2p(const std::filesystem::path& dir) {
  {
    std::ofstream(dir / "us_gold.json") << kG2pGold;
    std::ofstream(dir / "us_silver.json") << kG2pSilver;
  }
  auto g = audio::G2pEn::load(dir.string());
  check(g.ok(), "load a tiny lexicon");
  if (!g.ok()) return;
  // Known difference: without spaCy's tagger the tense of "read" after a
  // pronoun is unknown, so the lexicon's DEFAULT entry is used (misaki: VBD).
  const std::pair<std::string, std::string> kKnown[] = {{"I read a big zebra book.", "ˌI ɹˈid ɐ bˈɪɡ zˈibɹə ."}};
  int same = 0, known = 0;
  for (const auto& c : kG2pCases) {
    const std::string got = g->phonemize(c[0]);
    std::string want = c[1];
    for (const auto& [text, ours] : kKnown) {
      if (text == c[0]) want = ours, ++known;
    }
    same += got == c[1];
    check(got == want, std::string("G2P \"") + c[0] + "\": got \"" + got + "\", expected \"" + want + "\"");
  }
  std::vector<std::string> unknown;
  g->phonemize("The cat ate a xylophone.", &unknown);
  check(unknown.size() == 2 && unknown[0] == "xylophone" && unknown[1] == "ate", "unknown words are reported");
  check(!audio::G2pEn::load((dir / "missing").string()).ok(), "a folder without lexicons is an error");
  std::printf("  G2P: %d of %zu sentences equal misaki 0.9.4's phonemes (tiny lexicon), %d known heteronym difference; "
              "unknown words listed\n", same, std::size(kG2pCases), known);
}

void test_wav() {
  std::vector<float> pcm(2400);
  for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = 0.5f * static_cast<float>(std::sin(0.03 * static_cast<double>(i)));
  pcm[10] = 2.0f;  // clipped
  const std::string wav = audio::encode_wav16(pcm, 24000);
  auto back = audio::decode_wav({reinterpret_cast<const uint8_t*>(wav.data()), wav.size()});
  check(back.ok() && back->sample_rate == 24000 && back->samples.size() == pcm.size(), "WAV round trip: rate and length");
  if (back.ok()) {
    float err = 0;
    for (size_t i = 0; i < pcm.size(); ++i) {
      if (i != 10) err = std::max(err, std::fabs(back->samples[i] - pcm[i]));
    }
    check(err < 1.0f / 16384, "WAV round trip: 16-bit error");
    check(std::fabs(back->samples[10] - 32767.0f / 32768.0f) < 1e-4f, "WAV: values above 1 are clipped");
  }
  check(audio::encode_pcm16(pcm).size() == pcm.size() * 2, "raw PCM: 2 bytes per sample");
  std::printf("  WAV and raw PCM encoding\n");
}

// The real model, when it is available: durations for a fixed sentence equal
// the reference package's (kokoro 0.9.4, PyTorch 2.16, CPU).
void test_kokoro_real() {
  const char* dir = std::getenv("DYNALM_KOKORO_DIR");
  if (dir == nullptr) {
    std::printf("  Kokoro-82M: skipped (set DYNALM_KOKORO_DIR to a Kokoro folder to run)\n");
    return;
  }
  auto m = audio::KokoroModel::load(dir, 4);
  check(m.ok(), "load Kokoro-82M");
  if (!m.ok()) return;
  const std::string ps = "həlˈO wˈɜɹld. ðˌɪs ɪz ɐ tˈɛst ʌv ðə spˈiʧ sˈɪstəm.";
  auto text_ps = (*m)->phonemize("Hello world. This is a test of the speech system.");
  check(text_ps.ok() && *text_ps == ps, "phonemes of the fixed sentence");
  auto style = (*m)->voice_style("af_heart", 50);
  check(style.ok(), "voice af_heart");
  if (!style.ok()) return;
  std::vector<int32_t> dur;
  auto audio = (*m)->generate((*m)->phoneme_ids(ps), *style, 1.0f, true, 7, &dur);
  const std::vector<int32_t> want = {14, 2, 3, 2, 3, 3, 2, 1, 2, 2, 4, 3, 10, 4, 3, 1, 2, 2, 2, 2, 2, 1, 1, 2, 3, 2,
                                     3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 2, 2, 1, 1, 2, 2, 3, 3, 13, 6, 1};
  check(audio.ok() && dur == want, "durations equal the reference's");
  check(audio.ok() && audio->size() == 83400, "83400 samples (600 per frame)");
  std::printf("  Kokoro-82M: phonemes, durations and length equal the reference for the fixed sentence\n");
}

// The Qwen3-TTS text tokenizer, when DYNALM_QWEN3_TTS_DIR names a Qwen3-TTS
// folder: token ids equal transformers' Qwen2Tokenizer.
void test_qwen3_tts_tokenizer() {
  const char* dir = std::getenv("DYNALM_QWEN3_TTS_DIR");
  if (dir == nullptr) {
    std::printf("  Qwen3-TTS tokenizer: skipped (set DYNALM_QWEN3_TTS_DIR to a Qwen3-TTS folder to run)\n");
    return;
  }
  auto tok = audio::load_qwen3_tts_tokenizer(dir);
  check(tok.ok(), "load the Qwen3-TTS tokenizer");
  if (!tok.ok()) return;
  int same = 0;
  for (const auto& c : kQwenTokCases) {
    std::vector<TokenId> ids;
    for (const char* part : {"<|im_start|>assistant\n"}) (*tok)->encode(part, false, true, ids);
    std::vector<TokenId> body, tail;
    (*tok)->encode(c.text, false, false, body);
    (*tok)->encode("<|im_end|>\n<|im_start|>assistant\n", false, true, tail);
    ids.insert(ids.end(), body.begin(), body.end());
    ids.insert(ids.end(), tail.begin(), tail.end());
    const bool ok = std::vector<int>(ids.begin(), ids.end()) == c.ids;
    same += ok;
    check(ok, std::string("Qwen3-TTS tokens for \"") + c.text + "\"");
  }
  std::printf("  Qwen3-TTS tokenizer: %d of %zu texts give transformers' token ids\n", same, kQwenTokCases.size());
}

// ---- a tiny synthetic Qwen3-TTS folder ----------------------------------------
// Random weights in the real layout (talker, code predictor, 12 Hz codec), a
// byte-level vocabulary with "assistant" as one token: it checks loading, the
// prompt, generation and the decoder's shapes, not the voice.

struct TinySafetensors {
  struct T {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
  };
  std::vector<T> ts;
  uint32_t rng = 12345;
  float rnd() {
    rng = rng * 1664525u + 1013904223u;
    return (static_cast<float>(rng >> 8) / 16777216.0f - 0.5f) * 0.4f;
  }
  void add(const std::string& name, std::vector<int64_t> shape, float fill = NAN, bool bf16 = false) {
    int64_t n = 1;
    for (int64_t x : shape) n *= x;
    T t{name, bf16 ? "BF16" : "F32", std::move(shape), {}};
    for (int64_t i = 0; i < n; ++i) {
      const float v = std::isnan(fill) ? rnd() : fill;
      uint32_t bits;
      std::memcpy(&bits, &v, 4);
      if (bf16) {
        const uint16_t h = static_cast<uint16_t>(bits >> 16);
        t.bytes.insert(t.bytes.end(), {static_cast<uint8_t>(h & 0xff), static_cast<uint8_t>(h >> 8)});
      } else {
        for (int b = 0; b < 4; ++b) t.bytes.push_back(static_cast<uint8_t>(bits >> (8 * b)));
      }
    }
    ts.push_back(std::move(t));
  }
  void linear(const std::string& p, int64_t n, int64_t k, bool bias) {
    add(p + ".weight", {n, k});
    if (bias) add(p + ".bias", {n});
  }
  void conv(const std::string& p, int64_t cin, int64_t cout, int64_t k) {
    add(p + ".weight", {cout, cin, k});
    add(p + ".bias", {cout});
  }
  void convt(const std::string& p, int64_t cin, int64_t cout, int64_t k) {
    add(p + ".weight", {cin, cout, k});
    add(p + ".bias", {cout});
  }
  void snake(const std::string& p, int64_t c) {
    add(p + ".alpha", {c}, 0.0f);
    add(p + ".beta", {c}, 0.0f);
  }
  void stack(const std::string& p, int64_t h, int64_t heads, int64_t kv, int64_t hd, int64_t ff, bool qk_norm, bool scale) {
    const std::string l = p + "layers.0.";
    linear(l + "self_attn.q_proj", heads * hd, h, false);
    linear(l + "self_attn.k_proj", kv * hd, h, false);
    linear(l + "self_attn.v_proj", kv * hd, h, false);
    linear(l + "self_attn.o_proj", h, heads * hd, false);
    linear(l + "mlp.gate_proj", ff, h, false);
    linear(l + "mlp.up_proj", ff, h, false);
    linear(l + "mlp.down_proj", h, ff, false);
    add(l + "input_layernorm.weight", {h}, 1.0f);
    add(l + "post_attention_layernorm.weight", {h}, 1.0f);
    if (qk_norm) {
      add(l + "self_attn.q_norm.weight", {hd}, 1.0f);
      add(l + "self_attn.k_norm.weight", {hd}, 1.0f);
    }
    if (scale) {
      add(l + "self_attn_layer_scale.scale", {h}, 0.1f);
      add(l + "mlp_layer_scale.scale", {h}, 0.1f);
    }
    add(p + "norm.weight", {h}, 1.0f);
  }
  void write(const std::filesystem::path& p) const {
    std::string header = "{";
    size_t off = 0;
    for (const T& t : ts) {
      std::string shape;
      for (int64_t x : t.shape) shape += (shape.empty() ? "" : ",") + std::to_string(x);
      header += (header.size() > 1 ? "," : "") + std::string("\"") + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" +
                shape + "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
      off += t.bytes.size();
    }
    header += "}";
    while (header.size() % 8 != 0) header += ' ';
    std::ofstream f(p, std::ios::binary);
    const uint64_t n = header.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f << header;
    for (const T& t : ts) f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
  }
};

// GPT-2's byte-to-unicode map, as UTF-8.
std::string byte_symbol(int b) {
  int cp = b, extra = 0;
  const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
  if (!printable) {
    for (int i = 0; i < b; ++i) extra += !((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255));
    cp = 256 + extra;
  }
  std::string s;
  if (cp < 0x80) {
    s += static_cast<char>(cp);
  } else {
    s += static_cast<char>(0xC0 | (cp >> 6));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  }
  return s;
}

void write_text(const std::filesystem::path& p, const std::string& s) {
  std::ofstream f(p, std::ios::binary);
  f << s;
}

void test_qwen3_tts_synthetic(const std::filesystem::path& tmp) {
  namespace fs = std::filesystem;
  const fs::path dir = tmp / "qwen3-tts";
  fs::create_directories(dir / "speech_tokenizer");
  // Text vocabulary: 256 byte symbols, the 8 merges that build "assistant", then the control tokens.
  std::string vocab = "{";
  for (int b = 0; b < 256; ++b) {
    std::string s = byte_symbol(b);
    if (s == "\"" || s == "\\") s = "\\" + s;
    vocab += (b ? "," : "") + std::string("\"") + s + "\":" + std::to_string(b);
  }
  const std::string word = "assistant";
  std::string merges = "#version: 0.2\n";
  for (size_t i = 2; i <= word.size(); ++i) {
    vocab += ",\"" + word.substr(0, i) + "\":" + std::to_string(256 + i - 2);
    merges += word.substr(0, i - 1) + " " + word.substr(i - 1, 1) + "\n";
  }
  vocab += "}";
  write_text(dir / "vocab.json", vocab);
  write_text(dir / "merges.txt", merges);
  write_text(dir / "tokenizer_config.json",
             R"({"added_tokens_decoder":{"264":{"content":"<|im_start|>"},"265":{"content":"<|im_end|>"},)"
             R"("266":{"content":"<tts_pad>"},"267":{"content":"<tts_bos>"},"268":{"content":"<tts_eos>"}}})");
  const int h = 16, heads = 2, kv = 1, hd = 8, ff = 32, vocab_n = 1056, text_vocab = 300;
  const int ph = 8, pheads = 2, pkv = 1, phd = 4, pff = 16, cb = 32;
  write_text(dir / "config.json",
             R"({"model_type":"qwen3_tts","tokenizer_type":"qwen3_tts_tokenizer_12hz","tts_model_type":"custom_voice",)"
             R"("tts_pad_token_id":266,"tts_bos_token_id":267,"tts_eos_token_id":268,"talker_config":{)"
             R"("hidden_size":16,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"intermediate_size":32,)"
             R"("num_hidden_layers":1,"vocab_size":1056,"text_vocab_size":300,"text_hidden_size":16,"num_code_groups":16,)"
             R"("codec_pad_id":1032,"codec_bos_id":1033,"codec_eos_token_id":1034,"codec_think_id":1035,"codec_nothink_id":1036,)"
             R"("codec_think_bos_id":1037,"codec_think_eos_id":1038,"codec_language_id":{"english":1040},)"
             R"("spk_id":{"ryan":1045,"vivian":1046},"code_predictor_config":{"hidden_size":8,"num_attention_heads":2,)"
             R"("num_key_value_heads":1,"head_dim":4,"intermediate_size":16,"num_hidden_layers":1,"vocab_size":32}}})");
  write_text(dir / "generation_config.json", R"({"max_new_tokens":5,"temperature":0.9,"top_k":50,"repetition_penalty":1.05})");
  write_text(dir / "speech_tokenizer" / "config.json",
             R"({"decoder_config":{"codebook_dim":8,"latent_dim":8,"decoder_dim":32,"codebook_size":32,"hidden_size":8,)"
             R"("num_attention_heads":2,"num_key_value_heads":2,"head_dim":4,"intermediate_size":16,"sliding_window":4,)"
             R"("num_hidden_layers":1,"num_quantizers":16,"num_semantic_quantizers":1,"upsample_rates":[8,5,4,3],)"
             R"("upsampling_ratios":[2,2]}})");
  TinySafetensors m;
  m.stack("talker.model.", h, heads, kv, hd, ff, true, false);
  m.stack("talker.code_predictor.model.", ph, pheads, pkv, phd, pff, true, false);
  m.linear("talker.text_projection.linear_fc1", h, h, true);
  m.linear("talker.text_projection.linear_fc2", h, h, true);
  m.linear("talker.codec_head", vocab_n, h, false);
  m.add("talker.model.codec_embedding.weight", {vocab_n, h});
  m.linear("talker.code_predictor.small_to_mtp_projection", ph, h, true);
  for (int g = 0; g < 15; ++g) {
    m.add("talker.code_predictor.model.codec_embedding." + std::to_string(g) + ".weight", {cb, h});
    m.linear("talker.code_predictor.lm_head." + std::to_string(g), cb, ph, false);
  }
  m.add("talker.model.text_embedding.weight", {text_vocab, h}, NAN, true);
  m.write(dir / "model.safetensors");
  TinySafetensors c;
  const int cdim = 8, latent = 8, dec = 32;
  for (int g = 0; g < 16; ++g) {
    const std::string p = g == 0 ? "decoder.quantizer.rvq_first.vq.layers.0._codebook."
                                 : "decoder.quantizer.rvq_rest.vq.layers." + std::to_string(g - 1) + "._codebook.";
    c.add(p + "cluster_usage", {cb}, 1.0f);
    c.add(p + "embedding_sum", {cb, cdim / 2});
  }
  c.add("decoder.quantizer.rvq_first.output_proj.weight", {cdim, cdim / 2, 1});
  c.add("decoder.quantizer.rvq_rest.output_proj.weight", {cdim, cdim / 2, 1});
  c.conv("decoder.pre_conv.conv", cdim, latent, 3);
  c.linear("decoder.pre_transformer.input_proj", 8, latent, true);
  c.linear("decoder.pre_transformer.output_proj", latent, 8, true);
  c.stack("decoder.pre_transformer.", 8, 2, 2, 4, 16, false, true);
  for (int i = 0; i < 2; ++i) {
    const std::string p = "decoder.upsample." + std::to_string(i) + ".";
    c.convt(p + "0.conv", latent, latent, 2);
    c.add(p + "1.dwconv.conv.weight", {latent, 1, 7});
    c.add(p + "1.dwconv.conv.bias", {latent});
    c.add(p + "1.norm.weight", {latent}, 1.0f);
    c.add(p + "1.norm.bias", {latent}, 0.0f);
    c.add(p + "1.gamma", {latent}, 0.1f);
    c.linear(p + "1.pwconv1", 4 * latent, latent, true);
    c.linear(p + "1.pwconv2", latent, 4 * latent, true);
  }
  c.conv("decoder.decoder.0.conv", latent, dec, 7);
  const int rates[4] = {8, 5, 4, 3};
  for (int i = 0; i < 4; ++i) {
    const int in = dec >> i, out = dec >> (i + 1);
    const std::string p = "decoder.decoder." + std::to_string(i + 1) + ".block.";
    c.snake(p + "0", in);
    c.convt(p + "1.conv", in, out, 2 * rates[i]);
    for (int u = 0; u < 3; ++u) {
      const std::string up = p + std::to_string(u + 2) + ".";
      c.snake(up + "act1", out);
      c.snake(up + "act2", out);
      c.conv(up + "conv1.conv", out, out, 7);
      c.conv(up + "conv2.conv", out, out, 1);
    }
  }
  c.snake("decoder.decoder.5", dec >> 4);
  c.conv("decoder.decoder.6.conv", dec >> 4, 1, 7);
  c.write(dir / "speech_tokenizer" / "model.safetensors");

  check(audio::is_qwen3_tts_path(dir.string()), "a Qwen3-TTS folder is recognized");
  auto any = audio::load_tts_model(dir.string(), 2);
  check(any.ok(), "load the tiny Qwen3-TTS folder" + (any.ok() ? std::string() : ": " + any.status().to_string()));
  if (!any.ok()) return;
  auto* q = dynamic_cast<audio::Qwen3TtsModel*>(any->get());
  check(q != nullptr && (*any)->family() == "qwen3-tts", "loaded as qwen3-tts");
  if (q == nullptr) return;
  check(q->voices() == std::vector<std::string>{"ryan", "vivian"}, "speakers from config.json");
  audio::SpeechOptions o;
  o.sample = false;
  o.language = "english";
  auto c1 = q->generate_codes("hi there", o);
  auto c2 = q->generate_codes("hi there", o);
  check(c1.ok() && c2.ok() && *c1 == *c2, "greedy codes repeat");
  const size_t frames = c1.ok() ? c1->size() / 16 : 0;
  check(c1.ok() && c1->size() % 16 == 0 && frames >= 2 && frames <= 5, "2 to 5 frames (EOS blocked for 2, max_new_tokens 5)");
  bool in_range = c1.ok();
  for (int32_t v : c1.ok() ? *c1 : std::vector<int32_t>{}) in_range = in_range && v >= 0 && v < cb;
  check(in_range, "codes are inside the codebook");
  auto pcm = q->decode_codes(*c1);
  bool finite = pcm.ok();
  for (float v : pcm.ok() ? *pcm : std::vector<float>{}) finite = finite && std::isfinite(v);
  check(pcm.ok() && pcm->size() == frames * 1920 && finite, "1920 finite samples per frame");
  auto lg = q->talker_logits("hi there", o, *c1);
  check(lg.ok() && lg->size() == (frames + 1) * static_cast<size_t>(vocab_n), "teacher-forced logits: frames + 1 rows");
  o.instruct = "Speak slowly";
  o.sample = true;
  o.seed = 7;
  auto s = (*any)->synthesize("hi", o);
  check(s.ok() && s->sample_rate == 24000 && !s->pcm.empty() && s->pcm.size() % 1920 == 0, "sampled speech with an instruction");
  o.voice = "nobody";
  auto bad = (*any)->synthesize("hi", o);
  check(!bad.ok() && bad.status().code() == StatusCode::kInvalidArgument, "an unknown speaker is refused");
  o.voice.clear();
  o.speed = 1.5f;
  check(!(*any)->synthesize("hi", o).ok(), "speed other than 1 is refused");
  std::printf("  Qwen3-TTS (tiny synthetic folder): %zu frames, %zu samples\n", frames, pcm.ok() ? pcm->size() : 0);
}

}  // namespace

int main() {
  const auto dir = std::filesystem::temp_directory_path() / ("dynalm-tts-" + test::unique_suffix());
  std::filesystem::create_directories(dir);
  test_torch_file(dir);
  test_g2p(dir);
  test_wav();
  test_kokoro_real();
  test_qwen3_tts_tokenizer();
  test_qwen3_tts_synthetic(dir);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  if (failures != 0) {
    std::fprintf(stderr, "test_tts: %d of %d checks failed\n", failures, checks);
    return 1;
  }
  std::printf("test_tts: all %d checks passed\n", checks);
  return 0;
}
