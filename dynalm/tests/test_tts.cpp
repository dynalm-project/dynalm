// Text-to-speech building blocks without a model download: the PyTorch
// checkpoint reader (and its refusal to run code from a file), the English G2P
// against misaki on a tiny lexicon, WAV encoding, and, when DYNALM_KOKORO_DIR
// names a Kokoro-82M folder, the real model's durations for a fixed sentence.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "audio/g2p_en.h"
#include "audio/kokoro.h"
#include "audio/qwen3_tts.h"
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

}  // namespace

int main() {
  const auto dir = std::filesystem::temp_directory_path() / ("dynalm-tts-" + test::unique_suffix());
  std::filesystem::create_directories(dir);
  test_torch_file(dir);
  test_g2p(dir);
  test_wav();
  test_kokoro_real();
  test_qwen3_tts_tokenizer();
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  if (failures != 0) {
    std::fprintf(stderr, "test_tts: %d of %d checks failed\n", failures, checks);
    return 1;
  }
  std::printf("test_tts: all %d checks passed\n", checks);
  return 0;
}
