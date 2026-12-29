// Speech-to-text building blocks without a model download: WAV decoding,
// resampling, the Whisper log-mel spectrogram, and a tiny synthetic Whisper
// model (whisper.cpp file format) checked against a float64 reference of the
// same graph (encoder output and decoder logits).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "audio/mel.h"
#include "audio/wav.h"
#include "audio/whisper.h"
#include "dynacore/tensor/fp16.h"
#include "tests/tiny_whisper.h"

using namespace dynalm;
using namespace dynalm::test;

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

std::vector<uint8_t> wav(uint16_t format, uint16_t channels, uint32_t rate, uint16_t bits, const std::vector<uint8_t>& data) {
  std::vector<uint8_t> b = {'R', 'I', 'F', 'F'};
  wput32(b, static_cast<uint32_t>(36 + 8 + data.size()));  // + a LIST chunk the reader must skip
  for (char c : std::string("WAVEfmt ")) b.push_back(static_cast<uint8_t>(c));
  wput32(b, 16);
  wput16(b, format);
  wput16(b, channels);
  wput32(b, rate);
  wput32(b, rate * channels * bits / 8);
  wput16(b, static_cast<uint16_t>(channels * bits / 8));
  wput16(b, bits);
  for (char c : std::string("LIST")) b.push_back(static_cast<uint8_t>(c));
  wput32(b, 0);
  for (char c : std::string("data")) b.push_back(static_cast<uint8_t>(c));
  wput32(b, static_cast<uint32_t>(data.size()));
  b.insert(b.end(), data.begin(), data.end());
  return b;
}

void test_wav() {
  // 16-bit stereo: mono is the mean of the channels.
  std::vector<uint8_t> d;
  const int16_t frames[][2] = {{16384, -16384}, {32767, 32767}, {-32768, 0}};
  for (auto& f : frames) {
    wput16(d, static_cast<uint16_t>(f[0]));
    wput16(d, static_cast<uint16_t>(f[1]));
  }
  auto pcm = audio::decode_wav(wav(1, 2, 8000, 16, d));
  check(pcm.ok(), "16-bit stereo WAV decodes");
  if (pcm.ok()) {
    check(pcm->sample_rate == 8000 && pcm->channels == 2 && pcm->samples.size() == 3, "WAV header fields");
    check(std::fabs(pcm->samples[0]) < 1e-6f, "stereo mixdown (opposite channels cancel)");
    check(std::fabs(pcm->samples[1] - 32767.0f / 32768.0f) < 1e-6f, "16-bit full scale");
    check(std::fabs(pcm->samples[2] + 0.5f) < 1e-6f, "16-bit negative full scale mixed with 0");
  }
  // 32-bit float mono and 24-bit PCM.
  d.clear();
  for (float v : {0.25f, -1.0f}) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    wput32(d, u);
  }
  pcm = audio::decode_wav(wav(3, 1, 16000, 32, d));
  check(pcm.ok() && pcm->samples.size() == 2 && pcm->samples[0] == 0.25f && pcm->samples[1] == -1.0f, "float WAV");
  d = {0x00, 0x00, 0xC0};  // -0.5 in 24-bit
  pcm = audio::decode_wav(wav(1, 1, 16000, 24, d));
  check(pcm.ok() && pcm->samples.size() == 1 && std::fabs(pcm->samples[0] + 0.5f) < 1e-6f, "24-bit WAV");
  // Not a WAV, and an unsupported format: errors, not crashes.
  check(!audio::decode_wav(std::vector<uint8_t>{'O', 'g', 'g', 'S'}).ok(), "non-WAV input is an error");
  check(!audio::decode_wav(wav(6, 1, 8000, 8, {1, 2})).ok(), "A-law WAV is an error");
  check(!audio::decode_wav(wav(1, 1, 8000, 16, {})).ok() || audio::decode_wav(wav(1, 1, 8000, 16, {}))->samples.empty(),
        "empty data chunk");
}

void test_resample() {
  // A 1 kHz sine at 48 kHz, resampled to 16 kHz: same frequency and level.
  const int n = 48000;
  std::vector<float> s(n);
  for (int i = 0; i < n; ++i) s[static_cast<size_t>(i)] = 0.5f * std::sin(2 * 3.14159265358979 * 1000 * i / 48000.0);
  const std::vector<float> r = audio::resample(s, 48000, 16000);
  check(r.size() == 16000, "48 kHz -> 16 kHz length");
  double err = 0;
  for (int i = 200; i < 15800; ++i) {
    const double want = 0.5 * std::sin(2 * 3.14159265358979 * 1000 * i / 16000.0);
    err = std::max(err, std::fabs(r[static_cast<size_t>(i)] - want));
  }
  check(err < 2e-3, "resampled sine matches (max error " + std::to_string(err) + ")");
  // 44.1 kHz -> 16 kHz: DC stays DC; content above 8 kHz is removed.
  std::vector<float> dc(44100, 0.3f), hi(44100);
  for (int i = 0; i < 44100; ++i) hi[static_cast<size_t>(i)] = std::sin(2 * 3.14159265358979 * 12000 * i / 44100.0);
  const std::vector<float> rd = audio::resample(dc, 44100, 16000), rh = audio::resample(hi, 44100, 16000);
  check(rd.size() == 16000, "44.1 kHz -> 16 kHz length");
  double dc_err = 0, hi_peak = 0;
  for (int i = 200; i < 15800; ++i) {
    dc_err = std::max(dc_err, std::fabs(rd[static_cast<size_t>(i)] - 0.3));
    hi_peak = std::max(hi_peak, std::fabs(static_cast<double>(rh[static_cast<size_t>(i)])));
  }
  check(dc_err < 1e-4, "DC gain 1 (error " + std::to_string(dc_err) + ")");
  check(hi_peak < 1e-2, "12 kHz removed (peak " + std::to_string(hi_peak) + ")");
  check(audio::resample(s, 16000, 16000).size() == s.size(), "same rate is a copy");
}

void test_mel() {
  const int n_mel = 4, n_fft = 201;
  std::vector<float> filters(static_cast<size_t>(n_mel * n_fft), 0.0f);
  for (int j = 0; j < n_mel; ++j) filters[static_cast<size_t>(j * n_fft + 10 + 40 * j)] = 1.0f;
  // Frame counts (whisper.cpp): 1 s of audio -> 99 frames that cover it, 3100 in all with the 30 s pad.
  std::vector<float> one_s(16000, 0.0f);
  audio::MelSpectrogram m = audio::whisper_log_mel(one_s, filters, n_mel, nullptr);
  check(m.n_len == 3100 && m.n_len_org == 99, "mel frame counts " + std::to_string(m.n_len) + "/" + std::to_string(m.n_len_org));
  // Silence: log10(1e-10) = -10 everywhere, then (x + 4) / 4.
  bool all = true;
  for (float v : m.data) all &= v == -1.5f;
  check(all, "silence maps to -1.5");
  // A tone in bin 50 (2 kHz at 16 kHz / 400): the filter on bin 50 is the loudest.
  std::vector<float> tone(16000);
  for (int i = 0; i < 16000; ++i) tone[static_cast<size_t>(i)] = std::sin(2 * 3.14159265358979 * 2000 * i / 16000.0);
  m = audio::whisper_log_mel(tone, filters, n_mel, nullptr);
  const int f = 50;
  int best = 0;
  for (int j = 1; j < n_mel; ++j) {
    if (m.data[static_cast<size_t>(j) * m.n_len + f] > m.data[static_cast<size_t>(best) * m.n_len + f]) best = j;
  }
  check(best == 1, "tone lands in its mel bin");
  // Clamped to (max - 8) in log10 units, i.e. at least max - 2 after scaling.
  const float mx = *std::max_element(m.data.begin(), m.data.end());
  const float mn = *std::min_element(m.data.begin(), m.data.end());
  check(mx - mn <= 2.0f + 1e-5f, "dynamic range clamp");
  // Threads do not change the result.
  audio::MelSpectrogram mt = audio::whisper_log_mel(tone, filters, n_mel, [](size_t n, std::function<void(size_t, size_t)> fn) {
    fn(0, n / 3);
    fn(n / 3, n);
  });
  check(mt.data == m.data, "mel independent of the frame split");
}

using Mat = std::vector<double>;  // row-major

double gelu(double x) { return 0.5 * x * (1 + std::tanh(std::sqrt(2 / 3.14159265358979323846) * (x + 0.044715 * x * x * x))); }

// y[r] = x[r] W^T + b (W [out, in])
Mat linear(const Mat& x, int64_t rows, int64_t in, const Mat& w, int64_t out, const Mat* b) {
  Mat y(static_cast<size_t>(rows * out));
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t o = 0; o < out; ++o) {
      double acc = b != nullptr ? (*b)[static_cast<size_t>(o)] : 0.0;
      for (int64_t i = 0; i < in; ++i) acc += x[static_cast<size_t>(r * in + i)] * w[static_cast<size_t>(o * in + i)];
      y[static_cast<size_t>(r * out + o)] = acc;
    }
  }
  return y;
}

Mat layer_norm(const Mat& x, int64_t rows, int64_t d, const Mat& w, const Mat& b) {
  Mat y(x.size());
  for (int64_t r = 0; r < rows; ++r) {
    double mean = 0, var = 0;
    for (int64_t i = 0; i < d; ++i) mean += x[static_cast<size_t>(r * d + i)];
    mean /= static_cast<double>(d);
    for (int64_t i = 0; i < d; ++i) var += std::pow(x[static_cast<size_t>(r * d + i)] - mean, 2);
    var /= static_cast<double>(d);
    for (int64_t i = 0; i < d; ++i) {
      y[static_cast<size_t>(r * d + i)] =
          (x[static_cast<size_t>(r * d + i)] - mean) / std::sqrt(var + 1e-5) * w[static_cast<size_t>(i)] + b[static_cast<size_t>(i)];
    }
  }
  return y;
}

// Multi-head attention of q [nq, d] over k, v [nk, d]; causal: key j <= query i.
Mat attention(const Mat& q, int64_t nq, const Mat& k, const Mat& v, int64_t nk, int64_t d, int heads, bool causal) {
  const int64_t hd = d / heads;
  Mat out(static_cast<size_t>(nq * d), 0.0);
  for (int h = 0; h < heads; ++h) {
    for (int64_t i = 0; i < nq; ++i) {
      std::vector<double> s(static_cast<size_t>(nk));
      double mx = -1e300;
      const int64_t lim = causal ? i + 1 : nk;
      for (int64_t j = 0; j < lim; ++j) {
        double acc = 0;
        for (int64_t c = 0; c < hd; ++c) acc += q[static_cast<size_t>(i * d + h * hd + c)] * k[static_cast<size_t>(j * d + h * hd + c)];
        s[static_cast<size_t>(j)] = acc / std::sqrt(static_cast<double>(hd));
        mx = std::max(mx, s[static_cast<size_t>(j)]);
      }
      double sum = 0;
      for (int64_t j = 0; j < lim; ++j) sum += (s[static_cast<size_t>(j)] = std::exp(s[static_cast<size_t>(j)] - mx));
      for (int64_t j = 0; j < lim; ++j) {
        for (int64_t c = 0; c < hd; ++c) {
          out[static_cast<size_t>(i * d + h * hd + c)] += s[static_cast<size_t>(j)] / sum * v[static_cast<size_t>(j * d + h * hd + c)];
        }
      }
    }
  }
  return out;
}

void add_to(Mat& x, const Mat& y) {
  for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
}

Mat ref_encoder(TinyWhisper& m, const std::vector<float>& mel, int n_len) {
  const int64_t d = m.d, T = 2 * m.n_ctx, C = m.n_mels;
  auto& W = m.w;
  auto conv = [&](const Mat& x, int64_t cin, int64_t tin, const Mat& w, const Mat& b, int stride) {  // x [cin][tin]
    const int64_t tout = (tin + 2 - 3) / stride + 1;
    Mat y(static_cast<size_t>(d * tout));
    for (int64_t o = 0; o < d; ++o) {
      for (int64_t t = 0; t < tout; ++t) {
        double acc = b[static_cast<size_t>(o)];
        for (int64_t c = 0; c < cin; ++c) {
          for (int64_t k = 0; k < 3; ++k) {
            const int64_t s = stride * t + k - 1;
            if (s >= 0 && s < tin) acc += x[static_cast<size_t>(c * tin + s)] * w[static_cast<size_t>((o * cin + c) * 3 + k)];
          }
        }
        y[static_cast<size_t>(o * tout + t)] = gelu(acc);
      }
    }
    return y;
  };
  Mat x0(static_cast<size_t>(C * T));
  for (int64_t c = 0; c < C; ++c) {
    for (int64_t t = 0; t < T; ++t) x0[static_cast<size_t>(c * T + t)] = t < n_len ? mel[static_cast<size_t>(c * n_len + t)] : 0.0;
  }
  const Mat h1 = conv(x0, C, T, W["encoder.conv1.weight"], W["encoder.conv1.bias"], 1);
  const Mat h2 = conv(h1, d, T, W["encoder.conv2.weight"], W["encoder.conv2.bias"], 2);  // [d][n_ctx]
  const int64_t n = m.n_ctx;
  Mat x(static_cast<size_t>(n * d));
  for (int64_t t = 0; t < n; ++t) {
    for (int64_t c = 0; c < d; ++c) {
      x[static_cast<size_t>(t * d + c)] = h2[static_cast<size_t>(c * n + t)] + W["encoder.positional_embedding"][static_cast<size_t>(t * d + c)];
    }
  }
  for (int l = 0; l < m.enc_layers; ++l) {
    const std::string p = "encoder.blocks." + std::to_string(l) + ".";
    Mat y = layer_norm(x, n, d, W[p + "attn_ln.weight"], W[p + "attn_ln.bias"]);
    const Mat q = linear(y, n, d, W[p + "attn.query.weight"], d, &W[p + "attn.query.bias"]);
    const Mat k = linear(y, n, d, W[p + "attn.key.weight"], d, nullptr);
    const Mat v = linear(y, n, d, W[p + "attn.value.weight"], d, &W[p + "attn.value.bias"]);
    add_to(x, linear(attention(q, n, k, v, n, d, m.heads, false), n, d, W[p + "attn.out.weight"], d, &W[p + "attn.out.bias"]));
    y = layer_norm(x, n, d, W[p + "mlp_ln.weight"], W[p + "mlp_ln.bias"]);
    Mat f = linear(y, n, d, W[p + "mlp.0.weight"], 4 * d, &W[p + "mlp.0.bias"]);
    for (double& z : f) z = gelu(z);
    add_to(x, linear(f, n, 4 * d, W[p + "mlp.2.weight"], d, &W[p + "mlp.2.bias"]));
  }
  return layer_norm(x, n, d, W["encoder.ln_post.weight"], W["encoder.ln_post.bias"]);
}

Mat ref_logits(TinyWhisper& m, const Mat& enc, const std::vector<int32_t>& tokens) {
  const int64_t d = m.d, n = static_cast<int64_t>(tokens.size()), ne = m.n_ctx;
  auto& W = m.w;
  Mat x(static_cast<size_t>(n * d));
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t c = 0; c < d; ++c) {
      x[static_cast<size_t>(i * d + c)] = W["decoder.token_embedding.weight"][static_cast<size_t>(tokens[static_cast<size_t>(i)] * d + c)] +
                                          W["decoder.positional_embedding"][static_cast<size_t>(i * d + c)];
    }
  }
  for (int l = 0; l < m.dec_layers; ++l) {
    const std::string p = "decoder.blocks." + std::to_string(l) + ".";
    Mat y = layer_norm(x, n, d, W[p + "attn_ln.weight"], W[p + "attn_ln.bias"]);
    Mat q = linear(y, n, d, W[p + "attn.query.weight"], d, &W[p + "attn.query.bias"]);
    Mat k = linear(y, n, d, W[p + "attn.key.weight"], d, nullptr);
    Mat v = linear(y, n, d, W[p + "attn.value.weight"], d, &W[p + "attn.value.bias"]);
    add_to(x, linear(attention(q, n, k, v, n, d, m.heads, true), n, d, W[p + "attn.out.weight"], d, &W[p + "attn.out.bias"]));
    y = layer_norm(x, n, d, W[p + "cross_attn_ln.weight"], W[p + "cross_attn_ln.bias"]);
    q = linear(y, n, d, W[p + "cross_attn.query.weight"], d, &W[p + "cross_attn.query.bias"]);
    k = linear(enc, ne, d, W[p + "cross_attn.key.weight"], d, nullptr);
    v = linear(enc, ne, d, W[p + "cross_attn.value.weight"], d, &W[p + "cross_attn.value.bias"]);
    add_to(x, linear(attention(q, n, k, v, ne, d, m.heads, false), n, d, W[p + "cross_attn.out.weight"], d, &W[p + "cross_attn.out.bias"]));
    y = layer_norm(x, n, d, W[p + "mlp_ln.weight"], W[p + "mlp_ln.bias"]);
    Mat f = linear(y, n, d, W[p + "mlp.0.weight"], 4 * d, &W[p + "mlp.0.bias"]);
    for (double& z : f) z = gelu(z);
    add_to(x, linear(f, n, 4 * d, W[p + "mlp.2.weight"], d, &W[p + "mlp.2.bias"]));
  }
  const Mat last(x.end() - d, x.end());
  const Mat h = layer_norm(last, 1, d, W["decoder.ln.weight"], W["decoder.ln.bias"]);
  return linear(h, 1, d, W["decoder.token_embedding.weight"], m.n_vocab, nullptr);
}

double cosine(const Mat& a, const std::vector<float>& b) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += static_cast<double>(b[i]) * b[i];
  }
  return ab / std::sqrt(aa * bb);
}

void test_tiny_whisper() {
  TinyWhisper m;
  const std::vector<uint8_t> bytes = tiny_whisper(m);
  const std::string path = (std::filesystem::temp_directory_path() / "dynalm_test_whisper_tiny.bin").string();
  {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  check(audio::is_whisper_file(path), "tiny model has the ggml magic");
  auto model = audio::WhisperModel::load(path, 2);
  check(model.ok(), "tiny Whisper model loads: " + model.status().to_string());
  if (!model.ok()) return;
  check(!(*model)->multilingual(), "51864 tokens: English-only");
  check((*model)->hparams().n_audio_layer == 2 && (*model)->hparams().n_text_layer == 2, "layer counts");

  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const int n_len = 40;  // longer than the window (32 frames): the tail is cut
  std::vector<float> mel(static_cast<size_t>(m.n_mels * n_len));
  for (float& v : mel) v = nd(rng);
  auto enc = (*model)->encode(mel, n_len, 0);
  check(enc.ok() && enc->size() == static_cast<size_t>(m.n_ctx * m.d), "encoder output shape");
  if (!enc.ok()) return;
  const Mat ref = ref_encoder(m, mel, n_len);
  const double ce = cosine(ref, *enc);
  double max_err = 0;
  for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - (*enc)[i]));
  check(ce > 0.99999 && max_err < 5e-3, "encoder vs float64 reference: cosine " + std::to_string(ce) + ", max error " + std::to_string(max_err));

  // Decoder: <|startoftranscript|> <|notimestamps|> and two text tokens. Matmuls of up to 4 rows use int8
  // activations by default (DynaCore's kernel plan), so the tolerance is the int8 one.
  const std::vector<int32_t> tokens = {50257, 50362, 17, 250};
  auto logits = (*model)->decode_logits(mel, n_len, 0, tokens);
  check(logits.ok() && logits->size() == static_cast<size_t>(m.n_vocab), "decoder logits shape");
  if (logits.ok()) {
    const Mat rl = ref_logits(m, ref, tokens);
    const double cl = cosine(rl, *logits);
    const auto arg_ref = std::max_element(rl.begin(), rl.end()) - rl.begin();
    const auto arg = std::max_element(logits->begin(), logits->end()) - logits->begin();
    check(cl > 0.999, "decoder logits vs float64 reference: cosine " + std::to_string(cl));
    check(arg == arg_ref, "decoder argmax matches the reference");
  }
  // A whole transcription runs end to end (random weights: any text, but bounded and no error).
  std::vector<float> pcm(16000);
  for (float& v : pcm) v = 0.1f * nd(rng);
  auto tr = (*model)->transcribe(pcm, {});
  check(tr.ok(), "transcribe on the tiny model: " + tr.status().to_string());
  if (tr.ok()) check(tr->language == "en" && tr->tokens <= m.n_text_ctx, "transcript bounded by the text context");
  check(!(*model)->transcribe(std::vector<float>(800, 0.0f), {}).ok(), "50 ms of audio is too short");
  audio::TranscribeOptions de;
  de.language = "de";
  check(!(*model)->transcribe(pcm, de).ok(), "English-only model rejects --language de");
  std::filesystem::remove(path);
}

}  // namespace

int main() {
  test_wav();
  test_resample();
  test_mel();
  test_tiny_whisper();
  if (failures != 0) {
    std::fprintf(stderr, "%d of %d audio checks failed\n", failures, checks);
    return 1;
  }
  std::printf("all audio tests passed (%d checks)\n", checks);
  return 0;
}
