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

#include "audio/cohere.h"
#include "audio/mel.h"
#include "audio/nemo_features.h"
#include "audio/parakeet.h"
#include "audio/speech_model.h"
#include "audio/wav.h"
#include "audio/whisper.h"
#include "dynacore/tensor/fp16.h"
#include "tests/tiny_cohere.h"
#include "tests/tiny_parakeet.h"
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
  check(tr.ok() && tr->words.empty() && !(*model)->word_timestamps(), "Whisper has no word times");
  {
    // With timestamp tokens, on a tiny model with 3 decoder layers (whisper.cpp decodes 2-layer
    // distilled models without timestamps) and room for 28 tokens per window.
    TinyWhisper m3;
    m3.dec_layers = 3;
    m3.n_text_ctx = 64;
    const std::vector<uint8_t> b3 = tiny_whisper(m3);
    const auto p3 = std::filesystem::temp_directory_path() / "dynalm_tiny_whisper_ts.bin";
    std::ofstream(p3, std::ios::binary).write(reinterpret_cast<const char*>(b3.data()), static_cast<std::streamsize>(b3.size()));
    auto m3l = audio::WhisperModel::load(p3.string(), 2);
    check(m3l.ok(), "tiny 3-layer Whisper loads");
    if (m3l.ok()) {
      audio::TranscribeOptions tso;
      tso.timestamps = true;
      std::vector<float> pcm3(48000);
      for (float& v : pcm3) v = 0.1f * nd(rng);
      auto tt = (*m3l)->transcribe(pcm3, tso);
      check(tt.ok(), "transcribe with timestamps on the tiny model: " + tt.status().to_string());
      if (tt.ok()) {
        bool ordered = true;
        double prev = 0;
        std::string joined;
        for (const audio::TranscriptSegment& sg : tt->segments) {
          ordered = ordered && sg.start >= prev - 1e-9 && sg.end >= sg.start && sg.end <= 3.0 + 1e-9;
          prev = sg.start;
          joined += sg.text;
        }
        check(ordered, "timestamped segments ordered and within the 3 s of audio (" + std::to_string(tt->segments.size()) +
                           " segments, " + std::to_string(tt->tokens) + " tokens)");
        check(joined.find(tt->text) != std::string::npos, "the text is the segments' text");
      }
      auto nt = (*m3l)->transcribe(pcm3, {});
      check(nt.ok() && nt->segments.size() <= 1, "without timestamps: one segment per 30 s window");
    }
    std::filesystem::remove(p3);
  }
  check(!(*model)->transcribe(std::vector<float>(800, 0.0f), {}).ok(), "50 ms of audio is too short");
  audio::TranscribeOptions de;
  de.language = "de";
  check(!(*model)->transcribe(pcm, de).ok(), "English-only model rejects --language de");
  std::filesystem::remove(path);
}


// Float64 reference of transformers' ParakeetEncoder on the tiny model's weights.
Mat ref_parakeet_encoder(const TinyParakeet& m, const std::vector<float>& feat, int frames, int64_t& T_out) {
  auto W = [&](const std::string& n) { return Mat(m.w.at(n).begin(), m.w.at(n).end()); };
  const int C = m.sub_ch;
  // [C][H][Wd] layout, as PyTorch.
  auto conv = [&](const Mat& x, int cin, int H, int Wd, const Mat& w, const Mat& b, bool depthwise, int& Ho, int& Wo) {
    Ho = (H - 1) / 2 + 1;
    Wo = (Wd - 1) / 2 + 1;
    Mat y(static_cast<size_t>(C) * Ho * Wo);
    for (int c = 0; c < C; ++c) {
      for (int h = 0; h < Ho; ++h) {
        for (int x0 = 0; x0 < Wo; ++x0) {
          double acc = b[static_cast<size_t>(c)];
          for (int ci = depthwise ? c : 0; ci < (depthwise ? c + 1 : cin); ++ci) {
            for (int kh = 0; kh < 3; ++kh) {
              for (int kw = 0; kw < 3; ++kw) {
                const int ih = 2 * h + kh - 1, iw = 2 * x0 + kw - 1;
                if (ih < 0 || ih >= H || iw < 0 || iw >= Wd) continue;
                acc += w[static_cast<size_t>(((depthwise ? c : c * cin + ci)) * 9 + kh * 3 + kw)] *
                       x[(static_cast<size_t>(ci) * H + ih) * Wd + iw];
              }
            }
          }
          y[(static_cast<size_t>(c) * Ho + h) * Wo + x0] = acc;
        }
      }
    }
    return y;
  };
  Mat x0(feat.begin(), feat.end());  // [1][frames][mels]
  int H = 0, Wd = 0;
  Mat a = conv(x0, 1, frames, m.mels, W("encoder.subsampling.layers.0.weight"), W("encoder.subsampling.layers.0.bias"), false, H, Wd);
  for (double& v : a) v = std::max(v, 0.0);
  for (int li : {2, 5}) {
    int H2 = 0, W2 = 0;
    Mat dw = conv(a, C, H, Wd, W("encoder.subsampling.layers." + std::to_string(li) + ".weight"),
                  W("encoder.subsampling.layers." + std::to_string(li) + ".bias"), true, H2, W2);
    const Mat pw = W("encoder.subsampling.layers." + std::to_string(li + 1) + ".weight");
    const Mat pb = W("encoder.subsampling.layers." + std::to_string(li + 1) + ".bias");
    a.assign(dw.size(), 0.0);
    for (int c = 0; c < C; ++c) {
      for (int i = 0; i < H2 * W2; ++i) {
        double acc = pb[static_cast<size_t>(c)];
        for (int ci = 0; ci < C; ++ci) acc += pw[static_cast<size_t>(c * C + ci)] * dw[static_cast<size_t>(ci) * H2 * W2 + i];
        a[static_cast<size_t>(c) * H2 * W2 + i] = std::max(acc, 0.0);
      }
    }
    H = H2;
    Wd = W2;
  }
  const int64_t T = H, d = m.d, flat = static_cast<int64_t>(C) * Wd;
  Mat fl(static_cast<size_t>(T * flat));
  for (int64_t t = 0; t < T; ++t) {
    for (int c = 0; c < C; ++c) {
      for (int w = 0; w < Wd; ++w) fl[static_cast<size_t>(t * flat + c * Wd + w)] = a[(static_cast<size_t>(c) * H + t) * Wd + w];
    }
  }
  Mat lb = W("encoder.subsampling.linear.bias");
  Mat x = linear(fl, T, flat, W("encoder.subsampling.linear.weight"), d, &lb);
  const int64_t P = 2 * T - 1, hd = d / m.heads;
  Mat pos(static_cast<size_t>(P * d));
  for (int64_t p = 0; p < P; ++p) {
    for (int64_t i = 0; i < d / 2; ++i) {
      const double f = static_cast<double>(T - 1 - p) / std::pow(10000.0, 2.0 * static_cast<double>(i) / static_cast<double>(d));
      pos[static_cast<size_t>(p * d + 2 * i)] = std::sin(f);
      pos[static_cast<size_t>(p * d + 2 * i + 1)] = std::cos(f);
    }
  }
  auto silu = [](double v) { return v / (1 + std::exp(-v)); };
  for (int l = 0; l < m.layers; ++l) {
    const std::string p = "encoder.layers." + std::to_string(l) + ".";
    auto ffn = [&](const std::string& f) {
      Mat y = layer_norm(x, T, d, W(p + "norm_" + f + ".weight"), W(p + "norm_" + f + ".bias"));
      Mat hdn = linear(y, T, d, W(p + f + ".linear1.weight"), m.ff, nullptr);
      for (double& v : hdn) v = silu(v);
      Mat o = linear(hdn, T, m.ff, W(p + f + ".linear2.weight"), d, nullptr);
      for (size_t i = 0; i < x.size(); ++i) x[i] += 0.5 * o[i];
    };
    ffn("feed_forward1");
    {
      const Mat y = layer_norm(x, T, d, W(p + "norm_self_att.weight"), W(p + "norm_self_att.bias"));
      const Mat q = linear(y, T, d, W(p + "self_attn.q_proj.weight"), d, nullptr);
      const Mat k = linear(y, T, d, W(p + "self_attn.k_proj.weight"), d, nullptr);
      const Mat v = linear(y, T, d, W(p + "self_attn.v_proj.weight"), d, nullptr);
      const Mat rk = linear(pos, P, d, W(p + "self_attn.relative_k_proj.weight"), d, nullptr);
      const Mat bu = W(p + "self_attn.bias_u"), bv = W(p + "self_attn.bias_v");
      Mat o(static_cast<size_t>(T * d), 0.0);
      for (int h = 0; h < m.heads; ++h) {
        for (int64_t i = 0; i < T; ++i) {
          std::vector<double> s(static_cast<size_t>(T));
          double mx = -1e300;
          for (int64_t j = 0; j < T; ++j) {
            double ac = 0, bd = 0;
            for (int64_t c = 0; c < hd; ++c) {
              const double qi = q[static_cast<size_t>(i * d + h * hd + c)];
              ac += (qi + bu[static_cast<size_t>(h * hd + c)]) * k[static_cast<size_t>(j * d + h * hd + c)];
              bd += (qi + bv[static_cast<size_t>(h * hd + c)]) * rk[static_cast<size_t>((T - 1 - i + j) * d + h * hd + c)];
            }
            s[static_cast<size_t>(j)] = (ac + bd) / std::sqrt(static_cast<double>(hd));
            mx = std::max(mx, s[static_cast<size_t>(j)]);
          }
          double sum = 0;
          for (double& z : s) sum += (z = std::exp(z - mx));
          for (int64_t j = 0; j < T; ++j) {
            for (int64_t c = 0; c < hd; ++c) o[static_cast<size_t>(i * d + h * hd + c)] += s[static_cast<size_t>(j)] / sum * v[static_cast<size_t>(j * d + h * hd + c)];
          }
        }
      }
      add_to(x, linear(o, T, d, W(p + "self_attn.o_proj.weight"), d, nullptr));
    }
    {
      const Mat y = layer_norm(x, T, d, W(p + "norm_conv.weight"), W(p + "norm_conv.bias"));
      const Mat g2 = linear(y, T, d, W(p + "conv.pointwise_conv1.weight"), 2 * d, nullptr);
      Mat g(static_cast<size_t>(T * d));
      for (int64_t t = 0; t < T; ++t) {
        for (int64_t c = 0; c < d; ++c) {
          g[static_cast<size_t>(t * d + c)] = g2[static_cast<size_t>(t * 2 * d + c)] / (1 + std::exp(-g2[static_cast<size_t>(t * 2 * d + d + c)]));
        }
      }
      const Mat dw = W(p + "conv.depthwise_conv.weight"), mu = W(p + "conv.norm.running_mean"), var = W(p + "conv.norm.running_var"),
                ga = W(p + "conv.norm.weight"), be = W(p + "conv.norm.bias");
      Mat z(g.size());
      const int pad = (m.kernel - 1) / 2;
      for (int64_t t = 0; t < T; ++t) {
        for (int64_t c = 0; c < d; ++c) {
          double acc = 0;
          for (int kk = 0; kk < m.kernel; ++kk) {
            const int64_t s = t + kk - pad;
            if (s >= 0 && s < T) acc += dw[static_cast<size_t>(c * m.kernel + kk)] * g[static_cast<size_t>(s * d + c)];
          }
          const double bn = (acc - mu[static_cast<size_t>(c)]) / std::sqrt(var[static_cast<size_t>(c)] + 1e-5) * ga[static_cast<size_t>(c)] + be[static_cast<size_t>(c)];
          z[static_cast<size_t>(t * d + c)] = silu(bn);
        }
      }
      add_to(x, linear(z, T, d, W(p + "conv.pointwise_conv2.weight"), d, nullptr));
    }
    ffn("feed_forward2");
    x = layer_norm(x, T, d, W(p + "norm_out.weight"), W(p + "norm_out.bias"));
  }
  T_out = T;
  return x;
}

void test_tiny_parakeet() {
  TinyParakeet m;
  const auto dir = std::filesystem::temp_directory_path() / "dynalm_test_parakeet_tiny";
  std::filesystem::remove_all(dir);
  check(m.write(dir), "tiny Parakeet folder written");
  check(audio::is_parakeet_path(dir.string()) && audio::is_parakeet_path((dir / "model.safetensors").string()),
        "folder and its safetensors are recognized");
  auto loaded = audio::load_speech_model(dir.string(), 2);
  check(loaded.ok(), "tiny Parakeet loads: " + loaded.status().to_string());
  if (!loaded.ok()) return;
  auto* pk = dynamic_cast<audio::ParakeetModel*>(loaded->get());
  check(pk != nullptr && (*loaded)->family() == "parakeet", "load_speech_model picks Parakeet");
  if (pk == nullptr) return;

  // Features: 1 s -> 100 frames, each bin normalized over the frames.
  std::mt19937 rng(3);
  std::normal_distribution<float> nd(0.0f, 0.2f);
  std::vector<float> pcm(16000);
  for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = 0.3f * std::sin(0.07f * static_cast<float>(i)) + nd(rng);
  int frames = 0;
  const std::vector<float> feat = pk->features(pcm, &frames);
  check(frames == 100 && feat.size() == static_cast<size_t>(frames * m.mels), "features: 100 frames x 16 mels");
  double worst_mean = 0, worst_sd = 0;
  for (int b = 0; b < m.mels; ++b) {
    double mean = 0, var = 0;
    for (int f = 0; f < frames; ++f) mean += feat[static_cast<size_t>(f * m.mels + b)];
    mean /= frames;
    for (int f = 0; f < frames; ++f) var += std::pow(feat[static_cast<size_t>(f * m.mels + b)] - mean, 2);
    worst_mean = std::max(worst_mean, std::fabs(mean));
    worst_sd = std::max(worst_sd, std::fabs(std::sqrt(var / (frames - 1)) - 1.0));
  }
  check(worst_mean < 1e-4 && worst_sd < 1e-3, "features normalized per bin (mean 0, std 1)");

  auto enc = pk->encode(feat, frames);
  check(enc.ok(), "tiny Parakeet encodes");
  if (enc.ok()) {
    int64_t T = 0;
    const Mat ref = ref_parakeet_encoder(m, feat, frames, T);
    check(T == 13 && enc->size() == static_cast<size_t>(T * m.d), "encoder: 100 frames -> 13 (8x subsampling)");
    if (enc->size() == ref.size()) {
      double max_err = 0;
      for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - (*enc)[i]));
      const double c = cosine(ref, *enc);
      check(c > 0.99999 && max_err < 1e-3,
            "Parakeet encoder vs float64 reference: cosine " + std::to_string(c) + ", max error " + std::to_string(max_err));
    }
  }
  auto tr = (*loaded)->transcribe(pcm, {});
  check(tr.ok(), "tiny Parakeet transcribes: " + tr.status().to_string());
  auto tr2 = (*loaded)->transcribe(pcm, {});
  if (tr.ok() && tr2.ok()) {
    check(tr->text == tr2->text && tr->tokens == tr2->tokens, "transcription is deterministic");
    check(tr->tokens <= 10 * 13, "token count bounded by max_symbols_per_step x frames");
    check(tr->text.find("<blank>") == std::string::npos && tr->text.find("<unk>") == std::string::npos,
          "special tokens do not print");
  }
  if (tr.ok()) {
    bool ok = (*loaded)->word_timestamps();
    double prev = 0;
    for (const audio::TranscriptWord& w : tr->words) {
      ok = ok && !w.word.empty() && w.start >= prev - 1e-9 && w.end >= w.start && w.end <= tr->audio_seconds + 1e-9 &&
           tr->text.find(w.word) != std::string::npos;
      prev = w.start;
    }
    check(ok, "Parakeet words in order, inside the audio, from the text (" + std::to_string(tr->words.size()) + " words)");
    check(tr->words.empty() == tr->segments.empty(), "Parakeet segments come from the words");
  }
  audio::TranscribeOptions tro;
  tro.translate = true;
  check(!(*loaded)->transcribe(pcm, tro).ok(), "Parakeet refuses translation");
  check(!(*loaded)->transcribe(std::vector<float>(100, 0.0f), {}).ok(), "too-short audio is an error");
  std::filesystem::remove_all(dir);
}

// TDT token frames to word and segment times (transformers' ParakeetProcessor + NeMo grouping).
void test_tdt_timestamps() {
  const std::string m = "\xE2\x96\x81";
  const std::vector<audio::TdtToken> toks = {
      {m + "And", 3, 2}, {m + "so", 6, 1}, {",", 9, 1}, {m + "my", 10, 1}, {m + "fel", 12, 1}, {"low", 13, 2},
      {".", 20, 0},      {"", 21, 1},      {m + "Ask", 25, 3}, {"?", 30, 1}, {m, 31, 1},
  };
  std::vector<audio::TranscriptWord> words;
  std::vector<audio::TranscriptSegment> segs;
  audio::tdt_timestamps(toks, 0.08, words, segs);
  auto near = [](double a, double b) { return std::fabs(a - b) < 1e-9; };
  check(words.size() == 5, "TDT: 5 words (" + std::to_string(words.size()) + ")");
  if (words.size() == 5) {
    check(words[0].word == "And" && near(words[0].start, 0.24) && near(words[0].end, 0.40), "TDT: word spans [frame, frame + duration)");
    // The comma is pinned to the end of "so" (7 x 0.08), so "so," keeps its span.
    check(words[1].word == "so," && near(words[1].start, 0.48) && near(words[1].end, 0.56), "TDT: punctuation takes the previous end");
    check(words[3].word == "fellow." && near(words[3].start, 0.96) && near(words[3].end, 1.20), "TDT: subword pieces join one word");
    check(words[4].word == "Ask?" && near(words[4].start, 2.00) && near(words[4].end, 2.24), "TDT: question mark pinned");
  }
  check(segs.size() == 2 && segs[0].text == "And so, my fellow." && near(segs[0].start, 0.24) && near(segs[0].end, 1.20) &&
            segs[1].text == "Ask?" && near(segs[1].start, 2.00),
        "TDT: sentences end at . ? !");
  audio::tdt_timestamps({}, 0.08, words, segs);
  check(words.empty() && segs.empty(), "TDT: no tokens, no times");
}

void test_timestamp_formats() {
  check(audio::format_timestamp(3661.5, ',') == "01:01:01,500" && audio::format_timestamp(0.0004, '.') == "00:00:00.000" &&
            audio::format_timestamp(-1, '.') == "00:00:00.000" && audio::format_timestamp(59.9996, '.') == "00:01:00.000",
        "format_timestamp");
  audio::Transcript t;
  t.text = "Hello there. Bye.";
  t.language = "en";
  t.audio_seconds = 4;
  t.segments = {{0.0, 1.5, " Hello there."}, {1.5, 3.25, " Bye."}};
  t.words = {{0.0, 0.5, "Hello"}, {0.6, 1.5, "there."}, {1.5, 3.25, "Bye."}};
  check(audio::transcript_srt(t) == "1\n00:00:00,000 --> 00:00:01,500\nHello there.\n\n2\n00:00:01,500 --> 00:00:03,250\nBye.\n\n",
        "srt output");
  check(audio::transcript_vtt(t) == "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHello there.\n\n00:00:01.500 --> 00:00:03.250\nBye.\n\n",
        "vtt output");
  check(audio::transcript_lines(t) == "[00:00:00.000 --> 00:00:01.500]  Hello there.\n[00:00:01.500 --> 00:00:03.250]  Bye.\n",
        "timestamp lines");
  const json::Value plain = audio::transcript_json(t, true);
  const json::Value withw = audio::transcript_json(t, true, true);
  check(plain.find("words") == nullptr && plain.find("segments")->as_array().size() == 2, "verbose_json: words only when asked");
  const json::Value* ws = withw.find("words");
  check(ws != nullptr && ws->as_array().size() == 3 && ws->as_array()[1].find("word")->as_string() == "there." &&
            std::fabs(ws->as_array()[1].find("start")->as_number() - 0.6) < 1e-12,
        "verbose_json: words with word, start, end");
  check(audio::transcript_json(t, false, true).find("words") == nullptr, "json: no words");
}

// Values from PyTorch 2.16: torch.randn(n, generator=torch.Generator().manual_seed(n)).
void test_torch_randn() {
  struct Case {
    uint64_t n;
    float first[3], last[3];
  };
  const Case cases[] = {
      {1000, {-0.530559003f, -1.12997079f, -0.673383474f}, {1.62402606f, 2.40617418f, 1.17847562f}},
      {16000, {0.663022876f, 1.33666277f, -1.31385195f}, {-0.837384641f, 1.61252224f, -0.209181935f}},
      {37, {-0.0938475206f, -0.495990664f, 0.962138414f}, {0.808045447f, 2.52630162f, 2.52774739f}},
  };
  for (const Case& c : cases) {
    const std::vector<float> v = audio::torch_randn(c.n, c.n);
    double err = 0;
    for (int i = 0; i < 3; ++i) {
      err = std::max(err, static_cast<double>(std::fabs(v[static_cast<size_t>(i)] - c.first[i])));
      err = std::max(err, static_cast<double>(std::fabs(v[c.n - 3 + static_cast<size_t>(i)] - c.last[i])));
    }
    check(err < 1e-6, "torch.randn(" + std::to_string(c.n) + ") reproduced (max difference " + std::to_string(err) + ")");
  }
}

// Float64 reference of transformers' CohereAsrV2Encoder on the tiny model's weights.
Mat ref_cohere_encoder(const TinyCohere& m, const std::vector<float>& feat, int frames, int64_t& T_out) {
  auto W = [&](const std::string& n) { return Mat(m.w.at(n).begin(), m.w.at(n).end()); };
  auto silu = [](double v) { return v / (1 + std::exp(-v)); };
  auto rms = [](const Mat& x, int64_t rows, int64_t n, const Mat& w, double eps) {
    Mat y(x.size());
    for (int64_t r = 0; r < rows; ++r) {
      double ss = 0;
      for (int64_t i = 0; i < n; ++i) ss += x[static_cast<size_t>(r * n + i)] * x[static_cast<size_t>(r * n + i)];
      const double inv = 1 / std::sqrt(ss / static_cast<double>(n) + eps);
      for (int64_t i = 0; i < n; ++i) y[static_cast<size_t>(r * n + i)] = w[static_cast<size_t>(i)] * x[static_cast<size_t>(r * n + i)] * inv;
    }
    return y;
  };
  const int C = m.sub_ch;
  auto conv = [&](const Mat& x, int cin, int H, int Wd, const Mat& w, const Mat& b, bool depthwise, int& Ho, int& Wo) {
    Ho = (H - 1) / 2 + 1;
    Wo = (Wd - 1) / 2 + 1;
    Mat y(static_cast<size_t>(C) * Ho * Wo);
    for (int c = 0; c < C; ++c) {
      for (int h = 0; h < Ho; ++h) {
        for (int x0 = 0; x0 < Wo; ++x0) {
          double acc = b[static_cast<size_t>(c)];
          for (int ci = depthwise ? c : 0; ci < (depthwise ? c + 1 : cin); ++ci) {
            for (int kh = 0; kh < 3; ++kh) {
              for (int kw = 0; kw < 3; ++kw) {
                const int ih = 2 * h + kh - 1, iw = 2 * x0 + kw - 1;
                if (ih < 0 || ih >= H || iw < 0 || iw >= Wd) continue;
                acc += w[static_cast<size_t>((depthwise ? c : c * cin + ci) * 9 + kh * 3 + kw)] * x[(static_cast<size_t>(ci) * H + ih) * Wd + iw];
              }
            }
          }
          y[(static_cast<size_t>(c) * Ho + h) * Wo + x0] = acc;
        }
      }
    }
    return y;
  };
  const std::string sp = "encoder.pre_encode.conv.";
  int H = 0, Wd = 0;
  Mat a = conv(Mat(feat.begin(), feat.end()), 1, frames, m.mels, W(sp + "0.weight"), W(sp + "0.bias"), false, H, Wd);
  for (double& v : a) v = silu(v);
  for (int li : {2, 5}) {
    int H2 = 0, W2 = 0;
    Mat dw = conv(a, C, H, Wd, W(sp + std::to_string(li) + ".weight"), W(sp + std::to_string(li) + ".bias"), true, H2, W2);
    const Mat pw = W(sp + std::to_string(li + 1) + ".weight"), pb = W(sp + std::to_string(li + 1) + ".bias");
    a.assign(dw.size(), 0.0);
    for (int c = 0; c < C; ++c) {
      for (int i = 0; i < H2 * W2; ++i) {
        double acc = pb[static_cast<size_t>(c)];
        for (int ci = 0; ci < C; ++ci) acc += pw[static_cast<size_t>(c * C + ci)] * dw[static_cast<size_t>(ci) * H2 * W2 + i];
        a[static_cast<size_t>(c) * H2 * W2 + i] = silu(acc);
      }
    }
    H = H2;
    Wd = W2;
  }
  const int64_t T = H, d = m.d, flat = static_cast<int64_t>(C) * Wd, hd = d / m.heads;
  Mat fl(static_cast<size_t>(T * flat));
  for (int64_t t = 0; t < T; ++t) {
    for (int c = 0; c < C; ++c) {
      for (int w = 0; w < Wd; ++w) fl[static_cast<size_t>(t * flat + c * Wd + w)] = a[(static_cast<size_t>(c) * H + t) * Wd + w];
    }
  }
  Mat ob = W("encoder.pre_encode.out.bias");
  Mat x = linear(fl, T, flat, W("encoder.pre_encode.out.weight"), d, &ob);
  auto rope = [&](Mat& v) {
    for (int64_t t = 0; t < T; ++t) {
      for (int h = 0; h < m.heads; ++h) {
        for (int64_t i = 0; i < hd / 2; ++i) {
          const double f = static_cast<double>(t) / std::pow(10000.0, 2.0 * static_cast<double>(i) / static_cast<double>(hd));
          double& x1 = v[static_cast<size_t>((t * m.heads + h) * hd + i)];
          double& x2 = v[static_cast<size_t>((t * m.heads + h) * hd + i + hd / 2)];
          const double a1 = x1, a2 = x2;
          x1 = a1 * std::cos(f) - a2 * std::sin(f);
          x2 = a2 * std::cos(f) + a1 * std::sin(f);
        }
      }
    }
  };
  for (int l = 0; l < m.layers; ++l) {
    const std::string p = "encoder.layers." + std::to_string(l) + ".";
    auto ffn = [&](const std::string& f) {
      const Mat y = rms(x, T, d, W(p + "norm_" + f + ".weight"), 1e-6);
      Mat gb = W(p + f + ".gate_proj.bias"), ub = W(p + f + ".up_proj.bias"), db = W(p + f + ".down_proj.bias");
      Mat g = linear(y, T, d, W(p + f + ".gate_proj.weight"), m.ff, &gb);
      const Mat up = linear(y, T, d, W(p + f + ".up_proj.weight"), m.ff, &ub);
      for (size_t i = 0; i < g.size(); ++i) g[i] = silu(g[i]) * up[i];
      const Mat o = linear(g, T, m.ff, W(p + f + ".down_proj.weight"), d, &db);
      for (size_t i = 0; i < x.size(); ++i) x[i] += 0.5 * o[i];
    };
    ffn("feed_forward1");
    {
      const Mat y = rms(x, T, d, W(p + "norm_self_att.weight"), 1e-6);
      Mat q = rms(linear(y, T, d, W(p + "self_attn.linear_q.weight"), d, nullptr), T * m.heads, hd, W(p + "self_attn.q_norm.weight"), 1e-6);
      Mat k = rms(linear(y, T, d, W(p + "self_attn.linear_k.weight"), d, nullptr), T * m.heads, hd, W(p + "self_attn.k_norm.weight"), 1e-6);
      const Mat v = linear(y, T, d, W(p + "self_attn.linear_v.weight"), d, nullptr);
      rope(q);
      rope(k);
      Mat lob = W(p + "self_attn.linear_out.bias");
      add_to(x, linear(attention(q, T, k, v, T, d, m.heads, false), T, d, W(p + "self_attn.linear_out.weight"), d, &lob));
    }
    {
      const Mat y = rms(x, T, d, W(p + "norm_conv.weight"), 1e-6);
      Mat b1 = W(p + "conv.pointwise_conv1.bias"), b2 = W(p + "conv.pointwise_conv2.bias");
      const Mat g2 = linear(y, T, d, W(p + "conv.pointwise_conv1.weight"), 2 * d, &b1);
      Mat g(static_cast<size_t>(T * d));
      for (int64_t t = 0; t < T; ++t) {
        for (int64_t c = 0; c < d; ++c) g[static_cast<size_t>(t * d + c)] = g2[static_cast<size_t>(t * 2 * d + c)] / (1 + std::exp(-g2[static_cast<size_t>(t * 2 * d + d + c)]));
      }
      const Mat dw = W(p + "conv.depthwise_conv.weight"), dwb = W(p + "conv.depthwise_conv.bias"), mu = W(p + "conv.batch_norm.running_mean"),
                var = W(p + "conv.batch_norm.running_var"), ga = W(p + "conv.batch_norm.weight"), be = W(p + "conv.batch_norm.bias");
      Mat z(g.size());
      const int pad = (m.kernel - 1) / 2;
      for (int64_t t = 0; t < T; ++t) {
        for (int64_t c = 0; c < d; ++c) {
          double acc = dwb[static_cast<size_t>(c)];
          for (int kk = 0; kk < m.kernel; ++kk) {
            const int64_t s = t + kk - pad;
            if (s >= 0 && s < T) acc += dw[static_cast<size_t>(c * m.kernel + kk)] * g[static_cast<size_t>(s * d + c)];
          }
          z[static_cast<size_t>(t * d + c)] = silu((acc - mu[static_cast<size_t>(c)]) / std::sqrt(var[static_cast<size_t>(c)] + 1e-5) * ga[static_cast<size_t>(c)] + be[static_cast<size_t>(c)]);
        }
      }
      add_to(x, linear(z, T, d, W(p + "conv.pointwise_conv2.weight"), d, &b2));
    }
    ffn("feed_forward2");
  }
  T_out = T;
  return rms(x, T, d, W("encoder.final_norm.weight"), 1e-6);
}

void test_tiny_cohere() {
  TinyCohere m;
  const auto dir = std::filesystem::temp_directory_path() / "dynalm_test_cohere_tiny";
  std::filesystem::remove_all(dir);
  check(m.write(dir), "tiny Cohere Transcribe folder written");
  check(audio::is_cohere_transcribe_path(dir.string()), "folder recognized as Cohere Transcribe");
  auto loaded = audio::load_speech_model(dir.string(), 2);
  check(loaded.ok(), "tiny Cohere Transcribe loads: " + loaded.status().to_string());
  if (!loaded.ok()) return;
  auto* co = dynamic_cast<audio::CohereTranscribeModel*>(loaded->get());
  check(co != nullptr && (*loaded)->family() == "cohere-transcribe" && (*loaded)->weight_type() == "bf16", "load_speech_model picks Cohere");
  if (co == nullptr) return;
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.0f, 0.2f);
  std::vector<float> pcm(16000);
  for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = 0.3f * std::sin(0.05f * static_cast<float>(i)) + nd(rng);
  int frames = 0;
  const std::vector<float> feat = co->features(pcm, &frames);
  check(frames == 100, "features: 100 frames");
  auto enc = co->encode(feat, frames);
  check(enc.ok(), "tiny Cohere encodes");
  if (enc.ok()) {
    int64_t T = 0;
    const Mat ref = ref_cohere_encoder(m, feat, frames, T);
    if (enc->size() == ref.size()) {
      double max_err = 0;
      for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - (*enc)[i]));
      const double c = cosine(ref, *enc);
      check(c > 0.99999 && max_err < 1e-3, "Cohere encoder vs float64 reference: cosine " + std::to_string(c) + ", max error " + std::to_string(max_err));
    } else {
      check(false, "Cohere encoder output size");
    }
  }
  audio::TranscribeOptions en;
  en.language = "en";
  auto tr = (*loaded)->transcribe(pcm, en);
  auto tr2 = (*loaded)->transcribe(pcm, en);
  check(tr.ok() && tr2.ok(), "tiny Cohere transcribes");
  if (tr.ok() && tr2.ok()) {
    check(tr->text == tr2->text, "transcription is deterministic (seeded dither)");
    check(tr->tokens <= 24 - 6, "generation stops at max_length (24 with the 6-token prompt)");
    check(tr->text.find("<|") == std::string::npos, "special tokens do not print");
  }
  // 70 s of audio: cut into pieces of at most 35 s, one segment each.
  std::vector<float> longer(16000 * 70);
  for (size_t i = 0; i < longer.size(); ++i) longer[i] = 0.2f * std::sin(0.01f * static_cast<float>(i)) * (i % 16000 < 8000 ? 1.0f : 0.05f);
  auto tl = (*loaded)->transcribe(longer, {});
  check(tl.ok(), "70 s transcribes in chunks: " + tl.status().to_string());
  audio::TranscribeOptions bad;
  bad.language = "xx";
  check(!(*loaded)->transcribe(pcm, bad).ok(), "unknown language is an error");
  bad = {};
  bad.translate = true;
  check(!(*loaded)->transcribe(pcm, bad).ok(), "translation is refused");
  std::filesystem::remove_all(dir);
}
}  // namespace

int main() {
  test_wav();
  test_resample();
  test_mel();
  test_torch_randn();
  test_tiny_whisper();
  test_tiny_parakeet();
  test_tiny_cohere();
  test_tdt_timestamps();
  test_timestamp_formats();
  if (failures != 0) {
    std::fprintf(stderr, "%d of %d audio checks failed\n", failures, checks);
    return 1;
  }
  std::printf("all audio tests passed (%d checks)\n", checks);
  return 0;
}
