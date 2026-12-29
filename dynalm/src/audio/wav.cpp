#include "audio/wav.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>

namespace dynalm::audio {
namespace {

uint16_t le16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
uint32_t le32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

constexpr uint16_t kFormatPcm = 1;
constexpr uint16_t kFormatFloat = 3;
constexpr uint16_t kFormatExtensible = 0xFFFE;

// Zeroth-order modified Bessel function of the first kind (Kaiser window).
double bessel_i0(double x) {
  double sum = 1.0, term = 1.0;
  for (int k = 1; k < 50; ++k) {
    term *= (x / (2.0 * k)) * (x / (2.0 * k));
    sum += term;
    if (term < 1e-12 * sum) break;
  }
  return sum;
}

}  // namespace

Result<Pcm> decode_wav(std::span<const uint8_t> b) {
  if (b.size() < 12 || std::memcmp(b.data(), "RIFF", 4) != 0 || std::memcmp(b.data() + 8, "WAVE", 4) != 0) {
    return InvalidArgument("not a WAV file (no RIFF/WAVE header); convert it first, for example: "
                           "ffmpeg -i input -ar 16000 -ac 1 output.wav");
  }
  uint16_t format = 0, channels = 0, bits = 0;
  uint32_t rate = 0;
  const uint8_t* data = nullptr;
  size_t data_bytes = 0;
  size_t off = 12;
  while (off + 8 <= b.size()) {
    const uint8_t* ck = b.data() + off;
    const uint32_t size = le32(ck + 4);
    const size_t body = off + 8;
    const size_t avail = b.size() - body;
    if (std::memcmp(ck, "fmt ", 4) == 0) {
      if (size < 16 || avail < 16) return Corrupt("WAV: short fmt chunk");
      format = le16(ck + 8);
      channels = le16(ck + 10);
      rate = le32(ck + 12);
      bits = le16(ck + 22);
      if (format == kFormatExtensible) {
        if (size < 40 || avail < 40) return Corrupt("WAV: short WAVE_FORMAT_EXTENSIBLE fmt chunk");
        format = le16(ck + 8 + 24);  // first two bytes of the sub-format GUID
      }
    } else if (std::memcmp(ck, "data", 4) == 0) {
      data = ck + 8;
      // Streamed WAVs may carry 0 or 0xFFFFFFFF: take what is there.
      data_bytes = (size == 0 || size > avail) ? avail : size;
      break;
    }
    off = body + size + (size & 1);
  }
  if (format == 0) return Corrupt("WAV: no fmt chunk");
  if (data == nullptr) return Corrupt("WAV: no data chunk");
  if (channels == 0 || rate == 0) return Corrupt("WAV: zero channels or sample rate");
  const bool pcm = format == kFormatPcm && (bits == 8 || bits == 16 || bits == 24 || bits == 32);
  const bool flt = format == kFormatFloat && (bits == 32 || bits == 64);
  if (!pcm && !flt) {
    return Unsupported("WAV: format " + std::to_string(format) + " with " + std::to_string(bits) +
                       "-bit samples is not supported (16-bit PCM or 32-bit float work; "
                       "ffmpeg -i input -ar 16000 -ac 1 output.wav converts)");
  }
  const size_t bps = bits / 8;
  const size_t frame = bps * channels;
  const size_t frames = data_bytes / frame;
  Pcm out;
  out.sample_rate = static_cast<int>(rate);
  out.channels = channels;
  out.samples.resize(frames);
  for (size_t i = 0; i < frames; ++i) {
    double acc = 0;
    for (size_t c = 0; c < channels; ++c) {
      const uint8_t* p = data + i * frame + c * bps;
      double v = 0;
      if (flt) {
        if (bits == 32) {
          float f;
          std::memcpy(&f, p, 4);
          v = f;
        } else {
          double d;
          std::memcpy(&d, p, 8);
          v = d;
        }
      } else if (bits == 8) {
        v = (static_cast<int>(p[0]) - 128) / 128.0;
      } else if (bits == 16) {
        v = static_cast<int16_t>(le16(p)) / 32768.0;
      } else if (bits == 24) {
        int32_t s = static_cast<int32_t>(p[0] | (p[1] << 8) | (p[2] << 16));
        if (s & 0x800000) s -= 0x1000000;
        v = s / 8388608.0;
      } else {
        v = static_cast<int32_t>(le32(p)) / 2147483648.0;
      }
      acc += v;
    }
    out.samples[i] = static_cast<float>(acc / channels);
  }
  return out;
}

Result<Pcm> read_wav(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return NotFound("cannot open " + path);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  return decode_wav(bytes);
}

std::vector<float> resample(std::span<const float> in, int from_rate, int to_rate) {
  if (from_rate == to_rate || in.empty()) return {in.begin(), in.end()};
  constexpr double kPi = 3.14159265358979323846;
  const int g = std::gcd(from_rate, to_rate);
  const int64_t up = to_rate / g, down = from_rate / g;
  // Low-pass at the lower Nyquist, slightly inside it.
  const double cutoff = std::min(1.0, static_cast<double>(to_rate) / from_rate) * 0.95;
  constexpr int kZeros = 32;  // zero crossings of the sinc on each side
  constexpr double kBeta = 8.6;
  const double half_width = kZeros / cutoff;  // in input samples
  const auto taps = static_cast<int64_t>(std::ceil(half_width));
  const int64_t width = 2 * taps;
  // Output j sits at input position j * down / up = base + phase / up: the
  // weights depend only on the phase, so build them once per phase.
  std::vector<float> table(static_cast<size_t>(up * width));
  const double i0b = bessel_i0(kBeta);
  for (int64_t ph = 0; ph < up; ++ph) {
    const double frac = static_cast<double>(ph) / up;
    double sum = 0;
    for (int64_t i = 0; i < width; ++i) {
      const double d = static_cast<double>(i - taps + 1) - frac;  // tap offset from the output position
      const double r = d / half_width;
      const double x = d * cutoff;
      const double sinc = x == 0 ? 1.0 : std::sin(kPi * x) / (kPi * x);
      const double w = r * r < 1.0 ? sinc * bessel_i0(kBeta * std::sqrt(1.0 - r * r)) / i0b : 0.0;
      table[static_cast<size_t>(ph * width + i)] = static_cast<float>(w);
      sum += w;
    }
    for (int64_t i = 0; i < width; ++i) table[static_cast<size_t>(ph * width + i)] /= static_cast<float>(sum);
  }
  const auto n_in = static_cast<int64_t>(in.size());
  const int64_t n_out = (n_in * up + down - 1) / down;
  std::vector<float> out(static_cast<size_t>(n_out));
  for (int64_t j = 0; j < n_out; ++j) {
    const int64_t pos = j * down;
    const int64_t base = pos / up, ph = pos % up;
    const float* w = table.data() + ph * width;
    double acc = 0;
    for (int64_t i = 0; i < width; ++i) {
      const int64_t k = base + i - taps + 1;
      if (k >= 0 && k < n_in) acc += static_cast<double>(w[i]) * in[static_cast<size_t>(k)];
    }
    out[static_cast<size_t>(j)] = static_cast<float>(acc);
  }
  return out;
}

Result<std::vector<float>> load_wav_16k(std::span<const uint8_t> bytes) {
  ENGINE_ASSIGN_OR_RETURN(Pcm pcm, decode_wav(bytes));
  return resample(pcm.samples, pcm.sample_rate, kSampleRate);
}

std::string encode_pcm16(std::span<const float> pcm) {
  std::string out(pcm.size() * 2, '\0');
  for (size_t i = 0; i < pcm.size(); ++i) {
    const float v = std::clamp(pcm[i], -1.0f, 1.0f);
    const auto s = static_cast<int16_t>(std::lrint(v * 32767.0f));
    out[2 * i] = static_cast<char>(s & 0xFF);
    out[2 * i + 1] = static_cast<char>((s >> 8) & 0xFF);
  }
  return out;
}

std::string encode_wav16(std::span<const float> pcm, int sample_rate) {
  const std::string data = encode_pcm16(pcm);
  std::string h;
  auto u32 = [&](uint32_t v) {
    for (int i = 0; i < 4; ++i) h.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
  };
  auto u16 = [&](uint16_t v) {
    h.push_back(static_cast<char>(v & 0xFF));
    h.push_back(static_cast<char>(v >> 8));
  };
  h += "RIFF";
  u32(static_cast<uint32_t>(36 + data.size()));
  h += "WAVEfmt ";
  u32(16);
  u16(1);  // PCM
  u16(1);  // mono
  u32(static_cast<uint32_t>(sample_rate));
  u32(static_cast<uint32_t>(sample_rate) * 2);
  u16(2);
  u16(16);
  h += "data";
  u32(static_cast<uint32_t>(data.size()));
  return h + data;
}

}  // namespace dynalm::audio
