#include "vision/image.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>

#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_NO_PSD
#define STBI_NO_PIC
#define STBI_NO_PNM
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wdouble-promotion"
#elif defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include "stb/stb_image.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace dynalm::vision {

namespace {

// Untrusted input: refuse images whose pixel buffer would be unreasonable.
constexpr int64_t kMaxPixels = int64_t{1} << 28;  // 268M pixels (16384 x 16384)

}  // namespace

Result<RgbImage> decode_image(std::span<const uint8_t> bytes) {
  if (bytes.empty()) return InvalidArgument("image: no data");
  if (bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) return InvalidArgument("image: too large");
  int w = 0, h = 0, comp = 0;
  if (!stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp)) {
    return InvalidArgument(std::string("image: cannot decode (") + stbi_failure_reason() + "); PNG, JPEG, BMP, GIF and TGA are supported");
  }
  if (w <= 0 || h <= 0 || static_cast<int64_t>(w) * h > kMaxPixels) {
    return InvalidArgument("image: " + std::to_string(w) + "x" + std::to_string(h) + " is out of range");
  }
  unsigned char* px = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 3);
  if (px == nullptr) return InvalidArgument(std::string("image: cannot decode (") + stbi_failure_reason() + ")");
  RgbImage img;
  img.width = w;
  img.height = h;
  img.rgb.assign(px, px + static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
  stbi_image_free(px);
  return img;
}

Result<RgbImage> load_image_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return NotFound("image: cannot open " + path);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  auto img = decode_image(bytes);
  if (!img.ok()) return InvalidArgument(path + ": " + std::string(img.status().message()));
  return img;
}

RgbImage resize_pillow(const RgbImage& src, int32_t width, int32_t height, ResizeFilter filter) {
  // Fixed point: 22 bits = 32 (int32) - 8 (uint8 pixels) - 2 (accumulation headroom).
  constexpr int kPrecisionBits = 32 - 8 - 2;
  const double support_radius = filter == ResizeFilter::kBicubic ? 2.0 : 1.0;
  const auto resample = [filter](double x) -> double {
    if (x < 0.0) x = -x;
    if (filter == ResizeFilter::kBilinear) return x < 1.0 ? 1.0 - x : 0.0;
    constexpr double a = -0.5;  // Pillow's bicubic
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
  };
  const auto clip8 = [](int v) -> uint8_t { return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v)); };

  // Per output pixel: the first input pixel, how many, and their weights.
  const auto weights_for = [&](int in_size, int out_size, std::vector<int>& bounds, std::vector<int32_t>& weights) {
    double scale = static_cast<double>(in_size) / out_size;
    const double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = support_radius * filterscale;
    const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    std::vector<double> pre(static_cast<size_t>(out_size) * static_cast<size_t>(ksize));
    bounds.assign(static_cast<size_t>(out_size) * 2, 0);
    for (int xx = 0; xx < out_size; ++xx) {
      const double center = (xx + 0.5) * scale;
      double ww = 0.0;
      const double ss = 1.0 / filterscale;
      int xmin = static_cast<int>(center - support + 0.5);
      if (xmin < 0) xmin = 0;
      int xmax = static_cast<int>(center + support + 0.5);
      if (xmax > in_size) xmax = in_size;
      xmax -= xmin;
      int x = 0;
      for (; x < xmax; ++x) {
        const double w = resample((x + xmin - center + 0.5) * ss);
        pre[static_cast<size_t>(xx) * ksize + x] = w;
        ww += w;
      }
      for (x = 0; x < xmax; ++x) {
        if (ww != 0.0) pre[static_cast<size_t>(xx) * ksize + x] /= ww;
      }
      for (; x < ksize; ++x) pre[static_cast<size_t>(xx) * ksize + x] = 0;
      bounds[static_cast<size_t>(xx) * 2] = xmin;
      bounds[static_cast<size_t>(xx) * 2 + 1] = xmax;
    }
    weights.resize(pre.size());
    const double fxp = std::ldexp(1.0, kPrecisionBits);
    for (size_t i = 0; i < pre.size(); ++i) {
      // Pillow adds +/- 0.5 and truncates toward zero.
      weights[i] = static_cast<int32_t>(pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5));
    }
    return ksize;
  };

  const auto horizontal = [&](const std::vector<uint8_t>& in, int in_w, int in_h, int out_w) {
    std::vector<int> b;
    std::vector<int32_t> k;
    const int ksize = weights_for(in_w, out_w, b, k);
    std::vector<uint8_t> out(static_cast<size_t>(out_w) * static_cast<size_t>(in_h) * 3);
    for (int yy = 0; yy < in_h; ++yy) {
      const uint8_t* row = in.data() + static_cast<size_t>(yy) * in_w * 3;
      uint8_t* dst = out.data() + static_cast<size_t>(yy) * out_w * 3;
      for (int xx = 0; xx < out_w; ++xx) {
        const int xmin = b[static_cast<size_t>(xx) * 2], xcnt = b[static_cast<size_t>(xx) * 2 + 1];
        const int32_t* w = &k[static_cast<size_t>(xx) * ksize];
        const uint8_t* p = row + static_cast<size_t>(xmin) * 3;
        int32_t s0 = 1 << (kPrecisionBits - 1), s1 = s0, s2 = s0;
        for (int x = 0; x < xcnt; ++x, p += 3) {
          s0 += p[0] * w[x];
          s1 += p[1] * w[x];
          s2 += p[2] * w[x];
        }
        dst[xx * 3 + 0] = clip8(s0 >> kPrecisionBits);
        dst[xx * 3 + 1] = clip8(s1 >> kPrecisionBits);
        dst[xx * 3 + 2] = clip8(s2 >> kPrecisionBits);
      }
    }
    return out;
  };

  const auto vertical = [&](const std::vector<uint8_t>& in, int in_w, int in_h, int out_h) {
    std::vector<int> b;
    std::vector<int32_t> k;
    const int ksize = weights_for(in_h, out_h, b, k);
    const size_t n = static_cast<size_t>(in_w) * 3;
    std::vector<uint8_t> out(n * static_cast<size_t>(out_h));
    std::vector<int32_t> acc(n);
    for (int yy = 0; yy < out_h; ++yy) {
      const int ymin = b[static_cast<size_t>(yy) * 2], ycnt = b[static_cast<size_t>(yy) * 2 + 1];
      const int32_t* w = &k[static_cast<size_t>(yy) * ksize];
      std::fill(acc.begin(), acc.end(), 1 << (kPrecisionBits - 1));
      for (int y = 0; y < ycnt; ++y) {
        const uint8_t* row = in.data() + static_cast<size_t>(ymin + y) * n;
        for (size_t i = 0; i < n; ++i) acc[i] += row[i] * w[y];
      }
      uint8_t* dst = out.data() + static_cast<size_t>(yy) * n;
      for (size_t i = 0; i < n; ++i) dst[i] = clip8(acc[i] >> kPrecisionBits);
    }
    return out;
  };

  RgbImage dst;
  dst.width = width;
  dst.height = height;
  const bool need_h = width != src.width, need_v = height != src.height;
  if (need_h && need_v) {
    dst.rgb = vertical(horizontal(src.rgb, src.width, src.height, width), width, src.height, height);
  } else if (need_h) {
    dst.rgb = horizontal(src.rgb, src.width, src.height, width);
  } else if (need_v) {
    dst.rgb = vertical(src.rgb, src.width, src.height, height);
  } else {
    dst.rgb = src.rgb;
  }
  return dst;
}

ImageSize smart_resize_size(ImageSize in, int32_t align, int64_t min_pixels, int64_t max_pixels, bool round_half_even) {
  if (in.width <= 0 || in.height <= 0 || align <= 0) return {0, 0};
  const int width = in.width, height = in.height;
  const auto round_by = [align, round_half_even](float x) {
    const float q = x / static_cast<float>(align);
    return static_cast<int>(round_half_even ? std::nearbyint(q) : std::round(q)) * align;
  };
  const auto ceil_by = [align](float x) { return static_cast<int>(std::ceil(x / static_cast<float>(align))) * align; };
  const auto floor_by = [align](float x) { return static_cast<int>(std::floor(x / static_cast<float>(align))) * align; };
  int w_bar = std::max(align, round_by(static_cast<float>(width)));
  int h_bar = std::max(align, round_by(static_cast<float>(height)));
  if (max_pixels > 0 && static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
    const float beta = std::sqrt(static_cast<float>(height) * static_cast<float>(width) / static_cast<float>(max_pixels));
    h_bar = std::max(align, floor_by(static_cast<float>(height) / beta));
    w_bar = std::max(align, floor_by(static_cast<float>(width) / beta));
  } else if (min_pixels > 0 && static_cast<int64_t>(h_bar) * w_bar < min_pixels) {
    const float beta = std::sqrt(static_cast<float>(min_pixels) / (static_cast<float>(height) * static_cast<float>(width)));
    h_bar = ceil_by(static_cast<float>(height) * beta);
    w_bar = ceil_by(static_cast<float>(width) * beta);
  }
  if (max_pixels > 0 && static_cast<int64_t>(w_bar) * h_bar > max_pixels) {
    // A very thin image: the short edge was raised to `align`; cut the long edge.
    int& long_edge = w_bar > h_bar ? w_bar : h_bar;
    const int short_edge = w_bar > h_bar ? h_bar : w_bar;
    long_edge = std::max<int>(align, static_cast<int>(max_pixels / short_edge / align * align));
  }
  return {w_bar, h_bar};
}

std::vector<float> normalize_planar(const RgbImage& img, const float mean[3], const float std[3]) {
  const size_t n = static_cast<size_t>(img.width) * static_cast<size_t>(img.height);
  std::vector<float> out(3 * n);
  for (size_t i = 0; i < n; ++i) {
    for (size_t c = 0; c < 3; ++c) {
      const float v = static_cast<float>(img.rgb[i * 3 + c]) / 255.0f;
      out[c * n + i] = (v - mean[c]) / std[c];
    }
  }
  return out;
}

}  // namespace dynalm::vision
