#pragma once

// Images for vision encoders: decoding (PNG, JPEG, BMP, GIF, TGA through
// stb_image), Pillow's resampling, and the Qwen-VL sizing rule, each written
// to give the same pixels as llama.cpp's mtmd preprocessing.

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "dynacore/base/status.h"
#include "common/core.h"

namespace dynalm::vision {

// 8-bit RGB, row-major, interleaved.
struct RgbImage {
  int32_t width = 0, height = 0;
  std::vector<uint8_t> rgb;  // [height][width][3]
};

// Decodes an encoded image (PNG, JPEG, ...). JPEG decoders differ in their
// IDCT and chroma upsampling, so a JPEG can decode to slightly different
// pixels than in llama.cpp (wuffs); PNG decodes exactly.
Result<RgbImage> decode_image(std::span<const uint8_t> bytes);
Result<RgbImage> load_image_file(const std::string& path);

enum class ResizeFilter : uint8_t { kBilinear, kBicubic };

// Pillow's Image.resize (separable, antialiased when downsampling, 22-bit
// fixed-point weights), as llama.cpp's img_tool::resize_pillow.
RgbImage resize_pillow(const RgbImage& src, int32_t width, int32_t height, ResizeFilter filter);

struct ImageSize {
  int32_t width = 0, height = 0;
};

// The Qwen-VL "smart resize": the size nearest the image's, aligned to
// `align` on both edges, scaled to keep width * height in [min_pixels,
// max_pixels] (llama.cpp's calc_size_preserved_ratio with round half even).
// `round_half_even`: Python's round (Qwen-VL) or std::round (Gemma 4).
ImageSize smart_resize_size(ImageSize in, int32_t align, int64_t min_pixels, int64_t max_pixels,
                            bool round_half_even = true);

// Planar float pixels [3][height][width]: (v / 255 - mean[c]) / std[c].
std::vector<float> normalize_planar(const RgbImage& img, const float mean[3], const float std[3]);

}  // namespace dynalm::vision
