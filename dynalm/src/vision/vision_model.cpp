#include "vision/vision_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#include "dynacore/device/device_registry.h"
#include "dynacore/kernel/kernel_plan.h"
#include "dynacore/quantization/dequant.h"

namespace dynalm::vision {

namespace {

TensorView view2d(void* data, int64_t rows, int64_t cols, int64_t row_stride_bytes) {
  TensorLayout l;
  l.dtype = DType::kF32;
  l.shape = TensorShape{rows, cols};
  l.strides = {row_stride_bytes, 4, 0, 0};
  return TensorView(data, l);
}


float* row_ptr(const TensorView& v, int64_t r) {
  return reinterpret_cast<float*>(static_cast<std::byte*>(v.data()) + r * v.stride(0));
}

Result<Tensor> f32_tensor(int64_t rows, int64_t cols) { return Tensor::zeros(DType::kF32, TensorShape{rows, cols}); }

}  // namespace

VisionModel::~VisionModel() = default;

bool VisionModel::has_vision(const std::string& mmproj_path) {
  auto f = gguf::GgufFile::open(mmproj_path);
  if (!f.ok()) return false;
  auto v = (*f)->get_bool("clip.has_vision_encoder");
  return v.ok() && *v;
}

Result<std::unique_ptr<VisionModel>> VisionModel::load(const std::string& mmproj_path, int threads) {
  ENGINE_ASSIGN_OR_RETURN(std::unique_ptr<gguf::GgufFile> f, gguf::GgufFile::open(mmproj_path));
  auto arch = f->get_string("general.architecture");
  if (!arch.ok() || *arch != "clip") return InvalidArgument(mmproj_path + ": not an mmproj file (general.architecture is not 'clip')");
  std::unique_ptr<VisionModel> m(new VisionModel());
  VisionConfig& c = m->cfg_;
  auto proj = f->get_string("clip.vision.projector_type");
  if (!proj.ok()) proj = f->get_string("clip.projector_type");
  if (!proj.ok()) return Corrupt(mmproj_path + ": no clip.projector_type");
  c.projector = std::string(*proj);
  if (c.projector != "qwen3vl_merger" && c.projector != "gemma4v" && c.projector != "gemma4uv") {
    return Unsupported("vision projector '" + c.projector + "' (supported: qwen3vl_merger, gemma4v, gemma4uv)");
  }
  // gemma4uv (Gemma 4 12B): no ViT, only a patch embedder and the projection.
  const bool g4u = c.projector == "gemma4uv";
  const bool g4 = c.projector == "gemma4v" || g4u;
  if (auto v = f->get_bool("clip.has_vision_encoder"); !v.ok() || !*v) {
    return Unsupported(mmproj_path + ": no vision encoder (audio-only mmproj files are not supported)");
  }
  const auto get_int = [&](std::string_view key, int32_t& out, int64_t lo, int64_t hi) -> Status {
    ENGINE_ASSIGN_OR_RETURN(int64_t v, f->get_int(key));
    if (v < lo || v > hi) return Corrupt(std::string(key) + " is out of range");
    out = static_cast<int32_t>(v);
    return Status::Ok();
  };
  ENGINE_RETURN_IF_ERROR(get_int("clip.vision.image_size", c.image_size, 1, 1 << 16));
  ENGINE_RETURN_IF_ERROR(get_int("clip.vision.patch_size", c.patch_size, 1, 1024));
  ENGINE_RETURN_IF_ERROR(get_int("clip.vision.embedding_length", c.hidden, 1, 1 << 16));
  if (!g4u) {
    ENGINE_RETURN_IF_ERROR(get_int("clip.vision.feed_forward_length", c.ff, 1, 1 << 18));
    ENGINE_RETURN_IF_ERROR(get_int("clip.vision.block_count", c.layers, 1, 1024));
    ENGINE_RETURN_IF_ERROR(get_int("clip.vision.attention.head_count", c.heads, 1, 1024));
  }
  ENGINE_RETURN_IF_ERROR(get_int("clip.vision.projection_dim", c.proj_dim, 1, 1 << 18));
  if (g4) {
    // llama.cpp's Gemma 4 settings: 3 x 3 pooling unless the file says
    // otherwise, RoPE base 100, 70 to 1120 image tokens, 280 by default,
    // bicubic resize with std::round sizing.
    c.merge = 3;
    if (f->find("clip.vision.projector.scale_factor") != nullptr) {
      ENGINE_RETURN_IF_ERROR(get_int("clip.vision.projector.scale_factor", c.merge, 1, 16));
    }
    c.rope_theta = 100.0f;
    c.round_half_even = false;
    c.image_begin = "<|image>";
    c.image_end = "<image|>";
    c.image_pad = "<|image|>";
    if (g4u) {
      // As llama.cpp: the "unified" embedder takes k x k patches in one
      // linear, so a patch is k times larger and nothing is pooled.
      c.patch_size *= c.merge;
      c.merge = 1;
    }
    // llama.cpp decodes a Gemma 4 image's rows non-causally except on E2B
    // (projection 1536) and E4B (2560).
    c.bidirectional = g4u || (c.proj_dim != 1536 && c.proj_dim != 2560);
  } else {
    if (f->find("clip.vision.spatial_merge_size") != nullptr) {
      ENGINE_RETURN_IF_ERROR(get_int("clip.vision.spatial_merge_size", c.merge, 1, 16));
    }
    if (c.merge != 2) return Unsupported("qwen3vl_merger with spatial_merge_size " + std::to_string(c.merge) + " (2 only)");
    c.image_begin = "<|vision_start|>";
    c.image_end = "<|vision_end|>";
    c.image_pad = "<|image_pad|>";
  }
  if (!g4u && (c.hidden % c.heads != 0 || (c.hidden / c.heads) % 4 != 0)) return Corrupt("vision head size must divide by 4");
  if (auto use_gelu = f->get_bool("clip.use_gelu"); !use_gelu.ok() || !*use_gelu) {
    if (!g4) return Unsupported("qwen3vl_merger without clip.use_gelu (only the GELU feed-forward is implemented)");
  }
  ENGINE_ASSIGN_OR_RETURN(double eps, f->get_float("clip.vision.attention.layer_norm_epsilon"));
  c.eps = static_cast<float>(eps);
  for (const auto& [key, dst] : {std::pair<std::string_view, float*>{"clip.vision.image_mean", c.mean},
                                 std::pair<std::string_view, float*>{"clip.vision.image_std", c.std}}) {
    ENGINE_ASSIGN_OR_RETURN(gguf::Array a, f->get_array(key));
    ENGINE_ASSIGN_OR_RETURN(std::vector<float> v, gguf::GgufFile::array_floats(a));
    if (v.size() != 3) return Corrupt(std::string(key) + " needs 3 values");
    std::copy(v.begin(), v.end(), dst);
  }
  if (f->find("clip.vision.is_deepstack_layers") != nullptr) {
    ENGINE_ASSIGN_OR_RETURN(gguf::Array a, f->get_array("clip.vision.is_deepstack_layers"));
    if (a.count != static_cast<uint64_t>(c.layers) || a.elem_type != gguf::ValueType::kBool) return Corrupt("clip.vision.is_deepstack_layers needs one value per layer");
    for (uint64_t i = 0; i < a.count; ++i) {
      if (reinterpret_cast<const uint8_t*>(a.data)[i] != 0) c.deepstack.push_back(static_cast<int32_t>(i));
    }
  }
  // llama.cpp's Qwen-VL limits: 8 to 4096 image tokens, the model's own
  // limits when the file has them, then at most 46 x 46 tokens by default.
  const int64_t area = static_cast<int64_t>(c.patch_size) * c.patch_size * c.merge * c.merge;
  if (g4) {
    c.min_pixels = 70 * area;
    c.max_pixels = 280 * area;
  } else {
    c.min_pixels = 8 * area;
    c.max_pixels = 4096 * area;
    if (auto v = f->get_int("clip.vision.image_min_pixels"); v.ok() && *v > 0) c.min_pixels = *v;
    if (auto v = f->get_int("clip.vision.image_max_pixels"); v.ok() && *v > 0) c.max_pixels = *v;
    c.max_pixels = std::min<int64_t>(c.max_pixels, 46 * 46 * area);
  }
  c.min_pixels = std::min(c.min_pixels, c.max_pixels);

  ENGINE_RETURN_IF_ERROR(g4u ? m->bind_gemma4uv(*f) : g4 ? m->bind_gemma4v(*f) : m->bind(*f));
  m->file_ = std::move(f);
  const int n = threads > 0 ? threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  m->pool_ = std::make_unique<ThreadPool>(n);
  ENGINE_ASSIGN_OR_RETURN(m->cpu_, create_device(DeviceKind::kCpu, *m->pool_));
  // fp32 activations at every row count: a small image's few rows would
  // otherwise take the int8 decode kernels.
  KernelPlan plan = KernelPlan::defaults();
  plan.int8_decode_max_rows = 0;
  m->cpu_->set_kernel_plan(plan);
  return m;
}

Status VisionModel::bind(const gguf::GgufFile& f) {
  const VisionConfig& c = cfg_;
  const auto get = [&](const std::string& name, TensorShape shape, bool f32) -> Result<TensorView> {
    const gguf::TensorInfo* info = f.find_tensor(name);
    if (info == nullptr) return Corrupt("mmproj: missing tensor " + name);
    if (!(info->shape == shape)) {
      return Corrupt("mmproj: tensor " + name + " has shape " + info->shape.to_string() + ", expected " + shape.to_string());
    }
    ENGINE_ASSIGN_OR_RETURN(Tensor t, f.load_tensor(*info));
    if (t.dtype() == DType::kF32 || !f32) {
      owned_.push_back(t);
      return t.view();
    }
    // Norms, biases and the patch kernels are used as fp32 vectors.
    ENGINE_ASSIGN_OR_RETURN(Tensor out, Tensor::empty(DType::kF32, shape));
    const int64_t cols = shape[shape.rank() - 1];
    const int64_t rows = shape.numel() / cols;
    const int64_t rb = dtype_row_bytes(t.dtype(), cols);
    for (int64_t r = 0; r < rows; ++r) {
      if (!dequantize_row(t.dtype(), static_cast<const std::byte*>(t.data()) + r * rb, out.data_as<float>() + r * cols, cols)) {
        return Unsupported("mmproj: tensor " + name + " has an unsupported type");
      }
    }
    owned_.push_back(out);
    return out.view();
  };
  const int64_t H = c.hidden, F = c.ff, P = c.proj_dim, M = 4 * H;
  const int64_t kpix = 3 * static_cast<int64_t>(c.patch_size) * c.patch_size;
  const TensorShape patch_shape{H, 3, c.patch_size, c.patch_size};
  ENGINE_ASSIGN_OR_RETURN(patch_w0_, get("v.patch_embd.weight", patch_shape, true));
  ENGINE_ASSIGN_OR_RETURN(patch_w1_, get("v.patch_embd.weight.1", patch_shape, true));
  ENGINE_ASSIGN_OR_RETURN(patch_b_, get("v.patch_embd.bias", TensorShape{H}, true));
  // A still image is both frames of the temporal patch: one kernel, the sum.
  {
    ENGINE_ASSIGN_OR_RETURN(Tensor sum, Tensor::empty(DType::kF32, TensorShape{H, kpix}));
    const float* a = patch_w0_.data_as<const float>();
    const float* b = patch_w1_.data_as<const float>();
    for (int64_t i = 0; i < H * kpix; ++i) sum.data_as<float>()[i] = a[i] + b[i];
    owned_.push_back(sum);
    patch_w0_ = sum.view();
  }
  const gguf::TensorInfo* pe = f.find_tensor("v.position_embd.weight");
  if (pe == nullptr || pe->shape.rank() != 2 || pe->shape[1] != H) return Corrupt("mmproj: bad v.position_embd.weight");
  const auto side = static_cast<int64_t>(std::llround(std::sqrt(static_cast<double>(pe->shape[0]))));
  if (side * side != pe->shape[0]) return Corrupt("mmproj: v.position_embd.weight is not a square grid");
  ENGINE_ASSIGN_OR_RETURN(pos_embd_, get("v.position_embd.weight", pe->shape, true));
  ENGINE_ASSIGN_OR_RETURN(post_ln_w_, get("v.post_ln.weight", TensorShape{H}, true));
  ENGINE_ASSIGN_OR_RETURN(post_ln_b_, get("v.post_ln.bias", TensorShape{H}, true));
  if (f.find_tensor("v.pre_ln.weight") != nullptr) return Unsupported("qwen3vl_merger with a pre-layernorm");
  layers_.resize(static_cast<size_t>(c.layers));
  for (int32_t l = 0; l < c.layers; ++l) {
    Layer& L = layers_[static_cast<size_t>(l)];
    const std::string p = "v.blk." + std::to_string(l) + ".";
    ENGINE_ASSIGN_OR_RETURN(L.ln1_w, get(p + "ln1.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.ln1_b, get(p + "ln1.bias", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.qkv_w, get(p + "attn_qkv.weight", TensorShape{3 * H, H}, false));
    ENGINE_ASSIGN_OR_RETURN(L.qkv_b, get(p + "attn_qkv.bias", TensorShape{3 * H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.o_w, get(p + "attn_out.weight", TensorShape{H, H}, false));
    ENGINE_ASSIGN_OR_RETURN(L.o_b, get(p + "attn_out.bias", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.ln2_w, get(p + "ln2.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.ln2_b, get(p + "ln2.bias", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.up_w, get(p + "ffn_up.weight", TensorShape{F, H}, false));
    ENGINE_ASSIGN_OR_RETURN(L.up_b, get(p + "ffn_up.bias", TensorShape{F}, true));
    ENGINE_ASSIGN_OR_RETURN(L.down_w, get(p + "ffn_down.weight", TensorShape{H, F}, false));
    ENGINE_ASSIGN_OR_RETURN(L.down_b, get(p + "ffn_down.bias", TensorShape{H}, true));
    if (f.find_tensor(p + "ffn_gate.weight") != nullptr) return Unsupported("qwen3vl_merger with a gated feed-forward");
  }
  const auto get_merger = [&](const std::string& p, bool norm, Merger& mg) -> Status {
    if (norm) {
      ENGINE_ASSIGN_OR_RETURN(mg.norm_w, get(p + "norm.weight", TensorShape{M}, true));
      ENGINE_ASSIGN_OR_RETURN(mg.norm_b, get(p + "norm.bias", TensorShape{M}, true));
    }
    const std::string fc1 = norm ? p + "fc1." : p + "0.", fc2 = norm ? p + "fc2." : p + "2.";
    const gguf::TensorInfo* i1 = f.find_tensor(fc1 + "weight");
    if (i1 == nullptr || i1->shape.rank() != 2 || i1->shape[1] != M) return Corrupt("mmproj: bad " + fc1 + "weight");
    const int64_t mid = i1->shape[0];
    ENGINE_ASSIGN_OR_RETURN(mg.fc1_w, get(fc1 + "weight", TensorShape{mid, M}, false));
    ENGINE_ASSIGN_OR_RETURN(mg.fc1_b, get(fc1 + "bias", TensorShape{mid}, true));
    ENGINE_ASSIGN_OR_RETURN(mg.fc2_w, get(fc2 + "weight", TensorShape{P, mid}, false));
    ENGINE_ASSIGN_OR_RETURN(mg.fc2_b, get(fc2 + "bias", TensorShape{P}, true));
    return Status::Ok();
  };
  ENGINE_RETURN_IF_ERROR(get_merger("mm.", false, mm_));
  ds_.resize(c.deepstack.size());
  for (size_t i = 0; i < c.deepstack.size(); ++i) {
    ENGINE_RETURN_IF_ERROR(get_merger("v.deepstack." + std::to_string(c.deepstack[i]) + ".", true, ds_[i]));
    layers_[static_cast<size_t>(c.deepstack[i])].deepstack = static_cast<int32_t>(i);
  }
  return Status::Ok();
}

ImageSize VisionModel::target_size(ImageSize in) const {
  return smart_resize_size(in, cfg_.patch_size * cfg_.merge, cfg_.min_pixels, cfg_.max_pixels, cfg_.round_half_even);
}

Result<MediaSegment> VisionModel::encode(const RgbImage& image) {
  const ImageSize t = target_size({image.width, image.height});
  if (t.width <= 0 || t.height <= 0) return InvalidArgument("image: empty");
  // Bicubic without padding, as llama.cpp resizes Qwen-VL images.
  const RgbImage resized = resize_pillow(image, t.width, t.height, ResizeFilter::kBicubic);
  const std::vector<float> px = normalize_planar(resized, cfg_.mean, cfg_.std);
  return encode_pixels(px, t.width, t.height);
}

void VisionModel::merger(const Merger& mg, const TensorView& in, int64_t rows, const TensorView& out,
                         std::vector<float>& tmp) {
  const int64_t mid = mg.fc1_w.dim(0);
  tmp.resize(static_cast<size_t>(rows * mid));
  const TensorView h = view2d(tmp.data(), rows, mid, mid * 4);
  if (mg.norm_w.data() != nullptr) {
    cpu_->layer_norm(in, mg.norm_w, &mg.norm_b, cfg_.eps, in);
  }
  cpu_->matmul(in, mg.fc1_w, &mg.fc1_b, h);
  cpu_->activation(Activation::kGeluTanh, h, h);
  // Into a contiguous block, then into the (strided) slice of the output rows.
  const int64_t P = mg.fc2_w.dim(0);
  std::vector<float> y(static_cast<size_t>(rows * P));
  cpu_->matmul(h, mg.fc2_w, &mg.fc2_b, view2d(y.data(), rows, P, P * 4));
  for (int64_t r = 0; r < rows; ++r) std::copy_n(y.data() + r * P, P, row_ptr(out, r));
}

Result<MediaSegment> VisionModel::encode_pixels(std::span<const float> planar, int32_t width, int32_t height) {
  std::lock_guard<std::mutex> lock(mu_);
  if (cfg_.projector == "gemma4v" || cfg_.projector == "gemma4uv") {
    Result<MediaSegment> seg = cfg_.projector == "gemma4v" ? encode_gemma4v(planar, width, height)
                                                           : encode_gemma4uv(planar, width, height);
    if (seg.ok()) seg->bidirectional = cfg_.bidirectional;
    return seg;
  }
  const VisionConfig& c = cfg_;
  const int32_t ps = c.patch_size, align = ps * c.merge;
  if (width <= 0 || height <= 0 || width % align != 0 || height % align != 0) {
    return InvalidArgument("vision: image size must be a positive multiple of " + std::to_string(align));
  }
  if (planar.size() != static_cast<size_t>(3) * static_cast<size_t>(width) * static_cast<size_t>(height)) {
    return InvalidArgument("vision: pixel buffer size does not match the image size");
  }
  const int64_t npx = width / ps, npy = height / ps, n = npx * npy;
  const int64_t H = c.hidden, F = c.ff, M = 4 * H, P = c.proj_dim;
  const int64_t kpix = 3 * static_cast<int64_t>(ps) * ps;
  const int32_t nh = c.heads, hd = static_cast<int32_t>(H / nh), half = hd / 2, sec = hd / 4;
  Device& d = *cpu_;

  // Rows in merged order: 2x2 blocks of patches, (ty, tx, dy, dx).
  std::vector<int32_t> px_of(static_cast<size_t>(n)), py_of(static_cast<size_t>(n));
  {
    int64_t r = 0;
    for (int64_t ty = 0; ty < npy / 2; ++ty) {
      for (int64_t tx = 0; tx < npx / 2; ++tx) {
        for (int64_t dy = 0; dy < 2; ++dy) {
          for (int64_t dx = 0; dx < 2; ++dx, ++r) {
            px_of[static_cast<size_t>(r)] = static_cast<int32_t>(2 * tx + dx);
            py_of[static_cast<size_t>(r)] = static_cast<int32_t>(2 * ty + dy);
          }
        }
      }
    }
  }

  // --- patch embedding (the conv as a matmul over unrolled patches) ---
  ENGINE_ASSIGN_OR_RETURN(Tensor patches, f32_tensor(n, kpix));
  const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);
  d.host_parallel_for(static_cast<size_t>(n), [&](size_t b, size_t e) {
    for (size_t r = b; r < e; ++r) {
      float* dst = patches.data_as<float>() + static_cast<int64_t>(r) * kpix;
      const int64_t x0 = static_cast<int64_t>(px_of[r]) * ps, y0 = static_cast<int64_t>(py_of[r]) * ps;
      for (int64_t ch = 0; ch < 3; ++ch) {
        for (int64_t ky = 0; ky < ps; ++ky) {
          const float* src = planar.data() + static_cast<size_t>(ch) * plane + static_cast<size_t>((y0 + ky) * width + x0);
          std::copy_n(src, ps, dst + (ch * ps + ky) * ps);
        }
      }
    }
  });
  ENGINE_ASSIGN_OR_RETURN(Tensor x, f32_tensor(n, H));
  d.matmul(patches.view(), patch_w0_, &patch_b_, x.view());
  patches = Tensor();

  // --- learned position embeddings, bilinear with aligned corners to the patch grid ---
  {
    const int64_t side = static_cast<int64_t>(std::llround(std::sqrt(static_cast<double>(pos_embd_.dim(0)))));
    const float* pe = pos_embd_.data_as<const float>();
    const float sfx = npx > 1 && side > 1 ? static_cast<float>(npx - 1) / static_cast<float>(side - 1)
                                          : static_cast<float>(npx) / static_cast<float>(side);
    const float sfy = npy > 1 && side > 1 ? static_cast<float>(npy - 1) / static_cast<float>(side - 1)
                                          : static_cast<float>(npy) / static_cast<float>(side);
    const bool same = npx == side && npy == side;
    d.host_parallel_for(static_cast<size_t>(n), [&](size_t b, size_t e) {
      for (size_t r = b; r < e; ++r) {
        float* xr = x.data_as<float>() + static_cast<int64_t>(r) * H;
        const int64_t ox = px_of[r], oy = py_of[r];
        if (same) {
          const float* p = pe + (oy * side + ox) * H;
          for (int64_t i = 0; i < H; ++i) xr[i] += p[i];
          continue;
        }
        // ggml_interpolate, GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS.
        const float fy = static_cast<float>(oy) / sfy, fx = static_cast<float>(ox) / sfx;
        int64_t y0 = static_cast<int64_t>(std::floor(fy)), x0 = static_cast<int64_t>(std::floor(fx));
        int64_t y1 = y0 + 1, x1 = x0 + 1;
        y0 = std::clamp<int64_t>(y0, 0, side - 1);
        y1 = std::clamp<int64_t>(y1, 0, side - 1);
        x0 = std::clamp<int64_t>(x0, 0, side - 1);
        x1 = std::clamp<int64_t>(x1, 0, side - 1);
        const float dy = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
        const float dx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
        const float* a = pe + (y0 * side + x0) * H;
        const float* bb = pe + (y0 * side + x1) * H;
        const float* cc = pe + (y1 * side + x0) * H;
        const float* dd = pe + (y1 * side + x1) * H;
        for (int64_t i = 0; i < H; ++i) {
          xr[i] += a[i] * (1 - dx) * (1 - dy) + bb[i] * dx * (1 - dy) + cc[i] * (1 - dx) * dy + dd[i] * dx * dy;
        }
      }
    });
  }

  // 2-D RoPE (ggml's GGML_ROPE_TYPE_VISION with positions (y, x, y, x)):
  // pair (i, i + hd/2) turns by y for i < hd/4 and by x after, at
  // frequency base^(-2 j / (hd/2)), j = i within its quarter.
  std::vector<float> inv_freq(static_cast<size_t>(sec));
  {
    const float theta_scale = std::pow(10000.0f, -2.0f / static_cast<float>(half));
    float t = 1.0f;
    for (int32_t j = 0; j < sec; ++j, t *= theta_scale) inv_freq[static_cast<size_t>(j)] = t;
  }

  ENGINE_ASSIGN_OR_RETURN(Tensor xn, f32_tensor(n, H));
  ENGINE_ASSIGN_OR_RETURN(Tensor qkv, f32_tensor(n, 3 * H));
  ENGINE_ASSIGN_OR_RETURN(Tensor attn, f32_tensor(n, H));
  ENGINE_ASSIGN_OR_RETURN(Tensor tmp, f32_tensor(n, H));
  ENGINE_ASSIGN_OR_RETURN(Tensor up, f32_tensor(n, F));
  const float kq_scale = 1.0f / std::sqrt(static_cast<float>(hd));
  // One sequence of n tokens in fp32 KV blocks (identity block table).
  KvGeometry kv_geo;
  kv_geo.num_layers = 1;
  kv_geo.num_kv_heads = nh;
  kv_geo.head_dim = kv_geo.head_dim_v = hd;
  kv_geo.block_size = 16;
  kv_geo.num_blocks = static_cast<int32_t>((n + 15) / 16);
  kv_geo.dtype = DType::kF32;
  std::vector<float> kv_k(static_cast<size_t>(kv_geo.k_block_elems() * kv_geo.num_blocks));
  std::vector<float> kv_v(static_cast<size_t>(kv_geo.v_block_elems() * kv_geo.num_blocks));
  std::vector<int32_t> kv_table(static_cast<size_t>(kv_geo.num_blocks)), kv_pos(static_cast<size_t>(n));
  std::vector<int32_t> kv_rows(static_cast<size_t>(n), 0), kv_len{static_cast<int32_t>(n)};
  for (size_t i = 0; i < kv_table.size(); ++i) kv_table[i] = static_cast<int32_t>(i);
  for (size_t i = 0; i < kv_pos.size(); ++i) kv_pos[i] = static_cast<int32_t>(i);
  const KvLayerView kv_view{kv_k.data(), kv_v.data(), &kv_geo, kv_table};

  const int64_t nm = n / 4;  // merged rows
  const int64_t out_w = c.output_width();
  MediaSegment seg;
  seg.grid_w = static_cast<int32_t>(npx / 2);
  seg.grid_h = static_cast<int32_t>(npy / 2);
  seg.embd.assign(static_cast<size_t>(nm * out_w), 0.0f);
  std::vector<float> mtmp, mbuf;

  for (int32_t l = 0; l < c.layers; ++l) {
    const Layer& L = layers_[static_cast<size_t>(l)];
    d.layer_norm(x.view(), L.ln1_w, &L.ln1_b, c.eps, xn.view());
    d.matmul(xn.view(), L.qkv_w, &L.qkv_b, qkv.view());
    // RoPE on Q and K.
    d.host_parallel_for(static_cast<size_t>(n), [&](size_t b, size_t e) {
      for (size_t r = b; r < e; ++r) {
        float* row = qkv.data_as<float>() + static_cast<int64_t>(r) * 3 * H;
        const float py = static_cast<float>(py_of[r]), pxf = static_cast<float>(px_of[r]);
        for (int32_t i = 0; i < half; ++i) {
          const float theta = (i < sec ? py : pxf) * inv_freq[static_cast<size_t>(i % sec)];
          const float cs = std::cos(theta), sn = std::sin(theta);
          for (int64_t part = 0; part < 2; ++part) {  // Q, then K
            for (int32_t h = 0; h < nh; ++h) {
              float* v = row + part * H + static_cast<int64_t>(h) * hd;
              const float x0 = v[i], x1 = v[i + half];
              v[i] = x0 * cs - x1 * sn;
              v[i + half] = x0 * sn + x1 * cs;
            }
          }
        }
      }
    });
    // Bidirectional attention through the device's attention kernel, over an
    // fp32 KV block pool holding this image's keys and values.
    d.kv_store(view2d(qkv.data_as<float>() + H, n, H, 3 * H * 4), view2d(qkv.data_as<float>() + 2 * H, n, H, 3 * H * 4),
               kv_pos, kv_rows, {&kv_view, 1});
    AttentionParams ap;
    ap.q = view2d(qkv.data(), n, H, 3 * H * 4);
    ap.out = attn.view();
    ap.positions = kv_pos;
    ap.row_seq = kv_rows;
    ap.kv = {&kv_view, 1};
    ap.num_heads = nh;
    ap.scale = kq_scale;
    ap.causal = false;
    ap.seq_len = kv_len;
    d.attention(ap);
    d.matmul(attn.view(), L.o_w, &L.o_b, tmp.view());
    d.add(x.view(), tmp.view(), x.view());
    d.layer_norm(x.view(), L.ln2_w, &L.ln2_b, c.eps, xn.view());
    d.matmul(xn.view(), L.up_w, &L.up_b, up.view());
    d.activation(Activation::kGeluTanh, up.view(), up.view());
    d.matmul(up.view(), L.down_w, &L.down_b, tmp.view());
    d.add(x.view(), tmp.view(), x.view());
    if (L.deepstack >= 0) {
      // 2x2-merged rows of this layer's output -> deepstack slice.
      mbuf.assign(x.data_as<const float>(), x.data_as<const float>() + n * H);
      const TensorView in = view2d(mbuf.data(), nm, M, M * 4);
      const TensorView out = view2d(seg.embd.data() + (1 + L.deepstack) * P, nm, P, out_w * 4);
      merger(ds_[static_cast<size_t>(L.deepstack)], in, nm, out, mtmp);
    }
  }
  d.layer_norm(x.view(), post_ln_w_, &post_ln_b_, c.eps, x.view());
  const TensorView in = view2d(x.data(), nm, M, M * 4);
  merger(mm_, in, nm, view2d(seg.embd.data(), nm, P, out_w * 4), mtmp);
  ENGINE_RETURN_IF_ERROR(d.take_error());
  return seg;
}

Status VisionModel::bind_gemma4v(const gguf::GgufFile& f) {
  const VisionConfig& c = cfg_;
  const int64_t H = c.hidden, F = c.ff, P = c.proj_dim, hd = c.hidden / c.heads;
  const auto get = [&](const std::string& name, TensorShape shape, bool f32) -> Result<TensorView> {
    const gguf::TensorInfo* info = f.find_tensor(name);
    if (info == nullptr) return Corrupt("mmproj: missing tensor " + name);
    if (!(info->shape == shape)) {
      return Corrupt("mmproj: tensor " + name + " has shape " + info->shape.to_string() + ", expected " + shape.to_string());
    }
    ENGINE_ASSIGN_OR_RETURN(Tensor t, f.load_tensor(*info));
    if (t.dtype() == DType::kF32 || !f32) {
      owned_.push_back(t);
      return t.view();
    }
    ENGINE_ASSIGN_OR_RETURN(Tensor out, Tensor::empty(DType::kF32, shape));
    if (!dequantize_row(t.dtype(), t.data(), out.data_as<float>(), shape.numel())) {
      return Unsupported("mmproj: tensor " + name + " has an unsupported type");
    }
    owned_.push_back(out);
    return out.view();
  };
  // Gemma4ClippableLinear: optional scalar clamps beside the weight.
  const auto scalar = [&](const std::string& name, float fallback) -> Result<float> {
    const gguf::TensorInfo* info = f.find_tensor(name);
    if (info == nullptr) return fallback;
    if (info->shape.numel() != 1) return Corrupt("mmproj: " + name + " is not a scalar");
    ENGINE_ASSIGN_OR_RETURN(Tensor t, f.load_tensor(*info));
    float v = 0;
    if (!dequantize_row(t.dtype(), t.data(), &v, 1)) return Corrupt("mmproj: bad " + name);
    return v;
  };
  const auto linear = [&](const std::string& base, TensorShape shape, Linear& lin) -> Status {
    ENGINE_ASSIGN_OR_RETURN(lin.w, get(base + ".weight", shape, false));
    ENGINE_ASSIGN_OR_RETURN(lin.in_min, scalar(base + ".input_min", lin.in_min));
    ENGINE_ASSIGN_OR_RETURN(lin.in_max, scalar(base + ".input_max", lin.in_max));
    ENGINE_ASSIGN_OR_RETURN(lin.out_min, scalar(base + ".output_min", lin.out_min));
    ENGINE_ASSIGN_OR_RETURN(lin.out_max, scalar(base + ".output_max", lin.out_max));
    return Status::Ok();
  };
  {
    ENGINE_ASSIGN_OR_RETURN(TensorView pw, get("v.patch_embd.weight", TensorShape{H, 3, c.patch_size, c.patch_size}, true));
    ENGINE_ASSIGN_OR_RETURN(patch_w0_, pw.reshape(TensorShape{H, 3 * static_cast<int64_t>(c.patch_size) * c.patch_size}));
  }
  const gguf::TensorInfo* pe = f.find_tensor("v.position_embd.weight");
  if (pe == nullptr || pe->shape.rank() != 3 || pe->shape[0] != 2 || pe->shape[2] != H) {
    return Corrupt("mmproj: bad v.position_embd.weight (x and y tables expected)");
  }
  ENGINE_ASSIGN_OR_RETURN(pos_embd_, get("v.position_embd.weight", pe->shape, true));
  // Standardization of the pooled rows (the 26B-A4B mmproj): both or neither.
  if ((f.find_tensor("v.std_bias") != nullptr) != (f.find_tensor("v.std_scale") != nullptr)) {
    return Corrupt("mmproj: v.std_bias and v.std_scale go together");
  }
  if (f.find_tensor("v.std_bias") != nullptr) {
    for (auto [name, dst] : {std::pair{"v.std_bias", &g4_std_bias_}, std::pair{"v.std_scale", &g4_std_scale_}}) {
      ENGINE_ASSIGN_OR_RETURN(TensorView t, get(name, TensorShape{H}, true));
      const float* src = static_cast<const float*>(t.data());
      dst->assign(src, src + H);
    }
  }
  g4_.resize(static_cast<size_t>(c.layers));
  for (int32_t l = 0; l < c.layers; ++l) {
    G4Layer& L = g4_[static_cast<size_t>(l)];
    const std::string p = "v.blk." + std::to_string(l) + ".";
    ENGINE_ASSIGN_OR_RETURN(L.ln1, get(p + "ln1.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.ln2, get(p + "ln2.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.attn_post_norm, get(p + "attn_post_norm.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.ffn_post_norm, get(p + "ffn_post_norm.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.q_norm, get(p + "attn_q_norm.weight", TensorShape{hd}, true));
    ENGINE_ASSIGN_OR_RETURN(L.k_norm, get(p + "attn_k_norm.weight", TensorShape{hd}, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "attn_q", TensorShape{H, H}, L.q));
    ENGINE_RETURN_IF_ERROR(linear(p + "attn_k", TensorShape{H, H}, L.k));
    ENGINE_RETURN_IF_ERROR(linear(p + "attn_v", TensorShape{H, H}, L.v));
    ENGINE_RETURN_IF_ERROR(linear(p + "attn_out", TensorShape{H, H}, L.o));
    ENGINE_RETURN_IF_ERROR(linear(p + "ffn_gate", TensorShape{F, H}, L.gate));
    ENGINE_RETURN_IF_ERROR(linear(p + "ffn_up", TensorShape{F, H}, L.up));
    ENGINE_RETURN_IF_ERROR(linear(p + "ffn_down", TensorShape{H, F}, L.down));
  }
  ENGINE_RETURN_IF_ERROR(linear("mm.input_projection", TensorShape{P, H}, g4_proj_));
  return Status::Ok();
}

void VisionModel::clamped(const Linear& lin, const TensorView& x, const TensorView& y) {
  Device& d = *cpu_;
  const bool clamp_in = lin.in_min > -3.4e38f || lin.in_max < 3.4e38f;
  const bool clamp_out = lin.out_min > -3.4e38f || lin.out_max < 3.4e38f;
  const auto clamp_rows = [&](const TensorView& v, float lo, float hi) {
    d.host_parallel_for(static_cast<size_t>(v.dim(0)), [&](size_t b, size_t e) {
      for (size_t r = b; r < e; ++r) {
        float* row = row_ptr(v, static_cast<int64_t>(r));
        for (int64_t i = 0; i < v.dim(1); ++i) row[i] = std::clamp(row[i], lo, hi);
      }
    });
  };
  if (clamp_in) {
    // On a copy: the same input feeds other linears with other clamps.
    clamp_buf_.resize(static_cast<size_t>(x.dim(0) * x.dim(1)));
    const TensorView xc = view2d(clamp_buf_.data(), x.dim(0), x.dim(1), x.dim(1) * 4);
    for (int64_t r = 0; r < x.dim(0); ++r) std::copy_n(row_ptr(x, r), x.dim(1), row_ptr(xc, r));
    clamp_rows(xc, lin.in_min, lin.in_max);
    d.matmul(xc, lin.w, nullptr, y);
  } else {
    d.matmul(x, lin.w, nullptr, y);
  }
  if (clamp_out) clamp_rows(y, lin.out_min, lin.out_max);
}

Result<MediaSegment> VisionModel::encode_gemma4v(std::span<const float> planar, int32_t width, int32_t height) {
  const VisionConfig& c = cfg_;
  const int32_t ps = c.patch_size, k = c.merge;
  if (width <= 0 || height <= 0 || width % (ps * k) != 0 || height % (ps * k) != 0) {
    return InvalidArgument("vision: image size must be a positive multiple of " + std::to_string(ps * k));
  }
  if (planar.size() != static_cast<size_t>(3) * static_cast<size_t>(width) * static_cast<size_t>(height)) {
    return InvalidArgument("vision: pixel buffer size does not match the image size");
  }
  const int64_t npx = width / ps, npy = height / ps, n = npx * npy;
  const int64_t H = c.hidden, F = c.ff, P = c.proj_dim, kpix = 3 * static_cast<int64_t>(ps) * ps;
  const int32_t nh = c.heads, hd = static_cast<int32_t>(H / nh), half = hd / 2, quarter = hd / 4;
  const int64_t side = pos_embd_.dim(1);
  if (npx > side || npy > side) return InvalidArgument("vision: image larger than the position tables");
  Device& d = *cpu_;

  // Patches in row-major order (y, x), pixels scaled to [-1, 1] (2 * p - 1).
  ENGINE_ASSIGN_OR_RETURN(Tensor patches, f32_tensor(n, kpix));
  const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);
  d.host_parallel_for(static_cast<size_t>(n), [&](size_t b, size_t e) {
    for (size_t r = b; r < e; ++r) {
      float* dst = patches.data_as<float>() + static_cast<int64_t>(r) * kpix;
      const int64_t x0 = static_cast<int64_t>(r) % npx * ps, y0 = static_cast<int64_t>(r) / npx * ps;
      for (int64_t ch = 0; ch < 3; ++ch) {
        for (int64_t ky = 0; ky < ps; ++ky) {
          const float* src = planar.data() + static_cast<size_t>(ch) * plane + static_cast<size_t>((y0 + ky) * width + x0);
          for (int64_t kx = 0; kx < ps; ++kx) dst[(ch * ps + ky) * ps + kx] = 2.0f * src[kx] - 1.0f;
        }
      }
    }
  });
  ENGINE_ASSIGN_OR_RETURN(Tensor x, f32_tensor(n, H));
  d.matmul(patches.view(), patch_w0_, nullptr, x.view());
  patches = Tensor();
  {
    const float* tx = pos_embd_.data_as<const float>();
    const float* ty = tx + side * H;
    for (int64_t r = 0; r < n; ++r) {
      float* xr = x.data_as<float>() + r * H;
      const float* a = tx + (r % npx) * H;
      const float* b = ty + (r / npx) * H;
      for (int64_t i = 0; i < H; ++i) xr[i] += a[i] + b[i];
    }
  }
  // 2-D NeoX RoPE: dims [0, hd/2) turn by x, [hd/2, hd) by y; within each
  // half, pair (j, j + hd/4) at frequency theta^(-2 j / (hd/2)).
  std::vector<float> inv(static_cast<size_t>(quarter));
  for (int32_t j = 0; j < quarter; ++j) {
    inv[static_cast<size_t>(j)] = std::pow(c.rope_theta, -2.0f * static_cast<float>(j) / static_cast<float>(half));
  }
  ENGINE_ASSIGN_OR_RETURN(Tensor xn, f32_tensor(n, H));
  ENGINE_ASSIGN_OR_RETURN(Tensor q, f32_tensor(n, H));
  ENGINE_ASSIGN_OR_RETURN(Tensor kk, f32_tensor(n, H));
  ENGINE_ASSIGN_OR_RETURN(Tensor v, f32_tensor(n, H));
  ENGINE_ASSIGN_OR_RETURN(Tensor attn, f32_tensor(n, H));
  ENGINE_ASSIGN_OR_RETURN(Tensor tmp, f32_tensor(n, H));
  ENGINE_ASSIGN_OR_RETURN(Tensor g, f32_tensor(n, F));
  ENGINE_ASSIGN_OR_RETURN(Tensor u, f32_tensor(n, F));
  // Unit weights for the RMS norms without a weight (V, the pre-projection norm).
  ENGINE_ASSIGN_OR_RETURN(Tensor ones, f32_tensor(1, std::max<int64_t>(hd, H)));
  std::fill_n(ones.data_as<float>(), std::max<int64_t>(hd, H), 1.0f);
  const auto unit = [&](int64_t len) {
    TensorLayout l;
    l.dtype = DType::kF32;
    l.shape = TensorShape{len};
    l.strides = {4, 0, 0, 0};
    return TensorView(ones.data(), l);
  };
  const TensorView one_row = unit(hd);
  KvGeometry kv_geo;
  kv_geo.num_layers = 1;
  kv_geo.num_kv_heads = nh;
  kv_geo.head_dim = kv_geo.head_dim_v = hd;
  kv_geo.block_size = 16;
  kv_geo.num_blocks = static_cast<int32_t>((n + 15) / 16);
  kv_geo.dtype = DType::kF32;
  std::vector<float> kv_k(static_cast<size_t>(kv_geo.k_block_elems() * kv_geo.num_blocks));
  std::vector<float> kv_v(static_cast<size_t>(kv_geo.v_block_elems() * kv_geo.num_blocks));
  std::vector<int32_t> kv_table(static_cast<size_t>(kv_geo.num_blocks)), kv_pos(static_cast<size_t>(n));
  std::vector<int32_t> kv_rows(static_cast<size_t>(n), 0), kv_len{static_cast<int32_t>(n)};
  for (size_t i = 0; i < kv_table.size(); ++i) kv_table[i] = static_cast<int32_t>(i);
  for (size_t i = 0; i < kv_pos.size(); ++i) kv_pos[i] = static_cast<int32_t>(i);
  const KvLayerView kv_view{kv_k.data(), kv_v.data(), &kv_geo, kv_table};
  const auto heads = [&](const Tensor& t) { return view2d(t.data(), n * nh, hd, hd * 4); };

  for (int32_t l = 0; l < c.layers; ++l) {
    const G4Layer& L = g4_[static_cast<size_t>(l)];
    d.rms_norm(x.view(), L.ln1, c.eps, xn.view());
    clamped(L.q, xn.view(), q.view());
    clamped(L.k, xn.view(), kk.view());
    clamped(L.v, xn.view(), v.view());
    d.rms_norm(heads(q), L.q_norm, c.eps, heads(q));
    d.rms_norm(heads(kk), L.k_norm, c.eps, heads(kk));
    d.rms_norm(heads(v), one_row, c.eps, heads(v));
    d.host_parallel_for(static_cast<size_t>(n), [&](size_t b, size_t e) {
      for (size_t r = b; r < e; ++r) {
        const float px = static_cast<float>(static_cast<int64_t>(r) % npx);
        const float py = static_cast<float>(static_cast<int64_t>(r) / npx);
        for (float* base : {q.data_as<float>() + static_cast<int64_t>(r) * H, kk.data_as<float>() + static_cast<int64_t>(r) * H}) {
          for (int32_t h = 0; h < nh; ++h) {
            float* hv = base + static_cast<int64_t>(h) * hd;
            for (int32_t part = 0; part < 2; ++part) {
              float* s = hv + part * half;
              const float pos = part == 0 ? px : py;
              for (int32_t j = 0; j < quarter; ++j) {
                const float th = pos * inv[static_cast<size_t>(j)];
                const float cs = std::cos(th), sn = std::sin(th);
                const float a = s[j], bb = s[j + quarter];
                s[j] = a * cs - bb * sn;
                s[j + quarter] = a * sn + bb * cs;
              }
            }
          }
        }
      }
    });
    d.kv_store(kk.view(), v.view(), kv_pos, kv_rows, {&kv_view, 1});
    AttentionParams ap;
    ap.q = q.view();
    ap.out = attn.view();
    ap.positions = kv_pos;
    ap.row_seq = kv_rows;
    ap.kv = {&kv_view, 1};
    ap.num_heads = nh;
    ap.scale = 1.0f;
    ap.causal = false;
    ap.seq_len = kv_len;
    d.attention(ap);
    clamped(L.o, attn.view(), tmp.view());
    d.rms_norm(tmp.view(), L.attn_post_norm, c.eps, tmp.view());
    d.add(x.view(), tmp.view(), x.view());
    d.rms_norm(x.view(), L.ln2, c.eps, xn.view());
    clamped(L.gate, xn.view(), g.view());
    clamped(L.up, xn.view(), u.view());
    d.act_mul(Activation::kGeluTanh, g.view(), u.view(), g.view());
    clamped(L.down, g.view(), tmp.view());
    d.rms_norm(tmp.view(), L.ffn_post_norm, c.eps, tmp.view());
    d.add(x.view(), tmp.view(), x.view());
  }
  // Average pooling of k x k patches (row-major output grid), * sqrt(width).
  const int64_t ox = npx / k, oy = npy / k, no = ox * oy;
  ENGINE_ASSIGN_OR_RETURN(Tensor pooled, f32_tensor(no, H));
  const float scale = std::sqrt(static_cast<float>(H)) / static_cast<float>(k * k);
  for (int64_t r = 0; r < no; ++r) {
    float* out = pooled.data_as<float>() + r * H;
    const int64_t bx = (r % ox) * k, by = (r / ox) * k;
    for (int32_t dy = 0; dy < k; ++dy) {
      for (int32_t dx = 0; dx < k; ++dx) {
        const float* src = x.data_as<const float>() + ((by + dy) * npx + bx + dx) * H;
        for (int64_t i = 0; i < H; ++i) out[i] += src[i];
      }
    }
    for (int64_t i = 0; i < H; ++i) out[i] *= scale;
    if (!g4_std_bias_.empty()) {
      for (int64_t i = 0; i < H; ++i) out[i] = (out[i] - g4_std_bias_[static_cast<size_t>(i)]) * g4_std_scale_[static_cast<size_t>(i)];
    }
  }
  // Pre-projection RMS norm (no weight), then the projection.
  d.rms_norm(pooled.view(), unit(H), c.eps, pooled.view());
  MediaSegment seg;
  seg.grid_w = static_cast<int32_t>(ox);
  seg.grid_h = static_cast<int32_t>(oy);
  seg.embd.assign(static_cast<size_t>(no * P), 0.0f);
  clamped(g4_proj_, pooled.view(), view2d(seg.embd.data(), no, P, P * 4));
  ENGINE_RETURN_IF_ERROR(d.take_error());
  return seg;
}

// gemma4uv (llama.cpp's models/gemma4uv.cpp): patch (k x k of the base
// patches, pixels as given) -> LayerNorm -> linear with bias -> LayerNorm ->
// + x / y position tables -> LayerNorm -> RMS norm without a weight -> the
// projection. The LayerNorms are PyTorch's default (eps 1e-5).
Status VisionModel::bind_gemma4uv(const gguf::GgufFile& f) {
  const VisionConfig& c = cfg_;
  const int64_t H = c.hidden, P = c.proj_dim, kpix = 3 * static_cast<int64_t>(c.patch_size) * c.patch_size;
  const auto get = [&](const std::string& name, TensorShape shape, bool f32) -> Result<TensorView> {
    const gguf::TensorInfo* info = f.find_tensor(name);
    if (info == nullptr) return Corrupt("mmproj: missing tensor " + name);
    if (!(info->shape == shape)) {
      return Corrupt("mmproj: tensor " + name + " has shape " + info->shape.to_string() + ", expected " + shape.to_string());
    }
    ENGINE_ASSIGN_OR_RETURN(Tensor t, f.load_tensor(*info));
    if (t.dtype() == DType::kF32 || !f32) {
      owned_.push_back(t);
      return t.view();
    }
    ENGINE_ASSIGN_OR_RETURN(Tensor out, Tensor::empty(DType::kF32, shape));
    if (!dequantize_row(t.dtype(), t.data(), out.data_as<float>(), shape.numel())) {
      return Unsupported("mmproj: tensor " + name + " has an unsupported type");
    }
    owned_.push_back(out);
    return out.view();
  };
  ENGINE_ASSIGN_OR_RETURN(patch_w0_, get("v.patch_embd.weight", TensorShape{H, kpix}, false));
  ENGINE_ASSIGN_OR_RETURN(patch_b_, get("v.patch_embd.bias", TensorShape{H}, true));
  for (int i = 0; i < 3; ++i) {
    const std::string p = "v.patch_norm." + std::to_string(i + 1) + ".";
    const int64_t w = i == 0 ? kpix : H;
    ENGINE_ASSIGN_OR_RETURN(uv_norm_w_[i], get(p + "weight", TensorShape{w}, true));
    ENGINE_ASSIGN_OR_RETURN(uv_norm_b_[i], get(p + "bias", TensorShape{w}, true));
  }
  const gguf::TensorInfo* pe = f.find_tensor("v.position_embd.weight");
  if (pe == nullptr || pe->shape.rank() != 3 || pe->shape[0] != 2 || pe->shape[2] != H) {
    return Corrupt("mmproj: bad v.position_embd.weight (x and y tables expected)");
  }
  ENGINE_ASSIGN_OR_RETURN(pos_embd_, get("v.position_embd.weight", pe->shape, true));
  ENGINE_ASSIGN_OR_RETURN(g4_proj_.w, get("mm.input_projection.weight", TensorShape{P, H}, false));
  return Status::Ok();
}

Result<MediaSegment> VisionModel::encode_gemma4uv(std::span<const float> planar, int32_t width, int32_t height) {
  const VisionConfig& c = cfg_;
  const int32_t ps = c.patch_size;
  if (width <= 0 || height <= 0 || width % ps != 0 || height % ps != 0) {
    return InvalidArgument("vision: image size must be a positive multiple of " + std::to_string(ps));
  }
  if (planar.size() != static_cast<size_t>(3) * static_cast<size_t>(width) * static_cast<size_t>(height)) {
    return InvalidArgument("vision: pixel buffer size does not match the image size");
  }
  const int64_t npx = width / ps, npy = height / ps, n = npx * npy;
  const int64_t H = c.hidden, P = c.proj_dim, kpix = 3 * static_cast<int64_t>(ps) * ps;
  const int64_t side = pos_embd_.dim(1);
  if (npx > side || npy > side) return InvalidArgument("vision: image larger than the position tables");
  constexpr float kLayerNormEps = 1e-5f;
  Device& d = *cpu_;

  // Patches in row-major order (y, x), each laid out (channel, y, x) as ggml's im2col.
  ENGINE_ASSIGN_OR_RETURN(Tensor patches, f32_tensor(n, kpix));
  const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);
  d.host_parallel_for(static_cast<size_t>(n), [&](size_t b, size_t e) {
    for (size_t r = b; r < e; ++r) {
      float* dst = patches.data_as<float>() + static_cast<int64_t>(r) * kpix;
      const int64_t x0 = static_cast<int64_t>(r) % npx * ps, y0 = static_cast<int64_t>(r) / npx * ps;
      for (int64_t ch = 0; ch < 3; ++ch) {
        for (int64_t ky = 0; ky < ps; ++ky) {
          const float* src = planar.data() + static_cast<size_t>(ch) * plane + static_cast<size_t>((y0 + ky) * width + x0);
          std::copy_n(src, ps, dst + (ch * ps + ky) * ps);
        }
      }
    }
  });
  d.layer_norm(patches.view(), uv_norm_w_[0], &uv_norm_b_[0], kLayerNormEps, patches.view());
  ENGINE_ASSIGN_OR_RETURN(Tensor x, f32_tensor(n, H));
  d.matmul(patches.view(), patch_w0_, &patch_b_, x.view());
  patches = Tensor();
  d.layer_norm(x.view(), uv_norm_w_[1], &uv_norm_b_[1], kLayerNormEps, x.view());
  {
    const float* tx = pos_embd_.data_as<const float>();
    const float* ty = tx + side * H;
    for (int64_t r = 0; r < n; ++r) {
      float* xr = x.data_as<float>() + r * H;
      const float* a = tx + (r % npx) * H;
      const float* b = ty + (r / npx) * H;
      for (int64_t i = 0; i < H; ++i) xr[i] += a[i] + b[i];
    }
  }
  d.layer_norm(x.view(), uv_norm_w_[2], &uv_norm_b_[2], kLayerNormEps, x.view());
  // Pre-projection RMS norm (no weight), then the projection.
  ENGINE_ASSIGN_OR_RETURN(Tensor ones, f32_tensor(1, H));
  std::fill_n(ones.data_as<float>(), H, 1.0f);
  TensorLayout ul;
  ul.dtype = DType::kF32;
  ul.shape = TensorShape{H};
  ul.strides = {4, 0, 0, 0};
  d.rms_norm(x.view(), TensorView(ones.data(), ul), c.eps, x.view());
  MediaSegment seg;
  seg.grid_w = static_cast<int32_t>(npx);
  seg.grid_h = static_cast<int32_t>(npy);
  seg.embd.assign(static_cast<size_t>(n * P), 0.0f);
  d.matmul(x.view(), g4_proj_.w, nullptr, view2d(seg.embd.data(), n, P, P * 4));
  ENGINE_RETURN_IF_ERROR(d.take_error());
  return seg;
}

}  // namespace dynalm::vision
