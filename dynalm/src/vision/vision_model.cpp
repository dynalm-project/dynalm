#include "vision/vision_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#include "dynacore/device/device_registry.h"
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
  if (c.projector != "qwen3vl_merger") {
    return Unsupported("vision projector '" + c.projector + "' (supported: qwen3vl_merger)");
  }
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
  ENGINE_RETURN_IF_ERROR(get_int("clip.vision.feed_forward_length", c.ff, 1, 1 << 18));
  ENGINE_RETURN_IF_ERROR(get_int("clip.vision.block_count", c.layers, 1, 1024));
  ENGINE_RETURN_IF_ERROR(get_int("clip.vision.attention.head_count", c.heads, 1, 1024));
  ENGINE_RETURN_IF_ERROR(get_int("clip.vision.projection_dim", c.proj_dim, 1, 1 << 18));
  if (f->find("clip.vision.spatial_merge_size") != nullptr) {
    ENGINE_RETURN_IF_ERROR(get_int("clip.vision.spatial_merge_size", c.merge, 1, 16));
  }
  if (c.merge != 2) return Unsupported("qwen3vl_merger with spatial_merge_size " + std::to_string(c.merge) + " (2 only)");
  if (c.hidden % c.heads != 0 || (c.hidden / c.heads) % 4 != 0) return Corrupt("vision head size must divide by 4");
  if (auto use_gelu = f->get_bool("clip.use_gelu"); !use_gelu.ok() || !*use_gelu) {
    return Unsupported("qwen3vl_merger without clip.use_gelu (only the GELU feed-forward is implemented)");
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
  c.min_pixels = 8 * area;
  c.max_pixels = 4096 * area;
  if (auto v = f->get_int("clip.vision.image_min_pixels"); v.ok() && *v > 0) c.min_pixels = *v;
  if (auto v = f->get_int("clip.vision.image_max_pixels"); v.ok() && *v > 0) c.max_pixels = *v;
  c.max_pixels = std::min<int64_t>(c.max_pixels, 46 * 46 * area);
  c.min_pixels = std::min(c.min_pixels, c.max_pixels);

  ENGINE_RETURN_IF_ERROR(m->bind(*f));
  m->file_ = std::move(f);
  const int n = threads > 0 ? threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  m->pool_ = std::make_unique<ThreadPool>(n);
  ENGINE_ASSIGN_OR_RETURN(m->cpu_, create_device(DeviceKind::kCpu, *m->pool_));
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
  return smart_resize_size(in, cfg_.patch_size * cfg_.merge, cfg_.min_pixels, cfg_.max_pixels);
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

}  // namespace dynalm::vision
