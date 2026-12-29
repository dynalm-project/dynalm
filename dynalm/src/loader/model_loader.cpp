#include "loader/model_loader.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>

#include "loader/gguf/gguf.h"
#include "loader/gguf/gguf_model.h"
#include "loader/gguf/gguf_tokenizer.h"
#include "loader/hf/hf_model.h"
#include "loader/hf/hf_tokenizer.h"
#include "loader/safetensors/safetensors.h"
#include "logging/log.h"
#include "dynacore/quantization/dequant.h"
#include "common/core.h"

namespace dynalm {
namespace {

Result<std::string> detect_format(const std::string& path) {
  if (hf::is_hf_model(path)) return std::string("safetensors");
  std::ifstream in(path, std::ios::binary);
  if (!in) return NotFound("cannot open model file: " + path);
  char magic[4] = {};
  in.read(magic, 4);
  if (in.gcount() == 4 && std::memcmp(magic, "GGUF", 4) == 0) return std::string("gguf");
  return Unsupported("unrecognized model format (expected a GGUF file, a Hugging Face model directory or a "
                     ".safetensors file): " + path);
}

std::string join(const std::vector<std::string_view>& v) {
  std::string s;
  for (auto x : v) s += (s.empty() ? "" : ", ") + std::string(x);
  return s;
}

Status find_adapter(LoadedModel& m) {
  m.architecture = find_architecture(m.config.architecture);
  if (!m.architecture) {
    return Unsupported("architecture '" + m.config.architecture + "' is not supported (supported: " +
                       join(supported_architecture_ids()) + ")");
  }
  return Status::Ok();
}

// Format-independent tail: adapter semantics, weight validation, tokenizer
// and chat template.
Status finish(LoadedModel& m, TokenizerData tok_data, const std::string& chat_template) {
  ENGINE_RETURN_IF_ERROR(m.architecture->configure(m.config, m.weights));
  ENGINE_RETURN_IF_ERROR(m.architecture->prepare_weights(m.config, m.weights));
  ENGINE_RETURN_IF_ERROR(m.architecture->validate(m.config, m.weights));
  if (!m.unmapped_tensors.empty()) {
    LOG_WARN("{} tensor(s) in the model are not used by the engine, e.g. '{}'", m.unmapped_tensors.size(),
             m.unmapped_tensors.front());
  }
  ENGINE_ASSIGN_OR_RETURN(m.tokenizer, Tokenizer::create(std::move(tok_data)));
  // Some models pad the embedding matrix; the tokenizer may be smaller, never larger.
  if (m.tokenizer->vocab_size() > m.config.vocab_size) {
    return Corrupt("tokenizer vocab (" + std::to_string(m.tokenizer->vocab_size()) + ") larger than model vocab (" +
                   std::to_string(m.config.vocab_size) + ")");
  }
  if (auto tmpl = ChatTemplate::from_jinja(chat_template); tmpl.ok()) {
    m.chat_template = std::move(*tmpl);
  } else if (chat_template.empty()) {
    // Older conversions carry no template: use the one the model's name implies.
    const std::string file = std::filesystem::path(m.path).filename().string();
    const std::string_view names[] = {m.config.name, file};
    if (auto guess = ChatTemplate::from_model_name(names); guess.ok()) {
      LOG_INFO("Chat template: none in the model file; using {} (from the model name)",
               chat_format_name(guess->format()));
      m.chat_template = std::move(*guess);
    }
  }
  return Status::Ok();
}

// The PLE (engram) n-gram table of a model with ple.layers: from `engram_path`
// (a single-tensor GGUF; its split.* keys are ignored, as unsloth writes them
// for the whole model), else from the model's own parts, else from the one
// "*engram*.gguf[_file]" file beside the model. The table is read a few rows
// per token through the mapping, so it does not count as resident weights.
Status attach_engram(LoadedModel& m, const std::string& model_path, const std::string& engram_path,
                     std::span<const std::unique_ptr<gguf::GgufFile>> parts) {
  constexpr std::string_view kName = "per_layer_token_embd.weight";
  if (!m.config.ple.enabled()) {
    if (!engram_path.empty()) return InvalidArgument("--engram: this model has no per-layer n-gram embeddings (PLE)");
    return Status::Ok();
  }
  std::string file = engram_path;
  if (file.empty() && !m.weights.has(TensorRole::kPerLayerTokenEmbd)) {
    namespace fs = std::filesystem;
    std::vector<std::string> found;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(fs::path(model_path).parent_path().empty()
                                                    ? fs::path(".") : fs::path(model_path).parent_path(), ec)) {
      const std::string n = e.path().filename().string();
      if (!e.is_regular_file(ec) || n.find("engram") == std::string::npos) continue;
      if (!n.ends_with(".gguf_file") && !n.ends_with(".gguf")) continue;
      bool is_part = false;
      for (const auto& p : parts) is_part = is_part || fs::equivalent(e.path(), p->file().path(), ec);
      if (!is_part) found.push_back(e.path().string());
    }
    if (found.size() != 1) {
      return NotFound("this model needs its PLE (engram) table, which is not in the model file" +
                      std::string(found.empty() ? "" : " and more than one engram file is beside it") +
                      ": pass --engram <file>");
    }
    file = found.front();
    LOG_INFO("PLE table: {} (found beside the model; --engram chooses another)", file);
  }
  if (const Tensor* t = m.weights.find(TensorRole::kPerLayerTokenEmbd)) {
    m.weight_bytes -= t->view().span_bytes();  // inside the model's parts
    if (!file.empty()) m.unmapped_tensors.emplace_back(kName);  // replaced by --engram
  }
  if (file.empty()) return Status::Ok();
  ENGINE_ASSIGN_OR_RETURN(auto g, gguf::GgufFile::open(file));
  const gguf::TensorInfo* info = g->find_tensor(kName);
  if (info == nullptr) return NotFound("--engram: '" + file + "' has no " + std::string(kName));
  if (info->dtype && !dequant_supported(*info->dtype)) {
    return Unsupported("--engram: the table has type " + std::string(dtype_name(*info->dtype)) +
                       ", which has no CPU kernel yet");
  }
  ENGINE_ASSIGN_OR_RETURN(Tensor t, g->load_tensor(*info));  // keeps the mapping alive
  (void)m.weights.take(TensorRole::kPerLayerTokenEmbd);
  return m.weights.add(TensorRole::kPerLayerTokenEmbd, -1, std::move(t));
}

Result<std::unique_ptr<LoadedModel>> load_gguf(const std::string& path, const std::string& engram_path) {
  // A split model (gguf-split): every part; the first holds the metadata.
  ENGINE_ASSIGN_OR_RETURN(auto parts, gguf::open_parts(path));
  const gguf::GgufFile* file = parts[0].get();
  std::vector<const gguf::GgufFile*> part_ptrs;
  uint64_t n_tensors = 0, tensor_bytes = 0;
  for (const auto& p : parts) {
    part_ptrs.push_back(p.get());
    n_tensors += p->tensors().size();
    tensor_bytes += p->total_tensor_bytes();
  }
  auto m = std::make_unique<LoadedModel>();
  m->path = path;
  m->format = "gguf";
  if (auto ft = file->get_uint("general.file_type"); ft.ok()) {
    m->quantization = std::string(gguf::file_type_name(static_cast<uint32_t>(*ft)));
  }
  ENGINE_ASSIGN_OR_RETURN(m->config, gguf::read_model_config(*file));
  // block_count sizes per-layer state before any tensor is checked: bound it
  // by the file (each layer has tensors) and by the config limits (S10).
  ENGINE_RETURN_IF_ERROR(m->config.check_limits());
  if (static_cast<uint64_t>(m->config.num_layers) > n_tensors) {
    return Corrupt("GGUF: block_count " + std::to_string(m->config.num_layers) + " exceeds the " +
                   std::to_string(n_tensors) + " tensors in the file");
  }
  ENGINE_RETURN_IF_ERROR(find_adapter(*m));
  ENGINE_ASSIGN_OR_RETURN(auto mapping, gguf::map_tensors(part_ptrs, m->config.num_layers, m->config.nextn_layers));
  m->weights = std::move(mapping.registry);
  m->unmapped_tensors = std::move(mapping.unmapped);
  m->weight_bytes = static_cast<int64_t>(tensor_bytes);
  for (const gguf::GgufFile* p : part_ptrs) {
    for (const auto& info : p->tensors()) {
      if (info.dtype && !dequant_supported(*info.dtype)) {
        return Unsupported("tensor '" + std::string(info.name) + "' has type " + std::string(dtype_name(*info.dtype)) +
                           ", which has no CPU kernel yet");
      }
    }
  }
  ENGINE_RETURN_IF_ERROR(attach_engram(*m, path, engram_path, parts));
  ENGINE_ASSIGN_OR_RETURN(TokenizerData tok_data, gguf::read_tokenizer_data(*file));
  ENGINE_RETURN_IF_ERROR(finish(*m, std::move(tok_data), gguf::read_chat_template(*file)));
  m->rerank_template = gguf::read_rerank_template(*file);
  return m;
}

// The tensors making up one GPTQ/AWQ linear layer.
struct PackedParts {
  TensorRole role = TensorRole::kCount;
  int layer = -1;
  std::map<std::string, const safetensors::TensorInfo*> parts;  // qweight, scales, qzeros, g_idx
};

// Validates and repacks every packed layer into the registry (DD-041).
// Returns a summary such as "Q4_0 x168".
Result<std::string> repack_packed_layers(const quant::PackedScheme& s, const std::map<std::string, PackedParts>& layers,
                                         const std::vector<std::unique_ptr<safetensors::SafeTensorsFile>>& shards,
                                         LoadedModel& m) {
  auto data_of = [&](const safetensors::TensorInfo* t) -> const void* {
    for (const auto& sh : shards) {
      if (!sh->tensors().empty() && t >= sh->tensors().data() && t < sh->tensors().data() + sh->tensors().size()) {
        return sh->file().data() + t->offset;
      }
    }
    return nullptr;
  };
  std::map<std::string, int> counts;
  const int per = 32 / s.bits;
  for (const auto& [name, p] : layers) {
    auto part = [&](const char* c) -> const safetensors::TensorInfo* {
      auto it = p.parts.find(c);
      return it == p.parts.end() ? nullptr : it->second;
    };
    const auto *qw = part("qweight"), *sc = part("scales"), *qz = part("qzeros"), *gi = part("g_idx");
    if (!qw || !sc || !qz) return Corrupt("packed layer '" + name + "' needs qweight, scales and qzeros");
    if (p.layer >= m.config.num_layers) return Corrupt("packed layer '" + name + "' has an out-of-range layer");
    if (qw->dtype_name != "I32" || qz->dtype_name != "I32" || sc->dtype_name != "F16" || (gi && gi->dtype_name != "I32") ||
        qw->shape.rank() != 2 || sc->shape.rank() != 2 || qz->shape.rank() != 2 || (gi && gi->shape.rank() != 1)) {
      return Corrupt("packed layer '" + name + "': unexpected component dtypes or ranks");
    }
    quant::PackedLinear w;
    if (s.method == quant::PackedMethod::kGptq) {
      w.in = qw->shape[0] * per;
      w.out = qw->shape[1];
    } else {
      w.in = qw->shape[0];
      w.out = qw->shape[1] * per;
    }
    ENGINE_ASSIGN_OR_RETURN(quant::PackedShapes shp, quant::packed_shapes(s, w.in, w.out));
    if (qw->shape[0] != shp.qweight_rows || qw->shape[1] != shp.qweight_cols || sc->shape[0] != shp.groups ||
        sc->shape[1] != w.out || qz->shape[0] != shp.groups || qz->shape[1] != shp.qzeros_cols ||
        (gi && gi->shape[0] != w.in)) {
      return Corrupt("packed layer '" + name + "': component shapes do not match " + s.describe());
    }
    w.qweight = static_cast<const int32_t*>(data_of(qw));
    w.scales = static_cast<const uint16_t*>(data_of(sc));
    w.qzeros = static_cast<const int32_t*>(data_of(qz));
    w.g_idx = gi ? static_cast<const int32_t*>(data_of(gi)) : nullptr;
    if (!w.qweight || !w.scales || !w.qzeros || (gi && !w.g_idx)) return Internal("packed component not mapped");
    quant::RepackTarget target;
    ENGINE_ASSIGN_OR_RETURN(Tensor t, quant::repack(s, w, &target));
    m.weight_bytes += static_cast<int64_t>(dtype_row_bytes(t.dtype(), w.in)) * w.out;
    ++counts[std::string(quant::repack_target_name(target))];
    ENGINE_RETURN_IF_ERROR(m.weights.add(p.role, p.layer, std::move(t)));
  }
  std::string summary;
  for (const auto& [target, n] : counts) summary += (summary.empty() ? "" : ", ") + target + " x" + std::to_string(n);
  if (counts.count("F16")) {
    LOG_WARN("{} packed layer(s) use act-order or a group size that is not a multiple of 32; they run as F16",
             counts["F16"]);
  }
  return summary.empty() ? std::string("no packed layers") : summary;
}

// A Hugging Face model directory's tokenizer files -> TokenizerData: the load
// path and hf_tokenizer_support share it, so a check cannot disagree with a load.
struct HfTokenizer {
  TokenizerData data;
  std::optional<json::Value> tokenizer_config;
};
Result<HfTokenizer> read_hf_tokenizer(const std::filesystem::path& dir, const json::Value& cfg) {
  ENGINE_ASSIGN_OR_RETURN(json::Value tok_json, hf::read_json_file((dir / "tokenizer.json").string()));
  auto optional_json = [&](const char* name) -> std::optional<json::Value> {
    auto v = hf::read_json_file((dir / name).string(), 16 << 20);
    if (v.ok()) return std::move(*v);
    return std::nullopt;
  };
  HfTokenizer out;
  out.tokenizer_config = optional_json("tokenizer_config.json");
  const std::optional<json::Value> gen_cfg = optional_json("generation_config.json");
  hf::TokenizerFiles tf;
  tf.tokenizer = &tok_json;
  tf.tokenizer_config = out.tokenizer_config ? &*out.tokenizer_config : nullptr;
  tf.generation_config = gen_cfg ? &*gen_cfg : nullptr;
  tf.config = &cfg;
  ENGINE_ASSIGN_OR_RETURN(out.data, hf::read_tokenizer(tf));
  return out;
}

std::string describe_tokenizer(const TokenizerData& d) {
  return d.model == TokenizerData::Model::kSpm ? std::string("SentencePiece BPE")
                                               : "byte-level BPE, pre-tokenizer " + d.pre;
}

Result<std::unique_ptr<LoadedModel>> load_safetensors(const std::string& path) {
  namespace fs = std::filesystem;
  ENGINE_ASSIGN_OR_RETURN(hf::ModelFiles files, hf::locate(path));
  const fs::path dir(files.dir);
  ENGINE_ASSIGN_OR_RETURN(json::Value cfg, hf::read_json_file((dir / "config.json").string(), 4 << 20));

  auto m = std::make_unique<LoadedModel>();
  m->path = path;
  m->format = "safetensors";
  ENGINE_ASSIGN_OR_RETURN(m->config, hf::read_config(cfg));
  ENGINE_RETURN_IF_ERROR(find_adapter(*m));

  ENGINE_ASSIGN_OR_RETURN(std::optional<quant::PackedScheme> scheme, hf::read_quantization(cfg));

  // Map every shard's tensors; the tensors keep their mapped file alive.
  // GPTQ/AWQ components are gathered per linear layer and repacked below.
  m->weights = TensorRegistry(m->config.num_layers);
  std::map<std::string, int64_t> bytes_by_dtype;
  std::map<std::string, PackedParts> packed;  // by linear weight name
  std::map<std::pair<TensorRole, int>, std::vector<Tensor>> expert_parts;  // per-expert 2-D tensors
  const int32_t num_experts = m->config.moe.num_experts;
  if (scheme && num_experts > 0) return Unsupported("GPTQ/AWQ mixture-of-experts checkpoints are not supported yet");
  std::vector<std::unique_ptr<safetensors::SafeTensorsFile>> shards;
  for (const std::string& shard : files.weights) {
    ENGINE_ASSIGN_OR_RETURN(auto st, safetensors::SafeTensorsFile::open(shard));
    for (const safetensors::TensorInfo& info : st->tensors()) {
      TensorRole role;
      int layer, expert;
      if (num_experts > 0 && hf::parse_expert_name(info.name, role, layer, expert)) {
        if (layer >= m->config.num_layers || expert >= num_experts) {
          return Corrupt("expert tensor '" + info.name + "' is out of range");
        }
        auto& slot = expert_parts[{role, layer}];
        slot.resize(static_cast<size_t>(num_experts));
        ENGINE_ASSIGN_OR_RETURN(slot[static_cast<size_t>(expert)], st->load_tensor(info));
        m->weight_bytes += static_cast<int64_t>(info.nbytes);
        bytes_by_dtype[info.dtype_name] += static_cast<int64_t>(info.nbytes);
        continue;
      }
      std::string weight_name, component;
      if (scheme && hf::split_packed_name(info.name, weight_name, component) &&
          hf::parse_tensor_name(weight_name, m->config.architecture, role, layer)) {
        PackedParts& p = packed[weight_name];
        p.role = role;
        p.layer = layer;
        p.parts[component] = &info;
        continue;
      }
      if (!hf::parse_tensor_name(info.name, m->config.architecture, role, layer)) {
        m->unmapped_tensors.push_back(info.name);
        continue;
      }
      if (layer >= m->config.num_layers) {
        return Corrupt("tensor '" + info.name + "' refers to layer " + std::to_string(layer) + " but the model has " +
                       std::to_string(m->config.num_layers));
      }
      ENGINE_ASSIGN_OR_RETURN(Tensor t, st->load_tensor(info));
      ENGINE_RETURN_IF_ERROR(m->weights.add(role, layer, std::move(t)));
      m->weight_bytes += static_cast<int64_t>(info.nbytes);
      bytes_by_dtype[info.dtype_name] += static_cast<int64_t>(info.nbytes);
    }
    shards.push_back(std::move(st));
  }
  // Stack per-expert matrices into the IR's [experts, rows, cols] tensors
  // (one copy at load; GGUF and Granite-MoE checkpoints are already 3-D).
  for (auto& [key, parts] : expert_parts) {
    const Tensor& first = parts.front();
    for (size_t e = 0; e < parts.size(); ++e) {
      if (!parts[e].defined() || parts[e].dtype() != first.dtype() || !(parts[e].shape() == first.shape()) ||
          first.shape().rank() != 2) {
        return Corrupt("expert " + std::to_string(e) + " of " + std::string(tensor_role_name(key.first)) + " (layer " +
                       std::to_string(key.second) + ") is missing or inconsistent");
      }
    }
    const int64_t rows = first.shape()[0], cols = first.shape()[1];
    const auto bytes = static_cast<size_t>(dtype_row_bytes(first.dtype(), cols) * rows);
    ENGINE_ASSIGN_OR_RETURN(Tensor stacked, Tensor::empty(first.dtype(), {num_experts, rows, cols}));
    for (size_t e = 0; e < parts.size(); ++e) {
      std::memcpy(static_cast<std::byte*>(stacked.data()) + e * bytes, parts[e].data(), bytes);
    }
    ENGINE_RETURN_IF_ERROR(m->weights.add(key.first, key.second, std::move(stacked)));
  }
  // Reported "quantization": the dominant weight dtype (F32 / F16 / BF16).
  for (const auto& [name, bytes] : bytes_by_dtype) {
    if (m->quantization.empty() || bytes > bytes_by_dtype[m->quantization]) m->quantization = name;
  }
  if (scheme) {
    ENGINE_ASSIGN_OR_RETURN(std::string summary, repack_packed_layers(*scheme, packed, shards, *m));
    m->quantization = scheme->describe() + " -> " + summary;
  }
  ENGINE_RETURN_IF_ERROR(hf::apply_conventions(cfg, m->config, m->weights));

  ENGINE_ASSIGN_OR_RETURN(HfTokenizer tok, read_hf_tokenizer(dir, cfg));
  ENGINE_RETURN_IF_ERROR(finish(*m, std::move(tok.data), hf::read_chat_template(tok.tokenizer_config ? &*tok.tokenizer_config : nullptr)));
  return m;
}

}  // namespace

Result<std::string> gguf_tokenizer_support(const gguf::GgufFile& f) {
  ENGINE_ASSIGN_OR_RETURN(TokenizerData d, gguf::read_tokenizer_data(f));
  const std::string what = describe_tokenizer(d);
  ENGINE_RETURN_IF_ERROR(Tokenizer::create(std::move(d)).status());
  return what;
}

Result<std::string> hf_tokenizer_support(const std::string& dir) {
  ENGINE_ASSIGN_OR_RETURN(json::Value cfg, hf::read_json_file((std::filesystem::path(dir) / "config.json").string(), 4 << 20));
  ENGINE_ASSIGN_OR_RETURN(HfTokenizer tok, read_hf_tokenizer(dir, cfg));
  const std::string what = describe_tokenizer(tok.data);
  ENGINE_RETURN_IF_ERROR(Tokenizer::create(std::move(tok.data)).status());
  return what;
}

Result<std::unique_ptr<LoadedModel>> load_model(const std::string& path, const std::string& engram_path) {
  ENGINE_ASSIGN_OR_RETURN(std::string format, detect_format(path));
  if (format == "safetensors") {
    if (!engram_path.empty()) return InvalidArgument("--engram: only GGUF models have a PLE table");
    return load_safetensors(path);
  }
  return load_gguf(path, engram_path);
}

}  // namespace dynalm
