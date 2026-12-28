#pragma once

// ModelLoader: file → validated, runnable model description.
//
//   detect format → read metadata → config → architecture adapter → map
//   tensors → configure → validate → tokenizer → chat template
//
// Weights stay memory-mapped; nothing is copied or dequantized here.

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "chat_template/chat_template.h"
#include "loader/gguf/gguf.h"
#include "dynacore/base/status.h"
#include "model/architecture.h"
#include "model_ir/model_config.h"
#include "model_ir/tensor_registry.h"
#include "tokenizer/tokenizer.h"
#include "common/core.h"

namespace dynalm {

struct LoadedModel {
  std::string path;
  std::string format;        // "gguf"
  std::string quantization;  // e.g. "Q4_K_M", "F16"
  ModelConfig config;
  TensorRegistry weights;
  const ModelArchitecture* architecture = nullptr;
  std::unique_ptr<Tokenizer> tokenizer;
  std::optional<ChatTemplate> chat_template;
  std::vector<std::string> unmapped_tensors;  // present in the file, unused by the engine
  // Multi-token prediction layers after the trunk (ModelConfig::nextn_layers),
  // layer 0 first; run only as a speculative drafter (Transformer::enable_mtp).
  TensorRegistry mtp_weights;
  int64_t weight_bytes = 0;
};

// `engram_path`: the PLE (engram) table file of a qwen4exp model, in place of
// the model's own or the one found beside it (empty: none).
Result<std::unique_ptr<LoadedModel>> load_model(const std::string& path, const std::string& engram_path = {});

// Whether the engine can tokenize for a model, by the load path's own code
// (the file's tokenizer data, then Tokenizer::create), without its weights.
// On success, what it is ("byte-level BPE, pre-tokenizer qwen2"); otherwise
// the load error, e.g. an unsupported pre-tokenizer.
Result<std::string> gguf_tokenizer_support(const gguf::GgufFile& file);
Result<std::string> hf_tokenizer_support(const std::string& dir);  // config.json + tokenizer.json (+ optional files)

}  // namespace dynalm
