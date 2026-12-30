#include "loader/gguf/gguf_tokenizer.h"

#include "tokenizer/pretokenizer.h"

#include <algorithm>
#include <iterator>
#include "common/core.h"

namespace dynalm::gguf {
namespace {

TokenId optional_id(const GgufFile& f, std::string_view key) {
  auto v = f.get_int(key);
  return v.ok() ? static_cast<TokenId>(*v) : kNoToken;
}

bool optional_bool(const GgufFile& f, std::string_view key, bool fallback) {
  auto v = f.get_bool(key);
  return v.ok() ? *v : fallback;
}

}  // namespace

Status check_tokenizer_kind(std::string_view model, std::string_view pre) {
  if (model == "llama") return Status::Ok();  // SentencePiece: no pre-tokenizer
  if (model == "bert") return Status::Ok();   // BERT WordPiece: no pre-tokenizer
  if (model == "gemma4") return Status::Ok(); // SentencePiece-style BPE (its own splitting)
  if (model == "t5") return Status::Ok();     // SentencePiece unigram: no pre-tokenizer
  if (model != "gpt2") return Unsupported("tokenizer model '" + std::string(model) + "' is not supported yet");
  return pretokenizer_from_name(pre.empty() ? "default" : pre).status();
}

Result<TokenizerData> read_tokenizer_data(const GgufFile& f) {
  TokenizerData d;
  ENGINE_ASSIGN_OR_RETURN(std::string_view model, f.get_string("tokenizer.ggml.model"));
  auto pre = f.get_string("tokenizer.ggml.pre");
  ENGINE_RETURN_IF_ERROR(check_tokenizer_kind(model, pre.ok() ? *pre : std::string_view()));
  if (model == "gpt2" || model == "gemma4") d.model = TokenizerData::Model::kBpe;
  else if (model == "bert") d.model = TokenizerData::Model::kWpm;
  else if (model == "t5") d.model = TokenizerData::Model::kUgm;
  else d.model = TokenizerData::Model::kSpm;
  if (pre.ok()) d.pre = std::string(*pre);
  if (model == "gemma4") d.pre = "gemma4";

  ENGINE_ASSIGN_OR_RETURN(Array tok_arr, f.get_array("tokenizer.ggml.tokens"));
  ENGINE_ASSIGN_OR_RETURN(auto toks, GgufFile::array_strings(tok_arr));
  d.tokens.assign(toks.begin(), toks.end());

  if (auto a = f.get_array("tokenizer.ggml.scores"); a.ok()) {
    ENGINE_ASSIGN_OR_RETURN(d.scores, GgufFile::array_floats(*a));
  }
  if (auto a = f.get_array("tokenizer.ggml.token_type"); a.ok()) {
    ENGINE_ASSIGN_OR_RETURN(auto types, GgufFile::array_ints(*a));
    d.types.reserve(types.size());
    for (int64_t t : types) {
      d.types.push_back((t >= 0 && t <= 6) ? static_cast<TokenType>(t) : TokenType::kNormal);
    }
  }
  if (auto a = f.get_array("tokenizer.ggml.merges"); a.ok()) {
    ENGINE_ASSIGN_OR_RETURN(auto merges, GgufFile::array_strings(*a));
    d.merges.assign(merges.begin(), merges.end());
  }

  d.bos = optional_id(f, "tokenizer.ggml.bos_token_id");
  d.eos = optional_id(f, "tokenizer.ggml.eos_token_id");
  d.unk = optional_id(f, "tokenizer.ggml.unknown_token_id");
  d.pad = optional_id(f, "tokenizer.ggml.padding_token_id");
  if (d.model == TokenizerData::Model::kWpm) {
    // Some BERT GGUFs (e.g. bge-small-en-v1.5) omit bos/eos_token_id and set
    // `seperator_token_id` (sic, llama.cpp's spelling) plus "[CLS]"/"[SEP]".
    auto find_vocab = [&](std::string_view tok) -> TokenId {
      for (size_t i = 0; i < d.tokens.size(); ++i) {
        if (d.tokens[i] == tok) return static_cast<TokenId>(i);
      }
      return kNoToken;
    };
    if (d.bos == kNoToken) d.bos = find_vocab("[CLS]");
    if (d.eos == kNoToken) d.eos = optional_id(f, "tokenizer.ggml.seperator_token_id");
    if (d.eos == kNoToken) d.eos = optional_id(f, "tokenizer.ggml.separator_token_id");
    if (d.eos == kNoToken) d.eos = find_vocab("[SEP]");
  }
  for (std::string_view key : {"tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"}) {
    if (TokenId id = optional_id(f, key); id != kNoToken) d.eog.push_back(id);
  }

  // Defaults when the metadata is silent, as llama.cpp's: SPM vocabularies add
  // BOS, and so do the byte-level BPE families trained with it (Llama 3 and
  // its pre-tokenizer ids, Tekken); other BPE ones don't. Many Llama 3 GGUFs
  // have no add_bos_token key: without BOS their text scores worse (Llama 3.2
  // 1B, wikitext-2: perplexity +0.9%) and chat prompts lose the template's BOS.
  const bool spm = d.model == TokenizerData::Model::kSpm;
  const bool wpm = d.model == TokenizerData::Model::kWpm;
  static constexpr std::string_view kBosBpe[] = {"llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1",
                                                 "pixtral", "midm-2.0", "lfm2", "jina-v5-nano", "tekken"};
  const bool bpe_bos = d.model == TokenizerData::Model::kBpe &&
                       std::find(std::begin(kBosBpe), std::end(kBosBpe), d.pre) != std::end(kBosBpe);
  d.add_bos = optional_bool(f, "tokenizer.ggml.add_bos_token", spm || wpm || bpe_bos);
  if (d.pre == "gemma4") d.add_bos = true;  // as llama.cpp (PR 21500): Gemma 4 always starts with BOS
  d.add_eos = optional_bool(f, "tokenizer.ggml.add_eos_token", wpm);
  d.add_space_prefix = optional_bool(f, "tokenizer.ggml.add_space_prefix", spm);
  if (d.model == TokenizerData::Model::kUgm) {
    // llama.cpp's UGM defaults: no BOS, EOS; the charsmap is optional.
    d.add_bos = optional_bool(f, "tokenizer.ggml.add_bos_token", false);
    d.add_eos = optional_bool(f, "tokenizer.ggml.add_eos_token", true);
    d.remove_extra_whitespaces = optional_bool(f, "tokenizer.ggml.remove_extra_whitespaces", false);
    if (optional_bool(f, "tokenizer.ggml.normalizer.nfc", false)) {
      return Unsupported("UGM tokenizer with NFC normalization is not supported yet");
    }
    if (auto a = f.get_array("tokenizer.ggml.precompiled_charsmap"); a.ok()) {
      ENGINE_ASSIGN_OR_RETURN(auto bytes, GgufFile::array_ints(*a));
      d.precompiled_charsmap.reserve(bytes.size());
      for (int64_t b : bytes) d.precompiled_charsmap.push_back(static_cast<uint8_t>(b));
    }
    if (d.unk == kNoToken) d.unk = 2;  // llama.cpp's t5 default
    if (d.eos == kNoToken) d.eos = 1;
  }
  d.lowercase = optional_bool(f, "tokenizer.ggml.normalizer.lowercase", true);
  d.strip_accents = optional_bool(f, "tokenizer.ggml.normalizer.strip_accents", d.lowercase);
  d.sep = optional_id(f, "tokenizer.ggml.seperator_token_id");
  if (d.sep == kNoToken) d.sep = optional_id(f, "tokenizer.ggml.separator_token_id");
  d.pair_add_eos = optional_bool(f, "tokenizer.ggml.add_eos_token", false);
  d.pair_add_sep = optional_bool(f, "tokenizer.ggml.add_sep_token", wpm);
  return d;
}

std::string read_chat_template(const GgufFile& f) {
  auto t = f.get_string("tokenizer.chat_template");
  return t.ok() ? std::string(*t) : std::string();
}

std::string read_rerank_template(const GgufFile& f) {
  auto t = f.get_string("tokenizer.chat_template.rerank");
  return t.ok() ? std::string(*t) : std::string();
}

}  // namespace dynalm::gguf
