#pragma once

// Byte-level BPE pre-tokenizers: split text into words before BPE merges.
//
// Each variant is a hand-written matcher equivalent to the regex the model's
// HF tokenizer uses (std::regex has no Unicode classes and is slow). The
// variants and their source regexes:
//
//   kGpt2:      's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//   kLlama3:    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
//               ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//   kQwen2:     as kLlama3 with \p{N} (single digits)
//   kStarCoder: split every \p{N} into its own word, then kGpt2 on the rest
//               (SmolLM, StarCoder, Refact, Command-R)
//   kGpt4o:     [^\r\n\p{L}\p{N}]?[U]*[W]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|
//               [^\r\n\p{L}\p{N}]?[U]+[W]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}|
//                ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
//               with U = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}], W = [\p{Ll}\p{Lm}\p{Lo}\p{M}]
//               (o200k: Phi-4-mini, Llama 4); as the HF regex, marks included
//   kTekken:    as kGpt4o without the contraction suffixes and with \p{N} (Mistral tekken)
//   kTekkenNum3: as kTekken with numbers in right-aligned groups of three digits,
//               \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) (tekken-num3, NemoChonk)
//   kSeedCoder: as kQwen2 without the [\r\n]* after punctuation
//   kQwen35:    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
//               ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//               (qwen35, qwen4; qwen4's BPE also ignores merges for whole-token words)
//   kDeepSeekLlm, kDeepSeek3, kDeepSeekCoder: llama.cpp's regex sequences (pretokenizer.cpp)
// Also mapped: granite-docling to kGpt2, minicpm5 and lfm2 to kLlama3 (equivalent splits).

#include <string_view>
#include <vector>

#include "dynacore/base/status.h"
#include "common/core.h"

namespace dynalm {

enum class PreTokenizer {
  kGpt2, kLlama3, kQwen2, kStarCoder, kGpt4o, kDeepSeekLlm, kDeepSeek3, kDeepSeekCoder, kSeedCoder, kTekken, kTekkenNum3,
  kQwen35
};

// Maps a GGUF `tokenizer.ggml.pre` id (e.g. "llama-bpe", "qwen2", "smollm").
// Unknown ids are an error: silently using the wrong split changes token IDs.
Result<PreTokenizer> pretokenizer_from_name(std::string_view name);

// Appends the words of `text` to `out` as views into `text`. Every byte of
// `text` lands in exactly one word, in order.
void pretokenize(PreTokenizer kind, std::string_view text, std::vector<std::string_view>& out);

}  // namespace dynalm
