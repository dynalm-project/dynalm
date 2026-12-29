#pragma once

// Minimal Unicode support for tokenization: UTF-8 decoding and the three
// general categories the pre-tokenizers need.

#include <cstdint>
#include <string>
#include <string_view>
#include "common/core.h"

namespace dynalm::unicode {

struct CodepointRange {
  uint32_t first, last;
};

struct NfdRange {
  uint32_t first, last;
  uint32_t base;
};

struct CaseRange {
  uint32_t first, last;
  uint32_t step;
  int32_t delta;
};

// Decodes one code point at `s[i]`, advancing `i`. Invalid or truncated
// sequences decode as the single byte value (0x80..0xFF) so every input byte
// is consumed exactly once and nothing is dropped.
uint32_t decode_utf8(std::string_view s, size_t& i);

void append_utf8(uint32_t cp, std::string& out);

bool is_letter(uint32_t cp);
bool is_number(uint32_t cp);
bool is_whitespace(uint32_t cp);
bool is_punctuation(uint32_t cp);  // \p{P}
bool is_symbol(uint32_t cp);       // \p{S}
bool is_mark(uint32_t cp);         // \p{M}
bool is_control(uint32_t cp);      // \p{C} without unassigned (Cc, Cf, Co, Cs), as llama.cpp
// First code point of the canonical decomposition (NFD) of `cp`, or `cp`. llama.cpp's
// "NFD" for the WordPiece normalizer is this one-code-point mapping.
uint32_t nfd_base(uint32_t cp);
// The case classes of the GPT-4o (o200k) pre-tokenizer regex:
// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] and [\p{Ll}\p{Lm}\p{Lo}\p{M}].
bool is_upper_class(uint32_t cp);
bool is_lower_class(uint32_t cp);

// Simple Unicode lowercase mapping (ASCII and non-ASCII letters).
uint32_t to_lower(uint32_t cp);

// Length of a complete UTF-8 sequence starting with lead byte `c`, or 0 if
// `c` is not a valid lead byte.
int utf8_sequence_length(unsigned char c);

}  // namespace dynalm::unicode
