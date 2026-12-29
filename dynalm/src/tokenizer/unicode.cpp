#include "tokenizer/unicode.h"

#include <algorithm>
#include <iterator>

namespace dynalm::unicode {
namespace {

#include "tokenizer/unicode_tables.inc"
#include "tokenizer/unicode_wpm_tables.inc"
#include "common/core.h"

template <size_t N>
bool in_ranges(const CodepointRange (&ranges)[N], uint32_t cp) {
  // Binary search for the last range with first <= cp.
  auto it = std::upper_bound(std::begin(ranges), std::end(ranges), cp,
                             [](uint32_t v, const CodepointRange& r) { return v < r.first; });
  return it != std::begin(ranges) && cp <= std::prev(it)->last;
}

}  // namespace

int utf8_sequence_length(unsigned char c) {
  if (c < 0x80) return 1;
  if ((c & 0xE0) == 0xC0) return c >= 0xC2 ? 2 : 0;  // C0/C1 are overlong
  if ((c & 0xF0) == 0xE0) return 3;
  if ((c & 0xF8) == 0xF0) return c <= 0xF4 ? 4 : 0;
  return 0;
}

uint32_t decode_utf8(std::string_view s, size_t& i) {
  const auto c0 = static_cast<unsigned char>(s[i]);
  const int len = utf8_sequence_length(c0);
  if (len == 1 || len == 0 || i + len > s.size()) {
    ++i;
    return c0;
  }
  uint32_t cp = c0 & (0xFF >> (len + 1));
  for (int k = 1; k < len; ++k) {
    const auto c = static_cast<unsigned char>(s[i + k]);
    if ((c & 0xC0) != 0x80) {
      ++i;
      return c0;
    }
    cp = (cp << 6) | (c & 0x3F);
  }
  // Reject overlong encodings and surrogates.
  static constexpr uint32_t kMin[] = {0, 0, 0x80, 0x800, 0x10000};
  if (cp < kMin[len] || (cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF) {
    ++i;
    return c0;
  }
  i += len;
  return cp;
}

void append_utf8(uint32_t cp, std::string& out) {
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800) {
    out += static_cast<char>(0xC0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += static_cast<char>(0xE0 | (cp >> 12));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (cp >> 18));
    out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  }
}

bool is_letter(uint32_t cp) {
  if (cp < 0x80) return (cp | 0x20) >= 'a' && (cp | 0x20) <= 'z';
  return in_ranges(kLetterRanges, cp);
}

bool is_number(uint32_t cp) {
  if (cp < 0x80) return cp >= '0' && cp <= '9';
  return in_ranges(kNumberRanges, cp);
}

bool is_whitespace(uint32_t cp) {
  if (cp < 0x80) return cp == ' ' || (cp >= 0x09 && cp <= 0x0D);
  return in_ranges(kWhitespaceRanges, cp);
}

bool is_punctuation(uint32_t cp) {
  if (cp < 0x80) {
    return (cp >= 0x21 && cp <= 0x23) || (cp >= 0x25 && cp <= 0x2A) || (cp >= 0x2C && cp <= 0x2F) || cp == 0x3A ||
           cp == 0x3B || cp == 0x3F || cp == 0x40 || (cp >= 0x5B && cp <= 0x5D) || cp == 0x5F || cp == 0x7B || cp == 0x7D;
  }
  return in_ranges(kPunctuationRanges, cp);
}

bool is_symbol(uint32_t cp) {
  if (cp < 0x80) return cp == '$' || cp == '+' || (cp >= '<' && cp <= '>') || cp == '^' || cp == '`' || cp == '|' || cp == '~';
  return in_ranges(kSymbolRanges, cp);
}

bool is_mark(uint32_t cp) { return cp >= 0x80 && in_ranges(kMarkRanges, cp); }

bool is_control(uint32_t cp) {
  if (cp < 0x80) return cp < 0x20 || cp == 0x7F;
  return in_ranges(kControlRanges, cp);
}

uint32_t nfd_base(uint32_t cp) {
  if (cp < 0xC0) return cp;
  auto it = std::upper_bound(std::begin(kNfdBaseRanges), std::end(kNfdBaseRanges), cp,
                             [](uint32_t v, const NfdRange& r) { return v < r.first; });
  if (it == std::begin(kNfdBaseRanges)) return cp;
  const NfdRange& r = *std::prev(it);
  return cp <= r.last ? r.base : cp;
}

bool is_upper_class(uint32_t cp) {
  if (cp < 0x80) return cp >= 'A' && cp <= 'Z';
  return in_ranges(kUpperClassRanges, cp);
}

bool is_lower_class(uint32_t cp) {
  if (cp < 0x80) return cp >= 'a' && cp <= 'z';
  return in_ranges(kLowerClassRanges, cp);
}

uint32_t to_lower(uint32_t cp) {
  if (cp < 0x80) return (cp >= 'A' && cp <= 'Z') ? (cp + 32) : cp;
  auto it = std::upper_bound(std::begin(kLowerMapRanges), std::end(kLowerMapRanges), cp,
                             [](uint32_t v, const CaseRange& r) { return v < r.first; });
  if (it == std::begin(kLowerMapRanges)) return cp;
  const CaseRange& r = *std::prev(it);
  if (cp <= r.last && (cp - r.first) % r.step == 0) {
    return static_cast<uint32_t>(static_cast<int64_t>(cp) + r.delta);
  }
  return cp;
}

}  // namespace dynalm::unicode
