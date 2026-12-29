#include "tokenizer/pretokenizer.h"

#include <string>

#include "tokenizer/unicode.h"
#include "common/core.h"

namespace dynalm {
namespace {

using unicode::is_letter;
using unicode::is_number;
using unicode::is_whitespace;

// Code points with their starting byte offsets (offsets[n] = text size).
// Matchers take `n`, the logical end of the text being split, which is
// smaller than size() when splitting a sub-segment.
struct Cps {
  std::vector<uint32_t> cp;
  std::vector<size_t> off;

  void decode(std::string_view s) {
    cp.clear();
    off.clear();
    for (size_t i = 0; i < s.size();) {
      off.push_back(i);
      cp.push_back(unicode::decode_utf8(s, i));
    }
    off.push_back(s.size());
  }
  size_t size() const { return cp.size(); }
};

bool is_other(uint32_t c) { return !is_whitespace(c) && !is_letter(c) && !is_number(c); }
bool is_crlf(uint32_t c) { return c == '\r' || c == '\n'; }
uint32_t lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

// Length (in code points) of a contraction at i: 's 't 'm 'd 're 've 'll.
size_t match_contraction(const Cps& s, size_t i, size_t n, bool ignore_case) {
  if (i + 1 >= n || s.cp[i] != '\'') return 0;  // bounds first: i may be n
  auto at = [&](size_t k) { return ignore_case ? lower(s.cp[k]) : s.cp[k]; };
  const uint32_t a = at(i + 1);
  if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
  if (i + 2 < n) {
    const uint32_t b = at(i + 2);
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
  }
  return 0;
}

template <typename Pred>
size_t run_end(const Cps& s, size_t i, size_t n, Pred pred) {
  while (i < n && pred(s.cp[i])) ++i;
  return i;
}

// \s+(?!\S) then \s+ : a whitespace run leaves its last char for the next
// word when followed by non-space (so " word" keeps its leading space).
size_t match_trailing_ws(const Cps& s, size_t i, size_t n) {
  const size_t e = run_end(s, i, n, is_whitespace);
  if (e == n || e - i == 1) return e - i;
  return e - i - 1;
}

size_t match_gpt2(const Cps& s, size_t i, size_t n) {
  if (size_t m = match_contraction(s, i, n, false)) return m;
  // ` ?\p{L}+ | ` ?\p{N}+ | ` ?[^\s\p{L}\p{N}]+` — classes are disjoint.
  const size_t k = (s.cp[i] == ' ' && i + 1 < n) ? i + 1 : i;
  const uint32_t c = s.cp[k];
  if (is_letter(c)) return run_end(s, k, n, is_letter) - i;
  if (is_number(c)) return run_end(s, k, n, is_number) - i;
  if (is_other(c)) return run_end(s, k, n, is_other) - i;
  return match_trailing_ws(s, i, n);
}

size_t match_llama3(const Cps& s, size_t i, size_t n, size_t max_digits, bool crlf_after_other = true) {
  const uint32_t c = s.cp[i];
  if (size_t m = match_contraction(s, i, n, true)) return m;
  // [^\r\n\p{L}\p{N}]?\p{L}+
  if (is_letter(c)) return run_end(s, i, n, is_letter) - i;
  if (!is_crlf(c) && !is_number(c) && i + 1 < n && is_letter(s.cp[i + 1])) {
    return run_end(s, i + 1, n, is_letter) - i;
  }
  // \p{N}{1,max}
  if (is_number(c)) {
    size_t e = i;
    while (e < n && e - i < max_digits && is_number(s.cp[e])) ++e;
    return e - i;
  }
  // ` ?[^\s\p{L}\p{N}]+[\r\n]*` (seed-coder: without the [\r\n]*)
  const size_t k = (c == ' ' && i + 1 < n) ? i + 1 : i;
  if (is_other(s.cp[k])) {
    const size_t e = run_end(s, k, n, is_other);
    return (crlf_after_other ? run_end(s, e, n, is_crlf) : e) - i;
  }
  // \s*[\r\n]+ : whitespace up to and including the last newline of the run.
  const size_t e = run_end(s, i, n, is_whitespace);
  for (size_t m = e; m > i; --m) {
    if (is_crlf(s.cp[m - 1])) return m - i;
  }
  return match_trailing_ws(s, i, n);
}

// Qwen3.5 / Qwen4: as kQwen2 with marks joining letters:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
//  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
size_t match_qwen35(const Cps& s, size_t i, size_t n) {
  const auto letter_or_mark = [](uint32_t x) { return is_letter(x) || unicode::is_mark(x); };
  const auto other = [](uint32_t x) { return is_other(x) && !unicode::is_mark(x); };
  const uint32_t c = s.cp[i];
  if (size_t m = match_contraction(s, i, n, true)) return m;
  // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
  if (letter_or_mark(c)) return run_end(s, i, n, letter_or_mark) - i;
  if (!is_crlf(c) && !is_number(c) && i + 1 < n && letter_or_mark(s.cp[i + 1])) {
    return run_end(s, i + 1, n, letter_or_mark) - i;
  }
  if (is_number(c)) return 1;
  // ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
  const size_t k = (c == ' ' && i + 1 < n) ? i + 1 : i;
  if (other(s.cp[k])) return run_end(s, run_end(s, k, n, other), n, is_crlf) - i;
  // \s*[\r\n]+ : whitespace up to and including the last newline of the run.
  const size_t e = run_end(s, i, n, is_whitespace);
  for (size_t m = e; m > i; --m) {
    if (is_crlf(s.cp[m - 1])) return m - i;
  }
  return match_trailing_ws(s, i, n);
}

// GPT-4o alternatives 1-2 from k (after the optional prefix): the end of
// U*W+ (U* backs off until a W can start), else of U+W*, plus a contraction
// (none for tekken); 0 when neither matches.
size_t gpt4o_word(const Cps& s, size_t k, size_t n, bool contractions) {
  const size_t u = run_end(s, k, n, unicode::is_upper_class);
  size_t e = 0;
  for (size_t j = u + 1; j-- > k;) {
    if (j < n && unicode::is_lower_class(s.cp[j])) {
      e = run_end(s, j, n, unicode::is_lower_class);
      break;
    }
  }
  if (e == 0) {
    if (u == k) return 0;
    e = run_end(s, u, n, unicode::is_lower_class);
  }
  return contractions ? e + match_contraction(s, e, n, true) : e;
}

// Tekken (Mistral) is the same regex without the contraction suffix and with
// \p{N} (single digits).
// max_digits 0: right-aligned groups of three (tekken-num3).
size_t match_gpt4o(const Cps& s, size_t i, size_t n, bool contractions = true, size_t max_digits = 3) {
  const uint32_t c = s.cp[i];
  // [^\r\n\p{L}\p{N}]? taken first, then without it.
  if (!is_crlf(c) && !is_letter(c) && !is_number(c) && i + 1 < n) {
    if (const size_t e = gpt4o_word(s, i + 1, n, contractions)) return e - i;
  }
  if (const size_t e = gpt4o_word(s, i, n, contractions)) return e - i;
  // \p{N}{1,max}
  if (is_number(c)) {
    if (max_digits == 0) {
      const size_t run = run_end(s, i, n, is_number) - i;
      return run % 3 != 0 ? run % 3 : 3;
    }
    size_t e = i;
    while (e < n && e - i < max_digits && is_number(s.cp[e])) ++e;
    return e - i;
  }
  // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
  const size_t k = (c == ' ' && i + 1 < n) ? i + 1 : i;
  if (is_other(s.cp[k])) {
    const size_t e = run_end(s, k, n, is_other);
    return run_end(s, e, n, [](uint32_t x) { return is_crlf(x) || x == '/'; }) - i;
  }
  // \s*[\r\n]+ : whitespace up to and including the last newline of the run.
  const size_t e = run_end(s, i, n, is_whitespace);
  for (size_t m = e; m > i; --m) {
    if (is_crlf(s.cp[m - 1])) return m - i;
  }
  return match_trailing_ws(s, i, n);
}

template <typename Match>
void split(const Cps& s, std::string_view text, size_t begin, size_t end, Match match,
           std::vector<std::string_view>& out) {
  for (size_t i = begin; i < end;) {
    size_t len = match(i, end);
    if (len == 0) len = 1;  // unreachable for well-formed matchers; never stall
    out.push_back(text.substr(s.off[i], s.off[i + len] - s.off[i]));
    i += len;
  }
}

// ---------------------------------------------------------------------------
// DeepSeek: llama.cpp splits with a sequence of regexes; each one splits
// every piece of the previous one into its matches and the gaps between
// them (unicode_regex_split_stl). Regexes with \p{..} see non-ASCII code
// points as their general category, the others see them as themselves; in
// both, non-ASCII whitespace is \s and nothing else (llama.cpp maps it to \v).

using Piece = std::pair<size_t, size_t>;  // code point range [begin, end)

template <typename Match>
void split_pieces(const Cps& s, std::vector<Piece>& pieces, std::vector<Piece>& next, Match match) {
  next.clear();
  for (const auto& [b, e] : pieces) {
    size_t gap = b;
    for (size_t i = b; i < e;) {
      const size_t len = match(i, e);
      if (len == 0) {
        ++i;
        continue;
      }
      if (i > gap) next.emplace_back(gap, i);
      next.emplace_back(i, i + len);
      i += len;
      gap = i;
    }
    if (gap < e) next.emplace_back(gap, e);
  }
  pieces.swap(next);
}

bool in_list(const unicode::CodepointRange* r, size_t n, uint32_t c) {
  for (size_t i = 0; i < n; ++i) {
    if (c >= r[i].first && c <= r[i].last) return true;
  }
  return false;
}

// A non-ASCII whitespace code point never matches a literal class.
bool literal(uint32_t c) { return c < 0x80 || !is_whitespace(c); }

enum class Cat : uint8_t { kWs, kLetter, kNumber, kPunct, kMark, kSymbol, kOther };

Cat category(uint32_t c) {
  if (is_whitespace(c)) return Cat::kWs;
  if (is_letter(c)) return Cat::kLetter;
  if (is_number(c)) return Cat::kNumber;
  if (unicode::is_punctuation(c)) return Cat::kPunct;
  if (unicode::is_mark(c)) return Cat::kMark;
  if (unicode::is_symbol(c)) return Cat::kSymbol;
  return Cat::kOther;
}

// deepseek-llm, regex 2: \s?[...]+ with llama.cpp's list of cased letters.
constexpr unicode::CodepointRange kDeepSeekLlmLetters[] = {
    {0x41, 0x5A}, {0x61, 0x7A}, {0xB5, 0xB5}, {0xC0, 0xD6}, {0xD8, 0xF6}, {0xF8, 0x1BA},
    {0x1BC, 0x1BF}, {0x1C4, 0x293}, {0x295, 0x2AF}, {0x370, 0x373}, {0x376, 0x376},
    {0x377, 0x377}, {0x37B, 0x37D}, {0x37F, 0x37F}, {0x386, 0x386}, {0x388, 0x38A},
    {0x38C, 0x38C}, {0x38E, 0x3A1}, {0x3A3, 0x3F5}, {0x3F7, 0x481}, {0x48A, 0x52F},
    {0x531, 0x556}, {0x10A0, 0x10C5}, {0x13A0, 0x13F5}, {0x13F8, 0x13FD}, {0x1C90, 0x1CBA},
    {0x1CBD, 0x1CBF}, {0x1D00, 0x1D2B}, {0x1D6B, 0x1D77}, {0x1D79, 0x1D9A}, {0x1E00, 0x1F15},
    {0x1F18, 0x1F1D}, {0x1F20, 0x1F45}, {0x1F48, 0x1F4D}, {0x1F50, 0x1F57}, {0x1F59, 0x1F59},
    {0x1F5B, 0x1F5B}, {0x1F5D, 0x1F5D}, {0x1F5F, 0x1F7D}, {0x1F80, 0x1FB4}, {0x1FB6, 0x1FBC},
    {0x1FBE, 0x1FBE}, {0x1FC2, 0x1FC4}, {0x1FC6, 0x1FCC}, {0x1FD0, 0x1FD3}, {0x1FD6, 0x1FDB},
    {0x1FE0, 0x1FEC}, {0x1FF2, 0x1FF4}, {0x1FF6, 0x1FFC}, {0x2102, 0x2102}, {0x2107, 0x2107},
    {0x210A, 0x2113}, {0x2115, 0x2115}, {0x2119, 0x211D}, {0x2124, 0x2124}, {0x2126, 0x2126},
    {0x2128, 0x2128}, {0x212A, 0x212D}, {0x212F, 0x2134}, {0x2139, 0x2139}, {0x213C, 0x213F},
    {0x2145, 0x2149}, {0x214E, 0x214E}, {0x2183, 0x2183}, {0x2184, 0x2184}, {0x2C00, 0x2C7B},
    {0x2C7E, 0x2CE4}, {0x2CEB, 0x2CEE}, {0x2CF2, 0x2CF2}, {0x2CF3, 0x2CF3}, {0xA640, 0xA66D},
    {0xA680, 0xA69B}, {0xA722, 0xA76F}, {0xA771, 0xA787}, {0xA78B, 0xA78E}, {0xAB70, 0xABBF},
    {0xFB00, 0xFB06}, {0xFB13, 0xFB17}, {0xFF21, 0xFF3A}, {0xFF41, 0xFF5A}, {0x10400, 0x1044F},
    {0x104B0, 0x104D3}, {0x104D8, 0x104FB}, {0x10C80, 0x10CB2}, {0x10CC0, 0x10CF2},
    {0x118A0, 0x118DF}, {0x1E900, 0x1E943},
};

bool ds_llm_letter(uint32_t c) {
  return literal(c) && in_list(kDeepSeekLlmLetters, std::size(kDeepSeekLlmLetters), c);
}

// deepseek-llm, regex 3: \s?[!-/:-~！-／：-～‘-‟　-。]+
bool ds_llm_punct(uint32_t c) {
  return literal(c) && ((c >= 0x21 && c <= 0x2F) || (c >= 0x3A && c <= 0x7E) || (c >= 0xFF01 && c <= 0xFF0F) ||
                        (c >= 0xFF1A && c <= 0xFF5E) || (c >= 0x2018 && c <= 0x201F) || (c >= 0x3000 && c <= 0x3002));
}

// deepseek-llm regex 5 and deepseek-coder regex 4: [一-龥ࠀ-一가-퟿]+
bool ds_llm_cjk(uint32_t c) {
  return literal(c) && ((c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x0800 && c <= 0x4E00) || (c >= 0xAC00 && c <= 0xD7FF));
}

// deepseek-v3, regex 2: [一-龥぀-ゟ゠-ヿ]+
bool ds3_cjk(uint32_t c) {
  return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x3040 && c <= 0x309F) || (c >= 0x30A0 && c <= 0x30FF);
}

// \s?[class]+
template <typename Pred>
size_t opt_ws_run(const Cps& s, size_t i, size_t n, Pred in) {
  size_t k = i;
  if (is_whitespace(s.cp[k]) && k + 1 < n && in(s.cp[k + 1])) ++k;
  if (!in(s.cp[k])) return 0;
  return run_end(s, k, n, in) - i;
}

// deepseek-v3, regex 3:
// [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+|
//  ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
size_t match_deepseek3(const Cps& s, size_t i, size_t n) {
  const auto ascii_letter = [](uint32_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); };
  const auto ascii_punct = [](uint32_t c) {
    return (c >= 0x21 && c <= 0x2F) || (c >= 0x3A && c <= 0x40) || (c >= 0x5B && c <= 0x60) || (c >= 0x7B && c <= 0x7E);
  };
  const auto letter_mark = [](uint32_t c) { const Cat k = category(c); return k == Cat::kLetter || k == Cat::kMark; };
  const auto punct_symbol = [](uint32_t c) { const Cat k = category(c); return k == Cat::kPunct || k == Cat::kSymbol; };
  const uint32_t c = s.cp[i];
  if (ascii_punct(c) && i + 1 < n && ascii_letter(s.cp[i + 1])) return run_end(s, i + 1, n, ascii_letter) - i;
  {
    const Cat k = category(c);
    if (!is_crlf(c) && k != Cat::kLetter && k != Cat::kPunct && k != Cat::kSymbol && i + 1 < n &&
        letter_mark(s.cp[i + 1])) {
      return run_end(s, i + 1, n, letter_mark) - i;
    }
    if (letter_mark(c)) return run_end(s, i, n, letter_mark) - i;
  }
  {
    size_t k = i;
    if (c == ' ' && k + 1 < n && punct_symbol(s.cp[k + 1])) ++k;
    if (punct_symbol(s.cp[k])) return run_end(s, run_end(s, k, n, punct_symbol), n, is_crlf) - i;
  }
  if (!is_whitespace(c)) return 0;
  const size_t w = run_end(s, i, n, is_whitespace);
  for (size_t p = w; p > i; --p) {
    if (is_crlf(s.cp[p - 1])) return p - i;  // \s*[\r\n]+: up to the last line break of the run
  }
  if (w == n) return w - i;      // \s+(?!\S) at the end
  if (w - i >= 2) return w - i - 1;  // \s+(?!\S): leave one space for the next word
  return w - i;                  // \s+
}

void split_deepseek(PreTokenizer kind, const Cps& s, std::string_view text, std::vector<std::string_view>& out) {
  thread_local std::vector<Piece> pieces, next;
  pieces.assign(1, {0, s.size()});
  if (s.size() == 0) return;
  if (kind == PreTokenizer::kDeepSeekCoder) {
    // [\r\n], \s?\p{L}+, \s?\p{P}+, [一-龥ࠀ-一가-퟿]+, \p{N}
    split_pieces(s, pieces, next, [&](size_t i, size_t) -> size_t { return is_crlf(s.cp[i]) ? 1 : 0; });
    split_pieces(s, pieces, next, [&](size_t i, size_t e) { return opt_ws_run(s, i, e, is_letter); });
    split_pieces(s, pieces, next, [&](size_t i, size_t e) { return opt_ws_run(s, i, e, unicode::is_punctuation); });
    split_pieces(s, pieces, next, [&](size_t i, size_t e) -> size_t {
      return ds_llm_cjk(s.cp[i]) ? run_end(s, i, e, ds_llm_cjk) - i : 0;
    });
    split_pieces(s, pieces, next, [&](size_t i, size_t) -> size_t { return is_number(s.cp[i]) ? 1 : 0; });
  } else if (kind == PreTokenizer::kDeepSeekLlm) {
    split_pieces(s, pieces, next, [&](size_t i, size_t) -> size_t { return is_crlf(s.cp[i]) ? 1 : 0; });
    split_pieces(s, pieces, next, [&](size_t i, size_t e) { return opt_ws_run(s, i, e, ds_llm_letter); });
    split_pieces(s, pieces, next, [&](size_t i, size_t e) { return opt_ws_run(s, i, e, ds_llm_punct); });
    split_pieces(s, pieces, next, [&](size_t i, size_t e) -> size_t {  // \s+$
      return is_whitespace(s.cp[i]) && run_end(s, i, e, is_whitespace) == e ? e - i : 0;
    });
    split_pieces(s, pieces, next, [&](size_t i, size_t e) -> size_t {
      return ds_llm_cjk(s.cp[i]) ? run_end(s, i, e, ds_llm_cjk) - i : 0;
    });
    split_pieces(s, pieces, next, [&](size_t i, size_t e) -> size_t {
      return is_number(s.cp[i]) ? run_end(s, i, e, is_number) - i : 0;
    });
  } else {
    split_pieces(s, pieces, next, [&](size_t i, size_t e) -> size_t {  // \p{N}{1,3}
      size_t k = i;
      while (k < e && k - i < 3 && is_number(s.cp[k])) ++k;
      return k - i;
    });
    split_pieces(s, pieces, next, [&](size_t i, size_t e) -> size_t {
      return ds3_cjk(s.cp[i]) ? run_end(s, i, e, ds3_cjk) - i : 0;
    });
    split_pieces(s, pieces, next, [&](size_t i, size_t e) { return match_deepseek3(s, i, e); });
  }
  for (const auto& [b, e] : pieces) out.push_back(text.substr(s.off[b], s.off[e] - s.off[b]));
}

}  // namespace

Result<PreTokenizer> pretokenizer_from_name(std::string_view name) {
  // granite-docling's regex is GPT-2's without the final \s+ alternative, which
  // splits nothing differently (a lone space before a non-space is a gap either way).
  if (name == "default" || name == "gpt2" || name == "gpt-2" || name == "mpt" || name == "olmo" ||
      name == "granite-docling") {
    return PreTokenizer::kGpt2;
  }
  if (name == "llama3" || name == "llama-bpe" || name == "llama-v3" || name == "dbrx" ||
      name == "smaug-bpe" || name == "falcon3" || name == "minicpm5" || name == "lfm2") {
    return PreTokenizer::kLlama3;
  }
  if (name == "qwen2" || name == "deepseek-r1-qwen" || name == "megrez") {
    return PreTokenizer::kQwen2;
  }
  if (name == "smollm" || name == "starcoder" || name == "refact" || name == "command-r" ||
      name == "codeshell" || name == "exaone" || name == "minerva-7b") {
    return PreTokenizer::kStarCoder;
  }
  if (name == "gpt-4o" || name == "llama4") return PreTokenizer::kGpt4o;
  if (name == "deepseek-llm") return PreTokenizer::kDeepSeekLlm;
  if (name == "deepseek-v3") return PreTokenizer::kDeepSeek3;
  if (name == "deepseek-coder") return PreTokenizer::kDeepSeekCoder;
  if (name == "seed-coder") return PreTokenizer::kSeedCoder;
  if (name == "tekken") return PreTokenizer::kTekken;
  if (name == "tekken-num3") return PreTokenizer::kTekkenNum3;
  // qwen4 is qwen35's split; its BPE also takes a word that is a token whole
  // (llama.cpp's ignore_merges, set by the tokenizer for this id).
  if (name == "qwen35" || name == "qwen4") return PreTokenizer::kQwen35;
  return Unsupported("pre-tokenizer '" + std::string(name) + "' is not supported yet");
}

void pretokenize(PreTokenizer kind, std::string_view text, std::vector<std::string_view>& out) {
  // Reused per thread: tokenization runs per request, not per token, but
  // prompts can be long and this avoids regrowing two vectors each call.
  thread_local Cps s;
  s.decode(text);
  const size_t n = s.size();

  switch (kind) {
    case PreTokenizer::kGpt2:
      split(s, text, 0, n, [&](size_t i, size_t e) { return match_gpt2(s, i, e); }, out);
      break;
    case PreTokenizer::kLlama3:
      split(s, text, 0, n, [&](size_t i, size_t e) { return match_llama3(s, i, e, 3); }, out);
      break;
    case PreTokenizer::kQwen2:
      split(s, text, 0, n, [&](size_t i, size_t e) { return match_llama3(s, i, e, 1); }, out);
      break;
    case PreTokenizer::kSeedCoder:
      split(s, text, 0, n, [&](size_t i, size_t e) { return match_llama3(s, i, e, 1, false); }, out);
      break;
    case PreTokenizer::kGpt4o:
      split(s, text, 0, n, [&](size_t i, size_t e) { return match_gpt4o(s, i, e); }, out);
      break;
    case PreTokenizer::kTekken:
      split(s, text, 0, n, [&](size_t i, size_t e) { return match_gpt4o(s, i, e, false, 1); }, out);
      break;
    case PreTokenizer::kTekkenNum3:
      split(s, text, 0, n, [&](size_t i, size_t e) { return match_gpt4o(s, i, e, false, 0); }, out);
      break;
    case PreTokenizer::kQwen35:
      split(s, text, 0, n, [&](size_t i, size_t e) { return match_qwen35(s, i, e); }, out);
      break;
    case PreTokenizer::kDeepSeekCoder:
    case PreTokenizer::kDeepSeekLlm:
    case PreTokenizer::kDeepSeek3:
      split_deepseek(kind, s, text, out);
      break;
    case PreTokenizer::kStarCoder: {
      // Stage 1: every number code point is its own word. Stage 2: GPT-2
      // split of the text between numbers (matching never crosses a digit).
      size_t seg = 0;
      for (size_t i = 0; i <= n; ++i) {
        if (i == n || is_number(s.cp[i])) {
          split(s, text, seg, i, [&](size_t k, size_t e) { return match_gpt2(s, k, e); }, out);
          if (i < n) out.push_back(text.substr(s.off[i], s.off[i + 1] - s.off[i]));
          seg = i + 1;
        }
      }
      break;
    }
  }
}

}  // namespace dynalm
