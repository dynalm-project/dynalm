#include "audio/g2p_en.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <unordered_map>

#include "api/json.h"
#include "tokenizer/unicode.h"

namespace dynalm::audio {
namespace {

namespace fs = std::filesystem;
using U = std::u32string;
using UV = std::u32string_view;

// ---- strings ------------------------------------------------------------------

U to_u32(std::string_view s) {
  U out;
  for (size_t i = 0; i < s.size();) out.push_back(static_cast<char32_t>(unicode::decode_utf8(s, i)));
  return out;
}
std::string to_utf8(UV s) {
  std::string out;
  for (char32_t c : s) unicode::append_utf8(static_cast<uint32_t>(c), out);
  return out;
}
bool contains(UV set, char32_t c) { return set.find(c) != UV::npos; }
bool is_alpha_cp(char32_t c) { return unicode::is_letter(static_cast<uint32_t>(c)); }
bool is_digit_cp(char32_t c) { return c >= U'0' && c <= U'9'; }
bool is_upper_cp(char32_t c) { return unicode::is_upper_class(static_cast<uint32_t>(c)); }
bool is_lower_cp(char32_t c) { return unicode::is_lower_class(static_cast<uint32_t>(c)); }
char32_t lower_cp(char32_t c) { return static_cast<char32_t>(unicode::to_lower(static_cast<uint32_t>(c))); }
char32_t upper_cp(char32_t c) {
  if (c >= U'a' && c <= U'z') return c - 32;
  if (c >= 0xE0 && c <= 0xFE && c != 0xF7) return c - 32;
  return c;
}
U lower(UV s) {
  U o(s);
  for (char32_t& c : o) c = lower_cp(c);
  return o;
}
U upper(UV s) {
  U o(s);
  for (char32_t& c : o) c = upper_cp(c);
  return o;
}
U capitalize(UV s) {
  U o = lower(s);
  if (!o.empty()) o[0] = upper_cp(o[0]);
  return o;
}
bool isalpha_str(UV s) {  // Python str.isalpha
  if (s.empty()) return false;
  return std::all_of(s.begin(), s.end(), is_alpha_cp);
}
bool is_digit_str(UV s) {  // ^[0-9]+$
  return !s.empty() && std::all_of(s.begin(), s.end(), is_digit_cp);
}
bool ends_with(UV s, UV t) { return s.size() >= t.size() && s.substr(s.size() - t.size()) == t; }
bool starts_with(UV s, UV t) { return s.size() >= t.size() && s.substr(0, t.size()) == t; }
U replace_all(U s, UV from, UV to) {
  if (from.empty()) return s;
  size_t p = 0;
  while ((p = s.find(from, p)) != U::npos) {
    s.replace(p, from.size(), to);
    p += to.size();
  }
  return s;
}
U strip_chars(UV s, char32_t c) {
  size_t b = 0, e = s.size();
  while (b < e && s[b] == c) ++b;
  while (e > b && s[e - 1] == c) --e;
  return U(s.substr(b, e - b));
}

constexpr UV kDiphthongs = U"AIOQWYʤʧ";
constexpr UV kSubtokenJunks = U"',-._‘’/";
constexpr UV kPuncts = U";:,.!?—…\"“”";
constexpr UV kNonQuotePuncts = U";:,.!?—…";
constexpr UV kConsonants = U"bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ";
constexpr UV kUsTaus = U"AIOWYiuæɑəɛɪɹʊʌ";
constexpr UV kVowels = U"AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
constexpr char32_t kPrimary = U'ˈ', kSecondary = U'ˌ';
constexpr UV kStresses = U"ˌˈ";

bool lexicon_ord(char32_t c) {  // 39, 45, A-Z, a-z
  return c == 39 || c == 45 || (c >= 65 && c <= 90) || (c >= 97 && c <= 122);
}

int stress_weight(UV ps) {
  int w = 0;
  for (char32_t c : ps) w += contains(kDiphthongs, c) ? 2 : 1;
  return w;
}

bool has_any(UV ps, UV set) {
  return std::any_of(ps.begin(), ps.end(), [&](char32_t c) { return contains(set, c); });
}

U restress(UV ps) {
  // Each stress mark moves to just before the next vowel (keys i, or j - 0.5).
  std::vector<std::pair<double, char32_t>> ips;
  for (size_t i = 0; i < ps.size(); ++i) {
    double key = static_cast<double>(i);
    if (contains(kStresses, ps[i])) {
      for (size_t j = i; j < ps.size(); ++j) {
        if (contains(kVowels, ps[j])) {
          key = static_cast<double>(j) - 0.5;
          break;
        }
      }
    }
    ips.emplace_back(key, ps[i]);
  }
  std::stable_sort(ips.begin(), ips.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  U out;
  for (const auto& [k, c] : ips) out.push_back(c);
  return out;
}

U strip_stress(U ps) {
  ps.erase(std::remove_if(ps.begin(), ps.end(), [](char32_t c) { return contains(kStresses, c); }), ps.end());
  return ps;
}

U apply_stress(U ps, std::optional<double> stress) {
  if (!stress) return ps;
  const double s = *stress;
  const bool has_primary = contains(ps, kPrimary), has_secondary = contains(ps, kSecondary);
  if (s < -1) return strip_stress(ps);
  if (s == -1 || ((s == 0 || s == -0.5) && has_primary)) {
    ps.erase(std::remove(ps.begin(), ps.end(), kSecondary), ps.end());
    std::replace(ps.begin(), ps.end(), kPrimary, kSecondary);
    return ps;
  }
  if ((s == 0 || s == 0.5 || s == 1) && !has_primary && !has_secondary) {
    if (!has_any(ps, kVowels)) return ps;
    return restress(U(1, kSecondary) + ps);
  }
  if (s >= 1 && !has_primary && has_secondary) {
    std::replace(ps.begin(), ps.end(), kSecondary, kPrimary);
    return ps;
  }
  if (s > 1 && !has_primary && !has_secondary) {
    if (!has_any(ps, kVowels)) return ps;
    return restress(U(1, kPrimary) + ps);
  }
  return ps;
}

// ---- num2words (English) -----------------------------------------------------

const char* const kOnes[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                             "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
                             "eighteen", "nineteen"};
const char* const kTens[] = {"", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"};
const char* const kScales[] = {"", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion"};

void below_thousand(int n, std::vector<std::string>& out) {
  if (n >= 100) {
    out.push_back(kOnes[n / 100]);
    out.push_back("hundred");
    n %= 100;
    if (n == 0) return;
  }
  if (n < 20) {
    out.push_back(kOnes[n]);
  } else {
    out.push_back(kTens[n / 10]);
    if (n % 10) out.push_back(kOnes[n % 10]);
  }
}

// Words of num2words(n) with "and", hyphens and commas dropped (extend_num splits on them).
std::vector<std::string> cardinal_words(uint64_t n) {
  std::vector<std::string> out;
  if (n == 0) return {"zero"};
  std::vector<int> groups;
  for (uint64_t v = n; v > 0; v /= 1000) groups.push_back(static_cast<int>(v % 1000));
  for (size_t g = groups.size(); g-- > 0;) {
    if (groups[g] == 0) continue;
    below_thousand(groups[g], out);
    if (g > 0) out.push_back(kScales[g]);
  }
  return out;
}

std::string ordinal_of(const std::string& w) {
  static const std::unordered_map<std::string, std::string> kIrregular = {
      {"one", "first"}, {"two", "second"}, {"three", "third"}, {"five", "fifth"},
      {"eight", "eighth"}, {"nine", "ninth"}, {"twelve", "twelfth"}};
  if (auto it = kIrregular.find(w); it != kIrregular.end()) return it->second;
  if (!w.empty() && w.back() == 'y') return w.substr(0, w.size() - 1) + "ieth";
  return w + "th";
}

std::vector<std::string> ordinal_words(uint64_t n) {
  std::vector<std::string> w = cardinal_words(n);
  w.back() = ordinal_of(w.back());
  return w;
}

std::vector<std::string> year_words(int64_t v) {
  const int64_t high = v / 100, low = v % 100;
  if (high == 0 || (high % 10 == 0 && low < 10) || high >= 100) return cardinal_words(static_cast<uint64_t>(v));
  std::vector<std::string> out = cardinal_words(static_cast<uint64_t>(high));
  if (low == 0) {
    out.push_back("hundred");
  } else if (low < 10) {
    out.push_back("oh");
    out.push_back(kOnes[low]);
  } else {
    for (const std::string& s : cardinal_words(static_cast<uint64_t>(low))) out.push_back(s);
  }
  return out;
}

// ---- tokens ------------------------------------------------------------------

struct Token {
  U text;
  std::string tag;
  U whitespace;
  std::optional<U> phonemes;
  std::optional<double> stress;
  std::optional<U> currency;
  std::optional<U> alias;
  bool is_head = true;
  bool prespace = false;
  int rating = 0;
};

struct TokenContext {
  std::optional<bool> future_vowel;
  bool future_to = false;
};

std::string parent_tag(const std::string& tag) {
  if (tag.rfind("VB", 0) == 0) return "VERB";
  if (tag.rfind("NN", 0) == 0) return "NOUN";
  if (tag.rfind("ADV", 0) == 0 || tag.rfind("RB", 0) == 0) return "ADV";
  if (tag.rfind("ADJ", 0) == 0 || tag.rfind("JJ", 0) == 0) return "ADJ";
  return tag;
}

// misaki's SUBTOKEN_REGEX, matched by hand at position p of `w`. Returns the match length, 0 for none.
size_t subtoken_at(UV w, size_t p) {
  auto apos = [](char32_t c) { return c == U'\'' || c == U'‘' || c == U'’'; };
  const size_t n = w.size();
  // ^['‘’]+
  if (p == 0 && apos(w[0])) {
    size_t e = 0;
    while (e < n && apos(w[e])) ++e;
    return e;
  }
  // \p{Lu}(?=\p{Lu}\p{Ll})
  if (is_upper_cp(w[p]) && p + 2 < n + 0 && p + 2 <= n - 1 + 1 && p + 2 < n + 1) {
    if (p + 2 < n && is_upper_cp(w[p + 1]) && is_lower_cp(w[p + 2])) return 1;
  }
  // (?:^-)?(?:\d?[,.]?\d)+
  {
    size_t q = p;
    if (p == 0 && w[0] == U'-') q = 1;
    auto group = [&](size_t at) -> size_t {
      auto d = [&](size_t i) { return i < n && is_digit_cp(w[i]); };
      auto sep = [&](size_t i) { return i < n && (w[i] == U',' || w[i] == U'.'); };
      if (d(at) && sep(at + 1) && d(at + 2)) return 3;
      if (d(at) && d(at + 1)) return 2;
      if (sep(at) && d(at + 1)) return 2;
      if (d(at)) return 1;
      return 0;
    };
    size_t total = 0, g;
    while ((g = group(q + total)) != 0) total += g;
    if (total > 0) return q - p + total;
  }
  // [-_]+
  if (w[p] == U'-' || w[p] == U'_') {
    size_t e = p;
    while (e < n && (w[e] == U'-' || w[e] == U'_')) ++e;
    return e - p;
  }
  // ['‘’]{2,}
  if (apos(w[p]) && p + 1 < n && apos(w[p + 1])) {
    size_t e = p;
    while (e < n && apos(w[e])) ++e;
    return e - p;
  }
  // \p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})  (letters only: the apostrophe groups are left out)
  for (size_t e = p; e < n && is_alpha_cp(w[e]); ++e) {
    if (is_lower_cp(w[e]) && e + 1 < n && is_upper_cp(w[e + 1])) return e + 1 - p;
  }
  // \p{L}+(?:['‘’]\p{L})*
  if (is_alpha_cp(w[p])) {
    size_t e = p;
    while (e < n && is_alpha_cp(w[e])) ++e;
    while (e + 1 < n && apos(w[e]) && is_alpha_cp(w[e + 1])) {
      e += 1;
      while (e < n && is_alpha_cp(w[e])) ++e;
    }
    return e - p;
  }
  // [^-_\p{L}'‘’\d]
  if (!(w[p] == U'-' || w[p] == U'_' || is_alpha_cp(w[p]) || apos(w[p]) || is_digit_cp(w[p]))) return 1;
  // ['‘’]+$
  if (apos(w[p])) {
    size_t e = p;
    while (e < n && apos(w[e])) ++e;
    if (e == n) return e - p;
  }
  return 0;
}

std::vector<U> subtokenize(UV w) {
  std::vector<U> out;
  for (size_t p = 0; p < w.size();) {
    const size_t len = subtoken_at(w, p);
    if (len == 0) {
      ++p;
      continue;
    }
    out.emplace_back(w.substr(p, len));
    p += len;
  }
  return out;
}

Token merge_tokens(const std::vector<Token*>& ts, const std::optional<U>& unk) {
  Token m;
  for (size_t i = 0; i + 1 < ts.size(); ++i) m.text += ts[i]->text + ts[i]->whitespace;
  m.text += ts.back()->text;
  int best = -1;
  for (const Token* t : ts) {
    int w = 0;
    for (char32_t c : t->text) w += c == lower_cp(c) ? 1 : 2;
    if (w > best) best = w, m.tag = t->tag;
  }
  m.whitespace = ts.back()->whitespace;
  if (unk) {
    U ps;
    for (const Token* t : ts) {
      if (t->prespace && !ps.empty() && ps.back() != U' ' && t->phonemes && !t->phonemes->empty()) ps += U' ';
      ps += t->phonemes ? *t->phonemes : *unk;
    }
    m.phonemes = ps;
  }
  std::optional<double> stress;
  int nstress = 0;
  for (const Token* t : ts) {
    if (t->stress && (!stress || *stress != *t->stress)) stress = t->stress, ++nstress;
  }
  m.stress = nstress == 1 ? stress : std::nullopt;
  for (const Token* t : ts) {
    if (t->currency && (!m.currency || *t->currency > *m.currency)) m.currency = t->currency;
  }
  m.is_head = ts.front()->is_head;
  m.prespace = ts.front()->prespace;
  return m;
}

}  // namespace

// ---- lexicon -------------------------------------------------------------------

struct G2pEn::Lexicon {
  struct Value {
    bool dict = false;
    U s;
    std::vector<std::pair<std::string, std::optional<U>>> tags;  // dict entries
    const std::optional<U>* get(const std::string& tag) const {
      for (const auto& [t, v] : tags) {
        if (t == tag) return &v;
      }
      return nullptr;
    }
  };
  std::unordered_map<std::string, Value> golds, silvers;
  const std::pair<std::string, std::string> kAddSymbols[2] = {{".", "dot"}, {"/", "slash"}};

  const Value* find(const std::unordered_map<std::string, Value>& m, UV w) const {
    auto it = m.find(to_utf8(w));
    return it == m.end() ? nullptr : &it->second;
  }
  bool in_gold(UV w) const { return find(golds, w) != nullptr; }
  bool in_silver(UV w) const { return find(silvers, w) != nullptr; }
  static const char* symbol(UV w) {
    if (w == U"%") return "percent";
    if (w == U"&") return "and";
    if (w == U"+") return "plus";
    if (w == U"@") return "at";
    return nullptr;
  }

  using PR = std::pair<std::optional<U>, int>;

  PR get_nnp(UV word) const {
    U ps;
    for (char32_t c : word) {
      if (!is_alpha_cp(c)) continue;
      const Value* v = find(golds, U(1, upper_cp(c)));
      if (v == nullptr || v->dict) return {std::nullopt, 0};
      ps += v->s;
    }
    ps = apply_stress(ps, 0);
    const size_t at = ps.rfind(kSecondary);
    if (at != U::npos) ps[at] = kPrimary;
    return {ps, 3};
  }

  PR get_special_case(UV word, const std::string& tag, std::optional<double> stress, const TokenContext& ctx) const {
    if (tag == "ADD") {
      for (const auto& [k, v] : kAddSymbols) {
        if (word == to_u32(k)) return lookup(to_u32(v), "", -0.5, &ctx);
      }
    }
    if (const char* s = symbol(word)) return lookup(to_u32(s), "", std::nullopt, &ctx);
    {
      const U stripped = strip_chars(word, U'.');
      const U nodots = replace_all(U(word), U".", U"");
      if (contains(stripped, U'.') && isalpha_str(nodots)) {
        size_t longest = 0, cur = 0;
        for (char32_t c : word) {
          if (c == U'.') {
            longest = std::max(longest, cur), cur = 0;
          } else {
            ++cur;
          }
        }
        longest = std::max(longest, cur);
        if (longest < 3) return get_nnp(word);
      }
    }
    if (word == U"a" || word == U"A") return {tag == "DT" ? U"ɐ" : U"ˈA", 4};
    if (word == U"am" || word == U"Am" || word == U"AM") {
      if (tag.rfind("NN", 0) == 0) return get_nnp(word);
      if (!ctx.future_vowel || word != U"am" || (stress && *stress > 0)) return {gold_str(U"am"), 4};
      return {U"ɐm", 4};
    }
    if (word == U"an" || word == U"An" || word == U"AN") {
      if (word == U"AN" && tag.rfind("NN", 0) == 0) return get_nnp(word);
      return {U"ɐn", 4};
    }
    if (word == U"I" && tag == "PRP") return {U"ˌI", 4};
    if ((word == U"by" || word == U"By" || word == U"BY") && parent_tag(tag) == "ADV") return {U"bˈI", 4};
    if (word == U"to" || word == U"To" || (word == U"TO" && (tag == "TO" || tag == "IN"))) {
      if (!ctx.future_vowel) return {gold_str(U"to"), 4};
      return {*ctx.future_vowel ? U"tʊ" : U"tə", 4};
    }
    if (word == U"in" || word == U"In" || (word == U"IN" && tag != "NNP")) {
      const U st = (!ctx.future_vowel || tag != "IN") ? U(1, kPrimary) : U();
      return {st + U"ɪn", 4};
    }
    if (word == U"the" || word == U"The" || (word == U"THE" && tag == "DT")) {
      return {(ctx.future_vowel && *ctx.future_vowel) ? U"ði" : U"ðə", 4};
    }
    if (tag == "IN" && (lower(word) == U"vs" || lower(word) == U"vs.")) return lookup(U"versus", "", std::nullopt, &ctx);
    if (word == U"used" || word == U"Used" || word == U"USED") {
      const Value* v = find(golds, U"used");
      if (v != nullptr && v->dict) {
        const std::string want = (tag == "VBD" || tag == "JJ") && ctx.future_to ? "VBD" : "DEFAULT";
        if (const auto* e = v->get(want); e != nullptr && *e) return {**e, 4};
      }
    }
    return {std::nullopt, 0};
  }

  U gold_str(UV w) const {
    const Value* v = find(golds, w);
    if (v == nullptr) return U();
    if (!v->dict) return v->s;
    const auto* d = v->get("DEFAULT");
    return d != nullptr && *d ? **d : U();
  }

  bool is_known(UV word) const {
    if (in_gold(word) || symbol(word) != nullptr || in_silver(word)) return true;
    if (!isalpha_str(word) || !std::all_of(word.begin(), word.end(), lexicon_ord)) return false;
    if (word.size() == 1) return true;
    if (word == upper(word) && in_gold(lower(word))) return true;
    const U rest(word.substr(1));
    return rest == upper(rest);
  }

  PR lookup(U word, std::string tag, std::optional<double> stress, const TokenContext* ctx) const {
    std::optional<bool> is_nnp;
    if (word == upper(word) && !in_gold(word)) {
      word = lower(word);
      is_nnp = tag == "NNP";
    }
    const Value* v = find(golds, word);
    int rating = 4;
    if (v == nullptr && !(is_nnp && *is_nnp)) v = find(silvers, word), rating = 3;
    std::optional<U> ps;
    if (v != nullptr) {
      if (v->dict) {
        if (ctx != nullptr && !ctx->future_vowel && v->get("None") != nullptr) {
          tag = "None";
        } else if (v->get(tag) == nullptr) {
          tag = parent_tag(tag);
        }
        const auto* e = v->get(tag);
        if (e == nullptr) e = v->get("DEFAULT");
        if (e != nullptr) ps = *e;
      } else {
        ps = v->s;
      }
    }
    if (!ps || ((is_nnp && *is_nnp) && !contains(*ps, kPrimary))) {
      PR n = get_nnp(word);
      if (n.first) return n;
    }
    if (!ps) return {std::nullopt, rating};
    return {apply_stress(*ps, stress), rating};
  }

  static U suffix_s(UV stem) {
    const char32_t last = stem.back();
    if (contains(U"ptkfθ", last)) return U(stem) + U"s";
    if (contains(U"szʃʒʧʤ", last)) return U(stem) + U"ᵻz";
    return U(stem) + U"z";
  }
  PR stem_s(UV word, const std::string& tag, std::optional<double> stress, const TokenContext* ctx) const {
    if (word.size() < 3 || word.back() != U's') return {std::nullopt, 0};
    U stem;
    if (!ends_with(word, U"ss") && is_known(word.substr(0, word.size() - 1))) {
      stem = U(word.substr(0, word.size() - 1));
    } else if ((ends_with(word, U"'s") || (word.size() > 4 && ends_with(word, U"es") && !ends_with(word, U"ies"))) &&
               is_known(word.substr(0, word.size() - 2))) {
      stem = U(word.substr(0, word.size() - 2));
    } else if (word.size() > 4 && ends_with(word, U"ies") && is_known(U(word.substr(0, word.size() - 3)) + U"y")) {
      stem = U(word.substr(0, word.size() - 3)) + U"y";
    } else {
      return {std::nullopt, 0};
    }
    PR r = lookup(stem, tag, stress, ctx);
    if (!r.first || r.first->empty()) return {std::nullopt, r.second};
    return {suffix_s(*r.first), r.second};
  }
  static std::optional<U> suffix_ed(UV stem) {
    if (stem.empty()) return std::nullopt;
    const char32_t last = stem.back();
    if (contains(U"pkfθʃsʧ", last)) return U(stem) + U"t";
    if (last == U'd') return U(stem) + U"ᵻd";
    if (last != U't') return U(stem) + U"d";
    if (stem.size() < 2) return U(stem) + U"ɪd";
    if (contains(kUsTaus, stem[stem.size() - 2])) return U(stem.substr(0, stem.size() - 1)) + U"ɾᵻd";
    return U(stem) + U"ᵻd";
  }
  PR stem_ed(UV word, const std::string& tag, std::optional<double> stress, const TokenContext* ctx) const {
    if (word.size() < 4 || word.back() != U'd') return {std::nullopt, 0};
    U stem;
    if (!ends_with(word, U"dd") && is_known(word.substr(0, word.size() - 1))) {
      stem = U(word.substr(0, word.size() - 1));
    } else if (word.size() > 4 && ends_with(word, U"ed") && !ends_with(word, U"eed") &&
               is_known(word.substr(0, word.size() - 2))) {
      stem = U(word.substr(0, word.size() - 2));
    } else {
      return {std::nullopt, 0};
    }
    PR r = lookup(stem, tag, stress, ctx);
    if (!r.first) return {std::nullopt, r.second};
    return {suffix_ed(*r.first), r.second};
  }
  static std::optional<U> suffix_ing(UV stem) {
    if (stem.empty()) return std::nullopt;
    if (stem.size() > 1 && stem.back() == U't' && contains(kUsTaus, stem[stem.size() - 2])) {
      return U(stem.substr(0, stem.size() - 1)) + U"ɾɪŋ";
    }
    return U(stem) + U"ɪŋ";
  }
  PR stem_ing(UV word, const std::string& tag, std::optional<double> stress, const TokenContext* ctx) const {
    if (word.size() < 5 || !ends_with(word, U"ing")) return {std::nullopt, 0};
    U stem;
    const U base(word.substr(0, word.size() - 3));
    auto doubled = [&]() {
      if (ends_with(word, U"cking")) return true;
      if (word.size() < 5) return false;
      const char32_t a = word[word.size() - 5], b = word[word.size() - 4];
      return a == b && contains(U"bcdgklmnprstvxz", a);
    };
    if (word.size() > 5 && is_known(base)) {
      stem = base;
    } else if (is_known(base + U"e")) {
      stem = base + U"e";
    } else if (word.size() > 5 && doubled() && is_known(word.substr(0, word.size() - 4))) {
      stem = U(word.substr(0, word.size() - 4));
    } else {
      return {std::nullopt, 0};
    }
    PR r = lookup(stem, tag, stress, ctx);
    if (!r.first) return {std::nullopt, r.second};
    return {suffix_ing(*r.first), r.second};
  }

  PR get_word(U word, const std::string& tag, std::optional<double> stress, const TokenContext& ctx) const {
    PR sc = get_special_case(word, tag, stress, ctx);
    if (sc.first) return sc;
    const U wl = lower(word);
    if (word.size() > 1 && isalpha_str(replace_all(word, U"'", U"")) && word != wl && (tag != "NNP" || word.size() > 7) &&
        !in_gold(word) && !in_silver(word) && (word == upper(word) || U(word.substr(1)) == lower(word.substr(1))) &&
        (in_gold(wl) || in_silver(wl) || nonempty(stem_s(wl, tag, stress, &ctx)) || nonempty(stem_ed(wl, tag, stress, &ctx)) ||
         nonempty(stem_ing(wl, tag, stress, &ctx)))) {
      word = wl;
    }
    if (is_known(word)) return lookup(word, tag, stress, &ctx);
    if (ends_with(word, U"s'") && is_known(U(word.substr(0, word.size() - 2)) + U"'s")) {
      return lookup(U(word.substr(0, word.size() - 2)) + U"'s", tag, stress, &ctx);
    }
    if (ends_with(word, U"'") && is_known(word.substr(0, word.size() - 1))) {
      return lookup(U(word.substr(0, word.size() - 1)), tag, stress, &ctx);
    }
    if (PR r = stem_s(word, tag, stress, &ctx); r.first) return r;
    if (PR r = stem_ed(word, tag, stress, &ctx); r.first) return r;
    if (PR r = stem_ing(word, tag, stress ? stress : std::optional<double>(0.5), &ctx); r.first) return r;
    return {std::nullopt, 0};
  }
  static bool nonempty(const PR& r) { return r.first && !r.first->empty(); }

  static bool is_number(UV word, bool is_head) {
    if (std::none_of(word.begin(), word.end(), is_digit_cp)) return false;
    U w(word);
    for (UV s : {UV(U"ing"), UV(U"'d"), UV(U"ed"), UV(U"'s"), UV(U"st"), UV(U"nd"), UV(U"rd"), UV(U"th"), UV(U"s")}) {
      if (ends_with(w, s)) {
        w = w.substr(0, w.size() - s.size());
        break;
      }
    }
    for (size_t i = 0; i < w.size(); ++i) {
      const char32_t c = w[i];
      if (!(is_digit_cp(c) || c == U',' || c == U'.' || (is_head && i == 0 && c == U'-'))) return false;
    }
    return true;
  }
  static bool is_currency_amount(UV word) {
    const size_t dots = static_cast<size_t>(std::count(word.begin(), word.end(), U'.'));
    if (dots == 0) return true;
    if (dots > 1) return false;
    const U cents(word.substr(word.find(U'.') + 1));
    return cents.size() < 3;  // misaki also tests set(cents) == {0}, which never holds for a str
  }
  static std::pair<const char*, const char*> currency_units(UV c) {
    if (c == U"$") return {"dollar", "cent"};
    if (c == U"£") return {"pound", "pence"};
    if (c == U"€") return {"euro", "cent"};
    return {nullptr, nullptr};
  }

  PR get_number(U word, const std::optional<U>& currency, bool is_head) const {
    std::optional<U> suffix;
    {
      size_t e = word.size();
      while (e > 0 && ((word[e - 1] >= U'a' && word[e - 1] <= U'z') || word[e - 1] == U'\'')) --e;
      if (e < word.size()) suffix = word.substr(e), word = word.substr(0, e);
    }
    std::vector<PR> result;
    if (starts_with(word, U"-")) {
      result.push_back(lookup(U"minus", "", std::nullopt, nullptr));
      word = word.substr(1);
    }
    auto push_words = [&](const std::vector<std::string>& words) {
      for (const std::string& w : words) {
        if (w == "and") continue;
        result.push_back(lookup(to_u32(w), "", w == "point" ? std::optional<double>(-2) : std::nullopt, nullptr));
      }
    };
    auto digits_value = [](UV s) -> std::optional<uint64_t> {
      if (s.empty() || s.size() > 18) return std::nullopt;
      uint64_t v = 0;
      for (char32_t c : s) {
        if (!is_digit_cp(c)) return std::nullopt;
        v = v * 10 + (c - U'0');
      }
      return v;
    };
    auto extend_num = [&](UV num) {
      if (auto v = digits_value(num)) push_words(cardinal_words(*v));
    };
    const bool ordinal_suffix = suffix && (*suffix == U"st" || *suffix == U"nd" || *suffix == U"rd" || *suffix == U"th");
    const auto units = currency ? currency_units(*currency) : std::pair<const char*, const char*>{nullptr, nullptr};
    U nocomma = replace_all(word, U",", U"");
    if (is_digit_str(word) && ordinal_suffix) {
      if (auto v = digits_value(word)) push_words(ordinal_words(*v));
    } else if (result.empty() && word.size() == 4 && units.first == nullptr && is_digit_str(word)) {
      if (auto v = digits_value(word)) push_words(year_words(static_cast<int64_t>(*v)));
    } else if (!is_head && !contains(word, U'.')) {
      const U& num = nocomma;
      if (!num.empty() && (num[0] == U'0' || num.size() > 3)) {
        for (char32_t c : num) extend_num(U(1, c));
      } else if (num.size() == 3 && !ends_with(num, U"00")) {
        extend_num(num.substr(0, 1));
        if (num[1] == U'0') {
          result.push_back(lookup(U"O", "", -2, nullptr));
          extend_num(num.substr(2, 1));
        } else {
          extend_num(num.substr(1));
        }
      } else {
        extend_num(num);
      }
    } else if (std::count(word.begin(), word.end(), U'.') > 1 || !is_head) {
      size_t start = 0;
      while (start <= nocomma.size()) {
        size_t e = nocomma.find(U'.', start);
        if (e == U::npos) e = nocomma.size();
        const U num = nocomma.substr(start, e - start);
        if (!num.empty()) {
          const bool spell = num[0] == U'0' || (num.size() != 2 && std::any_of(num.begin() + 1, num.end(), [](char32_t c) { return c != U'0'; }));
          if (spell) {
            for (char32_t c : num) extend_num(U(1, c));
          } else {
            extend_num(num);
          }
        }
        start = e + 1;
      }
    } else if (units.first != nullptr && is_currency_amount(word)) {
      std::vector<std::pair<uint64_t, const char*>> pairs;
      const size_t dot = nocomma.find(U'.');
      const U a = nocomma.substr(0, dot), b = dot == U::npos ? U() : nocomma.substr(dot + 1);
      pairs.emplace_back(digits_value(a).value_or(0), units.first);
      if (dot != U::npos) pairs.emplace_back(digits_value(b).value_or(0), units.second);
      if (pairs.size() > 1) {
        if (pairs[1].first == 0) {
          pairs.resize(1);
        } else if (pairs[0].first == 0) {
          pairs.erase(pairs.begin());
        }
      }
      for (size_t i = 0; i < pairs.size(); ++i) {
        if (i > 0) result.push_back(lookup(U"and", "", std::nullopt, nullptr));
        push_words(cardinal_words(pairs[i].first));
        const U unit = to_u32(pairs[i].second);
        if (pairs[i].first != 1 && unit != U"pence") {
          result.push_back(stem_s(unit + U"s", "", std::nullopt, nullptr));
        } else {
          result.push_back(lookup(unit, "", std::nullopt, nullptr));
        }
      }
    } else {
      std::vector<std::string> words;
      if (is_digit_str(word)) {
        if (auto v = digits_value(word)) words = cardinal_words(*v);
      } else if (!contains(word, U'.')) {
        if (auto v = digits_value(nocomma)) words = ordinal_suffix ? ordinal_words(*v) : cardinal_words(*v);
      } else if (!nocomma.empty() && nocomma[0] == U'.') {
        words.push_back("point");
        for (char32_t c : nocomma.substr(1)) {
          if (is_digit_cp(c)) words.push_back(kOnes[c - U'0']);
        }
      } else {
        // num2words(float(word)): integer part, "point", then each digit of the
        // shortest decimal form (trailing zeros dropped; one zero kept).
        const size_t dot = nocomma.find(U'.');
        U ip = nocomma.substr(0, dot), fp = nocomma.substr(dot + 1);
        while (fp.size() > 1 && fp.back() == U'0') fp.pop_back();
        if (fp.empty()) fp = U"0";
        if (auto v = digits_value(ip.empty() ? U"0" : ip)) words = cardinal_words(*v);
        words.push_back("point");
        for (char32_t c : fp) {
          if (is_digit_cp(c)) words.push_back(kOnes[c - U'0']);
        }
      }
      push_words(words);
    }
    if (result.empty()) return {std::nullopt, 0};
    U ps;
    int rating = 5;
    for (size_t i = 0; i < result.size(); ++i) {
      if (!result[i].first) return {std::nullopt, 0};  // misaki would fail on a missing word too
      if (i > 0) ps += U' ';
      ps += *result[i].first;
      rating = std::min(rating, result[i].second);
    }
    if (suffix && (*suffix == U"s" || *suffix == U"'s")) return {suffix_s(ps), rating};
    if (suffix && (*suffix == U"ed" || *suffix == U"'d")) return {suffix_ed(ps), rating};
    if (suffix && *suffix == U"ing") return {suffix_ing(ps), rating};
    return {ps, rating};
  }

  U append_currency(U ps, const std::optional<U>& currency) const {
    if (!currency) return ps;
    const auto units = currency_units(*currency);
    if (units.first == nullptr) return ps;
    PR c = stem_s(to_u32(units.first) + U"s", "", std::nullopt, nullptr);
    return c.first ? ps + U" " + *c.first : ps;
  }

  PR operator()(const Token& tk, const TokenContext& ctx) const {
    U word = tk.alias ? *tk.alias : tk.text;
    std::replace(word.begin(), word.end(), U'‘', U'\'');
    std::replace(word.begin(), word.end(), U'’', U'\'');
    std::optional<double> stress;
    if (word != lower(word)) stress = word == upper(word) ? 2.0 : 0.5;
    PR r = get_word(word, tk.tag, stress, ctx);
    if (r.first) return {apply_stress(append_currency(*r.first, tk.currency), tk.stress), r.second};
    if (is_number(word, tk.is_head)) {
      PR n = get_number(word, tk.currency, tk.is_head);
      if (n.first) n.first = apply_stress(*n.first, tk.stress);
      return n;
    }
    return {std::nullopt, 0};
  }
};

namespace {

using Lex = G2pEn::Lexicon;

Status load_lexicon(const fs::path& path, std::unordered_map<std::string, Lex::Value>& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return NotFound("cannot open " + path.string());
  const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  json::ParseLimits limits;
  limits.max_bytes = 64 << 20;
  ENGINE_ASSIGN_OR_RETURN(json::Value root, json::parse(text, limits));
  if (!root.is_object()) return Corrupt(path.string() + " is not a JSON object");
  std::unordered_map<std::string, Lex::Value> d;
  for (const auto& [key, val] : root.as_object()) {
    Lex::Value v;
    if (val.is_string()) {
      v.s = to_u32(val.as_string());
    } else if (val.is_object()) {
      v.dict = true;
      for (const auto& [tag, e] : val.as_object()) {
        if (e.is_string()) {
          v.tags.emplace_back(tag, to_u32(e.as_string()));
        } else {
          v.tags.emplace_back(tag, std::nullopt);
        }
      }
      if (v.get("DEFAULT") == nullptr) return Corrupt(path.string() + ": entry " + key + " has no DEFAULT");
    } else {
      return Corrupt(path.string() + ": entry " + key + " is neither a string nor an object");
    }
    d.emplace(key, std::move(v));
  }
  // grow_dictionary: also the capitalized form of lowercase keys, and the
  // lowercase form of capitalized keys; the file's own keys win.
  out = d;
  for (const auto& [key, val] : d) {
    const U k = to_u32(key);
    if (k.size() < 2) continue;
    std::string extra;
    if (k == lower(k)) {
      if (k != capitalize(k)) extra = to_utf8(capitalize(k));
    } else if (k == capitalize(k)) {
      extra = to_utf8(lower(k));
    }
    if (!extra.empty()) out.emplace(extra, val);  // emplace keeps an existing key
  }
  return Status::Ok();
}

// ---- tokenizer and tagger (stand-ins for spaCy's) -----------------------------

bool is_space_cp(char32_t c) { return unicode::is_whitespace(static_cast<uint32_t>(c)); }

const std::vector<U>& abbreviations() {
  static const std::vector<U> k = {U"Mr.", U"Mrs.", U"Ms.", U"Dr.", U"St.", U"Jr.", U"Sr.", U"Prof.", U"vs.", U"etc.",
                                   U"Inc.", U"Ltd.", U"Co.", U"Mt.", U"No.", U"e.g.", U"i.e."};
  return k;
}

std::string punct_tag(char32_t c, bool opening) {
  switch (c) {
    case U'.': case U'!': case U'?': return ".";
    case U',': return ",";
    case U';': case U':': case U'—': case U'–': case U'…': return ":";
    case U'(': case U'[': case U'{': return "-LRB-";
    case U')': case U']': case U'}': return "-RRB-";
    case U'“': return "``";
    case U'”': return "''";
    case U'"': return opening ? "``" : "''";
    case U'$': case U'£': case U'€': return "$";
    case U'#': return "#";
    default: return "";
  }
}

bool prefix_char(char32_t c) {
  return contains(U"\"“‘'([{$£€#¿¡…", c);
}
bool suffix_char(char32_t c) {
  return contains(U".,!?;:)]}\"”’'…%", c);
}

std::vector<Token> tokenize(UV text) {
  struct Piece {
    U text;
    bool punct = false;
    bool opening = false;
  };
  std::vector<Token> out;
  size_t i = 0;
  const size_t n = text.size();
  while (i < n && is_space_cp(text[i])) ++i;
  while (i < n) {
    size_t e = i;
    while (e < n && !is_space_cp(text[e])) ++e;
    U chunk(text.substr(i, e - i));
    size_t next = e;
    while (next < n && is_space_cp(text[next])) ++next;
    const U ws = next > e ? U(U" ") : U();
    std::vector<Piece> pre, post;
    // Leading punctuation, one character at a time ("..." stays one piece).
    while (!chunk.empty() && prefix_char(chunk[0]) && chunk.size() > 1) {
      if (chunk[0] == U'\'' && chunk.size() > 1 && is_alpha_cp(chunk[1])) break;  // 'tis, 'em
      pre.push_back({U(1, chunk[0]), true, true});
      chunk.erase(0, 1);
    }
    // Trailing punctuation; abbreviations keep their period.
    while (!chunk.empty() && suffix_char(chunk.back())) {
      bool keep = false;
      if (chunk.back() == U'.') {
        for (const U& a : abbreviations()) keep |= chunk == a;
        // Initialisms such as "U.S." keep the final period: letters in runs of
        // at most two, each followed by one period.
        const U body = chunk.substr(0, chunk.size() - 1);
        if (body.size() >= 3 && contains(body, U'.') && body.find(U"..") == U::npos && body.back() != U'.') {
          bool ok = true;
          size_t run = 0;
          for (char32_t c : body) {
            if (c == U'.') {
              ok &= run > 0;
              run = 0;
            } else {
              ok &= is_alpha_cp(c) && ++run <= 2;
            }
          }
          keep |= ok;
        }
      }
      if (chunk.back() == U'\'' && chunk.size() > 1 && chunk[chunk.size() - 2] == U's') keep = true;  // dogs'
      if (keep || chunk.size() == 1) break;
      if (ends_with(chunk, U"...")) {
        post.insert(post.begin(), {U"...", true, false});
        chunk.resize(chunk.size() - 3);
        continue;
      }
      post.insert(post.begin(), {U(1, chunk.back()), true, false});
      chunk.pop_back();
    }
    std::vector<Piece> pieces = pre;
    if (!chunk.empty()) {
      // Currency signs before a number stand alone, as spaCy splits them.
      pieces.push_back({chunk, chunk.size() == 1 && !is_alpha_cp(chunk[0]) && !is_digit_cp(chunk[0]), false});
    }
    pieces.insert(pieces.end(), post.begin(), post.end());
    for (size_t k = 0; k < pieces.size(); ++k) {
      Token t;
      t.text = pieces[k].text;
      t.whitespace = k + 1 == pieces.size() ? ws : U();
      if (pieces[k].punct) t.tag = punct_tag(t.text[0], pieces[k].opening);
      out.push_back(std::move(t));
    }
    i = next;
  }
  // Tags for words: a rule set covering the decisions misaki makes with them.
  static const std::vector<U> kDet = {U"a", U"an", U"the", U"this", U"that", U"these", U"those", U"every", U"each",
                                      U"some", U"any", U"no", U"another"};
  static const std::vector<U> kPoss = {U"my", U"your", U"his", U"her", U"its", U"our", U"their"};
  static const std::vector<U> kPrep = {U"in", U"on", U"at", U"by", U"of", U"for", U"with", U"from", U"into", U"onto",
                                       U"over", U"under", U"about", U"after", U"before", U"between", U"through",
                                       U"during", U"without", U"within", U"against", U"among", U"upon", U"vs", U"vs."};
  static const std::vector<U> kPron = {U"i", U"you", U"he", U"she", U"it", U"we", U"they", U"me", U"him", U"us", U"them"};
  static const std::vector<U> kModal = {U"will", U"would", U"can", U"could", U"should", U"shall", U"must", U"may",
                                        U"might", U"do", U"does", U"did", U"to", U"don't", U"didn't", U"won't",
                                        U"can't", U"cannot"};
  auto in = [](const std::vector<U>& v, const U& w) { return std::find(v.begin(), v.end(), w) != v.end(); };
  bool sentence_start = true;
  std::string prev;
  U prev_lower;
  for (Token& t : out) {
    if (!t.tag.empty()) {
      if (t.tag == ".") sentence_start = true;
      prev = t.tag;
      continue;
    }
    const U wl = lower(t.text);
    std::string tag;
    if (std::any_of(t.text.begin(), t.text.end(), is_digit_cp) &&
        std::all_of(t.text.begin(), t.text.end(), [](char32_t c) { return is_digit_cp(c) || contains(U",.-", c) || (c >= U'a' && c <= U'z'); })) {
      tag = "CD";
    } else if (t.text == U"I") {
      tag = "PRP";
    } else if (in(kDet, wl)) {
      tag = "DT";
    } else if (in(kPoss, wl)) {
      tag = "PRP$";
    } else if (wl == U"to") {
      tag = "TO";
    } else if (in(kPrep, wl)) {
      tag = "IN";
    } else if (in(kPron, wl)) {
      tag = "PRP";
    } else if (!sentence_start && !t.text.empty() && is_upper_cp(t.text[0])) {
      tag = "NNP";
    } else if (in(kModal, prev_lower)) {
      tag = "VB";
    } else if (prev == "DT" || prev == "PRP$") {
      tag = "NN";
    } else if (wl.size() > 3 && ends_with(wl, U"ly")) {
      tag = "RB";
    } else if (t.text.size() == 1 && !is_alpha_cp(t.text[0]) && !is_digit_cp(t.text[0])) {
      tag = "SYM";
    }
    t.tag = tag;
    sentence_start = false;
    prev = tag;
    prev_lower = wl;
  }
  // Second pass with one word of lookahead, for the lexicon's verb entries: a
  // word before a determiner or possessive is a verb ("close the window"), and
  // after a subject it agrees with it ("They live", "Smith lives").
  for (size_t k = 0; k < out.size(); ++k) {
    Token& t = out[k];
    if (!t.tag.empty() || t.text.empty() || !is_alpha_cp(t.text[0])) continue;
    const std::string before = k > 0 ? out[k - 1].tag : ".";
    const std::string after = k + 1 < out.size() ? out[k + 1].tag : ".";
    const bool subject = before == "PRP" || before == "NNP";
    if (subject) {
      t.tag = ends_with(lower(t.text), U"s") ? "VBZ" : "VBP";
    } else if ((after == "DT" || after == "PRP$") && before != "DT" && before != "PRP$") {
      t.tag = "VB";
    }
  }
  return out;
}


// misaki keeps single tokens and token lists (pieces joined without spaces) apart.
struct Word {
  std::vector<Token> toks;
  bool list = false;
};

const std::vector<std::string>& punct_tags() {
  static const std::vector<std::string> k = {".", ",", "-LRB-", "-RRB-", "``", "\"\"", "''", ":", "$", "#", "NFP"};
  return k;
}

std::vector<Word> retokenize(std::vector<Token> tokens) {
  std::vector<Word> words;
  std::optional<U> currency;
  for (size_t i = 0; i < tokens.size(); ++i) {
    Token& token = tokens[i];
    std::vector<Token> tks;
    if (!token.alias && !token.phonemes) {
      for (U& s : subtokenize(token.text)) {
        Token t = token;
        t.text = std::move(s);
        t.whitespace.clear();
        t.is_head = true;
        t.prespace = false;
        tks.push_back(std::move(t));
      }
      if (tks.empty()) continue;
    } else {
      tks.push_back(token);
    }
    tks.back().whitespace = token.whitespace;
    for (size_t j = 0; j < tks.size(); ++j) {
      Token& tk = tks[j];
      const bool punct_tag_set = std::find(punct_tags().begin(), punct_tags().end(), tk.tag) != punct_tags().end();
      if (tk.alias || tk.phonemes) {
      } else if (tk.tag == "$" && Lex::currency_units(tk.text).first != nullptr) {
        currency = tk.text;
        tk.phonemes = U();
        tk.rating = 4;
      } else if (tk.tag == ":" && (tk.text == U"-" || tk.text == U"–")) {
        tk.phonemes = U"—";
        tk.rating = 3;
      } else if (punct_tag_set && !std::all_of(tk.text.begin(), tk.text.end(), [](char32_t c) {
                   const char32_t l = lower_cp(c);
                   return l >= 97 && l <= 122;
                 })) {
        if (tk.tag == "-LRB-") {
          tk.phonemes = U"(";
        } else if (tk.tag == "-RRB-") {
          tk.phonemes = U")";
        } else if (tk.tag == "``") {
          tk.phonemes = U"“";
        } else if (tk.tag == "\"\"" || tk.tag == "''") {
          tk.phonemes = U"”";
        } else {
          U ps;
          for (char32_t c : tk.text) {
            if (contains(kPuncts, c)) ps += c;
          }
          tk.phonemes = ps;
        }
        tk.rating = 4;
      } else if (currency) {
        if (tk.tag != "CD") {
          currency.reset();
        } else if (j + 1 == tks.size() && (i + 1 == tokens.size() || tokens[i + 1].tag != "CD")) {
          tk.currency = currency;
        }
      } else if (j > 0 && j + 1 < tks.size() && tk.text == U"2" && !tks[j - 1].text.empty() && !tks[j + 1].text.empty() &&
                 is_alpha_cp(tks[j - 1].text.back()) && is_alpha_cp(tks[j + 1].text.front())) {
        tk.alias = U"to";
      }
      if (tk.alias || tk.phonemes) {
        words.push_back({{tk}, false});
      } else if (!words.empty() && words.back().list && words.back().toks.back().whitespace.empty()) {
        tk.is_head = false;
        words.back().toks.push_back(tk);
      } else if (!tk.whitespace.empty()) {
        words.push_back({{tk}, false});
      } else {
        words.push_back({{tk}, true});
      }
    }
  }
  for (Word& w : words) {
    if (w.list && w.toks.size() == 1) w.list = false;
  }
  return words;
}

TokenContext token_context(const TokenContext& ctx, const std::optional<U>& ps, const Token& token) {
  std::optional<bool> vowel = ctx.future_vowel;
  if (ps && !ps->empty()) {
    for (char32_t c : *ps) {
      if (contains(kVowels, c) || contains(kConsonants, c) || contains(kNonQuotePuncts, c)) {
        vowel = contains(kNonQuotePuncts, c) ? std::nullopt : std::optional<bool>(contains(kVowels, c));
        break;
      }
    }
  }
  TokenContext out;
  out.future_vowel = vowel;
  out.future_to = token.text == U"to" || token.text == U"To" || (token.text == U"TO" && (token.tag == "TO" || token.tag == "IN"));
  return out;
}

void resolve_tokens(std::vector<Token>& tokens) {
  U text;
  for (size_t i = 0; i + 1 < tokens.size(); ++i) text += tokens[i].text + tokens[i].whitespace;
  text += tokens.back().text;
  bool prespace = contains(text, U' ') || contains(text, U'/');
  if (!prespace) {
    bool kinds[3] = {false, false, false};
    for (char32_t c : text) {
      if (contains(kSubtokenJunks, c)) continue;
      kinds[is_alpha_cp(c) ? 0 : is_digit_cp(c) ? 1 : 2] = true;
    }
    prespace = kinds[0] + kinds[1] + kinds[2] > 1;
  }
  for (size_t i = 0; i < tokens.size(); ++i) {
    Token& tk = tokens[i];
    if (!tk.phonemes) {
      if (i + 1 == tokens.size() && tk.text.size() == 1 && contains(kNonQuotePuncts, tk.text[0])) {
        tk.phonemes = tk.text;
        tk.rating = 3;
      } else if (std::all_of(tk.text.begin(), tk.text.end(), [](char32_t c) { return contains(kSubtokenJunks, c); })) {
        tk.phonemes = U();
        tk.rating = 3;
      }
    } else if (i > 0) {
      tk.prespace = prespace;
    }
  }
  if (prespace) return;
  struct Idx {
    bool primary;
    int weight;
    size_t i;
  };
  std::vector<Idx> idx;
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (tokens[i].phonemes && !tokens[i].phonemes->empty()) {
      idx.push_back({contains(*tokens[i].phonemes, kPrimary), stress_weight(*tokens[i].phonemes), i});
    }
  }
  if (idx.size() == 2 && tokens[idx[0].i].text.size() == 1) {
    Token& t = tokens[idx[1].i];
    t.phonemes = apply_stress(*t.phonemes, -0.5);
    return;
  }
  size_t primaries = 0;
  for (const Idx& x : idx) primaries += x.primary;
  if (idx.size() < 2 || primaries <= (idx.size() + 1) / 2) return;
  std::sort(idx.begin(), idx.end(), [](const Idx& a, const Idx& b) {
    if (a.primary != b.primary) return a.primary < b.primary;
    if (a.weight != b.weight) return a.weight < b.weight;
    return a.i < b.i;
  });
  idx.resize(idx.size() / 2);
  for (const Idx& x : idx) tokens[x.i].phonemes = apply_stress(*tokens[x.i].phonemes, -0.5);
}

}  // namespace

Result<G2pEn> G2pEn::load(const std::string& dir) {
  auto lex = std::make_shared<Lexicon>();
  ENGINE_RETURN_IF_ERROR(load_lexicon(fs::path(dir) / "us_gold.json", lex->golds));
  ENGINE_RETURN_IF_ERROR(load_lexicon(fs::path(dir) / "us_silver.json", lex->silvers));
  G2pEn g;
  g.lex_ = std::move(lex);
  return g;
}

std::string G2pEn::phonemize(std::string_view text, std::vector<std::string>* unknown_words) const {
  const Lexicon& lex = *lex_;
  std::vector<Word> words = retokenize(tokenize(to_u32(text)));
  TokenContext ctx;
  for (size_t wi = words.size(); wi-- > 0;) {
    Word& w = words[wi];
    if (!w.list) {
      Token& t = w.toks[0];
      if (!t.phonemes) {
        auto [ps, rating] = lex(t, ctx);
        t.phonemes = ps;
        t.rating = rating;
        if (!ps && unknown_words != nullptr) unknown_words->push_back(to_utf8(t.text));
      }
      ctx = token_context(ctx, t.phonemes, t);
      continue;
    }
    size_t left = 0, right = w.toks.size();
    while (left < right) {
      bool fixed = false;
      for (size_t k = left; k < right; ++k) fixed |= w.toks[k].alias.has_value() || w.toks[k].phonemes.has_value();
      std::optional<Token> tk;
      std::pair<std::optional<U>, int> r{std::nullopt, 0};
      if (!fixed) {
        std::vector<Token*> span;
        for (size_t k = left; k < right; ++k) span.push_back(&w.toks[k]);
        tk = merge_tokens(span, std::nullopt);
        r = lex(*tk, ctx);
      }
      if (r.first) {
        w.toks[left].phonemes = r.first;
        w.toks[left].rating = r.second;
        for (size_t k = left + 1; k < right; ++k) w.toks[k].phonemes = U();
        ctx = token_context(ctx, r.first, *tk);
        right = left;
        left = 0;
      } else if (left + 1 < right) {
        ++left;
      } else {
        --right;
        Token& last = w.toks[right];
        if (!last.phonemes) {
          if (std::all_of(last.text.begin(), last.text.end(), [](char32_t c) { return contains(kSubtokenJunks, c); })) {
            last.phonemes = U();
            last.rating = 3;
          } else if (unknown_words != nullptr) {
            unknown_words->push_back(to_utf8(last.text));
          }
        }
        left = 0;
      }
    }
    resolve_tokens(w.toks);
  }
  U out;
  const std::optional<U> unk = U();
  for (Word& w : words) {
    Token t;
    if (w.list) {
      std::vector<Token*> span;
      for (Token& x : w.toks) span.push_back(&x);
      t = merge_tokens(span, unk);
    } else {
      t = w.toks[0];
    }
    if (t.phonemes) {
      U ps = *t.phonemes;
      std::replace(ps.begin(), ps.end(), U'ɾ', U'T');
      std::replace(ps.begin(), ps.end(), U'ʔ', U't');
      out += ps;
    }
    out += t.whitespace;
  }
  return to_utf8(out);
}

}  // namespace dynalm::audio
