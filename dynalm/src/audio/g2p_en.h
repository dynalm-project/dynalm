#pragma once

// English text to Kokoro phonemes: a port of misaki 0.9.4's en.G2P (Apache
// 2.0, hexgrad) with its gold and silver lexicons, stress rules, -s/-ed/-ing
// stemming, numbers, currencies and letter spelling.
//
// Differences from misaki, on purpose:
// - No spaCy. A rule-based tokenizer and tagger stand in for its tokenizer and
//   part-of-speech tagger, so words whose lexicon entry depends on the part of
//   speech (heteronyms such as "read" or "live") use the default entry more
//   often than misaki does.
// - No espeak-ng fallback (GPL) for words outside the lexicons: like misaki
//   without a fallback, such words are dropped, and unknown_words() lists them.
// - No [word](/phonemes/) markup.

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "dynacore/base/status.h"
#include "common/core.h"

namespace dynalm::audio {

class G2pEn {
 public:
  // `dir` holds us_gold.json and us_silver.json (misaki/data).
  static Result<G2pEn> load(const std::string& dir);

  std::string phonemize(std::string_view text, std::vector<std::string>* unknown_words = nullptr) const;

  struct Lexicon;

 private:
  std::shared_ptr<const Lexicon> lex_;
};

}  // namespace dynalm::audio
