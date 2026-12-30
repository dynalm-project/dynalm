#pragma once

// Reasoning models (Qwen3, Qwen4, DeepSeek-R1) start a reply with their
// thinking in "<think>...</think>" (NemoChonk: "[THINK]...[/THINK]"), then the answer. Qwen4's prompt opens the
// think block itself; the engine puts that "<think>" back in front of the
// reply (GenerateParams::reply_prefix), so every reply has the same shape.
//
// ReasoningSplitter splits a streamed reply into the thinking and the answer
// (the OpenAI API's reasoning_content and content). The thinking is trimmed,
// and so is the whitespace between "</think>" and the answer. A reply that
// does not start with "<think>" is all answer. Text is held back only while
// it could still be a tag or trailing whitespace, so both parts stream live.
//
// ThinkDisplay formats a streamed reply for a terminal: the thinking between
// "<think>" and "</think>" lines, a blank line, then the answer. An empty
// think block (Qwen3 "/no_think", Qwen4 reasoning off) is not shown.

#include <string>
#include <string_view>
#include <utility>
#include "common/core.h"

namespace dynalm {

class ReasoningSplitter {
 public:
  struct Delta {
    std::string reasoning;
    std::string content;
  };

  Delta feed(std::string_view text) {
    held_ += text;
    Delta d;
    for (;;) {
      switch (state_) {
        case kStart: {
          const size_t b = held_.find_first_not_of(kSpace);
          if (b == std::string::npos) return d;  // only whitespace so far
          const std::string_view rest = std::string_view(held_).substr(b);
          bool may_open = false;
          for (const auto& [open, close] : kTags) {
            if (rest.size() < open.size() && open.starts_with(rest)) may_open = true;  // may still become a tag
            if (rest.starts_with(open)) {
              held_.erase(0, b + open.size());
              close_ = close;
              state_ = kThink;
              break;
            }
          }
          if (state_ == kThink) break;
          if (may_open) return d;
          state_ = kContent;
          break;
        }
        case kThink: {
          if (!started_) {  // the thinking starts at its first non-blank character
            const size_t b = held_.find_first_not_of(kSpace);
            held_.erase(0, b == std::string::npos ? held_.size() : b);
            if (held_.empty()) return d;
            started_ = true;
          }
          const size_t end = held_.find(close_);
          if (end != std::string::npos) {
            d.reasoning += rtrim(std::string_view(held_).substr(0, end));
            held_.erase(0, end + close_.size());
            state_ = kAfterThink;
            break;
          }
          // Hold a possible start of the closing tag and the whitespace before it.
          size_t keep = 0;
          for (size_t k = std::min(held_.size(), close_.size() - 1); k > 0; --k) {
            if (close_.starts_with(std::string_view(held_).substr(held_.size() - k))) {
              keep = k;
              break;
            }
          }
          const std::string_view body = rtrim(std::string_view(held_).substr(0, held_.size() - keep));
          d.reasoning += body;
          held_.erase(0, body.size());
          return d;
        }
        case kAfterThink: {
          const size_t b = held_.find_first_not_of(kSpace);
          if (b == std::string::npos) {
            held_.clear();
            return d;
          }
          held_.erase(0, b);
          state_ = kContent;
          break;
        }
        case kContent:
          d.content += held_;
          held_.clear();
          return d;
      }
    }
  }

  // End of the reply: whatever is still held back.
  Delta finish() {
    Delta d;
    if (state_ == kStart || state_ == kContent) d.content = std::move(held_);
    if (state_ == kThink) d.reasoning = rtrim(held_);
    held_.clear();
    return d;
  }

 private:
  static constexpr std::pair<std::string_view, std::string_view> kTags[] = {{"<think>", "</think>"},
                                                                             {"[THINK]", "[/THINK]"}};
  static constexpr const char* kSpace = " \t\r\n";
  static std::string_view rtrim(std::string_view s) {
    const size_t e = s.find_last_not_of(kSpace);
    return e == std::string_view::npos ? std::string_view() : s.substr(0, e + 1);
  }

  enum State { kStart, kThink, kAfterThink, kContent };
  State state_ = kStart;
  std::string_view close_ = kTags[0].second;
  bool started_ = false;
  std::string held_;
};

class ThinkDisplay {
 public:
  // Returns the text to print now.
  std::string feed(std::string_view text) { return show(split_.feed(text)); }
  // End of the reply: the rest, closing an open think block.
  std::string finish() {
    std::string out = show(split_.finish());
    if (thinking_) out += "\n</think>";
    thinking_ = false;
    return out;
  }

 private:
  std::string show(const ReasoningSplitter::Delta& d) {
    std::string out;
    if (!d.reasoning.empty()) {
      if (!thought_) out += "<think>\n";
      thinking_ = thought_ = true;
      out += d.reasoning;
    }
    if (!d.content.empty()) {
      if (thinking_) out += "\n</think>\n\n";
      thinking_ = false;
      out += d.content;
    }
    return out;
  }

  ReasoningSplitter split_;
  bool thinking_ = false;  // inside a shown think block
  bool thought_ = false;   // a think block was shown
};

}  // namespace dynalm
