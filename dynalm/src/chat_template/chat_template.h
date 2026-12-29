#pragma once

// Chat templates: turn a message list into the prompt text a model expects.
//
// Model files carry a Jinja template. Instead of embedding a Jinja engine,
// the family is detected from signature strings in the template source and
// rendered natively (the approach llama.cpp used for years). Rendered text
// contains control-token text ("<|im_start|>") and must be tokenized with
// parse_special = true. BOS is never rendered; the tokenizer adds it.
//
// Future: a Jinja subset interpreter for templates no family matches.

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "dynacore/base/status.h"
#include "common/core.h"

namespace dynalm {

// Where an image goes in message content (llama.cpp's default media marker).
inline constexpr std::string_view kMediaMarker = "<__media__>";
// Where an audio clip goes in message content.
inline constexpr std::string_view kAudioMarker = "<__audio__>";

struct ChatMessage {
  std::string role;  // "system" | "user" | "assistant"
  std::string content;
  // Encoded images (PNG, JPEG, ...), one per kMediaMarker in `content`, in order.
  std::vector<std::string> images;
  // WAV files, one per kAudioMarker in `content`, in order.
  std::vector<std::string> audio;
};

enum class ChatFormat {
  kChatMl,     // <|im_start|>role\n...<|im_end|>   (Qwen, SmolLM, Yi, ...)
  kLlama3,     // <|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>
  kLlama2,     // [INST] <<SYS>>...<</SYS>> ... [/INST]
  kMistral,    // [INST] ... [/INST] (system prepended to first user turn)
  kGemma,      // <start_of_turn>user\n...<end_of_turn>  (role "model")
  kPhi3,       // <|user|>\n...<|end|>
  kPhi4,       // <|user|>...<|end|>  (Phi-4-mini: no newlines)
  kDeepSeek2,  // <｜User｜>...<｜Assistant｜> (DeepSeek-V2/V3/R1)
  kGranite,    // <|start_of_role|>role<|end_of_role|>...<|end_of_text|>  (IBM Granite 3.x)
  kDeepSeekCoder,  // ### Instruction:\n...\n### Response:\n...<|EOT|>  (DeepSeek-Coder 1.x)
  kDeepSeekChat,   // User: ...\n\nAssistant: ...<｜end▁of▁sentence｜>  (DeepSeek-V2 / V2-Lite Chat)
  kGraniteCode,    // Question:\n...\n\nAnswer:\n...  (IBM Granite Code instruct)
  kQwen4,          // ChatML after a "Reasoning effort is set to high." system turn; <think> blocks (Qwen4)
  kMistralV15,     // [SYSTEM_PROMPT]...[/SYSTEM_PROMPT][MODEL_SETTINGS]...[INST]...[/INST]...</s>;
                   // [THINK] blocks (mistral_common tokenizer v15: NemoChonk)
  kGemma4,         // <|turn>role\n...<turn|>\n, assistant as "model", trimmed content (Gemma 4, no thinking)
};

std::string_view chat_format_name(ChatFormat f);
Result<ChatFormat> parse_chat_format(std::string_view name);

class ChatTemplate {
 public:
  // Detects the format from a Jinja template source. Unrecognized templates
  // are kUnsupported; callers may fall back to an explicit format.
  static Result<ChatTemplate> from_jinja(std::string_view jinja);
  // For a model file without a template (older GGUF conversions): the format
  // its name implies ("llama-2-7b-chat", "Mistral-7B-Instruct",
  // "deepseek-coder-1.3b-instruct"), else kUnsupported. `names`: the model's
  // general.name and file name.
  static Result<ChatTemplate> from_model_name(std::span<const std::string_view> names);
  explicit ChatTemplate(ChatFormat format, std::string default_system = {}, std::string turn_separator = "\n")
      : format_(format), default_system_(std::move(default_system)), separator_(std::move(turn_separator)) {}

  ChatFormat format() const { return format_; }
  const std::string& default_system() const { return default_system_; }

  // Renders the conversation. With `add_generation_prompt`, ends with the
  // assistant header so the model continues as the assistant.
  Result<std::string> apply(std::span<const ChatMessage> messages, bool add_generation_prompt) const;

 private:
  ChatFormat format_;
  std::string default_system_;  // used by templates that inject one when absent
  std::string separator_;       // text after each end-of-turn token (Granite: as in the template)
};

// The part of the reply a rendered prompt has already opened: "<think>" when
// the generation prompt ends inside an open think block (Qwen4 starts the
// reply with "<think>"), else empty. The engine puts it in front of the
// generated text, so the reply reads like a Qwen3 reply: "<think>...</think>answer".
std::string_view reply_opening(std::string_view prompt);

}  // namespace dynalm
