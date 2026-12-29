#include "chat_template/chat_template.h"
#include "common/core.h"

namespace dynalm {
namespace {

bool contains(std::string_view s, std::string_view needle) { return s.find(needle) != std::string_view::npos; }

// Extracts the literal default system prompt some ChatML templates inject
// when the conversation has none, e.g.
//   '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud...<|im_end|>\n'
// The "\n" appears as a two-character escape inside the Jinja string.
std::string extract_chatml_default_system(std::string_view jinja) {
  for (std::string_view head : {"<|im_start|>system\\n", "<|im_start|>system\n"}) {
    size_t pos = 0;
    while ((pos = jinja.find(head, pos)) != std::string_view::npos) {
      const size_t start = pos + head.size();
      const size_t end = jinja.find("<|im_end|>", start);
      if (end == std::string_view::npos) break;
      const std::string_view body = jinja.substr(start, end - start);
      // A literal prompt contains no Jinja expressions or string breaks.
      if (!body.empty() && !contains(body, "{{") && !contains(body, "{%") && !contains(body, "'") &&
          !contains(body, "\"") && !contains(body, "+")) {
        std::string out;
        for (size_t i = 0; i < body.size(); ++i) {
          if (body[i] == '\\' && i + 1 < body.size() && body[i + 1] == 'n') {
            out += '\n';
            ++i;
          } else {
            out += body[i];
          }
        }
        return out;
      }
      pos = start;
    }
  }
  return {};
}

// Granite 3.x: the default system prompt is built from string literals,
//   set system_message = "Knowledge Cutoff Date: ... developed by IBM."
//   ... {%- else %}{%- set system_message = system_message + " You are a helpful AI assistant." %}
// (the no-tools, no-documents branch). The turn separator is whatever the
// template writes after <|end_of_text|> (a newline or a space, by release).
std::string literal_after(std::string_view j, std::string_view head) {
  const size_t p = j.find(head);
  if (p == std::string_view::npos) return {};
  const size_t start = p + head.size();
  const size_t end = j.find('"', start);
  return end == std::string_view::npos ? std::string() : std::string(j.substr(start, end - start));
}

ChatTemplate granite_template(std::string_view j) {
  std::string system = literal_after(j, "set system_message = \"");
  const std::string tail = literal_after(j, "{%- else %}{%- set system_message = system_message + \"");
  if (!system.empty()) system += tail;
  std::string sep = "\n";
  constexpr std::string_view kEnd = "<|end_of_text|>";
  if (const size_t p = j.find(kEnd); p != std::string_view::npos) {
    const size_t q = j.find('\'', p + kEnd.size());
    if (q != std::string_view::npos && q - (p + kEnd.size()) <= 2) {
      sep = std::string(j.substr(p + kEnd.size(), q - p - kEnd.size()));
      if (sep == "\\n") sep = "\n";
    }
  }
  return ChatTemplate(ChatFormat::kGranite, std::move(system), std::move(sep));
}

// DeepSeek-Coder injects a literal system prompt when none is given:
//   {{'You are an AI programming assistant, ... refuse to answer\n'}}
std::string deepseek_coder_default_system(std::string_view j) {
  constexpr std::string_view kHead = "You are an AI programming assistant";
  const size_t p = j.find(kHead);
  if (p == std::string_view::npos) return {};
  const size_t q = j.find('\'', p);
  if (q == std::string_view::npos) return {};
  std::string out;
  const std::string_view body = j.substr(p, q - p);
  for (size_t i = 0; i < body.size(); ++i) {
    if (body[i] == '\\' && i + 1 < body.size() && body[i + 1] == 'n') {
      out += '\n';
      ++i;
    } else {
      out += body[i];
    }
  }
  return out;
}

constexpr std::string_view kDeepSeekCoderSystem =
    "You are an AI programming assistant, utilizing the Deepseek Coder model, developed by Deepseek Company, and you "
    "only answer questions related to computer science. For politically sensitive questions, security and privacy "
    "issues, and other non-computer science questions, you will refuse to answer\n";

}  // namespace

std::string_view chat_format_name(ChatFormat f) {
  switch (f) {
    case ChatFormat::kChatMl: return "chatml";
    case ChatFormat::kLlama3: return "llama3";
    case ChatFormat::kLlama2: return "llama2";
    case ChatFormat::kMistral: return "mistral";
    case ChatFormat::kGemma: return "gemma";
    case ChatFormat::kPhi3: return "phi3";
    case ChatFormat::kPhi4: return "phi4";
    case ChatFormat::kDeepSeek2: return "deepseek2";
    case ChatFormat::kGranite: return "granite";
    case ChatFormat::kDeepSeekCoder: return "deepseek-coder";
    case ChatFormat::kDeepSeekChat: return "deepseek-chat";
    case ChatFormat::kGraniteCode: return "granite-code";
    case ChatFormat::kQwen4: return "qwen4";
    case ChatFormat::kMistralV15: return "mistral-v15";
    case ChatFormat::kGemma4: return "gemma4";
  }
  return "?";
}

Result<ChatFormat> parse_chat_format(std::string_view name) {
  for (ChatFormat f : {ChatFormat::kChatMl, ChatFormat::kLlama3, ChatFormat::kLlama2, ChatFormat::kMistral,
                       ChatFormat::kGemma, ChatFormat::kPhi3, ChatFormat::kPhi4, ChatFormat::kDeepSeek2, ChatFormat::kGranite, ChatFormat::kDeepSeekCoder,
                       ChatFormat::kDeepSeekChat, ChatFormat::kGraniteCode, ChatFormat::kQwen4, ChatFormat::kGemma4,
                       ChatFormat::kMistralV15}) {
    if (chat_format_name(f) == name) return f;
  }
  return InvalidArgument("unknown chat template '" + std::string(name) + "'");
}

Result<ChatTemplate> ChatTemplate::from_jinja(std::string_view j) {
  if (j.empty()) return Unsupported("model has no chat template");
  // Qwen4: its own system turn first (the reasoning effort), then ChatML.
  if (contains(j, "<|im_start|>") && contains(j, "'Reasoning effort is set to '")) return ChatTemplate(ChatFormat::kQwen4);
  if (contains(j, "<|im_start|>")) return ChatTemplate(ChatFormat::kChatMl, extract_chatml_default_system(j));
  if (contains(j, "<|start_header_id|>")) return ChatTemplate(ChatFormat::kLlama3);
  if (contains(j, "<|start_of_role|>")) return granite_template(j);
  if (contains(j, "<start_of_turn>")) return ChatTemplate(ChatFormat::kGemma);
  if (contains(j, "<|turn>") && contains(j, "<turn|>")) return ChatTemplate(ChatFormat::kGemma4);
  if (contains(j, "<|user|>") && contains(j, "<|end|>")) return ChatTemplate(ChatFormat::kPhi3);
  // Phi-4-mini builds the tag from the role: '<|' + message['role'] + '|>'.
  if (contains(j, "'<|' + message['role'] + '|>'") && contains(j, "<|end|>") && contains(j, "<|assistant|>")) {
    return ChatTemplate(ChatFormat::kPhi4);
  }
  if (contains(j, "<｜User｜>")) return ChatTemplate(ChatFormat::kDeepSeek2);
  if (contains(j, "<<SYS>>")) return ChatTemplate(ChatFormat::kLlama2);
  // mistral_common tokenizer v15 (NemoChonk): system and settings blocks, [THINK] reasoning.
  if (contains(j, "[MODEL_SETTINGS]") && contains(j, "[SYSTEM_PROMPT]") && contains(j, "[THINK]")) {
    return ChatTemplate(ChatFormat::kMistralV15);
  }
  if (contains(j, "[INST]")) return ChatTemplate(ChatFormat::kMistral);
  if (contains(j, "'User: ' + message['content']") && contains(j, "'Assistant:'")) {
    return ChatTemplate(ChatFormat::kDeepSeekChat);
  }
  // Granite Code instruct: 'Question:\n' / 'Answer:\n' turns, 'System:\n' for a system prompt.
  if (contains(j, "'Question:") && contains(j, "'Answer:")) return ChatTemplate(ChatFormat::kGraniteCode);
  if (contains(j, "### Instruction:") && contains(j, "### Response:")) {
    return ChatTemplate(ChatFormat::kDeepSeekCoder, deepseek_coder_default_system(j));
  }
  return Unsupported("unrecognized chat template; pass an explicit format");
}

Result<ChatTemplate> ChatTemplate::from_model_name(std::span<const std::string_view> names) {
  std::string n;
  for (std::string_view s : names) {
    for (char c : s) n += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    n += ' ';
  }
  // Only instruction-tuned names: a base model has no chat format.
  const bool tuned = contains(n, "chat") || contains(n, "instruct");
  if (!tuned) return Unsupported("model has no chat template");
  if (contains(n, "llama-2") || contains(n, "llama2") || contains(n, "llama v2") || contains(n, "llama 2")) {
    return ChatTemplate(ChatFormat::kLlama2);
  }
  if (contains(n, "mistral") || contains(n, "mixtral")) return ChatTemplate(ChatFormat::kMistral);
  if (contains(n, "deepseek-coder") || contains(n, "deepseek coder")) {
    return ChatTemplate(ChatFormat::kDeepSeekCoder, std::string(kDeepSeekCoderSystem));
  }
  return Unsupported("model has no chat template");
}

Result<std::string> ChatTemplate::apply(std::span<const ChatMessage> msgs, bool gen) const {
  for (const ChatMessage& m : msgs) {
    if (m.role != "system" && m.role != "user" && m.role != "assistant") {
      return InvalidArgument("unsupported chat role '" + m.role + "'");
    }
  }
  std::string out;
  const bool has_system = !msgs.empty() && msgs.front().role == "system";

  switch (format_) {
    case ChatFormat::kChatMl:
      if (!has_system && !default_system_.empty()) {
        out += "<|im_start|>system\n" + default_system_ + "<|im_end|>\n";
      }
      for (const ChatMessage& m : msgs) out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
      if (gen) out += "<|im_start|>assistant\n";
      break;

    case ChatFormat::kQwen4:
      // As the template with its defaults (no enable_thinking, no tools): reasoning effort high, an
      // assistant turn of history as an empty think block and its trimmed content, the reply opening <think>.
      out += "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n";
      for (const ChatMessage& m : msgs) {
        if (m.role == "assistant") {
          const size_t b = m.content.find_first_not_of(" \t\r\n"), e = m.content.find_last_not_of(" \t\r\n");
          const std::string body = b == std::string::npos ? std::string() : m.content.substr(b, e - b + 1);
          out += "<|im_start|>assistant\n<think></think>" + body + "<|im_end|>\n";
        } else {
          out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
      }
      if (gen) out += "<|im_start|>assistant\n<think>";
      break;

    case ChatFormat::kLlama3:
      for (const ChatMessage& m : msgs) {
        out += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
      }
      if (gen) out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
      break;

    case ChatFormat::kPhi3:
      for (const ChatMessage& m : msgs) out += "<|" + m.role + "|>\n" + m.content + "<|end|>\n";
      if (gen) out += "<|assistant|>\n";
      break;

    case ChatFormat::kPhi4:
      for (const ChatMessage& m : msgs) out += "<|" + m.role + "|>" + m.content + "<|end|>";
      if (gen) out += "<|assistant|>";
      break;

    case ChatFormat::kGemma: {
      // No system role: prepend it to the first user turn.
      std::string pending_system = has_system ? msgs.front().content + "\n\n" : "";
      for (size_t i = has_system ? 1 : 0; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        const std::string role = m.role == "assistant" ? "model" : "user";
        out += "<start_of_turn>" + role + "\n";
        if (role == "user") {
          out += pending_system;
          pending_system.clear();
        }
        out += m.content + "<end_of_turn>\n";
      }
      if (gen) out += "<start_of_turn>model\n";
      break;
    }

    case ChatFormat::kGemma4: {
      // The template's no-tools, no-thinking path: a system turn when the
      // first message is one; content trimmed (as its Jinja `| trim`).
      auto trim = [](const std::string& s) {
        const size_t b = s.find_first_not_of(" \t\n\r"), e = s.find_last_not_of(" \t\n\r");
        return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
      };
      for (size_t i = 0; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        const std::string role = m.role == "assistant" ? "model" : m.role;
        out += "<|turn>" + role + "\n" + trim(m.content) + "<turn|>\n";
      }
      if (gen) out += "<|turn>model\n";
      break;
    }

    case ChatFormat::kLlama2:
    case ChatFormat::kMistral: {
      const bool llama2 = format_ == ChatFormat::kLlama2;
      std::string system = has_system ? msgs.front().content : "";
      for (size_t i = has_system ? 1 : 0; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        if (m.role == "user") {
          out += "[INST] ";
          if (!system.empty()) {
            out += llama2 ? "<<SYS>>\n" + system + "\n<</SYS>>\n\n" : system + "\n\n";
            system.clear();
          }
          out += m.content + " [/INST]";
        } else if (m.role == "assistant") {
          out += " " + m.content + "</s>";
        }
      }
      (void)gen;  // the model continues directly after [/INST]
      break;
    }

    case ChatFormat::kMistralV15: {
      // As the model's template with its defaults (text turns, no tools, reasoning_effort
      // high): system turns in place; the model settings before the first user turn; a run of
      // turns of one role in one [INST]...[/INST] or one assistant block, the texts joined by a
      // blank line; an assistant run's last text without trailing spaces, then </s>. History
      // carries no reasoning (the template drops it when absent). The reply follows [/INST].
      bool first_user = true, text = false;
      size_t strip = msgs.size();
      for (size_t i = 0; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        const bool first = i == 0 || msgs[i - 1].role != m.role;
        const bool last = i + 1 == msgs.size() || msgs[i + 1].role != m.role;
        if (first || m.role == "system") text = false;
        if (first && m.role == "assistant") {
          strip = msgs.size();
          for (size_t j = i; j < msgs.size() && msgs[j].role == "assistant"; ++j) {
            if (!msgs[j].content.empty()) strip = j;
          }
        }
        std::string body = m.content;
        if (i == strip) body.erase(body.find_last_not_of(' ') + 1);
        auto add = [&] {
          if (m.content.empty()) return;
          out += (text ? "\n\n" : "") + body;
          text = true;
        };
        if (m.role == "system") {
          out += "[SYSTEM_PROMPT]";
          add();
          out += "[/SYSTEM_PROMPT]";
        } else if (m.role == "user") {
          if (first_user) out += "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]";
          first_user = false;
          if (first) out += "[INST]";
          add();
          if (last) out += "[/INST]";
        } else {
          add();
          if (last) out += "</s>";
        }
      }
      (void)gen;  // the model continues directly after [/INST]
      break;
    }

    case ChatFormat::kGranite: {
      const std::string& system = has_system ? msgs.front().content : default_system_;
      if (!system.empty()) out += "<|start_of_role|>system<|end_of_role|>" + system + "<|end_of_text|>" + separator_;
      for (size_t i = has_system ? 1 : 0; i < msgs.size(); ++i) {
        out += "<|start_of_role|>" + msgs[i].role + "<|end_of_role|>" + msgs[i].content + "<|end_of_text|>" + separator_;
      }
      if (gen) out += "<|start_of_role|>assistant<|end_of_role|>";
      break;
    }

    case ChatFormat::kDeepSeekCoder:
      // As the template: a given system prompt verbatim, else the default
      // (which ends in a newline); no system turn markers.
      out += has_system ? msgs.front().content : default_system_;
      for (size_t i = has_system ? 1 : 0; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        if (m.role == "user") {
          out += "### Instruction:\n" + m.content + "\n";
        } else {
          out += "### Response:\n" + m.content + "\n<|EOT|>\n";
        }
      }
      if (gen) out += "### Response:";
      break;

    case ChatFormat::kDeepSeekChat:
      // As the template (and llama.cpp's deepseek2 format): turns in order,
      // a system message as plain text.
      for (const ChatMessage& m : msgs) {
        if (m.role == "user") {
          out += "User: " + m.content + "\n\n";
        } else if (m.role == "assistant") {
          out += "Assistant: " + m.content + "<｜end▁of▁sentence｜>";
        } else {
          out += m.content + "\n\n";
        }
      }
      if (gen) out += "Assistant:";
      break;

    case ChatFormat::kGraniteCode:
      // As transformers renders the template (trim_blocks: the newlines after
      // the block tags are dropped).
      for (const ChatMessage& m : msgs) {
        out += (m.role == "user" ? "Question:\n" : m.role == "system" ? "System:\n" : "Answer:\n") + m.content + "\n\n";
      }
      if (gen) out += "Answer:\n";
      break;

    case ChatFormat::kDeepSeek2:
      if (has_system) out += msgs.front().content;
      for (size_t i = has_system ? 1 : 0; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        if (m.role == "user") {
          out += "<｜User｜>" + m.content;
        } else {
          out += "<｜Assistant｜>" + m.content + "<｜end▁of▁sentence｜>";
        }
      }
      if (gen) out += "<｜Assistant｜>";
      break;
  }
  return out;
}

std::string_view reply_opening(std::string_view prompt) {
  for (std::string_view open : {std::string_view("<think>\n"), std::string_view("<think>")}) {
    if (prompt.ends_with(open)) return open;
  }
  return {};
}

}  // namespace dynalm
