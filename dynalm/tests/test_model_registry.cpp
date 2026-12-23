// Model name registry (registry/model_registry.h): every name resolves to its
// own entry, names and file names are unique (also without case, for
// case-insensitive file systems), URLs are Hugging Face GGUF download links,
// aliases point at real entries, and earlier file spellings are recognized.

#include <cstdio>
#include <set>
#include <string>

#include "registry/model_registry.h"

using namespace dynalm;

namespace {

int failures = 0;
int checks = 0;

void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}

std::string lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
  return out;
}

}  // namespace

int main() {
  std::set<std::string> names;
  std::set<std::string> files;
  const std::string hf = "https://huggingface.co/";
  for (const RegistryEntry& e : registry_entries()) {
    const std::string n(e.name);
    check(names.insert(n).second, "duplicate name " + n);
    check(n == lower(n), "name not lower case: " + n);
    check(n.find(':') != std::string::npos && is_model_name(n), "not a family:size name: " + n);
    check(files.insert(lower(e.file())).second, "duplicate file (ignoring case) " + std::string(e.file()));
    check(e.url.starts_with(hf) && e.url.find("/resolve/main/") != std::string_view::npos,
          "not a Hugging Face download link: " + n);
    check(lower(e.file()).ends_with(".gguf"), "not a GGUF file: " + n);
    check(!e.quant.empty() && !e.arch.empty() && !e.note.empty() && e.size_bytes > 0, "missing field: " + n);
    check(find_registry_entry(n) == &e, "name does not resolve to itself: " + n);
    check(find_registry_entry(n + ":latest") == &e, ":latest suffix: " + n);
    check(registry_entry_for_file(e.file()) == &e, "file does not name its entry: " + n);
  }
  check(names.size() >= 116, "expected at least 116 names, got " + std::to_string(names.size()));

  // Case-insensitive lookup, aliases and family defaults.
  check(find_registry_entry("Qwen3:4B") == find_registry_entry("qwen3:4b"), "case-insensitive name");
  for (const char* a : {"qwen3", "qwen:4b", "qwen2.5", "llama", "llama:1b", "llama:3b", "llama3.2", "gemma",
                        "gemma:270m", "gemma:1b", "gemma3", "smollm2", "granite3.1-moe", "phi3.5", "phi"}) {
    check(find_registry_entry(a) != nullptr, std::string("alias without an entry: ") + a);
  }
  check(find_registry_entry("no-such-model:1b") == nullptr, "unknown name resolves");

  // Files downloaded before the December 2026 names keep their name.
  check(registry_entry_for_file("qwen2.5-1.5b-instruct-q4_k_m.gguf") == find_registry_entry("qwen2.5:1.5b"),
        "earlier spelling of qwen2.5:1.5b");
  check(registry_entry_for_file("Qwen3-0.6B-Q8_0.gguf") == find_registry_entry("qwen3:0.6b-q8_0"),
        "8-bit qwen3:0.6b as qwen3:0.6b-q8_0");
  check(registry_entry_for_file("not-a-model.gguf") == nullptr, "unknown file named");

  if (failures != 0) {
    std::fprintf(stderr, "%d of %d checks failed\n", failures, checks);
    return 1;
  }
  std::printf("all model registry tests passed (%d checks)\n", checks);
  return 0;
}
