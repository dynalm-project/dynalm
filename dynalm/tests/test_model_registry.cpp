// Model name registry (registry/model_registry.h): every name resolves to its
// own entry, names and file names are unique (also without case, for
// case-insensitive file systems), URLs are Hugging Face GGUF download links,
// aliases point at real entries, and earlier file spellings are recognized.
// Other quantizations (registry/hf_quants.h): file-name parsing across
// uploaders, split files, the tree API listing (a saved sample, no network)
// and the qwen3:8b-q8_0 tag form.

#include <cstdio>
#include <initializer_list>
#include <set>
#include <string>

#include "registry/hf_quants.h"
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
                        "gemma:270m", "gemma:1b", "gemma3", "smollm2", "granite3.1-moe", "phi3.5", "phi",
                        "all-minilm", "bge-m3", "qwen3-embedding", "qwen3-reranker"}) {
    check(find_registry_entry(a) != nullptr, std::string("alias without an entry: ") + a);
  }
  check(find_registry_entry("no-such-model:1b") == nullptr, "unknown name resolves");

  // Files downloaded before the December 2026 names keep their name.
  check(registry_entry_for_file("qwen2.5-1.5b-instruct-q4_k_m.gguf") == find_registry_entry("qwen2.5:1.5b"),
        "earlier spelling of qwen2.5:1.5b");
  check(registry_entry_for_file("Qwen3-0.6B-Q8_0.gguf") == find_registry_entry("qwen3:0.6b-q8_0"),
        "8-bit qwen3:0.6b as qwen3:0.6b-q8_0");
  check(registry_entry_for_file("not-a-model.gguf") == nullptr, "unknown file named");

  // --- Other quantizations (issue #79) ---
  struct QCase { const char* file; const char* quant; };
  for (const QCase& c : std::initializer_list<QCase>{
           {"Qwen_Qwen3-8B-Q8_0.gguf", "Q8_0"},
           {"Qwen3-8B-Q4_K_M.gguf", "Q4_K_M"},
           {"qwen2.5-0.5b-instruct-q4_k_m.gguf", "Q4_K_M"},
           {"CodeLlama-13b-Instruct-hf.Q5_K_M.gguf", "Q5_K_M"},
           {"Bespoke-Stratos-7B.i1-Q3_K_M.gguf", "Q3_K_M"},
           {"Qwen3-8B-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"},
           {"Q8_0/Llama-3.3-70B-Instruct-Q8_0-00001-of-00002.gguf", "Q8_0"},
           {"Qwen_Qwen3-8B-bf16.gguf", "BF16"},
           {"model-fp16.gguf", "F16"},
           {"Qwen_Qwen3-8B-IQ3_XXS.gguf", "IQ3_XXS"},
           {"gpt-oss-20b-MXFP4.gguf", "MXFP4"},
           {"Llama-3.2-1B-Instruct.gguf", ""},
       }) {
    check(quant_of_file(c.file) == c.quant, std::string("quant of ") + c.file + ": got '" + quant_of_file(c.file) + "'");
  }
  check(quant_stem("Qwen_Qwen3-8B-Q8_0.gguf") == quant_stem("Qwen_Qwen3-8B-Q4_K_M.gguf"), "stems of one model match");
  check(quant_stem("Q8_0/M-Q8_0-00001-of-00002.gguf") == quant_stem("M-Q4_K_M.gguf"), "split stem");
  check(quant_stem("Qwen3-8B-Q8_0.gguf") != quant_stem("Qwen_Qwen3-8B-Q8_0.gguf"), "different uploaders differ");
  check(normalize_quant("q5_k_m") == "Q5_K_M" && normalize_quant("ud-q4_k_xl") == "UD-Q4_K_XL", "normalize");

  // A saved tree API page: flat files, a split file in a folder, an
  // incomplete split, a projector, an imatrix and a README.
  const char* tree = R"([
    {"type":"directory","oid":"x","size":0,"path":"Q8_0"},
    {"type":"file","oid":"a","size":3053,"path":".gitattributes"},
    {"type":"file","oid":"b","size":100,"lfs":{"oid":"AA11","size":5000,"pointerSize":135},"path":"Model-7B-Q4_K_M.gguf"},
    {"type":"file","oid":"c","size":100,"lfs":{"oid":"bb22","size":7000,"pointerSize":135},"path":"Model-7B-Q5_K_M.gguf"},
    {"type":"file","oid":"d","size":100,"lfs":{"oid":"cc33","size":6000,"pointerSize":135},"path":"Model-7B-Q3_K_M.gguf"},
    {"type":"file","oid":"e","size":100,"lfs":{"oid":"dd44","size":4000,"pointerSize":135},"path":"Q8_0/Model-7B-Q8_0-00002-of-00002.gguf"},
    {"type":"file","oid":"f","size":100,"lfs":{"oid":"ee55","size":5000,"pointerSize":135},"path":"Q8_0/Model-7B-Q8_0-00001-of-00002.gguf"},
    {"type":"file","oid":"g","size":100,"lfs":{"oid":"ff66","size":1000,"pointerSize":135},"path":"BF16/Model-7B-BF16-00001-of-00003.gguf"},
    {"type":"file","oid":"h","size":100,"lfs":{"oid":"0077","size":900,"pointerSize":135},"path":"mmproj-Model-7B-F16.gguf"},
    {"type":"file","oid":"i","size":100,"lfs":{"oid":"0088","size":10,"pointerSize":135},"path":"Model-7B.imatrix"},
    {"type":"file","oid":"j","size":100,"lfs":{"oid":"0099","size":5000,"pointerSize":135},"path":"Model-7B-abliterated-Q3_K_M.gguf"},
    {"type":"file","oid":"k","size":12,"path":"README.md"}
  ])";
  auto listing = parse_hf_tree(tree);
  check(listing.ok() && listing->size() == 11, "tree listing parsed (directories skipped)");
  if (listing.ok()) {
    check((*listing)[1].sha256 == "aa11" && (*listing)[1].size == 5000, "LFS oid (lower case) and size read");
    const auto groups = group_quants(*listing);
    check(list_quants(groups) == "Q3_K_M, Q4_K_M, Q5_K_M, Q8_0", "quant list: got " + list_quants(groups));
    auto q8 = pick_quant(*listing, "q8_0", "Model-7B-Q4_K_M.gguf");
    check(q8.ok() && q8->parts.size() == 2 && q8->parts[0].path == "Q8_0/Model-7B-Q8_0-00001-of-00002.gguf" &&
              q8->size() == 9000,
          "split Q8_0 picked in part order");
    auto q3 = pick_quant(*listing, "Q3_K_M", "Model-7B-Q4_K_M.gguf");
    check(q3.ok() && q3->parts.size() == 1 && q3->parts[0].path == "Model-7B-Q3_K_M.gguf" &&
              q3->parts[0].sha256 == "cc33",
          "Q3_K_M of the registry file's variant, not the abliterated one");
    auto q3any = pick_quant(*listing, "Q3_K_M", "Other-Q4_K_M.gguf");
    check(!q3any.ok(), "two Q3_K_M variants and no stem match: refused");
    auto missing = pick_quant(*listing, "Q6_K", "Model-7B-Q4_K_M.gguf");
    check(!missing.ok() && missing.status().code() == StatusCode::kNotFound &&
              missing.status().message().find("Q3_K_M, Q4_K_M, Q5_K_M, Q8_0") != std::string::npos,
          "missing quant lists the available ones");
    check(!pick_quant(*listing, "BF16", "Model-7B-Q4_K_M.gguf").ok(), "incomplete split file left out");
    check(!pick_quant(*listing, "8bit", "Model-7B-Q4_K_M.gguf").ok(), "not a quant name");
  }
  check(!parse_hf_tree(R"({"error":"Repository not found"})").ok(), "API error object refused");
  check(!parse_hf_tree("<html>").ok(), "not JSON refused");

  check(hf_next_page_url("HTTP/2 200\r\nlink: <https://huggingface.co/api/models/a/b/tree/main?cursor=xyz>; "
                         "rel=\"next\"\r\n\r\n") == "https://huggingface.co/api/models/a/b/tree/main?cursor=xyz",
        "next page from the Link header");
  check(hf_next_page_url("HTTP/2 200\r\ncontent-type: application/json\r\n") .empty(), "no next page");
  {
    std::string repo, rev;
    check(hf_repo_of_url("https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf", repo, rev) &&
              repo == "unsloth/Qwen3-8B-GGUF" && rev == "main",
          "repo of a registry link");
    check(!hf_repo_of_url("https://example.com/x.gguf", repo, rev), "not a Hugging Face link");
    check(hf_tree_api_url("a/b", "main") == "https://huggingface.co/api/models/a/b/tree/main?recursive=true",
          "tree API URL");
    check(hf_resolve_url("a/b", "main", "Q8_0/x.gguf") == "https://huggingface.co/a/b/resolve/main/Q8_0/x.gguf",
          "resolve URL");
  }

  // The tag form: <registry name>-<quant>. Registry names win.
  {
    auto t = parse_quant_ref("qwen3:8b-q8_0");
    check(t && t->entry == find_registry_entry("qwen3:8b") && t->quant == "Q8_0" && t->name() == "qwen3:8b-q8_0",
          "qwen3:8b-q8_0 is a tag");
    auto u = parse_quant_ref("Qwen3:8B-UD-Q4_K_XL");
    check(u && u->entry == find_registry_entry("qwen3:8b") && u->quant == "UD-Q4_K_XL", "UD tag, any case");
    check(!parse_quant_ref("qwen3:0.6b-q8_0"), "a registry -q8_0 name is not a tag");
    check(!parse_quant_ref("qwen3:8b"), "a plain name is not a tag");
    check(!parse_quant_ref("qwen3:8b-8bit"), "not a quant");
    check(!parse_quant_ref("no-such:1b-q8_0"), "unknown base");
    auto a = parse_quant_ref("qwen3-q5_k_m");
    check(a && a->entry == find_registry_entry("qwen3"), "alias base");
    check(quant_ref_name("qwen3:8b", "Q8_0").ok() && *quant_ref_name("qwen3:8b", "Q8_0") == "qwen3:8b-q8_0",
          "--quant builds the tag");
    check(*quant_ref_name("qwen3:0.6b", "q8_0") == "qwen3:0.6b-q8_0" &&
              find_registry_entry(*quant_ref_name("qwen3:0.6b", "q8_0")) != nullptr,
          "--quant q8_0 reaches the measured registry name");
    check(*quant_ref_name("qwen3:8b", "q4_k_m") == "qwen3:8b", "--quant of the registry quant is the name");
    check(!quant_ref_name("./x.gguf", "q8_0").ok() && !quant_ref_name("qwen3:8b", "eight").ok(), "--quant errors");
    // Resolves without the network; not downloaded in an empty store.
    auto r = resolve_model("qwen3:8b-q5_k_m");
    check(r.ok() && r->entry == find_registry_entry("qwen3:8b") && r->quant == "Q5_K_M", "tag resolves");
    check(quant_ref_for_file("Qwen3-8B-Q5_K_M.gguf") == "qwen3:8b-q5_k_m", "downloaded file named by its tag");
    check(quant_ref_for_file("Qwen3-8B-Q5_K_M-00002-of-00002.gguf").empty(), "later split parts unnamed");
  }

  if (failures != 0) {
    std::fprintf(stderr, "%d of %d checks failed\n", failures, checks);
    return 1;
  }
  std::printf("all model registry tests passed (%d checks)\n", checks);
  return 0;
}
