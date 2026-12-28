#pragma once

// Other quantizations of a registry model (issue #79, step 1).
//
// A registry name points at one file (usually Q4_K_M) in a Hugging Face
// repository that holds many quantizations of the same model. These helpers
// read that repository's file list (the Hugging Face tree API), find the
// file(s) for another quantization, and name the result:
//
//   dynalm pull qwen3:8b --quant q8_0     the Q8_0 file from qwen3:8b's repository
//   dynalm pull qwen3:8b-q8_0             the same, as a tag
//
// File names vary between uploaders (Model-Q8_0.gguf, Model.Q8_0.gguf,
// model-q8_0.gguf, Model.i1-Q3_K_M.gguf, UD-Q4_K_XL, and llama.cpp split files
// Q8_0/Model-Q8_0-00001-of-00002.gguf), so the quantization is read from the
// name by token, not by an exact pattern. Nothing here touches the network:
// the caller fetches the listing (cli/pull.cpp), which keeps this testable.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/core.h"
#include "dynacore/base/status.h"
#include "registry/model_registry.h"

namespace dynalm {

// One file in a Hugging Face repository listing.
struct HfRepoFile {
  std::string path;    // path in the repository, e.g. "Q8_0/Model-Q8_0-00001-of-00002.gguf"
  int64_t size = 0;    // bytes
  std::string sha256;  // the LFS object id (the file's SHA-256); empty for non-LFS files
};

// The file(s) of one quantization: one file, or every part of a split file in order.
struct QuantFiles {
  std::string quant;               // normalized, e.g. "Q8_0", "UD-Q4_K_XL", "BF16"
  std::string stem;                // the file name with the quantization and split suffix removed
  std::vector<HfRepoFile> parts;   // a single file, or parts 1..N
  int64_t size() const {
    int64_t s = 0;
    for (const HfRepoFile& p : parts) s += p.size;
    return s;
  }
};

// "owner/repo" and the revision of a https://huggingface.co/<owner>/<repo>/resolve/<rev>/... link.
bool hf_repo_of_url(std::string_view url, std::string& repo, std::string& revision);

// The tree API URL that lists every file of a repository at a revision.
std::string hf_tree_api_url(std::string_view repo, std::string_view revision);

// The download link of `path` in `repo` at `revision`.
std::string hf_resolve_url(std::string_view repo, std::string_view revision, std::string_view path);

// Parses one page of the tree API (a JSON array). Directories are skipped.
Result<std::vector<HfRepoFile>> parse_hf_tree(std::string_view json_text);

// The `rel="next"` URL of an HTTP Link header in `headers` ("" if none):
// the tree API pages long listings.
std::string hf_next_page_url(std::string_view headers);

// Upper case, '-' and '.' kept: "q8_0" -> "Q8_0", "ud-q4_k_xl" -> "UD-Q4_K_XL".
std::string normalize_quant(std::string_view q);

// The quantization a GGUF file name carries ("" if none can be read), e.g.
// "Qwen_Qwen3-8B-Q8_0.gguf" -> "Q8_0", "Model.i1-Q3_K_M.gguf" -> "Q3_K_M",
// "Model-UD-Q4_K_XL-00001-of-00002.gguf" -> "UD-Q4_K_XL", "model-bf16.gguf" -> "BF16".
std::string quant_of_file(std::string_view file_name);

// The file name with its quantization and split suffix removed, lower case,
// e.g. "Qwen_Qwen3-8B-Q8_0.gguf" -> "qwen_qwen3-8b-{q}". Files of one model in one
// repository share it; it is how a downloaded file is found again offline.
std::string quant_stem(std::string_view file_name);

// Groups the GGUF files of a listing by quantization (split parts joined,
// projector and imatrix files skipped), sorted by quantization name. An
// incomplete split file (a part missing) is left out.
std::vector<QuantFiles> group_quants(const std::vector<HfRepoFile>& files);

// The files for `quant` (any spelling; see normalize_quant). When the
// repository holds the quantization for several variants of the model, the
// one whose stem matches `prefer_file` (the registry file) wins. NotFound
// lists the quantizations the repository has.
Result<QuantFiles> pick_quant(const std::vector<HfRepoFile>& files, std::string_view quant,
                              std::string_view prefer_file);

// Comma-separated list of the quantizations in a listing, for messages.
std::string list_quants(const std::vector<QuantFiles>& groups);

// A name that asks for another quantization of a registry model.
struct QuantRef {
  const RegistryEntry* entry = nullptr;  // the registry model
  std::string quant;                     // normalized
  std::string name() const;              // the tag: "qwen3:8b-q8_0"
};

// "qwen3:8b-q8_0" -> {qwen3:8b, Q8_0}: a registry name or alias, '-', a
// quantization. std::nullopt when `name` is itself a registry name (those
// win, e.g. the measured "...-q8_0" names) or has no such form.
std::optional<QuantRef> parse_quant_ref(std::string_view name);

// The tag for a registry name or alias plus a quantization ("qwen3", "q8_0" ->
// "qwen3:8b-q8_0"); InvalidArgument when `name` is not a registry name or the
// quantization is not one (e.g. "8bit").
Result<std::string> quant_ref_name(std::string_view name, std::string_view quant);

// The first (or only) file of a downloaded quantization in the model
// directories, found offline by stem and quantization; "" if not downloaded.
std::string find_downloaded_quant(const QuantRef& ref);

// The tag of a downloaded file that is another quantization of a registry
// model ("Qwen_Qwen3-8B-Q8_0.gguf" -> "qwen3:8b-q8_0"), "" if none.
std::string quant_ref_for_file(std::string_view file_name);

}  // namespace dynalm
