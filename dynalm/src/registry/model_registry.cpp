#include "registry/model_registry.h"

#include "config/config.h"
#include "registry/hf_quants.h"

#include <cstdlib>
#include <filesystem>
#include <iterator>
#include <string>
#include <utility>

namespace dynalm {
namespace {

namespace fs = std::filesystem;

constexpr int64_t kMB = 1000 * 1000;

// Every URL resolved (HTTP 200) when it was added. Sizes are approximate, for
// messages only. Supported architectures only (docs/dynalm.md). Plain names
// (family:size) are the files measured in the December 2026 CPU sweep
// (docs/perf/cpu-model-sweep-2026-12.md) or, from 10B up, the 6–16 GB sweep
// (docs/perf/cpu-model-sweep-2026-12-6-16gb.md), except gemma3:270m,
// gemma3:1b and gemma4:26b (checked against llama.cpp, not speed-swept:
// docs/perf/gemma4-moe-26b-2026-12.md); a -q8_0 suffix is the 8-bit file the name gave before. The embedding
// and reranker names (all-minilm, bge-m3, qwen3-embedding, qwen3-reranker) are not
// speed-benchmarked: their vectors and scores were checked against llama.cpp
// (docs/perf/embed-rerank-2026-12.md). Sorted by name.
constexpr RegistryEntry kEntries[] = {
    {"aceinstruct:1.5b", "qwen2", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/AceInstruct-1.5B-GGUF/resolve/main/"
     "AceInstruct-1.5B-Q4_K_M.gguf",
     1117 * kMB, "AceInstruct 1.5B"},
    {"acereason-nemotron:7b", "qwen2", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/AceReason-Nemotron-7B-GGUF/resolve/main/"
     "AceReason-Nemotron-7B-Q4_K_M.gguf",
     4683 * kMB, "AceReason Nemotron 7B"},
    {"acereason-nemotron:7b-1.1", "qwen2", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/AceReason-Nemotron-1.1-7B-GGUF/resolve/main/"
     "AceReason-Nemotron-1.1-7B-Q4_K_M.gguf",
     4683 * kMB, "AceReason Nemotron 1.1 7B"},
    {"all-minilm:22m", "bert", "Q8_0",
     "https://huggingface.co/second-state/All-MiniLM-L6-v2-Embedding-GGUF/resolve/main/"
     "all-MiniLM-L6-v2-Q8_0.gguf",
     25 * kMB, "all-MiniLM-L6-v2 (embeddings, 384 dims)"},
    {"bespoke-stratos:7b", "qwen2", "Q4_K_M",
     "https://huggingface.co/mradermacher/Bespoke-Stratos-7B-i1-GGUF/resolve/main/"
     "Bespoke-Stratos-7B.i1-Q4_K_M.gguf",
     4683 * kMB, "Bespoke Stratos 7B"},
    {"bge-m3:567m", "bert", "Q8_0",
     "https://huggingface.co/ggml-org/bge-m3-Q8_0-GGUF/resolve/main/bge-m3-q8_0.gguf",
     635 * kMB, "BGE-M3 (multilingual embeddings, 1024 dims)"},
    {"codegemma:2b-code", "gemma", "Q4_K_M",
     "https://huggingface.co/bartowski/codegemma-2b-GGUF/resolve/main/codegemma-2b-Q4_K_M.gguf",
     1630 * kMB, "CodeGemma 2B"},
    {"codegemma:7b", "gemma", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/codegemma-7b-it-GGUF/resolve/main/"
     "codegemma-7b-it-Q4_K_M.gguf",
     5330 * kMB, "CodeGemma 7B Instruct"},
    {"codegemma:7b-code", "gemma", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/codegemma-7b-GGUF/resolve/main/"
     "codegemma-7b-Q4_K_M.gguf",
     5330 * kMB, "CodeGemma 7B"},
    {"codellama:13b", "llama", "Q4_K_M",
     "https://huggingface.co/mradermacher/CodeLlama-13b-Instruct-hf-GGUF/resolve/main/"
     "CodeLlama-13b-Instruct-hf.Q4_K_M.gguf",
     7871 * kMB, "CodeLlama 13B Instruct"},
    {"codellama:7b", "llama", "Q4_K_M",
     "https://huggingface.co/QuantFactory/CodeLlama-7b-Instruct-hf-GGUF/resolve/main/"
     "CodeLlama-7b-Instruct-hf.Q4_K_M.gguf",
     4081 * kMB, "CodeLlama 7B Instruct"},
    {"cogito:8b", "llama", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/cogito-v1-preview-llama-8B-GGUF/resolve/main/"
     "cogito-v1-preview-llama-8B-Q4_K_M.gguf",
     4921 * kMB, "Cogito v1 preview llama 8B"},
    {"deephermes3:8b", "llama", "Q4_K_M",
     "https://huggingface.co/QuantFactory/DeepHermes-3-Llama-3-8B-Preview-GGUF/resolve/main/"
     "DeepHermes-3-Llama-3-8B-Preview.Q4_K_M.gguf",
     4921 * kMB, "DeepHermes 3 Llama 3 8B Preview"},
    {"deepscaler:1.5b", "qwen2", "Q4_K_M",
     "https://huggingface.co/QuantFactory/DeepScaleR-1.5B-Preview-GGUF/resolve/main/"
     "DeepScaleR-1.5B-Preview.Q4_K_M.gguf",
     1117 * kMB, "DeepScaleR 1.5B Preview"},
    {"deepseek-coder-v2:16b", "deepseek2", "Q4_K_M",
     "https://huggingface.co/bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF/resolve/main/"
     "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf",
     10362 * kMB, "DeepSeek Coder V2 Lite Instruct"},
    {"deepseek-coder:1.3b", "llama", "Q4_K_M",
     "https://huggingface.co/mradermacher/deepseek-coder-1.3b-instruct-i1-GGUF/resolve/main/"
     "deepseek-coder-1.3b-instruct.i1-Q4_K_M.gguf",
     873 * kMB, "DeepSeek coder 1.3B instruct"},
    {"deepseek-coder:6.7b", "llama", "Q4_K_M",
     "https://huggingface.co/QuantFactory/deepseek-coder-6.7b-instruct-GGUF/resolve/main/"
     "deepseek-coder-6.7b-instruct.Q4_K_M.gguf",
     4083 * kMB, "DeepSeek coder 6.7B instruct"},
    {"deepseek-llm:7b", "llama", "Q4_K_M",
     "https://huggingface.co/mradermacher/deepseek-llm-7b-chat-GGUF/resolve/main/"
     "deepseek-llm-7b-chat.Q4_K_M.gguf",
     4223 * kMB, "DeepSeek LLM 7B chat"},
    {"deepseek-r1:1.5b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/"
     "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
     1117 * kMB, "DeepSeek R1 Distill Qwen 1.5B"},
    {"deepseek-r1:14b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF/resolve/main/"
     "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
     8987 * kMB, "DeepSeek R1 Distill Qwen 14B"},
    {"deepseek-r1:7b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF/resolve/main/"
     "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
     4683 * kMB, "DeepSeek R1 Distill Qwen 7B"},
    {"deepseek-r1:8b", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF/resolve/main/"
     "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf",
     4921 * kMB, "DeepSeek R1 Distill Llama 8B"},
    {"deepseek-r1:8b-0528-qwen3", "qwen3", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/DeepSeek-R1-0528-Qwen3-8B-GGUF/resolve/main/"
     "DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf",
     5028 * kMB, "DeepSeek R1 0528 Qwen3 8B"},
    {"dolphin3:8b", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/Dolphin3.0-Llama3.1-8B-GGUF/resolve/main/"
     "Dolphin3.0-Llama3.1-8B-Q4_K_M.gguf",
     4921 * kMB, "Dolphin3.0 Llama3.1 8B"},
    {"falcon3:10b", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/Falcon3-10B-Instruct-GGUF/resolve/main/"
     "Falcon3-10B-Instruct-Q4_K_M.gguf",
     6292 * kMB, "Falcon3 10B Instruct"},
    {"falcon3:1b", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/Falcon3-1B-Instruct-GGUF/resolve/main/"
     "Falcon3-1B-Instruct-Q4_K_M.gguf",
     1057 * kMB, "Falcon3 1B Instruct"},
    {"falcon3:3b", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/Falcon3-3B-Instruct-GGUF/resolve/main/"
     "Falcon3-3B-Instruct-Q4_K_M.gguf",
     2006 * kMB, "Falcon3 3B Instruct"},
    {"falcon3:7b", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/Falcon3-7B-Instruct-GGUF/resolve/main/"
     "Falcon3-7B-Instruct-Q4_K_M.gguf",
     4570 * kMB, "Falcon3 7B Instruct"},
    {"gemma2:2b", "gemma2", "Q4_K_M",
     "https://huggingface.co/bartowski/gemma-2-2b-it-GGUF/resolve/main/gemma-2-2b-it-Q4_K_M.gguf",
     1709 * kMB, "Gemma 2 2B Instruct"},
    {"gemma2:9b-base", "gemma2", "Q4_K_M",
     "https://huggingface.co/fedric95/gemma-2-9b-GGUF/resolve/main/gemma-2-9b-Q4_K_M.gguf",
     5761 * kMB, "Gemma 2 9B"},
    {"gemma3:12b", "gemma3", "Q4_K_M",
     "https://huggingface.co/ggml-org/gemma-3-12b-it-GGUF/resolve/main/gemma-3-12b-it-Q4_K_M.gguf",
     7301 * kMB, "Gemma 3 12B Instruct"},
    {"gemma3:12b-base", "gemma3", "Q4_K_M",
     "https://huggingface.co/mradermacher/gemma-3-12b-pt-GGUF/resolve/main/"
     "gemma-3-12b-pt.Q4_K_M.gguf",
     7301 * kMB, "Gemma 3 12B base"},
    {"gemma3:1b", "gemma3", "Q4_K_M",
     "https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf",
     806 * kMB, "Gemma 3 1B instruct (Gemma license)"},
    {"gemma3:270m", "gemma3", "Q8_0",
     "https://huggingface.co/unsloth/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q8_0.gguf",
     292 * kMB, "Gemma 3 270M instruct (Gemma license)"},
    {"gemma3:4b", "gemma3", "Q4_K_M",
     "https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf",
     2490 * kMB, "Gemma 3 4B Instruct"},
    {"gemma3:4b-base", "gemma3", "Q4_K_M",
     "https://huggingface.co/mradermacher/gemma-3-4b-pt-GGUF/resolve/main/"
     "gemma-3-4b-pt.Q4_K_M.gguf",
     2490 * kMB, "Gemma 3 4B base"},
    {"gemma4:26b", "gemma4", "Q4_0",
     "https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-Q4_0.gguf",
     14618 * kMB, "Gemma 4 26B-A4B instruct (mixture of experts; Gemma license; CPU)"},
    {"gemma:2b", "gemma", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/gemma-1.1-2b-it-GGUF/resolve/main/"
     "gemma-1.1-2b-it-Q4_K_M.gguf",
     1630 * kMB, "Gemma 1.1 2B Instruct"},
    {"gemma:7b", "gemma", "Q4_K_M",
     "https://huggingface.co/bartowski/gemma-1.1-7b-it-GGUF/resolve/main/"
     "gemma-1.1-7b-it-Q4_K_M.gguf",
     5330 * kMB, "Gemma 1.1 7B Instruct"},
    {"gemma:7b-base", "gemma", "Q4_K_M",
     "https://huggingface.co/MaziyarPanahi/gemma-7b-GGUF/resolve/main/gemma-7b.Q4_K_M.gguf",
     5330 * kMB, "Gemma 7B"},
    {"granite3.1-dense:2b", "granite", "Q4_K_M",
     "https://huggingface.co/bartowski/granite-3.1-2b-instruct-GGUF/resolve/main/"
     "granite-3.1-2b-instruct-Q4_K_M.gguf",
     1545 * kMB, "Granite 3.1 2B instruct"},
    {"granite3.1-dense:8b", "granite", "Q4_K_M",
     "https://huggingface.co/bartowski/granite-3.1-8b-instruct-GGUF/resolve/main/"
     "granite-3.1-8b-instruct-Q4_K_M.gguf",
     4943 * kMB, "Granite 3.1 8B instruct"},
    {"granite3.1-moe:1b", "granitemoe", "Q4_K_M",
     "https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF/resolve/main/"
     "granite-3.1-1b-a400m-instruct-Q4_K_M.gguf",
     822 * kMB, "Granite 3.1 1B a400m instruct (MoE)"},
    {"granite3.1-moe:3b", "granitemoe", "Q4_K_M",
     "https://huggingface.co/bartowski/granite-3.1-3b-a800m-instruct-GGUF/resolve/main/"
     "granite-3.1-3b-a800m-instruct-Q4_K_M.gguf",
     2017 * kMB, "Granite 3.1 3B a800m instruct (MoE)"},
    {"granite3.2:2b", "granite", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/granite-3.2-2b-instruct-GGUF/resolve/main/"
     "granite-3.2-2b-instruct-Q4_K_M.gguf",
     1545 * kMB, "Granite 3.2 2B instruct"},
    {"granite3.2:8b", "granite", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/granite-3.2-8b-instruct-GGUF/resolve/main/"
     "granite-3.2-8b-instruct-Q4_K_M.gguf",
     4943 * kMB, "Granite 3.2 8B instruct"},
    {"granite3.3:2b", "granite", "Q4_K_M",
     "https://huggingface.co/unsloth/granite-3.3-2b-instruct-GGUF/resolve/main/"
     "granite-3.3-2b-instruct-Q4_K_M.gguf",
     1545 * kMB, "Granite 3.3 2B instruct"},
    {"granite3.3:8b", "granite", "Q4_K_M",
     "https://huggingface.co/unsloth/granite-3.3-8b-instruct-GGUF/resolve/main/"
     "granite-3.3-8b-instruct-Q4_K_M.gguf",
     4943 * kMB, "Granite 3.3 8B instruct"},
    {"granite4.1:3b", "granite", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/granite-4.1-3b-GGUF/resolve/main/"
     "granite-4.1-3b-Q4_K_M.gguf",
     2100 * kMB, "Granite 4.1 3B"},
    {"granite4.1:8b", "granite", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/granite-4.1-8b-GGUF/resolve/main/"
     "granite-4.1-8b-Q4_K_M.gguf",
     5348 * kMB, "Granite 4.1 8B"},
    {"granite4.2:3b", "granite", "Q4_K_M",
     "https://huggingface.co/bartowski/granite-4.2-3b-GGUF/resolve/main/granite-4.2-3b-Q4_K_M.gguf",
     2317 * kMB, "Granite 4.2 3B"},
    {"granite4.2:8b", "granite", "Q4_K_M",
     "https://huggingface.co/bartowski/granite-4.2-8b-GGUF/resolve/main/granite-4.2-8b-Q4_K_M.gguf",
     5539 * kMB, "Granite 4.2 8B"},
    {"hermes3:8b", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/Hermes-3-Llama-3.1-8B-GGUF/resolve/main/"
     "Hermes-3-Llama-3.1-8B-Q4_K_M.gguf",
     4921 * kMB, "Hermes 3 Llama 3.1 8B"},
    {"januscoder:14b", "qwen3", "Q4_K_M",
     "https://huggingface.co/unsloth/JanusCoder-14B-GGUF/resolve/main/JanusCoder-14B-Q4_K_M.gguf",
     8998 * kMB, "JanusCoder 14B"},
    {"januscoder:8b", "qwen3", "Q4_K_M",
     "https://huggingface.co/unsloth/JanusCoder-8B-GGUF/resolve/main/JanusCoder-8B-Q4_K_M.gguf",
     5028 * kMB, "JanusCoder 8B"},
    {"lfm3:1.7b", "lfm3", "Q8_0",
     "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/"
     "LFM3-1.7B-Q8_0.gguf",
     1846 * kMB, "LFM3 1.7B (Liquid AI; short convolutions + attention; CPU)"},
    {"llama2:13b", "llama", "Q4_K_M",
     "https://huggingface.co/QuantFactory/Llama-2-13b-chat-hf-GGUF/resolve/main/"
     "Llama-2-13b-chat-hf.Q4_K_M.gguf",
     7871 * kMB, "Llama 2 13B chat"},
    {"llama2:7b", "llama", "Q4_K_M",
     "https://huggingface.co/QuantFactory/Llama-2-7b-chat-hf-GGUF/resolve/main/"
     "Llama-2-7b-chat-hf.Q4_K_M.gguf",
     4081 * kMB, "Llama 2 7B chat"},
    {"llama3.1:8b", "llama", "Q4_K_M",
     "https://huggingface.co/unsloth/Llama-3.1-8B-Instruct-GGUF/resolve/main/"
     "Llama-3.1-8B-Instruct-Q4_K_M.gguf",
     4921 * kMB, "Llama 3.1 8B Instruct"},
    {"llama3.2:1b", "llama", "Q4_K_M",
     "https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/main/"
     "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
     808 * kMB, "Llama 3.2 1B Instruct"},
    {"llama3.2:3b", "llama", "Q4_K_M",
     "https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-GGUF/resolve/main/"
     "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
     2019 * kMB, "Llama 3.2 3B Instruct"},
    {"llama3.2:3b-base", "llama", "Q4_K_M",
     "https://huggingface.co/Xylolabs/Llama-3.2-3B-GGUF/resolve/main/Llama-3.2-3B-Q4_K_M.gguf",
     2019 * kMB, "Llama 3.2 3B"},
    {"llama3:8b", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/Meta-Llama-3-8B-Instruct-GGUF/resolve/main/"
     "Meta-Llama-3-8B-Instruct-Q4_K_M.gguf",
     4921 * kMB, "Meta Llama 3 8B Instruct"},
    {"mathstral:7b", "mistral", "Q4_K_M",
     "https://huggingface.co/bartowski/mathstral-7B-v0.1-GGUF/resolve/main/"
     "mathstral-7B-v0.1-Q4_K_M.gguf",
     4373 * kMB, "Mathstral 7B v0.1"},
    {"medgemma1.5:4b", "gemma3", "Q4_K_M",
     "https://huggingface.co/unsloth/medgemma-1.5-4b-it-GGUF/resolve/main/"
     "medgemma-1.5-4b-it-Q4_K_M.gguf",
     2490 * kMB, "MedGemma 1.5 4B Instruct"},
    {"medgemma:4b", "gemma3", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/medgemma-4b-it-GGUF/resolve/main/"
     "medgemma-4b-it-Q4_K_M.gguf",
     2490 * kMB, "MedGemma 4B Instruct"},
    {"minicpm5:2b", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/MiniCPM5-2B-GGUF/resolve/main/MiniCPM5-2B-Q4_K_M.gguf",
     1616 * kMB, "MiniCPM5 2B"},
    {"ministral:8b", "mistral", "Q4_K_M",
     "https://huggingface.co/bartowski/Ministral-8B-Instruct-2410-GGUF/resolve/main/"
     "Ministral-8B-Instruct-2410-Q4_K_M.gguf",
     4912 * kMB, "Ministral 8B Instruct 2410"},
    {"mistral-nemo-minitron:8b", "mistral", "Q4_K_M",
     "https://huggingface.co/bartowski/Mistral-NeMo-Minitron-8B-Instruct-GGUF/resolve/main/"
     "Mistral-NeMo-Minitron-8B-Instruct-Q4_K_M.gguf",
     5145 * kMB, "Mistral NeMo Minitron 8B Instruct"},
    {"mistral-nemo:12b", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/Mistral-Nemo-Instruct-2407-GGUF/resolve/main/"
     "Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
     7473 * kMB, "Mistral Nemo Instruct 2407 GGUF"},
    {"mistral:7b", "mistral", "Q4_K_M",
     "https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF/resolve/main/"
     "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
     4373 * kMB, "Mistral 7B Instruct v0.3"},
    {"mistral:7b-v0.2", "mistral", "Q4_K_M",
     "https://huggingface.co/mradermacher/Mistral-7B-Instruct-v0.2-i1-GGUF/resolve/main/"
     "Mistral-7B-Instruct-v0.2.i1-Q4_K_M.gguf",
     4368 * kMB, "Mistral 7B Instruct v0.2"},
    {"nemotron-nano:8b", "llama", "Q4_K_M",
     "https://huggingface.co/unsloth/Llama-3.1-Nemotron-Nano-8B-v1-GGUF/resolve/main/"
     "Llama-3.1-Nemotron-Nano-8B-v1-Q4_K_M.gguf",
     4921 * kMB, "Llama 3.1 Nemotron Nano 8B v1"},
    {"openchat:7b", "mistral", "Q4_K_M",
     "https://huggingface.co/mradermacher/openchat-3.5-0106-i1-GGUF/resolve/main/"
     "openchat-3.5-0106.i1-Q4_K_M.gguf",
     4368 * kMB, "OpenChat 3.5 0106"},
    {"openhermes:7b", "mistral", "Q4_K_M",
     "https://huggingface.co/QuantFactory/OpenHermes-2.5-Mistral-7B-GGUF/resolve/main/"
     "OpenHermes-2.5-Mistral-7B.Q4_K_M.gguf",
     4368 * kMB, "OpenHermes 2.5 Mistral 7B"},
    {"openreasoning-nemotron:1.5b", "qwen2", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/OpenReasoning-Nemotron-1.5B-GGUF/resolve/main/"
     "OpenReasoning-Nemotron-1.5B-Q4_K_M.gguf",
     986 * kMB, "OpenReasoning Nemotron 1.5B"},
    {"openreasoning-nemotron:14b", "qwen2", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/OpenReasoning-Nemotron-14B-GGUF/resolve/main/"
     "OpenReasoning-Nemotron-14B-Q4_K_M.gguf",
     8987 * kMB, "OpenReasoning Nemotron 14B"},
    {"openthinker:7b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/OpenThinker-7B-GGUF/resolve/main/OpenThinker-7B-Q4_K_M.gguf",
     4683 * kMB, "OpenThinker 7B"},
    {"orca2:7b", "llama", "Q4_K_M",
     "https://huggingface.co/mradermacher/Orca-2-7b-i1-GGUF/resolve/main/Orca-2-7b.i1-Q4_K_M.gguf",
     4081 * kMB, "Orca 2 7B"},
    {"phi3.5:3.8b", "phi3", "Q4_K_M",
     "https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF/resolve/main/"
     "Phi-3.5-mini-instruct-Q4_K_M.gguf",
     2393 * kMB, "Phi 3.5 mini instruct"},
    {"phi3:14b", "phi3", "Q4_K_M",
     "https://huggingface.co/bartowski/Phi-3-medium-4k-instruct-GGUF/resolve/main/"
     "Phi-3-medium-4k-instruct-Q4_K_M.gguf",
     8568 * kMB, "Phi 3 medium 4k instruct"},
    {"phi3:14b-128k", "phi3", "Q4_K_M",
     "https://huggingface.co/bartowski/Phi-3-medium-128k-instruct-GGUF/resolve/main/"
     "Phi-3-medium-128k-instruct-Q4_K_M.gguf",
     8568 * kMB, "Phi 3 medium 128k instruct"},
    {"phi3:3.8b", "phi3", "Q4_K_M",
     "https://huggingface.co/bartowski/Phi-3-mini-4k-instruct-GGUF/resolve/main/"
     "Phi-3-mini-4k-instruct-Q4_K_M.gguf",
     2393 * kMB, "Phi 3 mini 4k instruct"},
    {"phi4-mini-reasoning:3.8b", "phi3", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/Phi-4-mini-reasoning-GGUF/resolve/main/"
     "Phi-4-mini-reasoning-Q4_K_M.gguf",
     2492 * kMB, "Phi 4 mini reasoning"},
    {"phi4-mini:3.8b", "phi3", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/Phi-4-mini-instruct-GGUF/resolve/main/"
     "Phi-4-mini-instruct-Q4_K_M.gguf",
     2492 * kMB, "Phi 4 mini instruct"},
    {"phi4-reasoning:14b", "phi3", "Q4_K_M",
     "https://huggingface.co/unsloth/Phi-4-reasoning-GGUF/resolve/main/phi-4-reasoning-Q4_K_M.gguf",
     9052 * kMB, "Phi 4 reasoning"},
    {"phi4-reasoning:14b-plus", "phi3", "Q4_K_M",
     "https://huggingface.co/unsloth/Phi-4-reasoning-plus-GGUF/resolve/main/"
     "Phi-4-reasoning-plus-Q4_K_M.gguf",
     9052 * kMB, "Phi 4 reasoning plus"},
    {"phi4:14b", "phi3", "Q4_K_M",
     "https://huggingface.co/bartowski/phi-4-GGUF/resolve/main/phi-4-Q4_K_M.gguf",
     9052 * kMB, "Phi 4"},
    {"qwen2.5-coder:0.5b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/"
     "Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
     398 * kMB, "Qwen2.5 Coder 0.5B Instruct"},
    {"qwen2.5-coder:1.5b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/"
     "Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
     986 * kMB, "Qwen2.5 Coder 1.5B Instruct"},
    {"qwen2.5-coder:1.5b-base", "qwen2", "Q4_K_M",
     "https://huggingface.co/QuantFactory/Qwen2.5-Coder-1.5B-GGUF/resolve/main/"
     "Qwen2.5-Coder-1.5B.Q4_K_M.gguf",
     986 * kMB, "Qwen2.5 Coder 1.5B"},
    {"qwen2.5-coder:14b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF/resolve/main/"
     "Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf",
     8987 * kMB, "Qwen2.5 Coder 14B Instruct"},
    {"qwen2.5-coder:14b-base", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-Coder-14B-GGUF/resolve/main/"
     "Qwen2.5-Coder-14B-Q4_K_M.gguf",
     8987 * kMB, "Qwen2.5 Coder 14B"},
    {"qwen2.5-coder:3b", "qwen2", "Q4_K_M",
     "https://huggingface.co/unsloth/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/"
     "Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf",
     1930 * kMB, "Qwen2.5 Coder 3B Instruct"},
    {"qwen2.5-coder:3b-base", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-Coder-3B-GGUF/resolve/main/"
     "Qwen2.5-Coder-3B-Q4_K_M.gguf",
     1930 * kMB, "Qwen2.5 Coder 3B"},
    {"qwen2.5-coder:7b", "qwen2", "Q4_K_M",
     "https://huggingface.co/unsloth/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/"
     "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
     4683 * kMB, "Qwen2.5 Coder 7B Instruct"},
    {"qwen2.5-coder:7b-base", "qwen2", "Q4_K_M",
     "https://huggingface.co/QuantFactory/Qwen2.5-Coder-7B-GGUF/resolve/main/"
     "Qwen2.5-Coder-7B.Q4_K_M.gguf",
     4683 * kMB, "Qwen2.5 Coder 7B"},
    {"qwen2.5-math:1.5b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-Math-1.5B-Instruct-GGUF/resolve/main/"
     "Qwen2.5-Math-1.5B-Instruct-Q4_K_M.gguf",
     986 * kMB, "Qwen2.5 Math 1.5B Instruct"},
    {"qwen2.5-math:1.5b-base", "qwen2", "Q4_K_M",
     "https://huggingface.co/QuantFactory/Qwen2.5-Math-1.5B-GGUF/resolve/main/"
     "Qwen2.5-Math-1.5B.Q4_K_M.gguf",
     986 * kMB, "Qwen2.5 Math 1.5B"},
    {"qwen2.5-math:7b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-Math-7B-Instruct-GGUF/resolve/main/"
     "Qwen2.5-Math-7B-Instruct-Q4_K_M.gguf",
     4683 * kMB, "Qwen2.5 Math 7B Instruct"},
    {"qwen2.5-math:7b-base", "qwen2", "Q4_K_M",
     "https://huggingface.co/QuantFactory/Qwen2.5-Math-7B-GGUF/resolve/main/"
     "Qwen2.5-Math-7B.Q4_K_M.gguf",
     4683 * kMB, "Qwen2.5 Math 7B"},
    {"qwen2.5:0.5b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/"
     "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
     398 * kMB, "Qwen2.5 0.5B Instruct"},
    {"qwen2.5:0.5b-base", "qwen2", "Q4_K_M",
     "https://huggingface.co/mradermacher/Qwen2.5-0.5B-GGUF/resolve/main/Qwen2.5-0.5B.Q4_K_M.gguf",
     398 * kMB, "Qwen2.5 0.5B"},
    {"qwen2.5:1.5b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/"
     "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
     986 * kMB, "Qwen2.5 1.5B Instruct"},
    {"qwen2.5:14b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/"
     "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
     8987 * kMB, "Qwen2.5 14B Instruct"},
    {"qwen2.5:14b-1m", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-1M-GGUF/resolve/main/"
     "Qwen2.5-14B-Instruct-1M-Q4_K_M.gguf",
     8987 * kMB, "Qwen2.5 14B Instruct 1M"},
    {"qwen2.5:3b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/main/"
     "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
     1930 * kMB, "Qwen2.5 3B Instruct"},
    {"qwen2.5:3b-base", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-3B-GGUF/resolve/main/Qwen2.5-3B-Q4_K_M.gguf",
     1930 * kMB, "Qwen2.5 3B"},
    {"qwen2.5:7b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/"
     "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
     4683 * kMB, "Qwen2.5 7B Instruct"},
    {"qwen2.5:7b-1m", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-1M-GGUF/resolve/main/"
     "Qwen2.5-7B-Instruct-1M-Q4_K_M.gguf",
     4683 * kMB, "Qwen2.5 7B Instruct 1M"},
    {"qwen2:0.5b", "qwen2", "Q4_K_M",
     "https://huggingface.co/Qwen/Qwen2-0.5B-Instruct-GGUF/resolve/main/"
     "qwen2-0_5b-instruct-q4_k_m.gguf",
     398 * kMB, "Qwen2 0.5B instruct"},
    {"qwen2:1.5b", "qwen2", "Q4_K_M",
     "https://huggingface.co/Qwen/Qwen2-1.5B-Instruct-GGUF/resolve/main/"
     "qwen2-1_5b-instruct-q4_k_m.gguf",
     986 * kMB, "Qwen2 1.5B instruct"},
    {"qwen2:7b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen2-7B-Instruct-GGUF/resolve/main/"
     "Qwen2-7B-Instruct-Q4_K_M.gguf",
     4683 * kMB, "Qwen2 7B Instruct"},
    {"qwen3-embedding:0.6b", "qwen3", "Q8_0",
     "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/"
     "Qwen3-Embedding-0.6B-Q8_0.gguf",
     639 * kMB, "Qwen3 Embedding 0.6B (embeddings, 1024 dims)"},
    {"qwen3-reranker:0.6b", "qwen3", "Q8_0",
     "https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/main/"
     "qwen3-reranker-0.6b-q8_0.gguf",
     639 * kMB, "Qwen3 Reranker 0.6B (reranker, /v1/rerank)"},
    {"qwen3-reranker:4b", "qwen3", "Q8_0",
     "https://huggingface.co/Voodisss/Qwen3-Reranker-4B-GGUF-llama_cpp/resolve/main/"
     "Qwen3-Reranker-4B.Q8_0.gguf",
     4280 * kMB, "Qwen3 Reranker 4B (reranker, /v1/rerank)"},
    {"qwen3:0.6b", "qwen3", "Q4_K_M",
     "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
     397 * kMB, "Qwen3 0.6B"},
    {"qwen3:0.6b-q8_0", "qwen3", "Q8_0",
     "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf",
     639 * kMB, "Qwen3 0.6B (thinking model), 8-bit"},
    {"qwen3:1.7b", "qwen3", "Q4_K_M",
     "https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
     1282 * kMB, "Qwen3 1.7B"},
    {"qwen3:1.7b-q8_0", "qwen3", "Q8_0",
     "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf",
     1830 * kMB, "Qwen3 1.7B (thinking model), 8-bit"},
    {"qwen3:14b", "qwen3", "Q4_K_M",
     "https://huggingface.co/ggml-org/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf",
     8998 * kMB, "Qwen3 14B"},
    {"qwen3:4b", "qwen3", "Q4_K_M",
     "https://huggingface.co/ggml-org/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
     2497 * kMB, "Qwen3 4B"},
    {"qwen3:4b-instruct-2507", "qwen3", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/Qwen3-4B-Instruct-2507-GGUF/resolve/main/"
     "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
     2497 * kMB, "Qwen3 4B Instruct 2507"},
    {"qwen3:4b-thinking-2507", "qwen3", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/Qwen3-4B-Thinking-2507-GGUF/resolve/main/"
     "Qwen3-4B-Thinking-2507-Q4_K_M.gguf",
     2497 * kMB, "Qwen3 4B Thinking 2507"},
    {"qwen3:8b", "qwen3", "Q4_K_M",
     "https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
     5028 * kMB, "Qwen3 8B"},
    {"qwen:14b", "qwen2", "Q4_K_M",
     "https://huggingface.co/mradermacher/Qwen1.5-14B-Chat-i1-GGUF/resolve/main/"
     "Qwen1.5-14B-Chat.i1-Q4_K_M.gguf",
     9191 * kMB, "Qwen1.5 14B chat"},
    {"qwen:7b", "qwen2", "Q4_K_M",
     "https://huggingface.co/bartowski/Qwen1.5-7B-Chat-GGUF/resolve/main/"
     "Qwen1.5-7B-Chat-Q4_K_M.gguf",
     4767 * kMB, "Qwen1.5 7B Chat"},
    {"seed-coder:8b", "llama", "Q4_K_M",
     "https://huggingface.co/unsloth/Seed-Coder-8B-Instruct-GGUF/resolve/main/"
     "Seed-Coder-8B-Instruct-Q4_K_M.gguf",
     5071 * kMB, "Seed Coder 8B Instruct"},
    {"seed-coder:8b-reasoning", "llama", "Q4_K_M",
     "https://huggingface.co/unsloth/Seed-Coder-8B-Reasoning-GGUF/resolve/main/"
     "Seed-Coder-8B-Reasoning-Q4_K_M.gguf",
     5071 * kMB, "Seed Coder 8B Reasoning"},
    {"smollm2:1.7b", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/main/"
     "SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
     1056 * kMB, "SmolLM2 1.7B Instruct"},
    {"smollm2:135m", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/"
     "SmolLM2-135M-Instruct-Q4_K_M.gguf",
     105 * kMB, "SmolLM2 135M Instruct"},
    {"smollm2:135m-base", "llama", "Q4_K_M",
     "https://huggingface.co/ggml-org/SmolLM2-135M-GGUF/resolve/main/SmolLM2-135M-Q4_K_M.gguf",
     101 * kMB, "SmolLM2 135M"},
    {"smollm2:135m-q8_0", "llama", "Q8_0",
     "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/"
     "SmolLM2-135M-Instruct-Q8_0.gguf",
     145 * kMB, "SmolLM2 135M Instruct, 8-bit"},
    {"smollm2:360m-base", "llama", "Q4_K_M",
     "https://huggingface.co/QuantFactory/SmolLM2-360M-GGUF/resolve/main/SmolLM2-360M.Q4_K_M.gguf",
     271 * kMB, "SmolLM2 360M"},
    {"smollm:1.7b", "llama", "Q4_K_M",
     "https://huggingface.co/QuantFactory/SmolLM-1.7B-Instruct-GGUF/resolve/main/"
     "SmolLM-1.7B-Instruct.Q4_K_M.gguf",
     1056 * kMB, "SmolLM 1.7B Instruct"},
    {"smollm:135m", "llama", "Q4_K_M",
     "https://huggingface.co/second-state/SmolLM-135M-Instruct-GGUF/resolve/main/"
     "SmolLM-135M-Instruct-Q4_K_M.gguf",
     105 * kMB, "SmolLM 135M Instruct"},
    {"smollm:135m-base", "llama", "Q4_K_M",
     "https://huggingface.co/QuantFactory/SmolLM-135M-GGUF/resolve/main/SmolLM-135M.Q4_K_M.gguf",
     105 * kMB, "SmolLM 135M"},
    {"solar:10.7b", "llama", "Q4_K_M",
     "https://huggingface.co/QuantFactory/SOLAR-10.7B-Instruct-v1.0-GGUF/resolve/main/"
     "SOLAR-10.7B-Instruct-v1.0.Q4_K_M.gguf",
     6464 * kMB, "SOLAR 10.7B Instruct"},
    {"starling-lm:7b", "mistral", "Q4_K_M",
     "https://huggingface.co/bartowski/Starling-LM-7B-beta-GGUF/resolve/main/"
     "Starling-LM-7B-beta-Q4_K_M.gguf",
     4368 * kMB, "Starling LM 7B beta"},
    {"tinyllama:1.1b", "llama", "Q4_K_M",
     "https://huggingface.co/QuantFactory/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/"
     "TinyLlama-1.1B-Chat-v1.0.Q4_K_M.gguf",
     668 * kMB, "TinyLlama 1.1B Chat v1.0"},
    {"tulu3.1:8b", "llama", "Q4_K_M",
     "https://huggingface.co/lmstudio-community/Llama-3.1-Tulu-3.1-8B-GGUF/resolve/main/"
     "Llama-3.1-Tulu-3.1-8B-Q4_K_M.gguf",
     4921 * kMB, "Llama 3.1 Tulu 3.1 8B"},
    {"tulu3:8b", "llama", "Q4_K_M",
     "https://huggingface.co/unsloth/Llama-3.1-Tulu-3-8B-GGUF/resolve/main/"
     "Llama-3.1-Tulu-3-8B-Q4_K_M.gguf",
     4921 * kMB, "Llama 3.1 Tulu 3 8B"},
    {"vicuna:7b", "llama", "Q4_K_M",
     "https://huggingface.co/QuantFactory/vicuna-7b-v1.5-GGUF/resolve/main/"
     "vicuna-7b-v1.5.Q4_K_M.gguf",
     4081 * kMB, "Vicuna 7B v1.5"},
    {"virtuoso-lite:10b", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/Virtuoso-Lite-GGUF/resolve/main/Virtuoso-Lite-Q4_K_M.gguf",
     6292 * kMB, "Virtuoso Lite 10B"},
    {"wizardlm:13b", "llama", "Q4_K_M",
     "https://huggingface.co/mradermacher/WizardLM-13B-V1.2-i1-GGUF/resolve/main/"
     "WizardLM-13B-V1.2.i1-Q4_K_M.gguf",
     7871 * kMB, "WizardLM 13B v1.2"},
    {"yi:9b", "llama", "Q4_K_M",
     "https://huggingface.co/bartowski/Yi-1.5-9B-Chat-GGUF/resolve/main/Yi-1.5-9B-Chat-Q4_K_M.gguf",
     5329 * kMB, "Yi 1.5 9B Chat"},
    {"zephyr:7b", "mistral", "Q4_K_M",
     "https://huggingface.co/QuantFactory/zephyr-7b-beta-GGUF/resolve/main/"
     "zephyr-7b-beta.Q4_K_M.gguf",
     4368 * kMB, "Zephyr 7B beta"},
};

// Short names. A family alone picks its default size.
constexpr std::pair<std::string_view, std::string_view> kAliases[] = {
    {"qwen3", "qwen3:4b"},
    {"qwen:4b", "qwen3:4b"},
    {"qwen2.5", "qwen2.5:1.5b"},
    {"llama", "llama3.2:3b"},
    {"llama:1b", "llama3.2:1b"},
    {"llama:3b", "llama3.2:3b"},
    {"llama3.2", "llama3.2:3b"},
    {"gemma", "gemma3:1b"},
    {"gemma:270m", "gemma3:270m"},
    {"gemma:1b", "gemma3:1b"},
    {"gemma3", "gemma3:1b"},
    {"smollm2", "smollm2:135m"},
    {"granite3.1-moe", "granite3.1-moe:1b"},
    {"phi3.5", "phi3.5:3.8b"},
    {"phi", "phi3.5:3.8b"},
    {"lfm3", "lfm3:1.7b"},
    // Embedding models and rerankers, by their Ollama names where Ollama has them.
    {"all-minilm", "all-minilm:22m"},
    {"bge-m3", "bge-m3:567m"},
    {"qwen3-embedding", "qwen3-embedding:0.6b"},
    {"qwen3-reranker", "qwen3-reranker:0.6b"},
};

std::string lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
  return out;
}

}  // namespace

std::span<const RegistryEntry> registry_entries() { return kEntries; }

const RegistryEntry* find_registry_entry(std::string_view name) {
  std::string n = lower(name);
  if (n.ends_with(":latest")) n.resize(n.size() - 7);
  for (const auto& [alias, target] : kAliases) {
    if (n == alias) {
      n = target;
      break;
    }
  }
  for (const RegistryEntry& e : kEntries) {
    if (e.name == n) return &e;
  }
  return nullptr;
}

const RegistryEntry* registry_entry_for_file(std::string_view file_name) {
  for (const RegistryEntry& e : kEntries) {
    if (e.file() == file_name) return &e;
  }
  // A copy downloaded under an earlier spelling of the same name
  // (qwen2.5-1.5b-instruct-q4_k_m.gguf for Qwen2.5-1.5B-Instruct-Q4_K_M.gguf).
  const std::string l = lower(file_name);
  for (const RegistryEntry& e : kEntries) {
    if (lower(e.file()) == l) return &e;
  }
  return nullptr;
}

bool is_model_name(std::string_view ref) {
  if (ref.empty() || ref.find_first_of("/\\") != std::string_view::npos) return false;
  const std::string l = lower(ref);
  return !l.ends_with(".gguf") && !l.ends_with(".safetensors");
}

std::string models_dir() {
  if (const char* env = std::getenv("DYNALM_MODELS_DIR"); env != nullptr && *env != '\0') return env;
  return (fs::path(dynalm_home()) / "models").string();
}

std::vector<std::string> model_search_dirs() {
  std::vector<std::string> dirs;
  std::error_code ec;
  const std::string store = models_dir();
  if (fs::is_directory(store, ec)) dirs.push_back(store);
  if (fs::is_directory("models", ec) && !(fs::exists(store, ec) && fs::equivalent("models", store, ec))) {
    dirs.emplace_back("models");
  }
  return dirs;
}

Result<ResolvedModel> resolve_model(std::string_view ref) {
  std::error_code ec;
  ResolvedModel r;
  const fs::path as_path{std::string(ref)};
  if (fs::exists(as_path, ec)) {
    r.path = std::string(ref);
    r.downloaded = true;
    r.entry = registry_entry_for_file(as_path.filename().string());
    return r;
  }
  const bool bare = !ref.empty() && ref.find_first_of("/\\") == std::string_view::npos;
  if (bare && !is_model_name(ref)) {
    // A bare file name with its extension, e.g. the name `dynalm models` prints.
    for (const std::string& dir : model_search_dirs()) {
      const fs::path c = fs::path(dir) / std::string(ref);
      if (fs::exists(c, ec)) {
        r.path = c.string();
        r.downloaded = true;
        r.entry = registry_entry_for_file(c.filename().string());
        return r;
      }
    }
  }
  if (!is_model_name(ref)) return NotFound("model file not found: " + std::string(ref));
  r.entry = find_registry_entry(ref);
  if (r.entry == nullptr) {
    if (auto q = parse_quant_ref(ref)) {
      // Another quantization of a registry model (qwen3:8b-q8_0).
      r.entry = q->entry;
      r.quant = q->quant;
      r.path = find_downloaded_quant(*q);
      r.downloaded = !r.path.empty();
      return r;
    }
    // A bare file name in a model directory, with or without .gguf.
    for (const std::string& dir : model_search_dirs()) {
      for (const fs::path& c : {fs::path(dir) / std::string(ref), fs::path(dir) / (std::string(ref) + ".gguf")}) {
        if (fs::exists(c, ec)) {
          r.path = c.string();
          r.downloaded = true;
          return r;
        }
      }
    }
    return NotFound("unknown model '" + std::string(ref) + "'. `dynalm models --available` lists the " +
                    std::to_string(std::size(kEntries)) +
                    " known names. Or pass a path to a .gguf file or a Hugging Face model directory.");
  }
  for (const std::string& dir : model_search_dirs()) {
    const fs::path p = fs::path(dir) / std::string(r.entry->file());
    if (fs::is_regular_file(p, ec)) {
      r.path = p.string();
      r.downloaded = true;
      return r;
    }
  }
  // An earlier spelling of the same file (case only), on case-sensitive file systems.
  for (const std::string& dir : model_search_dirs()) {
    for (const fs::directory_entry& d : fs::directory_iterator(dir, ec)) {
      if (d.is_regular_file(ec) && registry_entry_for_file(d.path().filename().string()) == r.entry) {
        r.path = d.path().string();
        r.downloaded = true;
        return r;
      }
    }
  }
  r.path = (fs::path(models_dir()) / std::string(r.entry->file())).string();
  return r;
}

}  // namespace dynalm
