#pragma once

// Registry of built-in architecture adapters (one .cpp per family).

#include <span>

#include "model/architecture.h"
#include "common/core.h"

namespace dynalm {

const ModelArchitecture& llama_architecture();
const ModelArchitecture& qwen_architecture();
const ModelArchitecture& gemma_architecture();
const ModelArchitecture& phi_architecture();
const ModelArchitecture& deepseek_architecture();
const ModelArchitecture& qwen3next_architecture();
const ModelArchitecture& qwen4exp_architecture();
const ModelArchitecture& nemochonk_architecture();
const ModelArchitecture& bert_architecture();
const ModelArchitecture& lfm3_architecture();

std::span<const ModelArchitecture* const> registered_architectures();

}  // namespace dynalm
