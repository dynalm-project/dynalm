#pragma once

// Reads tensors from a PyTorch checkpoint (`torch.save`: a zip archive with a
// pickled object graph and one stored entry per storage), without Python.
//
// Supported: the zip format torch writes (stored entries, zip64 sizes), pickle
// protocols 2 to 5 for the object graphs torch.save produces for state dicts
// and plain tensors (dicts, OrderedDicts, lists, tuples, ints, floats, strings,
// torch._utils._rebuild_tensor_v2 / _rebuild_parameter), and float32, float16
// and bfloat16 storages. Every other global is refused, so loading never runs
// code from the file. Nested dicts are flattened with "." ("decoder.module.x").

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "dynacore/base/status.h"
#include "dynacore/memory/mapped_file.h"
#include "common/core.h"

namespace dynalm {

struct TorchTensor {
  std::vector<int64_t> shape;
  // Row-major fp32 values. Points into the mapped file when the storage is
  // fp32 and the tensor contiguous, else into `owned`.
  const float* data = nullptr;
  std::vector<float> owned;
  int64_t numel() const;
};

struct TorchFile {
  std::shared_ptr<MappedFile> file;
  std::map<std::string, TorchTensor> tensors;  // flattened name -> tensor ("" for a bare tensor)
};

Result<TorchFile> read_torch_file(const std::string& path);

}  // namespace dynalm
