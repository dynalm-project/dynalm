#pragma once

// DynaLM Studio: the web page `dynalm serve` shows at /studio. Its files
// (dynalm/src/server/studio/) are compiled into the binary as byte arrays by
// embed_files.cmake, so the server needs nothing on disk and no network.

#include <cstddef>
#include <string_view>

namespace dynalm::studio {

struct File {
  const char* name;  // path below /studio/, e.g. "studio.js"
  const char* content_type;
  const unsigned char* data;
  size_t size;
};

extern const File kFiles[];
extern const size_t kFileCount;

}  // namespace dynalm::studio
