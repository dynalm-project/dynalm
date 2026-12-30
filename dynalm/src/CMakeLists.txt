configure_file(common/version.h.in ${CMAKE_CURRENT_BINARY_DIR}/generated/common/version.h @ONLY)

# dynalm_runtime (libdynalm): everything except the executable entry points.
# Tests, benchmarks, CLI and server all link against it.
add_library(dynalm_runtime STATIC
  api/json.cpp
  api/openai.cpp
  audio/audio_encoder.cpp
  audio/gemma4_audio.cpp
  audio/lfm3_audio.cpp
  audio/f32_gemm.cpp
  audio/cohere.cpp
  audio/g2p_en.cpp
  audio/kokoro.cpp
  audio/mel.cpp
  audio/nemo_features.cpp
  audio/parakeet.cpp
  audio/qwen3_tts.cpp
  audio/speech_model.cpp
  audio/wav.cpp
  audio/whisper.cpp
  bench/analysis.cpp
  bench/loadgen.cpp
  bench/cpu_report.cpp
  bench/perplexity.cpp
  chat_template/chat_template.cpp
  common/process.cpp
  common/sha256.cpp
  config/config.cpp
  diagnostics/doctor.cpp
  execution/batch_planner.cpp
  kv_cache/kv_cache.cpp
  logging/log.cpp
  metrics/metrics.cpp
  model/arch_bert.cpp
  model/arch_gemma.cpp
  model/arch_llama.cpp
  model/arch_phi.cpp
  model/arch_qwen.cpp
  model/arch_deepseek.cpp
  model/arch_qwen3next.cpp
  model/arch_lfm3.cpp
  model/arch_qwen4exp.cpp
  model/arch_nemochonk.cpp
  model/architecture.cpp
  model/transformer.cpp
  model/transformer_nemochonk.cpp
  model/expert_cache.cpp
  model_ir/model_config.cpp
  model_ir/tensor_registry.cpp
  loader/gguf/gguf.cpp
  loader/gguf/gguf_model.cpp
  loader/gguf/gguf_tokenizer.cpp
  loader/gptq_awq.cpp
  loader/hf/hf_model.cpp
  loader/hf/hf_tokenizer.cpp
  loader/safetensors/safetensors.cpp
  loader/torch/torch_file.cpp
  loader/model_loader.cpp
  loader/model_source.cpp
  prefix_cache/hash_prefix_cache.cpp
  prefix_cache/radix_prefix_cache.cpp
  prefix_cache/disk_prefix_cache.cpp
  registry/hf_quants.cpp
  registry/model_registry.cpp
  runtime/device_select.cpp
  runtime/autotune.cpp
  runtime/engine.cpp
  runtime/generator.cpp
  runtime/speculative.cpp
  runtime/eagle3.cpp
  runtime/sequence.cpp
  runtime/text_stream.cpp
  sampling/json_constraint.cpp
  sampling/sampler.cpp
  scheduler/scheduler.cpp
  tokenizer/pretokenizer.cpp
  tokenizer/tokenizer.cpp
  tokenizer/unicode.cpp
  vision/image.cpp
  vision/vision_model.cpp
)
set_target_properties(dynalm_runtime PROPERTIES OUTPUT_NAME dynalm)
target_include_directories(dynalm_runtime PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_BINARY_DIR}/generated)
# stb_image (vision/image.cpp only; public domain / MIT, vendored).
target_include_directories(dynalm_runtime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../third_party)
target_link_libraries(dynalm_runtime PUBLIC dynacore)

add_executable(dynalm cli/main.cpp cli/autotune.cpp cli/benchmark.cpp cli/inspect.cpp cli/manage.cpp cli/chat.cpp cli/pull.cpp cli/run.cpp cli/system.cpp cli/transcribe.cpp cli/speak.cpp)
if(WIN32)
  target_sources(dynalm PRIVATE cli/dynalm.manifest)  # UTF-8 process code page
endif()
target_link_libraries(dynalm PRIVATE dynalm_runtime)
# One place for the shipped binary: build/<preset>/bin/dynalm.
set_target_properties(dynalm PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# HTTP server (cpp-httplib: pinned single header, verified by SHA256).
if(ENABLE_SERVER)
  # DYNALM_HTTPLIB_HEADER: a local copy of httplib.h for offline builds (same
  # pinned version; checked against the hash below).
  # v0.61.0: the 0.1.4 pin (v0.18.3) is affected by published advisories, among them
  # header shadowing, CRLF injection and unbounded allocation (docs/security.md, S9).
  # The DYNALM_HTTPLIB_HEADER environment variable sets the default (CI caches the header there).
  set(DYNALM_HTTPLIB_HEADER "$ENV{DYNALM_HTTPLIB_HEADER}" CACHE FILEPATH "Local cpp-httplib v0.61.0 httplib.h (offline builds)")
  set(_httplib_dir ${CMAKE_BINARY_DIR}/_deps/httplib)
  set(_httplib_sha256 bc77114769db3b3c97e4a6d753dab797c3cadaaa48beead3806298b09702df18)
  # A header left in the build tree by an earlier pin (or modified) is re-verified, not trusted.
  if(EXISTS ${_httplib_dir}/httplib.h)
    file(SHA256 ${_httplib_dir}/httplib.h _have_hash)
    if(NOT _have_hash STREQUAL _httplib_sha256)
      message(STATUS "cpp-httplib in the build tree does not match the pin; fetching it again")
      file(REMOVE ${_httplib_dir}/httplib.h)
    endif()
  endif()
  if(NOT EXISTS ${_httplib_dir}/httplib.h AND DYNALM_HTTPLIB_HEADER)
    file(SHA256 "${DYNALM_HTTPLIB_HEADER}" _local_hash)
    if(NOT _local_hash STREQUAL _httplib_sha256)
      message(FATAL_ERROR "DYNALM_HTTPLIB_HEADER is not cpp-httplib v0.61.0 (SHA256 mismatch)")
    endif()
    file(COPY "${DYNALM_HTTPLIB_HEADER}" DESTINATION ${_httplib_dir})
  endif()
  if(NOT EXISTS ${_httplib_dir}/httplib.h)
    # A few attempts: transient DNS / connection / HTTP errors are common in
    # containers and CI. The hash is checked after the download, not with
    # EXPECTED_HASH: on a failed download EXPECTED_HASH raises a CMake error,
    # which fails the configure step even when a later attempt succeeds.
    set(_httplib_tmp ${_httplib_dir}/httplib.h.part)
    set(_httplib_err "")
    foreach(_attempt 1 2 3 4 5)
      file(REMOVE ${_httplib_tmp})
      file(DOWNLOAD https://raw.githubusercontent.com/yhirose/cpp-httplib/v0.61.0/httplib.h ${_httplib_tmp}
           TLS_VERIFY ON TIMEOUT 60 STATUS _dl)
      list(GET _dl 0 _dl_code)
      if(_dl_code EQUAL 0)
        file(SHA256 ${_httplib_tmp} _dl_hash)
        if(_dl_hash STREQUAL _httplib_sha256)
          file(RENAME ${_httplib_tmp} ${_httplib_dir}/httplib.h)
          break()
        endif()
        set(_httplib_err "SHA256 mismatch (got ${_dl_hash})")
      else()
        set(_httplib_err "${_dl}")
      endif()
      message(STATUS "cpp-httplib download attempt ${_attempt} failed: ${_httplib_err}")
      execute_process(COMMAND ${CMAKE_COMMAND} -E sleep 5)
    endforeach()
    file(REMOVE ${_httplib_tmp})
    if(NOT EXISTS ${_httplib_dir}/httplib.h)
      message(FATAL_ERROR "failed to download cpp-httplib: ${_httplib_err} "
                          "(offline? pass -DDYNALM_HTTPLIB_HEADER=/path/to/httplib.h or -DENABLE_SERVER=OFF)")
    endif()
  endif()
  # DynaLM Studio (GET /studio): its files are compiled in as byte arrays.
  set(_studio_files index.html studio.css studio.js favicon.svg geist.woff2 geist-mono.woff2 bricolage.woff2)
  set(_studio_dir ${CMAKE_CURRENT_SOURCE_DIR}/server/studio)
  set(_studio_cpp ${CMAKE_CURRENT_BINARY_DIR}/generated/server/studio_files.cpp)
  list(TRANSFORM _studio_files PREPEND ${_studio_dir}/ OUTPUT_VARIABLE _studio_deps)
  list(JOIN _studio_files "," _studio_names)  # a ';' list would split the shell command
  add_custom_command(
    OUTPUT ${_studio_cpp}
    COMMAND ${CMAKE_COMMAND} -DOUT=${_studio_cpp} -DDIR=${_studio_dir} -DFILES=${_studio_names}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/server/embed_files.cmake
    DEPENDS ${_studio_deps} ${CMAKE_CURRENT_SOURCE_DIR}/server/embed_files.cmake
    COMMENT "Embedding DynaLM Studio"
    VERBATIM)
  add_library(dynalm_server STATIC server/server.cpp bench/http_target.cpp ${_studio_cpp})
  # SYSTEM: third-party header warnings must not fail our -Wall build.
  target_include_directories(dynalm_server SYSTEM PRIVATE ${_httplib_dir})
  target_link_libraries(dynalm_server PUBLIC dynalm_runtime)
  # cpp-httplib's default listen backlog is 5: macOS (unlike Linux) refuses
  # connections beyond it, so a burst of new clients gets connection errors
  # instead of a response or a 503. Admission control happens per request.
  target_compile_definitions(dynalm_server PRIVATE CPPHTTPLIB_LISTEN_BACKLOG=1024)
  if(WIN32)
    target_link_libraries(dynalm_server PRIVATE ws2_32)
  endif()
  target_sources(dynalm PRIVATE cli/serve.cpp cli/cpu_report.cpp)
  target_include_directories(dynalm SYSTEM PRIVATE ${_httplib_dir})
  target_link_libraries(dynalm PRIVATE dynalm_server)
  target_compile_definitions(dynalm PRIVATE ENGINE_HAS_SERVER=1)
  set(ENGINE_HTTPLIB_DIR ${_httplib_dir} CACHE INTERNAL "cpp-httplib include dir")
endif()
