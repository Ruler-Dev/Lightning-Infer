# Immutable loading and mutable execution have separate compile owners.
add_library(infernix_model_loading STATIC registry.cpp)
target_sources(infernix_model_loading PRIVATE deepseek_v41/config.cpp deepseek_v41/gguf_storage.cpp)
target_sources(infernix_model_loading PRIVATE deepseek_v41/engram_hash.cpp)
target_sources(infernix_model_loading PRIVATE deepseek_v41/engram_rows.cpp)
target_sources(infernix_model_loading PRIVATE deepseek_v41/engram_direct.cpp)
target_sources(infernix_model_loading PRIVATE deepseek_v41/model.cpp)
target_sources(infernix_model_loading PRIVATE deepseek_v41/dspark_model.cpp)
infernix_internal_includes(infernix_model_loading)
target_link_libraries(infernix_model_loading PUBLIC infernix_artifact infernix_text infernix_ops)

include(deepseek_v41/cpu/sources.cmake)

# ds4-imported routed-expert kernels (INFERNIX_DEEPSEEK_DS4_EXPERTS=1, third_party/ds4/IMPORTS.md).
add_library(infernix_deepseek_ds4_experts STATIC deepseek_v41/ds4_experts.cu)
# Sync-lean decode CPU-lane gate kernel (INFERNIX_DEEPSEEK_SYNC_LEAN=1, lane_gate.h).
target_sources(infernix_deepseek_ds4_experts PRIVATE deepseek_v41/lane_gate.cu)
# Decode-shaped DSpark verification column copies and routed combine (verify_lean.h).
target_sources(infernix_deepseek_ds4_experts PRIVATE deepseek_v41/verify_lean.cu)
# Faster exact decode-layer attention/HC kernels (decode_layer_fast.h).
target_sources(infernix_deepseek_ds4_experts PRIVATE deepseek_v41/decode_layer_fast.cu)
# Expert-major prefill MoE kernels (ProgramToggles::prefill_expert_major).
target_sources(infernix_deepseek_ds4_experts PRIVATE deepseek_v41/prefill_experts.cu)
# Exact multi-column GGUF projection of the batched prompt attention (prefill_gemm.h); the
# canonical decode and lane chains must not be contracted (as gguf_dispatch.cu).
target_sources(infernix_deepseek_ds4_experts PRIVATE deepseek_v41/prefill_gemm.cu)
set_source_files_properties(deepseek_v41/prefill_gemm.cu PROPERTIES
  COMPILE_OPTIONS "--fmad=false;--ftz=false")
infernix_internal_includes(infernix_deepseek_ds4_experts)
infernix_cuda_non_rdc_archive(infernix_deepseek_ds4_experts)
target_include_directories(infernix_deepseek_ds4_experts PUBLIC
  "${PROJECT_SOURCE_DIR}/third_party" "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
target_link_libraries(infernix_deepseek_ds4_experts PRIVATE infernix_core infernix_cuda_runtime)

add_library(infernix_model_runtime STATIC)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/engram.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/compressor.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/dspark_program.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/expert.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/expert_class_cache.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/expert_residency.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/expert_prefetch.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/expert_miss_stager.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/cpu_miss_policy.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/program.cpp
  deepseek_v41/frontend/chat_template.cpp
  deepseek_v41/frontend/dsml.cpp
  deepseek_v41/frontend/output_session.cpp
  deepseek_v41/frontend/execution_adapter.cpp
  deepseek_v41/frontend/artifact_adapter.cpp
  deepseek_v41/frontend/tokenizer.cpp)
target_include_directories(infernix_model_runtime PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
infernix_internal_includes(infernix_model_runtime)
target_link_libraries(infernix_model_runtime PRIVATE infernix_deepseek_canonical_cpu)
target_link_libraries(infernix_model_runtime PUBLIC infernix_deepseek_ds4_experts)
target_link_libraries(infernix_model_runtime
  PUBLIC infernix_model_loading infernix_ops infernix_runtime_support
  PRIVATE infernix_media_decode infernix_jinja infernix_grammar infernix_xgrammar)
target_include_directories(infernix_model_runtime PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp)
target_include_directories(infernix_model_runtime SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson)

include(qwen3_5/loading_sources.cmake)
include(qwen3_5/frontend_sources.cmake)
include(qwen3_5/execution_sources.cmake)
include(qwen3_5/program_sources.cmake)
include(qwen4_exp/program_sources.cmake)

# Mistral 5 (branch mistral5): model-owned kernels, loader and the one-token GPU program.
add_library(infernix_mistral5_kernels STATIC mistral5/kernels.cu mistral5/nano_nvfp4.cu mistral5/nano_dense.cu)
set_source_files_properties(mistral5/kernels.cu PROPERTIES COMPILE_OPTIONS "--fmad=false;--ftz=false")
infernix_internal_includes(infernix_mistral5_kernels)
target_include_directories(infernix_mistral5_kernels PRIVATE "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
infernix_cuda_non_rdc_archive(infernix_mistral5_kernels)
target_link_libraries(infernix_mistral5_kernels PRIVATE infernix_core infernix_cuda_runtime)
add_library(infernix_mistral5 STATIC mistral5/config.cpp mistral5/gguf_storage.cpp
  mistral5/model.cpp mistral5/nano_storage.cpp mistral5/program.cpp)
infernix_internal_includes(infernix_mistral5)
# Mistral 5 routed experts on the CPU (host-RAM tier): llama.cpp AVX2 integer dots over the stored
# blocks. Uses the persistent worker team of the DeepSeek canonical CPU path.
add_library(infernix_mistral5_cpu STATIC mistral5/cpu/expert.cpp mistral5/cpu/expert_avx2.cpp)
infernix_internal_includes(infernix_mistral5_cpu)
target_link_libraries(infernix_mistral5_cpu PUBLIC infernix_core
  PRIVATE infernix_deepseek_canonical_cpu infernix_ggml_cpu_kernels)
set_property(TARGET infernix_mistral5_cpu PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
if(MSVC)
  set_source_files_properties(mistral5/cpu/expert_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  set_source_files_properties(mistral5/cpu/expert_avx2.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mno-avx512f")
endif()
target_link_libraries(infernix_mistral5 PUBLIC infernix_mistral5_kernels infernix_mistral5_cpu
  infernix_artifact infernix_ops infernix_gguf_blocks_cpu)
