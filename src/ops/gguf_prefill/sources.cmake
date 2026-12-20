add_library(infernix_gguf_prefill STATIC "${CMAKE_CURRENT_LIST_DIR}/gguf_prefill.cu")
infernix_internal_includes(infernix_gguf_prefill)
infernix_cuda_non_rdc_archive(infernix_gguf_prefill)
target_include_directories(infernix_gguf_prefill PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
target_compile_options(infernix_gguf_prefill PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
  $<$<COMPILE_LANGUAGE:CUDA>:--ftz=false>)
target_link_libraries(infernix_gguf_prefill PRIVATE infernix_core infernix_cuda_runtime)
