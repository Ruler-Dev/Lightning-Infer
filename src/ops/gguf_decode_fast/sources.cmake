add_library(infernix_gguf_decode_fast STATIC
  "${PROJECT_SOURCE_DIR}/src/ops/gguf_decode_fast/projection.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/gguf_decode_fast/gemv_v2.cu")
infernix_internal_includes(infernix_gguf_decode_fast)
infernix_cuda_non_rdc_archive(infernix_gguf_decode_fast)
target_include_directories(infernix_gguf_decode_fast PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
target_compile_options(infernix_gguf_decode_fast PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
  $<$<COMPILE_LANGUAGE:CUDA>:--ftz=false>)
target_link_libraries(infernix_gguf_decode_fast PRIVATE infernix_core infernix_cuda_runtime)
target_link_libraries(infernix_ops PRIVATE infernix_gguf_decode_fast)
