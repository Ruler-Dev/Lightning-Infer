add_library(infernix_gguf_blocks_cpu STATIC "${CMAKE_CURRENT_LIST_DIR}/blocks_cpu.cpp")
infernix_internal_includes(infernix_gguf_blocks_cpu)
target_include_directories(infernix_gguf_blocks_cpu PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
if(MSVC)
  target_compile_options(infernix_gguf_blocks_cpu PRIVATE /fp:strict)
else()
  target_compile_options(infernix_gguf_blocks_cpu PRIVATE -fno-fast-math -ffp-contract=off)
endif()
target_link_libraries(infernix_ops PRIVATE infernix_gguf_blocks_cpu)

add_library(infernix_gguf_cuda STATIC "${CMAKE_CURRENT_LIST_DIR}/gguf_dispatch.cu")
infernix_internal_includes(infernix_gguf_cuda)
infernix_cuda_non_rdc_archive(infernix_gguf_cuda)
target_include_directories(infernix_gguf_cuda PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
target_compile_options(infernix_gguf_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
  $<$<COMPILE_LANGUAGE:CUDA>:--ftz=false>)
target_link_libraries(infernix_gguf_cuda PRIVATE infernix_core infernix_cuda_runtime)
target_link_libraries(infernix_ops PRIVATE infernix_gguf_cuda)
