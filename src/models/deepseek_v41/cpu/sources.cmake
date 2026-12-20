find_package(Threads REQUIRED)

# llama.cpp AVX2 integer dot kernels (MIT, third_party/ggml-cpu-kernels/IMPORTS.md) for the
# non-canonical ggml CPU expert path (INFERNIX_DEEPSEEK_CPU_GGML=1).
add_library(infernix_ggml_cpu_kernels STATIC
  "${PROJECT_SOURCE_DIR}/third_party/ggml-cpu-kernels/src/ggml_x86_iq_kernels.c")
target_include_directories(infernix_ggml_cpu_kernels
  PUBLIC "${PROJECT_SOURCE_DIR}/third_party/ggml-cpu-kernels/src"
  PRIVATE "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
set_property(TARGET infernix_ggml_cpu_kernels PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
if(MSVC)
  target_compile_options(infernix_ggml_cpu_kernels PRIVATE /arch:AVX2 /GL- /wd4244 /wd4267)
else()
  target_compile_options(infernix_ggml_cpu_kernels PRIVATE -mavx2 -mfma -mf16c -mbmi2 -mno-avx512f)
endif()

add_library(infernix_deepseek_canonical_cpu STATIC
  "${CMAKE_CURRENT_LIST_DIR}/canonical_projection.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/canonical_projection_avx2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/canonical_block_decode_avx2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/canonical_fused_avx2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/canonical_team.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/canonical_expert.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/ggml_expert_avx2.cpp")
target_compile_features(infernix_deepseek_canonical_cpu PUBLIC cxx_std_20)
infernix_internal_includes(infernix_deepseek_canonical_cpu)
target_include_directories(infernix_deepseek_canonical_cpu PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
target_link_libraries(infernix_deepseek_canonical_cpu PRIVATE
  infernix_gguf_blocks_cpu infernix_ggml_cpu_kernels Threads::Threads)
set_property(TARGET infernix_deepseek_canonical_cpu PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)

if(MSVC)
  target_compile_options(infernix_deepseek_canonical_cpu PRIVATE /fp:strict /GL-)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/canonical_projection_avx2.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/canonical_block_decode_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/canonical_fused_avx2.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/ggml_expert_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  target_compile_options(infernix_deepseek_canonical_cpu PRIVATE
    -fno-fast-math -ffp-contract=off -frounding-math -fno-lto)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/canonical_projection_avx2.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/canonical_block_decode_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mno-avx512f")
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/canonical_fused_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mbmi;-mbmi2;-mno-avx512f")
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/ggml_expert_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mno-avx512f")
endif()

