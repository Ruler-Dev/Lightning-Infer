find_package(Threads REQUIRED)

add_library(infernix_deepseek_canonical_cpu STATIC
  "${CMAKE_CURRENT_LIST_DIR}/canonical_projection.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/canonical_projection_avx2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/canonical_block_decode_avx2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/canonical_fused_avx2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/canonical_team.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/canonical_expert.cpp")
target_compile_features(infernix_deepseek_canonical_cpu PUBLIC cxx_std_20)
infernix_internal_includes(infernix_deepseek_canonical_cpu)
target_include_directories(infernix_deepseek_canonical_cpu PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
target_link_libraries(infernix_deepseek_canonical_cpu PRIVATE
  infernix_gguf_blocks_cpu Threads::Threads)
set_property(TARGET infernix_deepseek_canonical_cpu PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)

if(MSVC)
  target_compile_options(infernix_deepseek_canonical_cpu PRIVATE /fp:strict /GL-)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/canonical_projection_avx2.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/canonical_block_decode_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/canonical_fused_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  target_compile_options(infernix_deepseek_canonical_cpu PRIVATE
    -fno-fast-math -ffp-contract=off -frounding-math -fno-lto)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/canonical_projection_avx2.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/canonical_block_decode_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mno-avx512f")
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/canonical_fused_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mbmi;-mbmi2;-mno-avx512f")
endif()

