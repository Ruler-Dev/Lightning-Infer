target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/manifold_hyper_connection.cu")
# DeepSeek-V4.1 residual guard (WP3): on-device first non-finite layer flag.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/residual_finite.cu")
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/mean.cu")
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/mean.cu" PROPERTIES
  COMPILE_OPTIONS "--fmad=false;--ftz=false")
