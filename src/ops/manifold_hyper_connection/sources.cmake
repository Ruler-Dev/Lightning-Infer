target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/manifold_hyper_connection.cu")
# DeepSeek-V4.1 residual guard (WP3): on-device first non-finite layer flag.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/residual_finite.cu")
