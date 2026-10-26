# Immutable loading and mutable execution have separate compile owners.
add_library(infernix_model_loading STATIC registry.cpp)
target_sources(infernix_model_loading PRIVATE deepseek_v41/config.cpp deepseek_v41/gguf_storage.cpp)
target_sources(infernix_model_loading PRIVATE deepseek_v41/engram_hash.cpp)
target_sources(infernix_model_loading PRIVATE deepseek_v41/engram_rows.cpp)
target_sources(infernix_model_loading PRIVATE deepseek_v41/model.cpp)
infernix_internal_includes(infernix_model_loading)
target_link_libraries(infernix_model_loading PUBLIC infernix_artifact infernix_text infernix_ops)

add_library(infernix_model_runtime STATIC)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/engram.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/compressor.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/expert.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/expert_class_cache.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/expert_residency.cpp)
target_sources(infernix_model_runtime PRIVATE deepseek_v41/program.cpp)
infernix_internal_includes(infernix_model_runtime)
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
