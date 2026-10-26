infernix_add_test(infernix_deepseek_v41_forward_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_forward.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_deepseek_v41_forward_test PROPERTIES LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 1800)
infernix_add_test(infernix_deepseek_v41_gguf_storage_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/config.cpp"
  LIBRARIES infernix_artifact)
infernix_add_test(infernix_deepseek_v41_engram_rows_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram_rows.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_rows.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_hash.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/config.cpp"
  LIBRARIES infernix_artifact infernix_core)
infernix_add_op_test(infernix_deepseek_v41_engram_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_rows.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_hash.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/config.cpp"
  LIBRARIES infernix_artifact infernix_ops infernix_gguf_blocks_cpu)
set_tests_properties(infernix_deepseek_v41_engram_test PROPERTIES LABELS "gpu" RUN_SERIAL TRUE)
infernix_add_op_test(infernix_deepseek_v41_compressor_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_compressor.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/compressor.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/config.cpp"
  LIBRARIES infernix_artifact infernix_ops)
set_tests_properties(infernix_deepseek_v41_compressor_test PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 600)
infernix_add_op_test(infernix_deepseek_v41_expert_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/expert.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/config.cpp"
  LIBRARIES infernix_artifact infernix_ops infernix_gguf_blocks_cpu)
set_tests_properties(infernix_deepseek_v41_expert_test PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 900)
infernix_add_test(infernix_deepseek_v41_engram_hash_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram_hash.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_hash.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/config.cpp"
  LIBRARIES infernix_artifact)
