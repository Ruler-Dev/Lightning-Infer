# Mistral 5 (branch mistral5). CPU-only tests; data derived from a model GGUF is passed by path.
infernix_add_test(infernix_mistral5_tekken_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tekken.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/mistral5/frontend/tekken.cpp"
  LIBRARIES infernix_text infernix::json)
target_include_directories(infernix_mistral5_tekken_test PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
set_tests_properties(infernix_mistral5_tekken_test PROPERTIES LABELS "cpu" SKIP_RETURN_CODE 77)
infernix_add_test(infernix_mistral5_chat_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_chat.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/mistral5/frontend/chat.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/mistral5/frontend/tekken.cpp"
  LIBRARIES infernix_text infernix::json)
target_include_directories(infernix_mistral5_chat_test PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
set_tests_properties(infernix_mistral5_chat_test PROPERTIES LABELS "cpu" SKIP_RETURN_CODE 77)
infernix_add_test(infernix_mistral5_gguf_storage_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/mistral5/gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/mistral5/config.cpp"
  LIBRARIES infernix_artifact)
set_tests_properties(infernix_mistral5_gguf_storage_test PROPERTIES LABELS "cpu")
# The CPU reference forward (oracle of the GPU program) as a library for tests and tools.
add_library(infernix_mistral5_reference STATIC
  "${PROJECT_SOURCE_DIR}/src/models/mistral5/reference/forward.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/mistral5/gguf_storage.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/mistral5/config.cpp")
infernix_test_includes(infernix_mistral5_reference)
target_link_libraries(infernix_mistral5_reference PUBLIC infernix_artifact infernix_gguf_blocks_cpu Threads::Threads)
infernix_op_oracle_options(infernix_mistral5_reference)
infernix_add_test(infernix_mistral5_reference_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_reference_forward.cpp"
  LIBRARIES infernix_mistral5_reference)
set_tests_properties(infernix_mistral5_reference_test PROPERTIES LABELS "cpu" SKIP_RETURN_CODE 77)
add_executable(infernix_mistral5_reference_run "${CMAKE_CURRENT_LIST_DIR}/reference_run.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/mistral5/frontend/chat.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/mistral5/frontend/tekken.cpp")
infernix_test_includes(infernix_mistral5_reference_run)
target_include_directories(infernix_mistral5_reference_run PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(infernix_mistral5_reference_run PRIVATE infernix_mistral5_reference infernix_text infernix::json)
infernix_add_test(infernix_mistral5_program_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_program.cpp"
  LIBRARIES infernix_mistral5 infernix_mistral5_reference)
set_tests_properties(infernix_mistral5_program_test PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
add_executable(infernix_mistral5_run "${CMAKE_CURRENT_LIST_DIR}/run.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/mistral5/mtp.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/mistral5/frontend/chat.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/mistral5/frontend/tekken.cpp")
infernix_test_includes(infernix_mistral5_run)
target_include_directories(infernix_mistral5_run PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(infernix_mistral5_run PRIVATE infernix_mistral5 infernix_text infernix::json)
infernix_add_test(infernix_mistral5_cpu_expert_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cpu_expert.cpp"
  LIBRARIES infernix_mistral5_cpu infernix_gguf_blocks_cpu)
set_tests_properties(infernix_mistral5_cpu_expert_test PROPERTIES SKIP_RETURN_CODE 77)
add_executable(infernix_mistral5_expert_check "${CMAKE_CURRENT_LIST_DIR}/expert_check.cpp")
infernix_test_includes(infernix_mistral5_expert_check)
target_link_libraries(infernix_mistral5_expert_check PRIVATE infernix_mistral5 infernix::json)
infernix_add_test(infernix_mistral5_nano_nvfp4_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nano_nvfp4.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/mistral5/nano_storage.cpp"
  LIBRARIES infernix_mistral5_kernels infernix_artifact infernix_core infernix_cuda_runtime)
set_tests_properties(infernix_mistral5_nano_nvfp4_test PROPERTIES LABELS "gpu")
infernix_add_test(infernix_mistral5_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernels.cpp"
  LIBRARIES infernix_mistral5_kernels infernix_gguf_blocks_cpu infernix_core infernix_cuda_runtime)
set_tests_properties(infernix_mistral5_kernels_test PROPERTIES LABELS "gpu")
infernix_add_test(infernix_mistral5_mtp_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/mistral5/mtp.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/mistral5/frontend/chat.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/mistral5/frontend/tekken.cpp"
  LIBRARIES infernix_mistral5 infernix_mistral5_reference infernix_text infernix::json)
target_include_directories(infernix_mistral5_mtp_test PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
set_tests_properties(infernix_mistral5_mtp_test PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)

infernix_add_test(infernix_mistral5_sparse_down_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_down.cpp"
  LIBRARIES infernix_mistral5_cpu infernix_gguf_blocks_cpu infernix_ggml_cpu_kernels)
set_tests_properties(infernix_mistral5_sparse_down_test PROPERTIES LABELS "cpu" SKIP_RETURN_CODE 77)
if(MSVC)
  target_compile_options(infernix_mistral5_sparse_down_test PRIVATE /arch:AVX2)
else()
  target_compile_options(infernix_mistral5_sparse_down_test PRIVATE -mavx2 -mfma -mf16c)
endif()

infernix_add_test(infernix_mistral5_nano_dense_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nano_dense.cpp"
  LIBRARIES infernix_mistral5_kernels infernix_core infernix_cuda_runtime)
set_tests_properties(infernix_mistral5_nano_dense_test PROPERTIES LABELS "gpu")

infernix_add_test(infernix_mistral5_nano_group_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nano_group.cpp"
  LIBRARIES infernix_mistral5_kernels infernix_core infernix_cuda_runtime)
set_tests_properties(infernix_mistral5_nano_group_test PROPERTIES LABELS "gpu")
