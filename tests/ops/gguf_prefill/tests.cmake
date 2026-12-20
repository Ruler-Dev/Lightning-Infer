infernix_add_op_test(infernix_gguf_prefill_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf_prefill.cpp"
  LIBRARIES infernix_gguf_prefill infernix_ops)
target_include_directories(infernix_gguf_prefill_test PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
set_tests_properties(infernix_gguf_prefill_test PROPERTIES LABELS "gpu" RUN_SERIAL TRUE)
if(MSVC)
  target_compile_options(infernix_gguf_prefill_test PRIVATE /fp:strict)
endif()
add_test(NAME infernix_gguf_prefill_decomposition_cpu
  COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_LIST_DIR}/test_decomposition.py")
set_tests_properties(infernix_gguf_prefill_decomposition_cpu PROPERTIES LABELS "cpu")
