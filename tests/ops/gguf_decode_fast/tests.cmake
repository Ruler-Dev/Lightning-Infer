infernix_add_op_test(infernix_gguf_decode_fast_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_projection.cpp"
  LIBRARIES infernix_ops infernix_gguf_decode_fast)
target_include_directories(infernix_gguf_decode_fast_test PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
if(MSVC)
  target_compile_options(infernix_gguf_decode_fast_test PRIVATE /fp:strict)
endif()
set_tests_properties(infernix_gguf_decode_fast_test PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME infernix_gguf_decode_fast_host_test
  COMMAND infernix_gguf_decode_fast_test --host-only)
set_tests_properties(infernix_gguf_decode_fast_host_test PROPERTIES LABELS "cpu" TIMEOUT 180)
add_test(NAME infernix_gguf_decode_fast_case_inventory_test
  COMMAND infernix_gguf_decode_fast_test --format Q5_K --case real-up --list)
set_tests_properties(infernix_gguf_decode_fast_case_inventory_test PROPERTIES
  LABELS "cpu" TIMEOUT 10 PASS_REGULAR_EXPRESSION "selected_cases=6")
add_test(NAME infernix_gguf_decode_fast_empty_selection_test
  COMMAND infernix_gguf_decode_fast_test --format Q5_K --case narrow --list)
set_tests_properties(infernix_gguf_decode_fast_empty_selection_test PROPERTIES
  LABELS "cpu" TIMEOUT 10 WILL_FAIL TRUE)

# GEMV v2 (WP4): bitwise vs canonical projection_fp32 and the previous fast kernel.
infernix_add_op_test(infernix_gguf_gemv_v2_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemv_v2.cpp"
  LIBRARIES infernix_ops infernix_gguf_decode_fast)
target_include_directories(infernix_gguf_gemv_v2_test PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
if(MSVC)
  target_compile_options(infernix_gguf_gemv_v2_test PRIVATE /fp:strict)
endif()
set_tests_properties(infernix_gguf_gemv_v2_test PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME infernix_gguf_gemv_v2_host_test COMMAND infernix_gguf_gemv_v2_test --host-only)
set_tests_properties(infernix_gguf_gemv_v2_host_test PROPERTIES LABELS "cpu" TIMEOUT 60)
