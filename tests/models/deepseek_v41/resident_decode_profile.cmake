infernix_add_test(infernix_deepseek_v41_resident_decode_profile
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_resident_decode_profile.cpp"
  LIBRARIES infernix_engine infernix::json)
set_tests_properties(infernix_deepseek_v41_resident_decode_profile PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 1200)
