infernix_add_test(infernix_deepseek_v41_resident_decode_profile
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_resident_decode_profile.cpp"
  LIBRARIES infernix_engine infernix_artifact infernix::json CUDA::cudart)
set_tests_properties(infernix_deepseek_v41_resident_decode_profile PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 1200)
# CPU-only: option whitelist/parser, environment protocol, residency fingerprints and an
# end-to-end --dry-run of a prime+ABBA variant plan (clean and with an injected ID divergence).
add_test(NAME infernix_deepseek_v41_resident_decode_profile_self_test
  COMMAND infernix_deepseek_v41_resident_decode_profile --self-test)
set_tests_properties(infernix_deepseek_v41_resident_decode_profile_self_test PROPERTIES TIMEOUT 120)
