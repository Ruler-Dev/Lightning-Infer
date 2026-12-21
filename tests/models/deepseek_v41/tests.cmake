infernix_add_test(infernix_deepseek_v41_kv_experts_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_experts.cpp"
  LIBRARIES infernix_core)
infernix_add_test(infernix_deepseek_v41_canonical_cpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/cpu/test_canonical_projection.cpp"
  LIBRARIES infernix_deepseek_canonical_cpu)
target_include_directories(infernix_deepseek_v41_canonical_cpu_test PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
if(MSVC)
  target_compile_options(infernix_deepseek_v41_canonical_cpu_test PRIVATE /fp:strict /GL-)
else()
  target_compile_options(infernix_deepseek_v41_canonical_cpu_test PRIVATE
    -fno-fast-math -ffp-contract=off -frounding-math)
endif()
set_tests_properties(infernix_deepseek_v41_canonical_cpu_test PROPERTIES SKIP_RETURN_CODE 77)
infernix_add_test(infernix_deepseek_v41_canonical_fused_cpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/cpu/test_canonical_fused.cpp"
  LIBRARIES infernix_deepseek_canonical_cpu)
target_include_directories(infernix_deepseek_v41_canonical_fused_cpu_test PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
if(MSVC)
  target_compile_options(infernix_deepseek_v41_canonical_fused_cpu_test PRIVATE /fp:strict /GL-)
else()
  target_compile_options(infernix_deepseek_v41_canonical_fused_cpu_test PRIVATE
    -fno-fast-math -ffp-contract=off -frounding-math)
endif()
set_tests_properties(infernix_deepseek_v41_canonical_fused_cpu_test PROPERTIES
  LABELS "cpu" SKIP_RETURN_CODE 77 TIMEOUT 900)
# ggml CPU expert path (INFERNIX_DEEPSEEK_CPU_GGML=1) vs the canonical path; --real, --bench.
infernix_add_test(infernix_deepseek_v41_cpu_ggml_expert_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/cpu/test_cpu_ggml_expert.cpp"
  LIBRARIES infernix_deepseek_canonical_cpu infernix_ggml_cpu_kernels)
target_include_directories(infernix_deepseek_v41_cpu_ggml_expert_test PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
if(MSVC)
  target_compile_options(infernix_deepseek_v41_cpu_ggml_expert_test PRIVATE /fp:strict /GL-)
else()
  target_compile_options(infernix_deepseek_v41_cpu_ggml_expert_test PRIVATE
    -fno-fast-math -ffp-contract=off -frounding-math)
endif()
set_tests_properties(infernix_deepseek_v41_cpu_ggml_expert_test PROPERTIES
  LABELS "cpu" SKIP_RETURN_CODE 77 TIMEOUT 300)
infernix_add_test(infernix_deepseek_v41_tokenizer_adapter_cpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer_adapter_cpu.cpp"
  LIBRARIES infernix_model_runtime)
infernix_add_test(infernix_deepseek_v41_engine_generation_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_generation.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_deepseek_v41_engine_generation_test PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 1800)
infernix_add_test(infernix_deepseek_v41_artifact_frontend_cpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_artifact_frontend_cpu.cpp"
  LIBRARIES infernix_model_runtime infernix_serve)
set_tests_properties(infernix_deepseek_v41_artifact_frontend_cpu_test PROPERTIES SKIP_RETURN_CODE 77)
infernix_add_test(infernix_deepseek_v41_frontend_execution_adapter_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend_execution_adapter.cpp"
  LIBRARIES infernix_model_runtime)
infernix_add_test(infernix_deepseek_v41_engine_adapter_cpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_adapter_cpu.cpp"
  LIBRARIES infernix_engine infernix_artifact)
infernix_add_test(infernix_deepseek_v41_expert_host_budget_test
  SOURCES "${PROJECT_SOURCE_DIR}/tests/test_expert_host_budget.cpp")
infernix_add_test(infernix_deepseek_v41_prefix_state_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_state_cache.cpp"
    "${PROJECT_SOURCE_DIR}/src/runtime/prefix_cache/block_hash.cpp")
infernix_add_test(infernix_deepseek_v41_prefill_memory_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_memory.cpp")
infernix_add_test(infernix_deepseek_v41_cpu_miss_policy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cpu_miss_policy.cpp")
infernix_add_test(infernix_deepseek_v41_expert_reuse_policy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_reuse_policy.cpp")
infernix_add_test(infernix_deepseek_v41_prefill_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_plan.cpp")
# Expert-major prefill MoE placement and packing (INFERNIX_DEEPSEEK_PREFILL_EXPERT_MAJOR): host only.
infernix_add_test(infernix_deepseek_v41_prefill_expert_major_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_expert_major.cpp")
# Expert-major grouped kernels vs ds4_routed_experts (bitwise per row) and the route-order combine
# vs manifold_hc_post; with --bench, microseconds per row on each GPU. Synthetic weights.
infernix_add_test(infernix_deepseek_v41_prefill_experts_gpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_experts.cu"
  LIBRARIES infernix_model_runtime infernix_deepseek_ds4_experts infernix_ops)
set_tests_properties(infernix_deepseek_v41_prefill_experts_gpu_test PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 300)
# Batched DSpark verification undo helpers (INFERNIX_DEEPSEEK_DSPARK_BATCHED): host only.
infernix_add_test(infernix_deepseek_v41_verification_undo_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_verification_undo.cpp")
# Lean decode schedule helpers (INFERNIX_DEEPSEEK_LEAN_DECODE): host only.
infernix_add_test(infernix_deepseek_v41_decode_lean_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_decode_lean.cpp")
# Sync-lean CPU-lane gate kernel (INFERNIX_DEEPSEEK_SYNC_LEAN): synthetic, every GPU.
infernix_add_test(infernix_deepseek_v41_lane_gate_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lane_gate.cpp"
  LIBRARIES infernix_deepseek_ds4_experts infernix_cuda_runtime)
set_tests_properties(infernix_deepseek_v41_lane_gate_test PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 120)
# Decode-shaped DSpark verification helpers (INFERNIX_DEEPSEEK_DSPARK_VERIFY_LEAN): the plan is
# host only (default run); --gpu adds the synthetic copy/combine kernel checks.
infernix_add_test(infernix_deepseek_v41_verify_lean_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_verify_lean.cpp"
  LIBRARIES infernix_deepseek_ds4_experts infernix_cuda_runtime)
# Source-miss staging (INFERNIX_DEEPSEEK_MISS_PREFETCH) on a synthetic shard: CPU and disk only.
infernix_add_test(infernix_deepseek_v41_miss_stager_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_miss_stager.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/expert_miss_stager.cpp"
  LIBRARIES infernix_core)
set_tests_properties(infernix_deepseek_v41_miss_stager_test PROPERTIES LABELS "cpu" TIMEOUT 120)
infernix_add_test(infernix_deepseek_v41_prefetch_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_prefetch.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/expert_prefetch.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/expert_class_cache.cpp"
  LIBRARIES infernix_qwen4_exp_expert_cache)
infernix_add_test(infernix_deepseek_v41_tail_tier_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_tail_tier.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/expert_tail_tier.cpp"
  LIBRARIES infernix_qwen4_exp_expert_cache)
set_tests_properties(infernix_deepseek_v41_tail_tier_test PROPERTIES LABELS "cpu" TIMEOUT 120)
# WP2: exchange and background-move mechanics with real CUDA copies (no model file).
infernix_add_test(infernix_deepseek_v41_exchange_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_exchange_cuda.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/expert_prefetch.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/expert_class_cache.cpp"
  LIBRARIES infernix_qwen4_exp_expert_cache infernix_cuda_runtime)
set_tests_properties(infernix_deepseek_v41_exchange_cuda_test PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 300)
# WP2: ExpertResidency exchange, prompt freeze and background moves on a synthetic GGUF layout.
infernix_add_test(infernix_deepseek_v41_residency_exchange_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_residency_exchange.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_deepseek_v41_residency_exchange_test PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 300)
infernix_add_test(infernix_deepseek_v41_cpu_projection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/cpu/test_gguf_projection.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/cpu/gguf_projection.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/cpu/gguf_projection_avx2.cpp"
  LIBRARIES infernix_gguf_blocks_cpu)
target_include_directories(infernix_deepseek_v41_cpu_projection_test PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
if(MSVC)
  set_source_files_properties(
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/cpu/gguf_projection_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  set_source_files_properties(
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/cpu/gguf_projection_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()
set_tests_properties(infernix_deepseek_v41_cpu_projection_test PROPERTIES SKIP_RETURN_CODE 77)
infernix_op_oracle_options(infernix_deepseek_v41_cpu_projection_test)
infernix_add_test(infernix_deepseek_v41_frontend_chat_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend_chat.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/frontend/chat_template.cpp"
  LIBRARIES infernix_jinja infernix::json)
set_tests_properties(infernix_deepseek_v41_frontend_chat_test PROPERTIES SKIP_RETURN_CODE 77)
infernix_add_test(infernix_deepseek_v41_frontend_dsml_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend_dsml.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/frontend/dsml.cpp"
  LIBRARIES infernix::json)
infernix_add_test(infernix_deepseek_v41_output_session_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_output_session.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/frontend/output_session.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/frontend/dsml.cpp"
  LIBRARIES infernix::json)
include("${CMAKE_CURRENT_LIST_DIR}/resident_decode_profile.cmake")
infernix_add_test(infernix_deepseek_v41_forward_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_forward.cpp"
  LIBRARIES infernix_model_runtime)
infernix_add_test(infernix_deepseek_v41_class_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_class_cache.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/expert_class_cache.cpp"
  LIBRARIES infernix_qwen4_exp_expert_cache)
set_tests_properties(infernix_deepseek_v41_forward_test PROPERTIES LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 1800)
infernix_add_test(infernix_deepseek_v41_gguf_storage_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/config.cpp"
  LIBRARIES infernix_artifact)
infernix_add_test(infernix_deepseek_v41_engram_rows_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram_rows.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_rows.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_direct.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_hash.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/config.cpp"
  LIBRARIES infernix_artifact infernix_core)
infernix_add_op_test(infernix_deepseek_v41_engram_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_rows.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_direct.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_hash.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/config.cpp"
  LIBRARIES infernix_artifact infernix_ops infernix_gguf_blocks_cpu)
set_tests_properties(infernix_deepseek_v41_engram_test PROPERTIES LABELS "gpu" RUN_SERIAL TRUE)
infernix_add_op_test(infernix_deepseek_v41_compressor_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_compressor.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_deepseek_v41_compressor_test PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 600)
infernix_add_op_test(infernix_deepseek_v41_expert_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/expert.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/config.cpp"
  LIBRARIES infernix_artifact infernix_ops infernix_gguf_blocks_cpu infernix_deepseek_canonical_cpu)
set_tests_properties(infernix_deepseek_v41_expert_test PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 900)
infernix_add_test(infernix_deepseek_v41_canonical_block_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/cpu/test_canonical_block_decode.cpp"
  LIBRARIES infernix_deepseek_canonical_cpu)
target_include_directories(infernix_deepseek_v41_canonical_block_test PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
set_property(TARGET infernix_deepseek_v41_canonical_block_test PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
if(MSVC)
  target_compile_options(infernix_deepseek_v41_canonical_block_test PRIVATE /fp:strict /GL-)
else()
  target_compile_options(infernix_deepseek_v41_canonical_block_test PRIVATE
    -fno-fast-math -ffp-contract=off -frounding-math -fno-lto)
endif()
set_tests_properties(infernix_deepseek_v41_canonical_block_test PROPERTIES
  LABELS "cpu" SKIP_RETURN_CODE 77 TIMEOUT 180)
infernix_add_test(infernix_deepseek_v41_engram_hash_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram_hash.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_hash.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/config.cpp"
  LIBRARIES infernix_artifact)

infernix_add_test(infernix_deepseek_v41_attention_metrics_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attention_metrics.cpp")
set_tests_properties(infernix_deepseek_v41_attention_metrics_test PROPERTIES LABELS "cpu")
# WP3: CPU lane (host-only, bitwise vs main thread) and the on-device residual guard (GPU).
infernix_add_test(infernix_deepseek_v41_cpu_lane_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cpu_lane.cpp"
  LIBRARIES infernix_deepseek_canonical_cpu)
target_include_directories(infernix_deepseek_v41_cpu_lane_test PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src" "${CMAKE_CURRENT_LIST_DIR}/cpu")
if(MSVC)
  target_compile_options(infernix_deepseek_v41_cpu_lane_test PRIVATE /fp:strict /GL-)
else()
  target_compile_options(infernix_deepseek_v41_cpu_lane_test PRIVATE
    -fno-fast-math -ffp-contract=off -frounding-math)
endif()
set_tests_properties(infernix_deepseek_v41_cpu_lane_test PROPERTIES
  LABELS "cpu" SKIP_RETURN_CODE 77 TIMEOUT 300)
infernix_add_test(infernix_deepseek_v41_residual_finite_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_residual_finite.cpp"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_deepseek_v41_residual_finite_test PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 120)
infernix_add_test(infernix_deepseek_v41_schedule_toggles_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_schedule_toggles.cpp"
  LIBRARIES infernix_model_runtime)

infernix_add_test(infernix_deepseek_v41_dspark_model_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dspark_model.cpp"
  LIBRARIES infernix_model_loading infernix_core)
set_tests_properties(infernix_deepseek_v41_dspark_model_test PROPERTIES LABELS "cpu" TIMEOUT 120)
infernix_add_test(infernix_deepseek_v41_dspark_program_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dspark_program.cpp"
  LIBRARIES infernix_model_runtime)
infernix_op_oracle_options(infernix_deepseek_v41_dspark_program_test)
if(MSVC)
  target_compile_options(infernix_deepseek_v41_dspark_program_test PRIVATE /fp:strict)
endif()
set_tests_properties(infernix_deepseek_v41_dspark_program_test PROPERTIES LABELS "cpu" TIMEOUT 120)
infernix_add_test(infernix_deepseek_v41_dspark_decode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dspark_decode.cpp"
  LIBRARIES infernix_runtime_support)
infernix_op_oracle_options(infernix_deepseek_v41_dspark_decode_test)
if(MSVC)
  target_compile_options(infernix_deepseek_v41_dspark_decode_test PRIVATE /fp:strict)
endif()
set_tests_properties(infernix_deepseek_v41_dspark_decode_test PROPERTIES LABELS "cpu" TIMEOUT 120)
infernix_add_test(infernix_deepseek_v41_dspark_forward_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dspark_forward.cpp"
  LIBRARIES infernix_model_runtime)
infernix_op_oracle_options(infernix_deepseek_v41_dspark_forward_test)
if(MSVC)
  target_compile_options(infernix_deepseek_v41_dspark_forward_test PRIVATE /fp:strict)
endif()
set_tests_properties(infernix_deepseek_v41_dspark_forward_test PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 300)
# Engram row fetch on the real model files: mmap faults vs direct reads at queue depth (no GPU;
# needs the artifact path, skipped without it).
infernix_add_test(infernix_deepseek_v41_engram_direct_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/bench_engram_direct.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_rows.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_direct.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_hash.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/config.cpp"
  LIBRARIES infernix_artifact infernix_core)
set_tests_properties(infernix_deepseek_v41_engram_direct_bench PROPERTIES
  LABELS "manual" SKIP_RETURN_CODE 77)
# Offline Engram row-stream replay of a benchmark conversation (cache hit rates; no table reads).
infernix_add_test(infernix_deepseek_v41_engram_replay
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/bench_engram_replay.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram_hash.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/gguf_storage.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/config.cpp"
  LIBRARIES infernix_artifact infernix_core)
# Standalone unbuffered random-read latency microbench (any file; offsets list or random).
infernix_add_test(infernix_deepseek_v41_engram_stall_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/bench_engram_stall.cpp"
  LIBRARIES infernix_core)
set_tests_properties(infernix_deepseek_v41_engram_stall_bench PROPERTIES
  LABELS "manual" SKIP_RETURN_CODE 77)
set_tests_properties(infernix_deepseek_v41_engram_replay PROPERTIES
  LABELS "manual" SKIP_RETURN_CODE 77)
# ds4-imported routed-expert kernels vs ExpertBlock: bandwidth + numerics (synthetic blocks).
infernix_add_test(infernix_deepseek_v41_ds4_experts_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/bench_ds4_experts.cu"
  LIBRARIES infernix_model_runtime infernix_deepseek_ds4_experts infernix_ops)
set_tests_properties(infernix_deepseek_v41_ds4_experts_bench PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 600)
# Decode-layer attention/HC microbenchmark (synthetic weights, real shapes) + exactness dump/compare.
infernix_add_test(infernix_deepseek_v41_decode_layer_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/bench_decode_layer.cu"
  LIBRARIES infernix_model_runtime infernix_deepseek_ds4_experts infernix_ops)
set_tests_properties(infernix_deepseek_v41_decode_layer_bench PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 600)
