# Original-GGUF FP32 projection candidate (phase 4)

Status after MAIN integration (2026-10-26 evening): **compiled and linked,
not GPU-tested, qualified or performance-measured**. The worker added files below the two
`gguf_decode_fast` directories. It changes no shared dispatch, CMake, Program,
residency, Qwen code or binaries. MAIN owns integration and opt-in policy.
No build, GPU call, benchmark or model-payload read was performed during authoring.

MAIN registered the kernel archive and test in tests.cmake and built them with
six BelowNormal jobs. The archive is linked ONLY into the test, not infernix_ops
or product dispatch. Production Qwen is still active, so no test execution or
payload read is authorized yet. The CMake snippet below is a prospective product
integration example, not a statement that its infernix_ops dependency is enabled.

## Scope and arithmetic

`src/ops/gguf_decode_fast/projection.h` is a private implementation API for the
existing `projection_fp32` Weight contract, not a second model runtime or new Op.
`try_gguf_projection_fp32(input, weight, output, stream)` supports original
IQ2_XS/IQ3_XXS embedded-scale blocks, BF16 contiguous `[K,T]` and FP32 contiguous
`[N,T]`, all positive N/T, and positive K divisible by 256. Other formats return
false before validation or CUDA use; invalid views of supported formats throw.
Weight bytes remain unchanged, including original FP16 scales. There is no q8_1
activation conversion, BF16 weight rounding, hidden allocation or workspace.

The CUDA implementation decodes into registers and multiplies immediately. Four
rows share a CTA; each row retains the old 64-lane association. Per-block shared
decoded arrays, format switches and two per-block CTA barriers are removed. A
final two-warp reduction retains the old association. Grid-stride job indexing is
64-bit; row and column tails do not access missing operands. No SM-count query,
cross-CTA partials, atomics or persistent state affect results.

The old GPU implementation is **FP32, not FP64**:
`src/ops/linear/gguf/gguf_dispatch.cu`, `linear_kernel`, widens BF16, decodes into
`shared float decoded[256]` and accumulates FP32. Its IQ scalar decoders are in
`src/ops/linear/gguf/blocks_cuda.cuh`. Its owning manifest explicitly sets
`--fmad=false --ftz=false`. CPU `gguf_projection_avx2.cpp` calls scalar
`blocks_cpu.cpp` decoding, then FP32 AVX2 FMA. These are source observations, not
performance measurements; the new candidate targets the GPU route only.

The candidate uses explicit RN FP32 multiply and add intrinsics, **not FMA**,
with the same lane progression and reduction as the current GPU implementation.
Compile without fast math/FTZ. Every column must be bitwise independent of T,
column position, device SM count and graph/eager execution. Bitwise agreement with
the old GPU route is an extra regression requirement, not a numerical oracle.

The independent oracle reads little-endian wire fields itself and shares only
the canonical fixed GGML codebook constants, not production decoders or dot
products. It widens represented BF16 exactly and evaluates the complete FP64 dot
over represented FP32 weights. Every output of the candidate, old GPU baseline
and public projection is checked independently:

```
abs(actual - dot64) <= sum(abs(w_hat * x_bf16)) * K * 2^-24
```

This is the existing `projection_fp32` normal-range tolerance, not a looser
candidate-specific threshold. Explicit gradual-underflow probes additionally
allow `(K+1)*2^-150` (the same allowance used by native FP32 projection tests).
Nonfinite inputs/scales/products/accumulations are outside this finite-domain
qualification; nonfinite results fail. Zero bounds demand exact numerical zero.
No relative-only tolerance or reference rounding is used. Original byte extents
are never sanitized to make them pass.

MXFP4 is intentionally not included: its 17-byte blocks and 32-value arithmetic
need a separate mapping/qualification. This candidate is SIMT GEMV-oriented;
although it preserves all T semantics, it is not an optimized prefill GEMM.
Small-N occupancy and high-T weight reuse remain measurement questions. No speed
claim, Qwen runtime parity claim, or whole-Engine improvement is established.

MAIN's workload clarification: the 2.00 bpw experts are predominantly IQ1_M,
IQ2_XXS and IQ2_XS; IQ3_XXS/MXFP4 primarily serve non-expert projections. This
contribution therefore accelerates only the IQ2_XS portion of those expert
formats. IQ1_M/IQ2_XXS fast paths and Tensor Core GEMM remain higher-priority
follow-ups before evaluating the end-to-end benchmark goals. They are not
implemented or claimed by this turn.

## Integration by MAIN (not applied here)

Keep the current public dispatch unchanged and call the private API only from
the explicitly authorized opt-in integration. A false return leaves the existing
projection available; do not swallow validation/launch exceptions as fallbacks.
Until integration, the suite invokes the candidate directly and the public entry
as a baseline. Public correctness alone does not prove public route reachability.
After a future production selection, requalify through its actual public route.

The following are proposed snippets for MAIN's existing manifests, **not new
CMake files** and not commands executed by this contribution:

```cmake
add_library(infernix_gguf_decode_fast STATIC
  "${PROJECT_SOURCE_DIR}/src/ops/gguf_decode_fast/projection.cu")
infernix_internal_includes(infernix_gguf_decode_fast)
infernix_cuda_non_rdc_archive(infernix_gguf_decode_fast)
target_include_directories(infernix_gguf_decode_fast PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
target_compile_options(infernix_gguf_decode_fast PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
  $<$<COMPILE_LANGUAGE:CUDA>:--ftz=false>)
target_link_libraries(infernix_gguf_decode_fast PRIVATE
  infernix_core infernix_cuda_runtime)
target_link_libraries(infernix_ops PRIVATE infernix_gguf_decode_fast)

infernix_add_op_test(infernix_gguf_decode_fast_test
  SOURCES "${PROJECT_SOURCE_DIR}/tests/ops/gguf_decode_fast/test_projection.cpp"
  LIBRARIES infernix_ops infernix_gguf_decode_fast)
target_include_directories(infernix_gguf_decode_fast_test PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
if(MSVC)
  target_compile_options(infernix_gguf_decode_fast_test PRIVATE /fp:strict)
endif()
set_tests_properties(infernix_gguf_decode_fast_test PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
```

Use the already configured CUDA 13 / C++20 toolchain. The fixed GGML tables are
included from their existing source, not copied; their license remains at
`third_party/ggml-quants/LICENSE` (read before implementation).

Only after explicit permission that the machine is free: reconfigure MAIN's
build with its existing options, then below-normal priority and at most 8 jobs:

```powershell
cmake --build build-windows --target infernix_gguf_decode_fast_test -j 8
```

Before **each** GPU invocation, MAIN must acquire `C:\AI\infernix\gpu.lock`, write
its owner, and satisfy all contract process/VRAM/game/power-plan gates. In
particular do not run beside production Qwen PID31504. Do not kill it. Execute
the produced test executable from its actual build output directory, one GPU at
a time (use `$exe` for its verified path):

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:INFERNIX_NUMERICS_SMS = '70'
& $exe --device 0 --dump "$PWD\gguf-fast-gpu0.f32"
& $exe --device 1 --dump "$PWD\gguf-fast-gpu1.f32"
Get-FileHash .\gguf-fast-gpu0.f32, .\gguf-fast-gpu1.f32 -Algorithm SHA256
```

Each dump destination must be new. Dumps contain every initial candidate output
in deterministic case order. Compare their complete bytes/hashes; the test also
checks every output against FP64 and the old/public GPU routes on each device.
No lock is acquired automatically by the executable. Release only your verified
lock ownership after each run, as required by the workspace contract.

## Cases and original bytes

The default suite does not open any model file. It covers both formats, small
and ragged N, K=256/512/768/1280/2304/5120/16384, T=1/2/3/17/256, scale/sign/grid
sweeps (including FP16 zeros/subnormals/max finite), basis vectors, cancellation,
signed zeros, BF16/subnormal FP32 products, `[2304,5120]` and `[5120,2304]`, and a
262145-row case forcing the capped-grid stride. Every column is also checked as
an individual call. Graph cases replay three times, change the input between
replays, and check candidate and public outputs with the complete FP64 oracle.
Device input/weight bytes and input/output guards must remain unchanged.
Invalid payload, alignment, layout, shape, dtype and alias views are rejected.

MAIN can supply a **verified absolute byte offset of actual tensor/expert data**
in an explicitly selected original shard. The test reads exactly
`N*(K/256)*74` or `N*(K/256)*98` bytes, capped at 64 MiB, read-only, without
repacking or dequantizing the file in advance. It does not guess names, locate
tensor metadata, walk directories, or prove that a supplied offset has the
declared type/shape. MAIN must resolve that metadata from the existing GGUF
index. No stored tensor source has been read during this task.

```powershell
& $exe --device 0 --original IQ2_XS $shard $absoluteByteOffset 2304 5120 3
& $exe --device 1 --original IQ3_XXS $shard $absoluteByteOffset $N $K 3
```

Use separate verified extents for each type, both GPUs, and representative real
projection shapes. Passing only synthetic cases is not originalbytes evidence.
An original-mode run performs the same FP64/baseline/public/column/graph/guard
checks over the exact supplied bytes; graph input changes do not alter weights.

`--benchmark` is opt-in and follows conformance for each measured case:

```powershell
& $exe --device 0 --benchmark
& $exe --device 1 --original IQ2_XS $shard $absoluteByteOffset 2304 5120 1 --benchmark
```

This temporary candidate comparison uses the old `gguf::linear_dispatch` and the
private candidate with identical operands, stream and warm/reused device data:
8 paired warmups, 7 alternating-order samples, 64 eager launches per sample,
CUDA-event times per call. It reports median/min/max for both and
candidate/baseline ratios at each case; include slowdowns, not just winners.
It is not cold-weight bandwidth, graph latency, public opt-in-route timing or
Engine throughput. MAIN must measure the eventual integrated route separately
before any production performance/qualification claim.
