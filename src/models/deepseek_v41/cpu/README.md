# Bounded CPU expert projection sidecar

This is an unintegrated x86-64 AVX2/FMA CPU primitive, not a CPU miss service or
an addition to the public Ops. Only its dedicated test target registers these
sources; no production caller or CPU miss-service route uses them yet.

## Contract

gguf_projection_tile_avx2(format, weights, input, output) computes one token
against 1..8 contiguous expert rows. K = input.size() must be positive and
divisible by 256; N = output.size() is the tile row count. The weight span is
exactly N * (K / 256) * block_bytes original row-major GGUF bytes, including
embedded scales. Only GGUF_IQ1_M, GGUF_IQ2_XXS, GGUF_IQ2_XS are admitted.
Weights may be byte-unaligned; input/output need only their natural C++ alignment.
The three spans must be disjoint. The caller supplies valid accessible spans,
keeps read operands alive and unchanged, and owns output exclusively during a call.
Outputs overwrite their tile; no bias, activation, routing weight or accumulation
into an existing output is performed.

The caller can slice rows and tokens without changing each row's arithmetic.
The numerical domain is finite BF16 inputs, finite decoded weights, products,
and partial sums; nonfinite payloads are outside this contract, not scanned or
sanitized. gguf_projection_avx2_available() checks CPU AVX2/FMA and OS AVX state,
not the per-thread floating-point environment. An unsupported CPU throws before
entering the separately compiled AVX2 implementation. Invalid shapes, overlap,
or MXCSR rounding/FTZ/DAZ settings throw before any output write. There is no
scalar fallback advertised as AVX2 and no process-wide FP-state mutation.

## Rounding and resources

BF16 words are extended exactly to FP32 by shifting their bits, including signed
zero and subnormals. The existing qualified ops::gguf::decode_blocks produces
FP32 weights from original stored scales and tables, one block at a time. No
weight BF16 cast, activation q8 quantization, table copy, or persistent weight
repacking is introduced. Each row uses 32 FP32 FMA lanes followed by a fixed
pairwise FP32 reduction. Output remains FP32. This has the mathematical and cast
semantics of the current GGUF projection_fp32 Op, not its CUDA reduction order
or bitwise results. Its FMA rounding also differs from CUDA's unfused multiply/add.

Round-to-nearest-even and gradual underflow are required (MXCSR rounding bits
zero, FTZ and DAZ disabled); FP exceptions should remain masked as in the default
thread environment. The caller must not enable fast-math or reassociation.
The FP64 oracle criterion is abs(error) <= sum(abs(w*x))*K*2^-24 +
(K+1)*2^-150, with decoded FP32 weights and exactly represented BF16 input.
Exact one-hot tests separately exercise codec/cast seams without reduction error;
the sign of an exactly zero reduction is not a bitwise cross-device guarantee.

The compute path has no heap allocation, I/O, worker threads or residency state.
ISA detection is cached on its first call using a thread-safe local static.
Explicit kernel scratch is 3072 bytes (two 256-float blocks and 8x32 partials),
plus the existing decoder's bounded single-block scratch and compiler stack.
Work is proportional to N*K; K is caller-bounded, not subject to an artificial
model-width cap. Input conversion is shared across the tile's rows, but decoding
is still scalar and includes the existing decoder's validation/block copy. This
is a correctness-first SIMD dot kernel; no speedup or Zen 3 throughput is claimed.

## Integration and suggested verification (not performed here)

- Compile gguf_projection.cpp and the test for baseline x86-64, without AVX2.
  Compile only gguf_projection_avx2.cpp with MSVC /arch:AVX2 /fp:strict,
  or GCC/Clang -mavx2 -mfma -fno-fast-math -ffp-contract=off. Use C++20 and
  strict FP for the baseline/test too; disable cross-ISA LTO/inlining. Source
  guards reject an AVX dispatcher or an AVX-512 specialization.
- Link the existing infernix_gguf_blocks_cpu decoder, not a new copy or CUDA
  runtime. Include src and, for the test's independent unpack oracle, the
  existing third_party/ggml-quants/src header directory. The shared header's
  existing MIT license remains at third_party/ggml-quants/LICENSE.
- Build tests/models/deepseek_v41/cpu/test_gguf_projection.cpp as a separate
  CPU-only executable after authorization. Run it on the target Ryzen 9 5900X;
  run --expert-shapes separately for full synthetic 2304x5120 and 5120x2304
  projections. No model bytes or model I/O are needed. Exit 77 means numerical
  tests skipped on a CPU lacking AVX2/FMA (after safe-rejection validation).
- Run under ASan/UBSan where supported; test a non-AVX2 host/VM to check safe
  rejection. Check assembly for AVX2/FMA only in the specialized object and
  absence of AVX-512/VNNI. The default suite checks FP-state rejection and
  preservation, source/canary integrity, exact per-row slice determinism and an
  independent FP64 dot oracle (shared immutable codebooks, separate unpack).
- Default numerical fixtures include N=1,2,7,8,9,17; K=256,512,768,2304,5120;
  alternating signs; zero, subnormal, normal and maximum finite signed FP16
  scales; every codebook index and all IQ2 sign indices; IQ1 delta signs and
  local scales; one-hot BF16/FP32 seams and every finite BF16 bit pattern.
  Codebooks are shared oracle inputs, not independently rederived tables.
  These cases do not exhaust all grid/sign/scale cross-products or replace
  the existing separately qualified block-codec suite.
- Main should wire existing expert ownership/scheduling to row tiles and retain
  existing BF16 activation seams between gate/up, clamped SwiGLU and down. This
  primitive does not implement SwiGLU or any residency/runtime framework.
- After numerical qualification, measure CPU tile latency and whole-miss service
  costs separately before choosing CPU versus upload. CPU affinity/CCD scheduling,
  admission budgets and cancellation belong to the existing caller/runtime.

Main-session verification on 2026-10-26: Release MSVC 19.44 build and the complete
default suite plus --expert-shapes passed on the Ryzen 9 5900X. The registered
CTest default suite also passed. Log: phase3-sidecar-tests-20261026.log in the
external project handoff directory. An initially missing test-only codebook
include path was fixed before these runs. No GPU, model payload, CPU service
performance, sanitizer or non-AVX2-host result is claimed. Phase-4 CPU miss-service
integration remains incomplete, including CPU/GPU placement equivalence.
