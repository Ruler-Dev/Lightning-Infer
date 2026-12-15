# Bounded CPU expert projection sidecar

This is an unintegrated x86-64 AVX2/FMA CPU primitive, not a CPU miss service or
an addition to the public Ops. Only its dedicated test target registers these
sources; no production caller or CPU miss-service route uses them yet.

## Contract

gguf_projection_tile_avx2(format, weights, input, output) computes one token
against 1..8 contiguous expert rows. K = input.size() must be positive and
divisible by 256; N = output.size() is the tile row count. The weight span is
exactly N * (K / 256) * block_bytes original row-major GGUF bytes, including
embedded scales. Only GGUF_IQ1_M, GGUF_IQ2_XXS, GGUF_IQ2_XS, GGUF_IQ2_S, GGUF_IQ3_XXS,
GGUF_IQ3_S and GGUF_MXFP4 are admitted (the canonical path uses the same list; MXFP4 is read
as 256-value groups of eight 17-byte blocks and reduced with 32 canonical lanes, matching the
GPU's 32 active lanes for 32-value blocks).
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

# Canonical CPU expert path: tile and fused kernels

`canonical_expert.h` computes routed experts on the CPU with the canonical arithmetic shared with
the GPU projection kernel (`ops/gguf_decode_fast/projection.cu`): FP32 weights decoded exactly from
the stored IQ1_M / IQ2_XXS / IQ2_XS blocks, BF16 activations widened exactly, one separately
rounded multiply and add per element into 64 lanes (lane l takes elements l, l+64, l+128, l+192 of
every 256-block in block order), a 16/8/4/2/1 tree per 32-lane half and half0 + half1, BF16 gate/up
rounding, `portable_silu` with the clamp, BF16 activation and the same down projection. Two kernels
implement it and produce identical bits for every input in the numerical domain (finite weights,
activations, products and sums):

- `tile` (original): 8-row x 6-token tiles, each 256-block decoded to memory (reference decoder or,
  with `fast_blocks`, the AVX2 block decoder), a condition-variable fork-join per projection and a
  serial scalar SwiGLU.
- `fused` (`canonical_fused_avx2.cpp`, `canonical_team.cpp`): register-resident rows. Octet q of a
  block is lane register q mod 8, so the 64 lanes are eight YMM accumulators (four per 32-lane half;
  MSVC keeps four live without spills, so a row is reduced half by half, which changes no lane's
  order). Codes come from small tables (IQ2: FP32 grid rows and FP32 sign masks, xor then times the
  block scale; IQ1_M: int8 8 * (code + delta) times scale / 8, exact for every finite scale), group
  scales are computed eight lanes at a time with the decoder's own operations in a short pre-pass
  per K segment, rows are processed in tiles of 16 that share one K segment (10 blocks = 10 KB of
  FP32 input in L1), and the next rows' segment is prefetched. Gate and up rows of one item are
  computed together and finished with an exact AVX2 SwiGLU (`_mm256_fmadd_ps` for `std::fma`,
  `_mm256_round_ps` nearest for `std::rint`, IEEE division, min/max with the same NaN rule as
  `fmin`/`fmax`). A persistent team (pattern of the Qwen `CpuExpertTeam`) runs one round per call:
  phase 1 = gate/up/SwiGLU items of every expert of the call, completion barrier, phase 2 = down
  items; items are claimed through an atomic counter, helpers are pinned one per physical core
  (alternating CCDs, highest cores first, so cores 0 and 6 stay free for the caller, the CUDA host
  threads and the OS), spin `spin_us` after a round and then park on `std::atomic::wait`.

Exactness notes. Multiplies and adds are explicit intrinsics in a `/fp:strict`, `fp_contract(off)`
translation unit; the generated assembly contains `vfmadd` only inside the SiLU polynomial (checked
with `/FAs`). Results do not depend on the worker count, pinning, item sizes, prefetch, segment or
batch composition (each output is one row's fixed operation sequence). Outside the domain (NaN or
infinite block scales or activations) the value classes agree but NaN payload/sign selection may
differ, because the compiler may commute the operands of an add; the same is true of the tile path.

## API and toggles

- `canonical_expert_avx2(gate, up, down, input, output, T, limit, workers, fast_blocks)` (used by
  `program.cpp`, unchanged signature) runs `canonical_cpu_default_kernel()`:
  `INFERNIX_DEEPSEEK_CPU_FUSED=1` selects `fused` (default 0 = `tile`).
- `canonical_experts_avx2(jobs, T, limit, {workers, fast_blocks, kernel})`: all CPU experts of a
  layer in one call (shared input widened once, one team round). Jobs must share K and M; outputs
  must not alias inputs, weights or each other.
- `canonical_cpu_team_prepare(workers)`: wake-ahead, see below.
- `canonical_projection_fused_avx2(...)`: one projection through the fused path (tests).
- Workers: 1..11 (`canonical_projection_max_workers`, `cpu_miss_max_workers`;
  `INFERNIX_DEEPSEEK_CPU_WORKERS[_n]`).
- Team (read once from the environment; `set_canonical_team_options` for tests):
  `INFERNIX_DEEPSEEK_CPU_PIN` (1), `INFERNIX_DEEPSEEK_CPU_CPUS` (explicit helper CPU list),
  `INFERNIX_DEEPSEEK_CPU_SPIN_US` (200), `INFERNIX_DEEPSEEK_CPU_PREFETCH_ROWS` (2, 0 = off),
  `INFERNIX_DEEPSEEK_CPU_GATE_UP_ROWS` (16), `INFERNIX_DEEPSEEK_CPU_DOWN_ROWS` (32).
- Cost model (`cpu_miss_policy.h`): with `INFERNIX_DEEPSEEK_CPU_FUSED=1` the native options set
  `cpu_bytes_per_second` to `fused_cpu_bytes_per_second_prior(workers)` (measured, below) unless
  `INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND[_n]` is given (0 keeps the FLOP model); a CPU miss then
  costs bytes / bandwidth and every timing sample refines the bandwidth (EMA 0.2). Decode only:
  the bandwidth model does not scale with T.

The fused path needs AVX2, FMA3, BMI1/BMI2 (`pdep`; fast on Zen 3, microcoded and very slow on
Zen 1/2) and OS YMM state (`canonical_fused_avx2_available()`).

## Qualification (2026-10-27, Ryzen 9 5900X, MSVC 19.44)

`infernix_deepseek_v41_canonical_fused_cpu_test` (default suite, about 3 s): exhaustive SwiGLU
(every BF16 gate and up pattern against a set of the other operand and limits, plus 5 M random FP32
pairs, 19 M cases) and `portable_silu` (all BF16 patterns + 4 M random FP32); fused projection
against the independent oracle and the tile path for every format with matrices that enumerate
every grid entry x sign index (IQ2) or grid x delta (IQ1_M) and zero/subnormal/max/negative scales,
K = 256/512/2304/4096/5120, N = 1..41 and the full 2304x5120 / 5120x2304 shapes, T = 1..7, workers
1..11 and four team settings; full experts (five format classes, T = 1 and 3) and 6-expert batches
(shared and distinct inputs) against the tile path; caller FP environment preserved; rejections.
`--real <shards>` compares fused and tile on original expert bytes read from the GGUF shards
(layers 36 and 38 complete experts, 128-row slices of layers 0 and 39: every format at K = 5120
and K = 2304). All bitwise equal. The tile suite (`infernix_deepseek_v41_canonical_cpu_test`) and
`infernix_deepseek_v41_cpu_miss_policy_test` pass with the raised worker cap.

Measured with `--bench` (cold weights: synthetic experts with realistic scales rotated over a 1.1 GB
pool, larger than the 2 x 32 MB L3; K = 5120, M = 2304, T = 1; classes all-IQ1_M 7.74 MB,
all-IQ2_XXS 9.12 MB, all-IQ2_XS 10.23 MB, IQ2_XXS/IQ2_XXS/IQ1_M 8.66 MB), ms per expert, ranges over
the four classes, back-to-back calls:

| kernel | 6 workers | 8 | 10 | 11 |
|---|---|---|---|---|
| tile + fast blocks, 1 expert/call | 1.65-1.83 | 1.4-1.9 | 1.2-2.0 | 1.2-1.9 |
| fused, 1 expert/call | 0.52-0.59 | 0.41-0.53 | 0.35-0.45 | 0.32-0.39 |
| fused, 6 experts/call | 0.53-0.58 | 0.40-0.45 | 0.34-0.36 | 0.30-0.35 |

(The engine profile measured 1.64 ms per tile expert at 6 workers.) Single thread, hot weights:
about 0.6 ns per 8-weight octet for every format (tile with fast blocks: 1.4-1.8 ns). The DRAM read
probe (`--bandwidth`) gives 38-42 GB/s with 6-12 threads; the fused kernel reaches 22-29 GB/s at
10-11 workers. A call after the helpers have parked (gap longer than `spin_us`) costs about
+0.05 ms at 10 workers for the OS wake-up; `canonical_cpu_team_prepare` issued about 150 us before
the call recovers half of it, `INFERNIX_DEEPSEEK_CPU_SPIN_US=3000` all of it (at the price of spinning
helper cores between layers).

# ggml CPU expert kernel (`INFERNIX_DEEPSEEK_CPU_GGML=1`, not canonical)

Why the canonical fused path stops at ~20 GB/s (measured 2026-12-15, `test_cpu_ggml_expert
--bench`, real shapes 5120 -> 2304 -> 5120 and the model's format triples): it is compute-bound,
not memory-bound. One core decodes and multiplies only 1.9-2.9 GB/s of weights (every weight is
expanded to FP32 and multiplied/added separately, in the canonical lane order), and a hot
(cache-resident) expert at 10 workers is no faster than a cold one (IQ2_S/IQ2_S/IQ3_S: 16.2 vs
15.9 GB/s; IQ2_XXS/IQ2_XXS/IQ3_XXS: 25.0 vs 22.7 GB/s). The IQ3/IQ2_S formats are the slowest
(13-18 GB/s cold). Team synchronization and input widening are small in comparison.

The ggml kernel (`ggml_expert.h`, `ggml_expert_avx2.cpp`, AVX2 dot kernels imported from llama.cpp
in `third_party/ggml-cpu-kernels`, see its IMPORTS.md) quantizes each projection input once to
Q8_K (and Q8_0 for MXFP4) and computes every row with integer `vec_dot_<type>_q8_K` kernels on
the stored weights. One core reaches 4.0-6.3 GB/s, so 10 workers are DRAM-bound. One team round
per call: input quantization (one item per 256 values), gate/up rows + BF16 rounding + canonical
SwiGLU (the last item finishing a 256-row block quantizes that block of the activation, so no
extra phase), down rows. Rows per item: `INFERNIX_DEEPSEEK_CPU_GGML_GATE_UP_ROWS` (16),
`INFERNIX_DEEPSEEK_CPU_GGML_DOWN_ROWS` (32). No per-call allocation after the first call.
Results are deterministic and independent of workers/rows/batching, but not bitwise equal to the
canonical path or the GPU (Q8 activation rounding): cosine vs fused >= 0.9995 on original expert
bytes of all 7 format triples (`--real`), relative L2 error ~3%; per projection cosine >= 0.9998.
IQ1_M is covered too (llama.cpp `vec_dot_iq1_m_q8_K`, BMI2 `pdep` branch). Needs AVX2, FMA, F16C,
BMI2 (`ggml_cpu_available`); otherwise the call falls back to the fused kernel.

Cold-weight ms/expert (pool 1.1 GB, T = 1, back-to-back calls, median of 400; GB/s from the mean):

| triple (MB) | fused 10 w | ggml 10 w | fused 11 w | ggml 11 w |
|---|---|---|---|---|
| IQ2_XXS/IQ2_XXS/IQ3_XXS (10.6) | 0.471 (22.7) | 0.335 (30.9) | 0.439 (24.2) | 0.333 (30.6) |
| IQ2_XS/IQ2_XS/MXFP4 (13.1) | 0.546 (23.0) | 0.384 (32.5) | 0.491 (26.2) | 0.352 (36.5) |
| IQ2_S/IQ2_S/IQ3_S (12.6) | 0.891 (13.9) | 0.411 (29.4) | 0.839 (13.5) | 0.378 (31.2) |
| IQ3_XXS/IQ3_XXS/MXFP4 (15.3) | 0.759 (19.1) | 0.416 (35.8) | 0.698 (20.7) | 0.421 (32.3) |

Switches: `INFERNIX_DEEPSEEK_CPU_GGML=1` (takes precedence over `INFERNIX_DEEPSEEK_CPU_FUSED`;
runtime-switchable through `update_runtime_options`; sets the CPU cost-model prior
`ggml_cpu_bytes_per_second_prior`), or `CanonicalCpuKernel::ggml` /
`set_canonical_cpu_default_kernel`.

GSQ-RCO IQ2_XXS triples (2026-12-15 17:57, machine ~20% busy, so slower than the table above;
median ms/expert, 10 / 11 workers): IQ1_M x3 (7.7 MB) fused 0.401 / 0.402, ggml 0.363 / 0.334;
IQ2_XXS/IQ2_XXS/IQ1_M (8.7 MB) fused 0.404 / 0.414, ggml 0.402 / 0.340; IQ2_XS/IQ2_XS/IQ1_M
(9.4 MB) fused 0.478 / 0.470, ggml 0.421 / 0.384; IQ1_M/IQ1_M/IQ2_XXS (8.2 MB) fused 0.468 / 0.436,
ggml 0.389 / 0.347. The upstream IQ1_M kernel is compute-bound: one core 2.9 GB/s hot (fused 2.5),
so IQ1_M gains only ~10-20%. Original GSQ-RCO expert bytes, all 8 triples: cosine >= 0.99937.
