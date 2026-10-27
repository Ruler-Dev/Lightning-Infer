# Original-GGUF FP32 projection candidate (phase 4)

## October 27 sidecar: bounded qualification and exact column reuse

This revision is source-only: no build, linked CPU gate, CUDA run or performance
measurement was executed by the sidecar. MAIN owns the integrated build and lock.
No public Ops or forward dispatch was changed. Earlier compiled evidence below
does not qualify the new multi-column specializations or this revised driver.

The actual four original shard headers were read without weight payloads
(5,315,726 descriptor/metadata bytes, excluding padding). Routed banks are exactly
60 IQ1_M (29), 42 IQ2_XXS (16), 18 IQ2_XS (17); all 120 shared banks are Q5_K (13).
The artifact gguf_storage.json agrees. IQ2_S, IQ3_XXS and MXFP4 remain supported
extras, not requirements invented for the present expert inventory.

The existing T=1 candidate kernel is retained. T=2..6 adds one accumulator per
column and decodes each original weight once for all columns. The 64-lane per-dot
visitation, RN multiply/add, two-warp tree and FP32 output boundary stay unchanged;
there is no activation quantization or FMA. T>6 retains the previous kernel.
Expected benefit is reduced decode/packed-load instruction work for verification,
not a measured speedup: the weight-decode part can ideally shrink by up to T,
while dot work still grows with T. Costs: 35 additional format/column kernel
instantiations, 2..6 accumulators per thread, shared upper-warp storage 32..96 B
instead of 16 B, fewer independent CTAs, possible register/occupancy regression.
Small N can lose parallelism; T=1 has no claimed new arithmetic speedup. Benchmark
each GPU independently and retain every slowdown before considering promotion.

Short-run selection (names case-sensitive): repeat --format, select --case by
exact ID or group, optionally --tokens. Groups: smoke, seams, sweep, grid,
real-up, real-down, narrow (MXFP4 only). --list and --host-only return before
CUDA availability/device queries; empty/mistyped selections fail, never pass.
Real-up/down cover N,K=2304,5120 and 5120,2304 for every T=1..6 with graph replay.
All existing independent bytes/FP64, baseline/public bitwise, single-column seam,
guard and original-byte preservation checks remain active for selected cases.

After MAIN builds infernix_gguf_decode_fast_test, CPU-only commands:

    $exe = 'C:\AI\infernix\deepseek\build-windows\bin\infernix_gguf_decode_fast_test.exe'
    & $exe --host-only
    & $exe --format Q5_K --case real-up --list
    ctest --test-dir C:\AI\infernix\deepseek\build-windows -R '^infernix_gguf_decode_fast_(host|case_inventory|empty_selection)_test$' --output-on-failure

Future GPU windows, MAIN only, full external guard/lock and 70 numerics SMs:

    & $exe --device 0 --format IQ1_M --format IQ2_XXS --format IQ2_XS --format Q5_K --case smoke
    & $exe --device 1 --format IQ1_M --format IQ2_XXS --format IQ2_XS --format Q5_K --case smoke
    & $exe --device 0 --format IQ2_XS --case real-up-t6 --benchmark --dump C:\AI\infernix\lightning-infer-ds4\fast-iq2xs-up-t6-gpu0.f32
    & $exe --device 1 --format IQ2_XS --case real-up-t6 --benchmark --dump C:\AI\infernix\lightning-infer-ds4\fast-iq2xs-up-t6-gpu1.f32

Use the same selected ID on both GPUs and compare complete dumps. Repeat the
real-up/down groups per required format and T; these independent invocations
permit releasing the GPU lock between short windows. No-argument full sweeps
now include more real-shape columns; do not assume they fit a short window.
--benchmark still runs conformance first, then 8 paired warmups and 7 alternating
samples of 64 launches. JSON includes original packed bytes and reuse selection.
Weights are warm/reused, often L2-resident: timings are not SSD/RAM transfer,
cold HBM bandwidth, CPU miss, forward throughput or end-to-end tok/s.

Real Q5_K shared expert layer 0, original shard 4, verified header descriptors:

    $shared = 'C:\AI\models\deepseek-v4.1\deepseek-v4.1-flash-IST-DAS-2.00bpw\DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00004-of-00004.gguf'
    & $exe --device 0 --original Q5_K $shared 14917684096 2304 5120 6 --benchmark
    & $exe --device 0 --original Q5_K $shared 14925794176 5120 2304 6 --benchmark
    & $exe --device 0 --original Q5_K $shared 14933904256 2304 5120 6 --benchmark

Those are gate, down, up respectively: exactly 8,110,080 original bytes each,
one bounded read per invocation, no full-bank load or per-token disk streaming.
Repeat on device 1; use T=1..5 as needed. Paths/offsets are deliberately explicit,
not inferred from a glob or an unrelated Strata table. --original rejects a
conflicting --format and does not combine with synthetic case/token filters.

MAIN integration checkpoint, October 26, 2026: all seven format candidates compile and link;
--host-only passes without CUDA initialization. This checks wire/oracle fixtures only, not GPU
execution or performance. Full build/CPU evidence is in
phase4-split-prefetch-build-20261026-2229.log outside the repository. Public dispatch remains unchanged.

The original four 2.00 bpw GGUF headers (5,315,776 bytes total, no tensor payload reads) confirm
120 routed banks: 60 IQ1_M, 42 IQ2_XXS, 18 IQ2_XS. The 120 shared banks are Q5_K.
IQ2_S, IQ3_XXS and MXFP4 support is additional coverage, not a claim they occur in routed banks.


## Current status — seven-format extension, 2026-10-26

**Source-only, test-only candidate; this extension has not been built or run on
CUDA. No GPU qualification or performance claim.** The earlier two-format
IQ2_XS/IQ3_XXS README recorded MAIN's successful archive/test compile and link
(six BelowNormal jobs), but no GPU execution. That historical build does not
validate the modified source. MAIN owns tests.cmake, builds and public dispatch;
none is changed by this contribution. The existing archive remains linked only
into the test, not product dispatch. No Program, residency, Qwen path, binary,
model payload, GPU tool, production process, branch or remote was touched.
Production Qwen PID31504 must not be interfered with.

The artifact inventory supplied for this task is **60 IQ1_M (ggml 29), 42
IQ2_XXS (16), 18 IQ2_XS (17) routed-expert bank roles, plus 120 shared Q5_K
roles**. These are bank-role counts, not expert counts or byte totals. The
inventory was supplied by the caller from gguf_storage.json; this worker did
not open that resource or any model payload. IQ1_M is real and is retained,
not removed to fit the earlier mistaken expectation. Internal QType enum
values are not GGML wire type IDs.

| Candidate format | Values/block | Original bytes/block | Intended coverage |
|---|---:|---:|---|
| IQ1_M | 256 | 56 | All actual routed-expert formats |
| IQ2_XXS | 256 | 66 | All actual routed-expert formats |
| IQ2_XS | 256 | 74 | All actual routed-expert formats |
| Q5_K | 256 | 176 | Actual shared experts |
| IQ2_S | 256 | 82 | Additional requested format |
| IQ3_XXS | 256 | 98 | Retained requested format |
| MXFP4 | 32 | 17 | Additional requested format, including odd block strides |

These are implemented candidate paths, not qualified formats. BF16, FP32,
Q8_0, IQ1_S, IQ4_NL and native packed types are declined before operand
inspection. Their existing public routes are unaffected by this test-only work.

## Boundary and arithmetic

The private boundary is

detail::try_gguf_projection_fp32(input, weight, output, stream).

It consumes original contiguous GgufBlocks, BF16 x[K,T], FP32 out[N,T], positive
N/K/T and whole format blocks. Every positive T is accepted, including decode
and DSpark verification widths 1..6. x/out require 16-byte alignment; qdata
requires 2 bytes (4 for Q5_K), containment in payload and disjoint active ranges.
Supported malformed views throw before launch; unsupported formats return false.
There is no allocation, workspace, synchronization, activation quantization,
weight requantization, repacking or mutable state. Streams and CUDA Graphs are
retained. This is SIMT GEMV, not an optimized prefill GEMM or a complete expert
MLP/DSpark integration.

Four rows share a CTA. Each row preserves the canonical GPU linear_dispatch
64-thread input visitation, per-lane progression and two-warp reduction.
For 256-value blocks, each lane visits lane, lane+64, lane+128, lane+192.
For MXFP4, only lanes 0..31 accumulate one value per 32-value block; upper lanes
remain zero. Grouping MXFP4 into 256-value chunks would change association and
is deliberately not done. Grid-stride jobs are 64-bit; tail rows still reach
all CTA barriers. No atomics, SM-count queries or cross-CTA partials are used.

IQ1_M reconstructs the FP16 scale from the high nibbles of its final four
16-bit scale words, retains all sixteen local scale groups and each octet's
+/-1/8 shift, and uses the existing compressed GPU codebook. Q5_K reconstructs
both six-bit scale/minimum fields and its high code plane; the multiply and
minimum subtraction are separate RN operations. IQ2_XXS retains packed parity
signs and local scales; IQ2_S uses all eight explicit sign bits. MXFP4 preserves
the canonical exponent arithmetic, including exponents 0, 1 and 255.

Decode, products and accumulation use FP32 with explicit round-to-nearest
multiply/add/subtract intrinsics, never BF16 weight narrowing or FMA. MAIN's
existing candidate manifest sets --fmad=false and --ftz=false; do not enable
fast math or flush-to-zero. The scalar GPU baseline is in
src/ops/linear/gguf/{gguf_dispatch.cu,blocks_cuda.cuh}; its reduction and
non-FMA policy are the bitwise regression target, not a mathematical oracle.
The CPU projection's AVX2 FMA dot is not the GPU accumulation baseline.

## Independent oracle and tests

oracle.h reads little-endian wire fields directly. It shares fixed GGML
codebooks, not production decoding or dot functions. IQ1_M uses the separate
signed-byte CPU codebook, not compressed GPU words; MXFP4 uses a mathematical
power of two and explicit FP4 levels. Decoding is evaluated in FP64 then rounded
to the represented FP32 weight; the complete dot widens BF16 exactly to FP64.
The original bound is retained:

    abs(actual - dot64) <= sum(abs(w_hat * x_bf16)) * K * 2^-24

Gradual-underflow cases additionally allow (K+1)*2^-150. This allowance applies
to explicit underflow cases and MXFP4, whose small exponents can create
subnormal products even with ordinary activations. Zero bounds require zero.
Finite input, represented weight, product and accumulation domains are assumed;
nonfinite results fail. MXFP4 exponent/code combinations overflowing FP32 are
explicitly rejected by the oracle, not clipped or silently sanitized. Arbitrary
original-byte fixtures can therefore fail the finite-domain gate. The GPU
candidate does not scan payloads on the host to reject such values.

The test's --host-only branch returns before any CUDA call, device probe,
original-file read or GPU allocation. It checks:

- Wire sweeps for all seven formats against independent decoding and the
  existing CPU scalar decode (an additional bitwise regression, not the oracle).
- IQ1_M split-scale edges, all eight local scale codes (odd multipliers 1..15),
  both shift signs and all columns; packed IQ sign parity for all 128 indices.
- Q5_K all six-bit scale/minimum values across all eight groups and high planes.
- MXFP4 all 256 exponents and 16 nibbles, including finite-domain rejections.
- FP64 one-hot dot/extent indexing at T=1..6 across both sides of block boundaries.

After MAIN rebuilds, an authorized CPU-only check is:

    & $exe --host-only

That compiled test was **not run during this extension**. Lightweight JavaScript
source-derived arithmetic checks did run on the CPU: 99,072 assertions passed
covering all 2,048 IQ1 CPU/GPU codebook entries and eight components, all parity
signs, all 65,536 reconstructed scale bit patterns, all MXFP4 exponents,
32/256-value lane visitation and sampled Q5_K column mapping. This checks the
reviewed formulas/tables, not C++ compilation, CUDA execution or performance.

The future GPU suite covers all seven formats, T=1/2/3/4/5/6/17/256, ragged N,
K=256/512/768/1280/2304/5120/16384, basis/cancellation/signed-zero/underflow
inputs, scale/sign/codebook sweeps, both [2304,5120] and [5120,2304], and a
262145-row capped-grid-stride case. IQ1_M/IQ2_S add 2048/1024-row codebook
sweeps. MXFP4 also covers K=32/96/288 at every T=1..6, including graph replay.
Each output is independently checked against FP64 and bitwise against canonical
GPU and public projection. Every column is also checked alone. Graphs replay
three times with changed activations; input/weight bytes and guards must remain
unchanged. Invalid payload/alignment/layout/shape/dtype/alias cases are retained.
This expanded suite costs more verification time than the historical two-format
suite; its existing timeout and runtime have not been measured here.

## Deferred execution — MAIN only

No builds or GPU invocations are authorized by this contribution. MAIN owns
build/test registration and opt-in/public selection. Leave production dispatch
unchanged until explicitly authorized and qualified through the real route.
Public correctness in this suite alone does not prove candidate reachability.

Before every future GPU invocation, acquire C:/AI/infernix/gpu.lock, write your
owner.txt, satisfy all workspace process/VRAM/game/power-plan gates, and release
only your own verified lock afterward. Never run beside production Qwen or kill
it. Use the verified executable path, explicit device, and one GPU at a time:

    $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
    $env:INFERNIX_NUMERICS_SMS = '70'
    & $exe --device 0 --dump "$PWD/gguf-fast-gpu0.f32"
    & $exe --device 1 --dump "$PWD/gguf-fast-gpu1.f32"
    Get-FileHash ./gguf-fast-gpu0.f32, ./gguf-fast-gpu1.f32 -Algorithm SHA256

Dump destinations must be new. Compare complete outputs across devices, not just
summary errors. The executable does not acquire the external lock itself.

--original FORMAT FILE BYTE_OFFSET N K T accepts every format in the table.
MAIN must supply a verified absolute data offset and type/shape from the index;
the test never guesses a shard or reads metadata. It reads exactly
N*(K/block_elements)*block_bytes, read-only, capped at 64 MiB, with separately
bounded activation/output extents. Whole-block K is required (32 for MXFP4,
otherwise 256). Graph/column/oracle/baseline/byte-preservation checks still apply.
Do not confuse supplied synthetic bytes with real original-payload evidence.
Examples for future individually authorized runs:

    & $exe --device 0 --original IQ1_M $shard $absoluteByteOffset 2304 5120 6
    & $exe --device 1 --original IQ2_XXS $shard $absoluteByteOffset $N $K 6
    & $exe --device 0 --original Q5_K $shard $absoluteByteOffset $N $K 1

--benchmark is opt-in, after conformance: identical warm/reused weights, inputs
and stream for old GPU and candidate; 8 paired warmups, 7 alternating-order
samples, 64 eager launches/sample, CUDA-event median/min/max and ratios. Report
slowdowns and outliers as well as gains. This is not cold-weight bandwidth,
graph latency, opt-in public-route timing or whole-Engine throughput.

## Remaining risks and evidence gates

- Compilation and linked host tests are unverified for this extension.
- Canonical GPU bit association, signed zeros, subnormals, graph replay, tails
  and cross-device identity are encoded requirements, not measured successes.
- Real original-byte and public integrated expert/DSpark routes remain untested.
- Larger source/instantiation count and four-row CTA register pressure may cost
  compile time, occupancy or latency; small-N/high-T reuse remains unmeasured.
- No speed, acceptance-rate, end-to-end quality or Qwen parity claim is made.
  Fixed GGML tables retain their existing third_party/ggml-quants/LICENSE.

October 27 integrated build checkpoint: standalone T=2..6 candidate and bounded driver
compile/link in phase4-speed-build-20261027.log. Host/inventory/empty-selection tests
pass (3/3; combined selected CPU gate 23/23). CUDA correctness and speed still require
the guarded GPU windows; no public dispatch or forward promotion occurred.

## October 27 dense-attention candidate

The measured attention profile identifies five dense projections as the main stream-time scopes. Original GGUF headers show query_a [1280,5120] and kv [512,5120] in Q8_0; query_b [32768,1280], each output_a group [1024,4096], and output_b [5120,8192] in Q5_K. Add Q8_0 to the private candidate and independent wire/FP64 oracle, preserving the existing 64-lane association, RN operations, graph/column seams and original-byte guards. Host probes cover signed codes and half-scale edges. Q8_0 uses 32 elements/34 bytes.

This is not a public projection dispatch change. Original dense shapes on both GPUs must pass conformance and paired measurements before any model-only routing change. Expert-shape Q5_K results must not be extrapolated to these dense shapes.


Grouped output_a private gate (2026-10-27): --original-grouped Q5_K FILE OFFSET 1024 4096 8 --benchmark checks all eight original weight groups against eight independent public/baseline projections and independent FP64 dots. One candidate launch replaces eight public launches without changing per-row arithmetic. Both 70-SM devices pass, graph/guards/original-byte checks pass, and the entire 32768-byte FP32 output is cross-device bit-identical. Warm reused-weight medians: PRO 156.092499 -> 91.155502 us (1.71x); 5080 114.880005 -> 61.585503 us (1.87x). Seven alternating paired 64-launch samples. Logs: external phase4-dense-20261027-053155 and -053211. Not selected by Model/Program yet; no end-to-end speedup claim.
