# Exact-weight GGUF prefill projection candidate

This is a private implementation of the existing projection mathematics, not a new
model-facing Op or an enabled production route. Parent CMake, projection dispatch,
ExpertBlock and SegmentExecution are deliberately untouched. Main owns their
integration and must keep this route opt-in until the CUDA and product numerical
qualification is complete. Source presence or a CPU proof is not GPU qualification.

## Integration API

Include `ops/gguf_prefill/gguf_prefill.h` from an Op integration translation unit.
Both entries are in `infernix::ops::detail`:

```cpp
std::size_t gguf_prefill_workspace_bytes(const Weight& weight, int slab_rows = 64);
void gguf_prefill(const Tensor& input, const Weight& weight, Tensor& out,
                  void* workspace, std::size_t workspace_bytes,
                  cudaStream_t stream, int slab_rows = 64);
```

The two-dimensional native Weight describes original contiguous GGUF block rows
`[N,K]`, including embedded scales. A matrix slice may start inside its declared
parent payload. Formats are IQ1_M, IQ2_XXS, IQ2_XS, Q5_K, IQ2_S, IQ3_XXS, MXFP4,
Q6_K and IQ3_S.
K must contain whole format blocks. N and T are positive. No role/name dispatch,
requantization, activation quantization, expert routing, bias or scatter occurs.

Input is BF16 `[K,T]` with `nb[0]=2` and `nb[1]>=2*K`, divisible by two.
Output is FP32 `[N,T]` with `nb[0]=4` and `nb[1]>=4*N`, divisible by four.
Other axes equal one. In particular, for a caller's gate/up allocation
`[2N,T]`, separate gate and up views have logical width N, token pitch
`2*N*4` and data pointers at offsets zero and `N*4`. Untouched sibling slices,
padding and source operands are preserved. Arbitrary K-axis strides are not supported.

Scratch capacity is exactly `4*K*min(slab_rows,N)` bytes, from a 256-byte aligned
pointer; there is no additional trailing padding or device-dependent query.
It is a slab of decoded FP32 weights, not three complete decomposed matrices.
Minimum capacity with `slab_rows=1` is `4*K` bytes. At K=5120 this is 20 KiB;
the default 64-row slab needs 1.25 MiB when N>=64. At K=2304 the corresponding
capacities are 9 KiB and 576 KiB. Tiny slabs trade capacity for more launches and
poor row-tile utilization. Query validation expects an already-bound native Weight.

All operand ranges and used scratch are disjoint. Only the first queried scratch
bytes may be overwritten. The caller owns storage and its stream-ordered lifetime;
concurrent calls cannot share that storage without external ordering. There is no
hidden allocation, retained scratch, synchronization, GPU query or graph ownership.

## Arithmetic and association

For each row slab, the existing CUDA GGUF decoder writes its exact decoded FP32
values once, reused across all tokens. Its existing embedded-scale arithmetic is
retained with `--fmad=false --ftz=false`. This is the baseline's decoder, not a
new interpretation of stored codes. The test oracle instead indexes original bytes
independently and uses only the existing immutable GGML codebooks; no production
CPU or CUDA decoder is used by that oracle. The codebooks retain their license in
`third_party/ggml-quants/LICENSE`.

For a nonzero operand with unbiased FP32 exponent in [-40,40], define
`trunc10(w)` by clearing its lowest 13 fraction bits. The weight decomposition is

```text
h = trunc10(w)
r = RN32(w - h)
m = trunc10(r)
l = RN32(r - m)
w = h + m + l                 (exact real identity)
```

Each subtraction is exact; the first two terms retain ten fraction bits each and
the final term retains the remaining bits. Each term is exactly TF32-representable.
The BF16 activation is already exactly TF32-representable. Each component product
has at most 19 significant bits, hence is exact FP32. All nonzero products entering
MMA are normal: the smallest possible quantum is 2^-110. An eight-column partial
dot starting from zero therefore has no subnormal inputs/accumulators, and cannot
overflow in this range. Three WMMA 16x16x8 TF32 operations retain all three terms;
conversion to TF32 does not discard any of their bits.

Unsafe multiplicands (including subnormals and extreme exponents) are masked out
of MMA. Their original FP32/BF16 products are included exactly once using explicit
`__fmaf_rn`. The running output sum lives in ordinary FP32 registers, never an MMA
accumulator; an explicit FP32 addition merges each normal partial dot. This avoids
depending on unspecified tensor handling of subnormal running sums. Neighboring
unsafe outputs cannot change another output's arithmetic. Every output traverses
K in the same groups of eight, independent of row slab and token chunk sizes.

Two BF16 terms are not sufficient for arbitrary FP32 values: for example
`1 + 2^-8 + 2^-16` needs a third term under truncation. Likewise two TF32 terms do
not represent `1 + 2^-11 + 2^-22`. Particular GGUF scale/integer combinations may
need fewer terms, but that is not assumed. Unsafe exponents never rely on a small
third term surviving a narrowing conversion. Positive and negative zero need not
retain their sign through the dot product.

This preserves decoded operands, **not scalar-baseline bit identity**. The baseline
uses different per-lane sums and reduction association. Reassociation alone can
change FP32 logits. The qualification test prints per-case and total baseline bit
mismatches; it does not treat mathematical-oracle success as permission to enable
the route or as proof of unchanged greedy/model quality. No SM-count-dependent
reduction, split-K or cross-CTA output atomics are used.

## Oracle bound and acceptance

For finite represented inputs, finite decoded weights, and no intermediate overflow,
let `S=sum(abs(x[k]*w[k]))` in exact/high precision, `u=2^-23` and
`q=(4K+64)*u`. When q<1 the candidate uses the conservative bound

```text
abs(output - FP64_dot) <= q/(1-q) * S + (4K+64)*2^-149
```

The operation count covers component accumulation, merging partial dots, missing
pair FMAs, and FP64-oracle summation error. Using 2^-23 rather than 2^-24 does not
assume round-to-nearest inside MMA. The absolute floor covers gradual underflow
in the explicit FP32 arithmetic. This is an arithmetic worst-case bound, not a
measured model quality budget. It is intentionally loose and cannot alone justify
production enablement. The suite checks its Frobenius form and a finite per-output
gross cap. Basis-vector probes additionally require exact decoded weight values,
so a silently single-narrowed operand cannot hide behind a long-dot error bound.
Nonfinite fixture values/outputs fail qualification. The API does not scan device
values or promise finite-oracle bounds for nonfinite inputs/overflow or q>=1.

## Build ownership and ready tests

Main includes `src/ops/gguf_prefill/sources.cmake` only from
`tests/ops/tests.cmake`, before `tests/ops/gguf_prefill/tests.cmake`. The candidate
test links `infernix_gguf_prefill` and `infernix_ops` directly; `infernix_ops` does
not link the candidate archive. The implementation remains test-only.
The source fragment owns one non-RDC archive, necessary to reuse the decoder's
translation-unit-local device tables without exporting them. Do not compile the
same CUDA source both directly and through its archive. No parent CMake was edited.

CPU-only, safe while production is busy:

```text
py -3.11 -B tests/ops/gguf_prefill/test_decomposition.py
```

GPU target `infernix_gguf_prefill_test` is ready for main's authorized build/run:
all nine formats; T=1/15/16/17/31/32/33/65; partial N tiles; K=512 and real
expert K=5120 and K=2304; exact one-hot probes; extreme/subnormal operands; pitched gate/up
siblings; parent weight offsets; exact minimum scratch; invalid operands; source
preservation; canaries; slab sizes 1/15/16/17/64; token chunks; graph capture/replay
with scratch poisoning and changed activations; independent FP64 byte oracle;
and direct scalar-baseline bit comparison. Raw original blocks can be supplied
without regenerating or editing any scale/code:

```text
infernix_gguf_prefill_test --fixture iq1_m RAW_BLOCKS N K T
```

The explicit fixture must exactly contain N packed rows at K and be at most 16 MiB;
the test does not open a model unless explicitly given its path, and never walks a
container or searches for payloads. No original model bytes were read in this slice.
Default synthetic tests exercise real K, not full model expert-bank dimensions.
The earlier six CPU suites and runtime compile did not include this new candidate.
This candidate's compilation and decomposition tests require their own recorded build/check. Performance, device conformance,
cross-device chunk identity and full public-Op/model qualification remain
unmeasured/unverified. The per-K shared staging, three MMA passes and slab launches have real costs;
no speedup or equivalence claim is made.
