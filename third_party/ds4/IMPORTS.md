# Code imported from antirez/ds4 ("DwarfStar")

- Upstream: https://github.com/antirez/ds4 (local read-only clone `C:\AI\refs\ds4`)
- Commit: `2c2efba`
- License: MIT, see `LICENSE` in this directory (copyright the ds4.c authors, the ggml authors,
  DeepSeek). The vendored ggml-cuda code that ds4 carries in `cuda/mmq/` is itself MIT
  (llama.cpp commit `5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a`, see ds4 `cuda/mmq/VENDOR.md`).
- Every imported file keeps the MIT notice and a "Modified for Infernix" note.

| Infernix file | Upstream path(s) | Changes |
|---|---|---|
| `third_party/ds4/ds4_routed_experts.cuh` | `cuda/mmq/vecdotq.cuh` (`get_int_b2`, `get_int_b4`, `unpack_ksigns`, `vec_dot_iq2_xxs_q8_1`, `vec_dot_iq2_xs_q8_1`, `vec_dot_iq1_m_q8_1`, `vec_dot_q2_K_q8_1` + `_impl_mmvq`, `vec_dot_q8_0_q8_1` + `_impl`, `VDR_*_MMVQ`) | Reduced to IQ1_M, IQ2_XXS, IQ2_XS, Q2_K, Q8_0; `ggml_cuda_dp4a` -> `__dp4a`; Q2_K impl inlined; built against Infernix `third_party/ggml-quants/src/ggml-common.h` (`GGML_COMMON_DECL_CUDA`/`IMPL_CUDA` tables). |
| same | `cuda/mmq/quantize.cu` `quantize_q8_1` | BF16 input, one token per `blockIdx.y`, shuffle reductions inlined (no padding to `MATRIX_ROW_PADDING`). |
| same | `cuda/mmq/ds4_mmq.cu` `ds4_mmq_moe_gate_up_mid_q8_1_qwarp32_kernel`, `ds4_mmq_half_warp_sum_f32` | One weight pointer per (token, slot) assignment instead of a stacked `[n_expert, rows, K]` tensor; runtime `top_k` (ds4: 6); BF16 activations; the SwiGLU result is quantized to Q8_1 inside the CTA (64 rows = two Q8_1 blocks) instead of a separate quantize launch; optional router weights. Clamp/SiLU/non-finite guard unchanged. |
| same | `cuda/mmq/ds4_mmq.cu` `ds4_mmq_moe_down_sum6_q8_1_qwarp32_kernel` | Per-assignment pointers, runtime `top_k`; `ROWS` default 1 (ds4: 8, 1 only for MXFP4 on Spark) after measurement on the RTX 5080 / RTX PRO 4000; `SUM=false` mode writes each slot to its own output column (Infernix route-order combine). |
| `third_party/ds4/ds4_grouped_experts.cuh` | `cuda/mmq/ds4_mmq.cu` (the two kernels above), `cuda/mmq/vecdotq.cuh` (`vec_dot_iq2_xxs_q8_1`, `vec_dot_iq2_xs_q8_1`, `vec_dot_iq1_m_q8_1`) | Expert-major prefill variants: one CTA runs up to 4/8 rows (tokens) of one expert over a tile list (expert, first row, rows); multi-row vec-dot variants decode each IQ2_XXS / IQ2_XS / IQ1_M weight block once and repeat only the integer dots and per-row float epilogue (same operations per row as the single-row functions); per-row input column index into the chunk's Q8_1 activations; each row written to its own FP32 output row (top_k 1, no router weight). |
| `src/models/deepseek_v41/prefill_experts.{h,cu}` | host side modeled on the ds4 vec impls | New Infernix host API: grouped launches per (gate, down) format pair, column gather, route-order combine (`INFERNIX_DEEPSEEK_PREFILL_EXPERT_MAJOR`). |
| `src/models/deepseek_v41/ds4_experts.{h,cu}` | host side modeled on `ds4_mmq_moe_gate_up_mid_vec_impl` / `ds4_mmq_moe_down_sum6_vec_impl` | New Infernix host API (Weight/Tensor validation, format dispatch, workspace layout, `INFERNIX_DEEPSEEK_DS4_EXPERTS` switch, `INFERNIX_DEEPSEEK_DS4_DOWN_ROWS` tuning). |

### Infernix INT8 Tensor Core prefill on sm_120a

`INFERNIX_DEEPSEEK_EM_IMMA=1` opts into the eight-token grouped kernels
for IQ2_XXS, IQ2_XS and IQ1_M. The default is off. Start a fresh process
for each setting. The switch is read once and only affects grouped
prefill. The four-token kernels, Q8_0 and decode keep their existing
dispatch. Gate/up and down select their implementations independently.
IMMA always computes 32 output channels per CTA, so `PREFILL_EM_DOWN_ROWS`
only tunes the dp4a route. A short tile aliases its first row for padding
and writes only the requested rows.

Use the same DSA1 combo profile, artifact, placement, staging, chunking,
and resource limits in all three runs. Keep the existing DS4 selection
and `INFERNIX_DEEPSEEK_PREFILL_EXPERT_MAJOR=1`. The profile must already
use grouped DS4 experts (`PREFILL_EM_KERNEL=ds4` or `auto` with
`DS4_EXPERTS=1`). Keep the exact KV profile separate. The following
settings all take the `INFERNIX_DEEPSEEK_` prefix.

| Setting | Competitive control | Tile control | Candidate |
|---|---:|---:|---:|
| `PREFILL_EM_TILE` | 4 | 8 | 8 |
| `PREFILL_EM_DOWN_ROWS` | 1 | 1 | 1 |
| `EM_FULL_DOT` | 3 | 3 | 3 |
| `DS4_IQ2_PACKED_SIGNS` | 0 | 0 | 0 |
| `EM_IMMA` | 0 | 0 | 1 |

The eight-token control isolates the MMA change. The four-token control
is the performance baseline. `EM_FULL_DOT` affects only tile 4. For the
integrated gate, compare the sum of `moe_ms` across all internal chunks
of the 8192-ID prompt, without prefix reuse or prime. The target is 19 s,
from the reported roughly 60 s MoE component of DSA1 combo. Record
`wall_ms`, `attention_ms`, `sync_ms`, per-device GPU and upload times,
grouped/exact counts and remote rows. Some counters overlap. Validate
logits and state bitwise and report the 32 generated IDs. Repeat in ABBA
order against each control. Report wall throughput separately. These
are qualification instructions, with no measured IMMA speedup yet.

#### Arithmetic and isolated checks

Each warp computes one K32 group in alternating 256-element blocks for
two original half-warp lanes. IQ2_XXS uses the existing `ops::mma_s8`
K32 wrapper. IQ2_XS and IQ1_M use two K16 integer MMAs to retain their
distinct half scales. IQ1_M encodes each coefficient in signed eighths
(-9 to 9) and restores the factor 1/8 before applying the FP16 scales.
Only integer products are combined by MMA. Each K32 group starts at zero.
The FP32 lane chains, reduction offsets 8/4/2/1, clamp, SwiGLU, Q8_1
rounding and ordered output sum retain DS4 semantics. Gate/up uses 16 KiB
and down 8 KiB of shared memory per CTA. No device workspace is added.
See NVIDIA's [MMA fragment layouts](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16832)
and the existing `src/ops/common/mma.cuh` implementation.

On each device run `infernix_deepseek_v41_prefill_experts_gpu_test --device N`
with `EM_IMMA` at 0 and 1 in separate processes. The test directly checks
both implementations even with the flag off. It compares Q8_1 intermediates
and FP32 outputs bitwise and checks both projection lengths against scalar
FP64 references with independent decoding and explicit truncation bounds.

Add `--bench-stages` for individual gate/up and down CUDA-event medians
plus the dispatched pair. The tool constructs both tile sizes internally.
Keep `EM_FULL_DOT=3` so the dispatched tile-4 pair matches the isolated
`dp4a4full` measurement. The isolated routes use one down row for dp4a.
Compare `dp4a8` and `imma8` at T=8, 16, 24 and 32 per expert, and report
short and ragged cases as well. Stage medians are independent measurements
and need not sum to the pair median. Check register spills and occupancy
if performance is below target.

### IQ2_XXS packed signs on sm_120a

The first candidate used ggml's `ksigns64` sign table. It passed the
correctness checks, but the reported comparisons against the original
DS4 kernels showed 4-10% slower decode and up to 4% slower prefill.
The table candidate was removed. These results apply to the first
candidate only. The arithmetic variant still needs separate measurement.

Set `INFERNIX_DEEPSEEK_DS4_IQ2_PACKED_SIGNS=1` before launch to select
arithmetic sign expansion in DS4 routed and grouped gate/up and down
projections. The first use caches the option. All other values select
the original sign expansion. This option leaves the choice of DS4 to
the caller. Keep DS4 off in the exact KV profile.

The arithmetic variant keeps the unsigned IQ2_XXS grid and expands signs
in registers. Multiplying the seven sign bits by `0x00204081` creates four
nonoverlapping copies seven bits apart. The low bit of the population
count supplies parity at bit 28. Extracting bits 0 and 4 of each byte
gives two words of four 0/1 flags. Multiplication by 255 gives the XOR
masks. Adding the flags after XOR cannot carry between bytes because
the magnitudes are 8, 25 and 43. The signed dp4a operations, integer
truncation, FP32 reductions, Q8_1 boundaries and slot order stay in place.

Qualification on each device, with the switch at 0 and 1 in separate processes:

- `infernix_deepseek_v41_prefill_experts_gpu_test --device N --bench` checks
  both decoders against a scalar oracle for every octet, both adjacent
  bit values and zero or set upper fields. It checks FP64 projections at
  K=5120 and 2304 and Q8_1 and FP32 parity. Repeat with
  `INFERNIX_DEEPSEEK_EM_FULL_DOT` at 0 and 3. Tile 4 covers both dot
  modes and tile 8 uses the regular dot.
- `infernix_deepseek_v41_ds4_experts_bench --device N --combo C`, with C=0
  (XXS/IQ1_M) and C=1 (XXS/XXS), compares both kernel variants against the
  selected DS4 launch for weighted T=1..6 and per-slot T=1. Use
  `INFERNIX_DEEPSEEK_DS4_EXPERTS=0` for this standalone benchmark so the
  separate ExpertBlock comparison stays independent. The benchmark calls
  DS4 directly. Compare `cols_us` and `ds4_us` across sign settings.
- Both tools report medians of five CUDA-event samples after warmup.
  Alternate process order for at least five pairs. Report geometric mean
  time ratios per device, worst shape and any regressions. Target at least
  3% lower time and no repeatable slowdown above 2% on the main shapes.
  For m13 Engine comparisons keep DS4 enabled, hold placement and residency
  fixed and vary only the sign switch. Validate logits and state before
  timing. Use ABBA with 8192 prompt IDs, prefix reuse disabled and prime
  excluded. Pool computed tokens over elapsed prefill time and report
  decode separately.

### Existing switches

Grouped prefill only, startup setting `INFERNIX_DEEPSEEK_EM_FULL_DOT`
(default 0, bit 0 gate/up, bit 1 down). For four-token IQ tiles, compute
the padded rows using the existing aliases of the first row and discard
them before reduction and stores. The Q8_0 and eight-token paths stay
unchanged. Check each mode in a separate process with
`infernix_deepseek_v41_prefill_experts_gpu_test --device N --bench`.

Use in Infernix (switch `INFERNIX_DEEPSEEK_DS4_EXPERTS=1`, default 0):
`ExpertBlock::execute` (every routed/shared expert call site with 2 <= T <= 48, or T = 1 when GEMV v2 is off; a lone T=1 expert measured no faster than GEMV v2) and the lane decode path of
`ffn_pipelined` (`program.cpp`, `run_resident_gpus`: all VRAM-resident GPU routes of a layer in one
launch set). Not bitwise to the exact FP32 path: activations are quantized to Q8_1 as in ds4 and
llama.cpp (synthetic check: cosine >= 0.99992, relative L2 ~1.2% vs ExpertBlock).
Benchmark: `tests/models/deepseek_v41/bench_ds4_experts.cu`
(`infernix_deepseek_v41_ds4_experts_bench`).
