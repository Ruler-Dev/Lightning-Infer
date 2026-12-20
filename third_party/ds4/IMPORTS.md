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
