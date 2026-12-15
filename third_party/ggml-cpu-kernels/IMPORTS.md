# ggml CPU kernels imported from llama.cpp

Upstream: llama.cpp (ggml), read-only reference checkout C:\AI\refs\llama.cpp-unsloth,
commit f2b957af64f30e889054fd4a9ac17c483b821a54. License: MIT, copied unchanged to `LICENSE`
(Copyright (c) 2023-2026 The ggml authors). Used only by the non-canonical DeepSeek CPU expert
path `INFERNIX_DEEPSEEK_CPU_GGML=1` (src/models/deepseek_v41/cpu/ggml_expert*.{h,cpp}).

## Files

### src/ggml_x86_iq_kernels.c (modified for Infernix)

Assembled from verbatim excerpts (function bodies unchanged; each excerpt is delimited by a
`// ---- verbatim: <path> lines a-b ----` comment in the file):

| upstream path | lines | content |
|---|---|---|
| ggml/src/ggml-impl.h | 487-507 | `ggml_e8m0_to_fp32_half` |
| ggml/src/ggml-quants.c | 621-626 | `nearest_int` |
| ggml/src/ggml-quants.c | 2769-2806 | `quantize_row_q8_K_ref` |
| ggml/src/ggml-cpu/arch/x86/quants.c | 24-300 | SIMD helpers (`hsum_float_8`, `mul_add_epi8`, ...) |
| ggml/src/ggml-cpu/arch/x86/quants.c | 302-398 | `quantize_row_q8_0` |
| ggml/src/ggml-cpu/arch/x86/quants.c | 515-553 | scale shuffles |
| ggml/src/ggml-cpu/arch/x86/quants.c | 982-1066 | `ggml_vec_dot_mxfp4_q8_0` |
| ggml/src/ggml-cpu/arch/x86/quants.c | 2687-2722 | `keven_signs_q2xs` table |
| ggml/src/ggml-cpu/arch/x86/quants.c | 2724-2840 | `ggml_vec_dot_iq2_xxs_q8_K` |
| ggml/src/ggml-cpu/arch/x86/quants.c | 2842-3137 | `ggml_vec_dot_iq2_xs_q8_K` |
| ggml/src/ggml-cpu/arch/x86/quants.c | 3139-3322 | `ggml_vec_dot_iq2_s_q8_K` |
| ggml/src/ggml-cpu/arch/x86/quants.c | 3324-3446 | `ggml_vec_dot_iq3_xxs_q8_K` |
| ggml/src/ggml-cpu/arch/x86/quants.c | 3448-3656 | `ggml_vec_dot_iq3_s_q8_K` |

What changed:
- The upstream include block (ggml-quants.h, ggml-impl.h, simd-mappings.h, quants.h,
  ggml-cpu-impl.h) is replaced by a small shim: `GGML_RESTRICT`, `UNUSED`, `MIN`,
  `GGML_CPU_FP16_TO_FP32` / `GGML_CPU_FP32_TO_FP16` through F16C instructions,
  `GGML_CPU_E8M0_TO_FP32_HALF` through the imported `ggml_e8m0_to_fp32_half`.
- Exported functions are renamed by `#define` to an `infernix_ggml_` prefix (no clash with a
  linked ggml).
- An Infernix wrapper `infernix_ggml_quantize_row_q8_K(const float*, void*, int64_t)` is
  appended (calls `quantize_row_q8_K_ref`).
- Only the functions above are kept. The file must be compiled with AVX2 (it `#error`s
  otherwise); the inactive `__AVX__`/scalar `#elif` branches are left as upstream.
- Generated reproducibly from the upstream file by line ranges (the table above).

### src/ggml_x86_iq_kernels.h (new, Infernix)

C declarations of the exported functions with the upstream signatures (not an upstream file).

### Shared header (not duplicated)

Block layouts and grid tables (`block_q8_K`, `block_iq2_xxs`, `iq2xxs_grid`, `kvalues_fp4`,
...) come from the existing `third_party/ggml-quants/src/ggml-common.h`. It is byte-identical
(after newline normalization) to ggml/src/ggml-common.h at f2b957af, so no second copy is kept.

## Not imported

IQ1_M (`ggml_vec_dot_iq1_m_q8_K`) is not used by the DeepSeek-V4.1-Flash-1214 UD-Q2_K_XL
experts; experts with an IQ1_M tensor fall back to the canonical fused kernel. Weights are always
read as stored (no repacking or requantization).
