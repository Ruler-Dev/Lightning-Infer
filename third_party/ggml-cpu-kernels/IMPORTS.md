# ggml CPU kernels imported from llama.cpp

Upstream: llama.cpp (ggml), read-only reference checkout C:\AI\refs\llama.cpp-unsloth,
commit f2b957af64f30e889054fd4a9ac17c483b821a54. License: MIT, copied unchanged to `LICENSE`
(Copyright (c) 2023-2026 The ggml authors). Used by the Mistral 5 CPU expert lane and the non-canonical DeepSeek CPU expert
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
| ggml/src/ggml-cpu/arch/x86/quants.c | 3777-3982 | `ggml_vec_dot_iq1_m_q8_K` (uses `iq1s_grid`, `IQ1M_DELTA`) |
| ggml/src/ggml-cpu/arch/x86/quants.c | 1638-1828 | `ggml_vec_dot_q2_K_q8_K` (branch mistral5: Mistral 5 expert down matrices) |

What changed:
- The upstream include block (ggml-quants.h, ggml-impl.h, simd-mappings.h, quants.h,
  ggml-cpu-impl.h) is replaced by a small shim: `GGML_RESTRICT`, `UNUSED`, `MIN`,
  `GGML_CPU_FP16_TO_FP32` / `GGML_CPU_FP32_TO_FP16` through F16C instructions,
  `GGML_CPU_E8M0_TO_FP32_HALF` through the imported `ggml_e8m0_to_fp32_half`, and on MSVC
  `__BMI2__` (MSVC /arch:AVX2 does not define it) so the IQ1_M kernel takes its upstream `pdep`
  branch; the Infernix caller checks BMI2 at run time (`ggml_cpu_available`).
- Exported functions are renamed by `#define` to an `infernix_ggml_` prefix (no clash with a
  linked ggml).
- An Infernix wrapper `infernix_ggml_quantize_row_q8_K(const float*, void*, int64_t)` is
  appended (calls `quantize_row_q8_K_ref`).
- Only the functions above are kept. The file must be compiled with AVX2 (GCC/Clang:
  `-mavx2 -mfma -mf16c -mbmi2`; it `#error`s without AVX2
  ); the inactive `__AVX__`/scalar `#elif` branches are left as upstream.
- Generated reproducibly from the upstream file by line ranges (the table above).

### src/ggml_x86_iq_kernels.h (new, Infernix)

C declarations of the exported functions with the upstream signatures (not an upstream file).

### Local AVX2 pair kernels for Mistral 5

The final section in `src/ggml_x86_iq_kernels.c` and the matching header declarations
are local extensions under the same MIT license. The IQ2_XXS and Q2_K pair dots
derive from the two x86/quants.c excerpts at lines 2724-2840 and 1638-1828 above.
They share grid/sign or bit/scale decoding across two Q8_K inputs, accumulate integer
products separately and preserve each input's original block FMA and final reduction.
Keep this section when regenerating the verbatim excerpts.

### Shared header (not duplicated)

Block layouts and grid tables (`block_q8_K`, `block_iq2_xxs`, `iq2xxs_grid`, `kvalues_fp4`,
...) come from the existing `third_party/ggml-quants/src/ggml-common.h`. It is byte-identical
(after newline normalization) to ggml/src/ggml-common.h at f2b957af, so no second copy is kept.

## Formats

IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S (Q8_K activations) and MXFP4 (Q8_0), i.e. every
format of the canonical CPU path. Weights are always read as stored (no repacking or
requantization).

The experimental infernix_iq2_gather_one and infernix_iq2_gather_pair
entry points are local adaptations of the two-input IQ2_XXS reduction,
with AVX2 gathers from the same ggml grid and sign tables.

The infernix_iq2_simd variants reconstruct the eighth sign from byte
parity and assemble four grid entries by blending broadcasts. This is
a local implementation inspired by the approach discussed in
[Strata #5765](https://github.com/Niko1221/Strata/pull/5765).
