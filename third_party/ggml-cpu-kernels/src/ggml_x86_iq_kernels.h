// Infernix declarations for the AVX2 ggml kernels in ggml_x86_iq_kernels.c (llama.cpp commit
// f2b957af, MIT, see ../LICENSE and ../IMPORTS.md). Signatures are the upstream ggml-cpu ones;
// names carry an infernix_ prefix. Blocks are the original GGUF layouts of ggml-common.h:
// x = weight row blocks, y = activation blocks (block_q8_K for the IQ formats, block_q8_0 for
// MXFP4). nrc must be 1; bs, bx and by are ignored.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Activation quantization: k must be a multiple of 256 (q8_K) or 32 (q8_0).
// y is block_q8_K[k / 256] (292 bytes each) or block_q8_0[k / 32] (34 bytes each).
void infernix_ggml_quantize_row_q8_K(const float* x, void* y, int64_t k); // quantize_row_q8_K_ref
void infernix_ggml_quantize_row_q8_0(const float* x, void* y, int64_t k);

void infernix_ggml_vec_dot_mxfp4_q8_0(int n, float* s, size_t bs, const void* vx, size_t bx,
                                      const void* vy, size_t by, int nrc);
void infernix_ggml_vec_dot_iq2_xxs_q8_K(int n, float* s, size_t bs, const void* vx, size_t bx,
                                        const void* vy, size_t by, int nrc);
void infernix_ggml_vec_dot_iq2_xs_q8_K(int n, float* s, size_t bs, const void* vx, size_t bx,
                                       const void* vy, size_t by, int nrc);
void infernix_ggml_vec_dot_iq2_s_q8_K(int n, float* s, size_t bs, const void* vx, size_t bx,
                                      const void* vy, size_t by, int nrc);
void infernix_ggml_vec_dot_iq3_xxs_q8_K(int n, float* s, size_t bs, const void* vx, size_t bx,
                                        const void* vy, size_t by, int nrc);
void infernix_ggml_vec_dot_iq3_s_q8_K(int n, float* s, size_t bs, const void* vx, size_t bx,
                                      const void* vy, size_t by, int nrc);
void infernix_ggml_vec_dot_iq1_m_q8_K(int n, float* s, size_t bs, const void* vx, size_t bx,
                                      const void* vy, size_t by, int nrc);
void infernix_ggml_vec_dot_q2_K_q8_K(int n, float* s, size_t bs, const void* vx, size_t bx,
                                    const void* vy, size_t by, int nrc);

// Local AVX2 two-input dots. n is a multiple of 256, vx is one shared weight row.
void infernix_ggml_vec_dot_iq2_xxs_q8_K_pair(int n, const void *vx, const void *vy, const void *vz,
                                            float *sy, float *sz);
void infernix_ggml_vec_dot_q2_K_q8_K_pair(int n, const void *vx, const void *vy, const void *vz,
                                         float *sy, float *sz);

void infernix_iq2_gather_pair(int n, const void *x, const void *y, const void *z, float *a, float *b);
void infernix_iq2_gather_one(int n, const void *x, const void *y, float *a);

void infernix_iq2_simd_pair(int n, const void *x, const void *y, const void *z, float *a, float *b);
void infernix_iq2_simd_one(int n, const void *x, const void *y, float *a);

// Sizes of the activation blocks above.
#define INFERNIX_GGML_Q8_K_BLOCK_BYTES 292
#define INFERNIX_GGML_Q8_0_BLOCK_BYTES 34

#ifdef __cplusplus
}
#endif
