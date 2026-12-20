#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

/**
 * Op: manifold hyper-connection coefficients.
 * Math: r[t] = 1/sqrt(mean_{s,d}(residual[s*H+d,t]^2) + norm_eps),
 * z[i,t] = mixes[i,t]*r[t]*scale[group(i)] + base[i], M=(2+S)*S.
 * pre[s,t]=sigmoid(z[s,t])+hc_eps; post[s,t]=2*sigmoid(z[S+s,t]).
 * Start C[j,k,t] from row softmax(z[2*S+j*S+k,t]) + hc_eps.
 * Normalize each column by sum+hc_eps, then iterations-1 repetitions of row
 * normalization and column normalization, both dividing by sum+hc_eps.
 * group(i) is 0 for i<S, 1 for S<=i<2*S and 2 otherwise.
 * Shapes/domain: contiguous FP32 residual [S*H,T], mixes [M,T], scale [3], base [M],
 * pre/post [S,T], comb [S*S,T] with feature j*S+k. S=1..4, positive H,T,
 * iterations>=1, finite norm_eps>0, finite hc_eps>0, finite represented inputs
 * whose square sums are finite. No intermediate BF16 casting.
 * Numeric: FP32 evaluation, independent FP64 formula, pointwise absolute/relative
 * tolerance 2e-5. Effects: writes pre/post/comb only, all operands disjoint.
 * Workspace: none. Execution: stream ordered, CUDA Graph capture supported.
 */
void manifold_hc_coefficients(const Tensor& residual, const Tensor& mixes, const Tensor& scale,
                              const Tensor& base, std::int32_t streams, float norm_eps,
                              float hc_eps, std::int32_t iterations, Tensor& pre, Tensor& post,
                              Tensor& comb, cudaStream_t stream);

/**
 * Op: weighted hyper-stream collapse and RMS normalization.
 * Math: v[d,t] = BF16_RNE(sum_s mix[s,t]*residual[s*H+d,t]), or BF16_RNE(residual[d,t])
 * when mix is null. out[d,t] = BF16_RNE(v[d,t]/sqrt(mean_d(v^2)+eps)*norm_weight[d]).
 * If out_f32 is supplied it receives the exact FP32 widening of out, not an
 * unrounded normalization. Both BF16 casts are semantic activation boundaries.
 * Shapes/domain: FP32 residual [S*H,T], optional FP32 mix [S,T], FP32 norm_weight [H], BF16 out
 * [H,T], optional FP32 out_f32 [H,T]. S=1..4, positive H,T, finite eps>0 and
 * finite represented values/products. residual/out/out_f32 permit pitched columns with
 * contiguous feature axes. Other tensors are contiguous.
 * Numeric: FP64 formula after semantic casts; relative tolerance 1/128 plus 2e-6
 * absolute, including both activation casts and FP32 arithmetic.
 * Effects: writes out/out_f32 only, operands disjoint. Workspace: none.
 * Execution: stream ordered, CUDA Graph capture supported.
 */
void manifold_hc_pre_norm(const Tensor& residual, const Tensor* mix, const Tensor& norm_weight,
                          std::int32_t streams, float eps, Tensor& out, Tensor* out_f32,
                          cudaStream_t stream);

/**
 * FP32 weighted collapse followed by FP32 RMS normalization, without BF16 casts.
 * Same residual/mix/weight geometry as manifold_hc_pre_norm; out is FP32 [H,T].
 * Finite represented operands and eps>0; FP64 formula oracle with FP32 reduction
 * and storage error, 3e-6 absolute plus 3e-6 relative for finite square sums.
 * Disjoint operands; pitched columns allowed. Workspace: none; no allocation.
 * Execution: stream ordered and CUDA Graph capture safe.
 */
void manifold_hc_pre_norm_fp32(const Tensor& residual, const Tensor* mix,
                               const Tensor& norm_weight, std::int32_t streams,
                               float eps, Tensor& out, cudaStream_t stream);

/**
 * Op: manifold hyper-connection residual update.
 * Math: h_new[k*H+d,t] = post[k,t]*block_output[d,t] + sum_j comb[j*S+k,t]*h_old[j*H+d,t].
 * Shapes/domain: contiguous FP32 residual [S*H,T], block_output [H,T], post [S,T], comb [S*S,T],
 * S=1..4 and every positive H,T. Finite inputs/products.
 * Numeric: FP64 formula on represented inputs, error <= 8*2^-24 times the sum
 * of absolute products. Effects: updates residual in place; all old streams are read
 * before any stream at that feature is written. Other operands disjoint from residual.
 * Workspace: none. Execution: stream ordered, CUDA Graph capture supported.
 */
void manifold_hc_post(const Tensor& block_output, const Tensor& post, const Tensor& comb,
                      std::int32_t streams, Tensor& residual, cudaStream_t stream);

/**
 * Op: FP32 hyper-stream expansion, residual[s*H+d,t]=input[d,t] for every stream s.
 * Contiguous FP32 input [H,T], residual [S*H,T], S=1..4, positive H,T. Exact word copy,
 * disjoint operands; writes residual only, no workspace, stream/capture compatible.
 */
void manifold_hc_expand(const Tensor& input, std::int32_t streams, Tensor& residual,
                        cudaStream_t stream);

/**
 * Op: ordered FP32 hyper-stream mean.
 * Math: a[d,t]=+0.0f; for s=0..S-1 in order, a=RN_FP32(a+residual[s*H+d,t]);
 * out[d,t]=RN_FP32(a*RN_FP32(1/S)). No reassociation, intermediate BF16 cast,
 * or flushing of subnormal inputs/results; signed zeros follow FP32 round-to-nearest-even.
 * Shapes/domain: FP32 residual [S*H,T], FP32 out [H,T], S=1..4, positive H,T,
 * finite represented inputs and finite ordered sums. Both views permit pitched columns
 * with contiguous float-aligned features and positive float-aligned column pitches.
 * Numeric: exact FP32 words against the ordered FP32 formula, including signed zero.
 * Effects: reads residual, writes only out's logical elements; the complete addressed
 * storage spans, including intercolumn padding, must be disjoint. Null, misaligned,
 * overlapping, invalid shape/stride, and overflowing address ranges are rejected.
 * Workspace: none. Execution: stream ordered, CUDA Graph capture supported.
 */
void manifold_hc_mean(const Tensor& residual, std::int32_t streams, Tensor& out,
                      cudaStream_t stream);

}
