#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

/**
 * Op: normalized key gate and shared-value residual update.
 * For each token t and stream s, k[d]=BF16_RNE(keys_values[s*H+d,t]),
 * v[d]=BF16_RNE(keys_values[S*H+d,t]), and
 * a = sum_d(residual[s*H+d,t]*weight[s*H+d]*k[d]) /
 *     (sqrt(mean_d(residual^2)+eps)*sqrt(mean_d(k^2)+eps)*sqrt(H)).
 * g = sigmoid(copysign(sqrt(max(abs(a),1e-6)),a)).
 * residual_new[s*H+d,t] = residual_old[s*H+d,t] + g*v[d].
 * Both key/value BF16 casts are semantic activation boundaries. The gate and
 * its reductions use FP64, then g is cast to FP32 for the residual FP32 FMA.
 * Shapes/domain: FP32 residual [S*H,T], keys_values [(S+1)*H,T], weight [S*H],
 * S=1..4, positive H,T, finite eps>0, finite represented values and BF16 casts.
 * Matrix feature axes are contiguous; column pitches may exceed their widths.
 * Numeric: independent FP64 formula, absolute error <= 3*2^-24 *
 * (1+abs(residual_old)+abs(v)), including final gate/residual rounding.
 * Effects: residual updated in place only; other operands are disjoint from
 * residual and unchanged. Workspace: none; no allocation, stream ordered,
 * CUDA Graph capture supported; single-column and batch results are identical.
 */
void normalized_key_gate(const Tensor& keys_values, const Tensor& weight, std::int32_t streams,
                         float eps, Tensor& residual, cudaStream_t stream);

}
