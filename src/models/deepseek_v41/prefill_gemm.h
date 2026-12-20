#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace infernix::models::deepseek_v41::prefill {

// Multi-column GGUF projection for the batched prompt attention, bitwise identical per output
// to ops::projection_fp32 (gguf::linear_dispatch, the canonical reference): every output
// (row, token) is accumulated by 64 virtual lanes, lane v adding RN(decoded * activation) of
// columns v, v+64, v+128, v+192 of every block in block order (RN multiply, RN add, no FMA;
// blocks decoded with the reference's decode_lane), then the two 32-lane halves are reduced
// with the shfl_down 16..1 tree and added (half0 + half1). Unlike linear_dispatch, a CTA
// decodes a tile once for 16 columns (8 rows x 32 columns for full BF16 Q5_K tiles).
//
// input: contiguous BF16 or FP32 [K, T]; weight: GGUF blocks [N, K] (any format of
// decode_lane); out: contiguous FP32 [N, T]. Returns false (nothing launched) when not served.
[[nodiscard]] bool gguf_gemm(const Tensor& input, const Weight& weight, Tensor& out,
                             cudaStream_t stream, bool wide_q5 = false);

// Batched output_a only. Eight independent Q5_K [1024,4096] groups read BF16
// [32768,T] directly and write FP32 [8192,T], contiguous, 1 <= T <= 128.
// Same lane arithmetic as gguf_gemm. False means no launch.
[[nodiscard]] bool grouped_output_a(const Tensor& input, const Weight& weight, Tensor& out,
                                    cudaStream_t stream);

// Multi-column native FP32/BF16-weight projection, bitwise identical per output to
// ops::projection_fp32's direct kernel (projection_direct_f32: 128 threads per output, thread t
// fmaf-accumulating columns t, t+128, ... in order, then block_reduce_sum<128>). A CTA keeps the
// 128-thread partial sums of a 4-row x 16-column tile in registers, so each weight row is read
// once per 16 columns. input: BF16 or FP32 [K, T] (pitched columns allowed; BF16 input only with
// FP32 weights, as the direct kernel); weight: contiguous FP32 or BF16 [N, K]; out: contiguous
// FP32 [N, T]. Returns false (nothing launched) when not served.
[[nodiscard]] bool direct_gemm(const Tensor& input, const Weight& weight, Tensor& out,
                               cudaStream_t stream);

}
