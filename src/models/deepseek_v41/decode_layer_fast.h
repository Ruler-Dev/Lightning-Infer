#pragma once

// Faster decode-step (T=1) kernels for the DeepSeek V4.1 attention block and the manifold
// hyper-connection (HC) "pre" ops (ProgramToggles::fast_layer, INFERNIX_DEEPSEEK_FAST_LAYER=1).
//
// Every entry is bitwise identical to the reference op sequence named on it: the same values
// are computed in the same accumulation order with the same reductions (same per-thread strided
// chains, same shuffle trees, same per-warp attention partitions); only the memory-level
// parallelism (batched loads), the number of launches and the work-to-block mapping change.
// Entries return false without launching when a shape is not served (the caller keeps its
// reference path).
//
// No allocation; explicit stream; CUDA Graph capture safe. `ticket` words are caller-owned
// device memory, zero-initialized once and reset by the kernels themselves.

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::models::deepseek_v41::fast {

// Scratch of hc_pre: two ticket words, one FP32 sum and H <= 8192 collapsed values
// (zero-initialized once; the kernel resets the tickets). One scratch per concurrent stream.
inline constexpr std::size_t kHcScratchBytes = 16 + 8192 * 4;

// HC coefficients of one site, optionally with the sublayer input norm in the same launch:
//   ops::projection_fp32(residual, fn, mixes) (native FP32 fn [M, S*H], FP32 residual);
//   ops::manifold_hc_coefficients(residual, mixes, scale, base, ...) -> pre, post, comb;
//   if norm_weight: ops::manifold_hc_pre_norm(residual, norm_mix, *norm_weight, streams,
//                                             rms_eps, *norm_out, norm_out_f32).
// T=1, S=1..4, H <= 8192, M = (2+S)*S. Bitwise identical to that sequence.
[[nodiscard]] bool hc_pre(const Tensor& residual, const Weight& fn, const Tensor& scale,
                          const Tensor& base, int streams, float norm_eps, float hc_eps,
                          int iterations, Tensor& mixes, Tensor& pre, Tensor& post, Tensor& comb,
                          const Tensor* norm_mix, const Tensor* norm_weight, float rms_eps,
                          Tensor* norm_out, Tensor* norm_out_f32, void* scratch,
                          cudaStream_t stream);

// HC_TAIL_PARALLEL (ProgramToggles::hc_tail_parallel, process-wide, read at launch; initial
// value from INFERNIX_DEEPSEEK_HC_TAIL_PARALLEL=1 for standalone users): hc_pre's coefficient
// tail (logits, softmax, Sinkhorn) runs with one lane per comb element instead of one thread,
// every element through the same operations in the same order (bitwise the same).
void set_hc_tail_parallel(bool enabled) noexcept;
[[nodiscard]] bool hc_tail_parallel() noexcept;

// ops::manifold_hc_pre_norm with streams=1 and no mix (query_a and kv norms) for the query
// latent, and for the kv row the following chain, all in one launch:
//   kv = pre_norm(kv_raw); rotary_tail(kv, position, freq, rope_dim) in place;
//   block_float_round(kv, E4M3_E8M0) in place; mqa_ring_write(kv, position, sequence, window).
// query_out/query_out_f32 as manifold_hc_pre_norm's out/out_f32. Bitwise identical.
[[nodiscard]] bool query_kv_norm(const Tensor& query_a, const Tensor& query_norm,
                                 const Tensor& kv_raw, const Tensor& kv_norm, float eps,
                                 const Tensor& positions, const Tensor& sequences,
                                 const Tensor& frequency, int rotary_dim, Tensor& query_out,
                                 Tensor& query_out_f32, Tensor& kv_out, Tensor& window,
                                 cudaStream_t stream);

// FP32 x FP32-weight (or BF16 x FP32-weight) T=1 projection, bitwise ops::projection_fp32 for a
// native contiguous FP32 weight (detail::projection_direct_f32).
[[nodiscard]] bool projection_f32(const Tensor& input, const Weight& weight, Tensor& out,
                                  cudaStream_t stream);

// ops::sparse_mqa(..., SparseMqaPrecision::fp32) (8-warp partitioned FP32 kernel), T=1,
// width 512, optionally followed in the same launch by rotary_tail(out, position, frequency,
// rotary_dim, inverse=true) and block_float_round(out, E4M3_E8M0) (`epilogue_frequency`
// non-null). Bitwise identical (same partitions, chains, merge order).
[[nodiscard]] bool sparse_mqa_fp32(const Tensor& query, const Tensor& window,
                                   const Tensor& positions, const Tensor& sequences,
                                   const Tensor& sinks, int window_size, const Tensor* compressed,
                                   const Tensor* selected, float scale, Tensor& out,
                                   const Tensor* epilogue_frequency, int rotary_dim,
                                   cudaStream_t stream);

// Shadow check (ProgramToggles::fast_layer_check): counts the BF16 elements of `a` and `b`
// (same element count, contiguous) whose bits differ into result[0] and the smallest differing
// index into result[1] (result: two zeroed unsigned words; set result[1] to 0xFFFFFFFF first).
[[nodiscard]] bool compare_bf16(const Tensor& a, const Tensor& b, unsigned* result,
                                cudaStream_t stream);

// The routed combine of one decode layer in one launch:
//   for r in 0..count-1: ops::manifold_hc_post(columns[r], weights[r], one, 1, result);
//   ops::manifold_hc_post(result, post, comb, streams, residual).
// columns: `count` <= 16 contiguous FP32 [H] device pointers. Bitwise identical.
inline constexpr int kMaxCombineColumns = 16;
[[nodiscard]] bool routed_combine(const float* const* columns, int count, const Tensor& weights,
                                  const Tensor& one, Tensor& result, const Tensor& post,
                                  const Tensor& comb, int streams, Tensor& residual,
                                  cudaStream_t stream);

}
