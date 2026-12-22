#pragma once

#include "infernix/ops/sparse_mqa.h"

namespace infernix::ops {

/**
 * Op: causal sparse MQA over one sequence's immutable previous ring and chunk.
 * BF16 query/out [D,H,T], old_window [D,R,1], chunk_kv [D,T], FP32 sinks [H].
 * Column t has global position p=begin+t and attends global positions
 * max(0,p-W+1)..p, in that order. A position g<begin reads physical slot g%R
 * in old_window; g>=begin reads chunk_kv[:,g-begin]. old_window is the snapshot
 * immediately BEFORE begin: each max(0,begin-W+1)<=g<begin must be in slot g%R.
 * This snapshot and chunk_kv must remain unchanged until the Op completes.
 * T may exceed R; future chunk columns never replace rows needed by earlier ones.
 *
 * Optional BF16 compressed [D,C,1] and I32 selected [K,T] appear together.
 * Optional contiguous I32 selected_counts [T] gives each column's logical list
 * length in [0,K]; absent counts mean K. Counts require the bank/list pair.
 * Only that prefix is visited; -1 holes are skipped, duplicates retain mass.
 * Entries in each visited prefix must be -1 or [0,C); callers express compressed
 * row visibility via these lists, even if compressed contains future rows.
 * Counts must match the corresponding decode call's list extent for bitwise
 * partitioned equivalence: trimming -1 slots changes the eight-way boundaries.
 *
 * Mathematics, sink mass, BF16_RNE output and finite-input/FP32 range restrictions
 * are those of sparse_mqa. For identical logical rows and list lengths, preserves
 * its FP64 baseline and partitioned FP32 arithmetic per column. Explicit
 * fp64_partitioned=true opts into the decode candidate's eight-way FP64
 * partitioned arithmetic, bit-identical per column for the same logical rows
 * and list lengths, rather than the serial FP64 baseline. It requires precision
 * fp64; false retains existing dispatch. No profile is automatically promoted.
 * This does not equate the profiles. Independent FP64-oracle pointwise criterion
 * after BF16 storage: 2e-6+abs(ideal)/256. D=1..512; H,T,R positive; 1<=W<=R; begin>=0 and
 * begin+T-1<=INT32_MAX. C,K positive when supplied. One sequence only.
 * Features contiguous; ring/compressed rows contiguous; chunk rows, selected
 * columns and query/out token slabs may be pitched, with nonoverlapping strides.
 * Device index/count values and input finiteness are caller preconditions, not
 * host readbacks. Writes out only; all inputs disjoint from out. No allocation,
 * workspace, ring writes or synchronization; stream ordered and capture safe.
 * A caller committing T>R rows afterward must retain only the final min(T,W)
 * rows (or issue ordered writes), never colliding slots in one mqa_ring_write.
 */
void sparse_mqa_prefill(const Tensor& query, const Tensor& old_window, const Tensor& chunk_kv,
                        std::int32_t begin, const Tensor& sinks, std::int32_t window_size,
                        const Tensor* compressed, const Tensor* selected,
                        const Tensor* selected_counts, float scale, Tensor& out,
                        cudaStream_t stream, SparseMqaPrecision precision = SparseMqaPrecision::fp64,
                        bool fp64_partitioned = false);

/**
 * sparse_mqa_prefill for query columns first..first+T-1 of a chunk: query/out [D,H,T],
 * selected [K,T] and selected_counts [T] hold only those columns, chunk_kv [D,first+T] holds
 * the chunk's columns 0..first+T-1 (at least every one a tile column attends). Column t has
 * global position begin+first+t; every other rule, and every column's arithmetic, is that of
 * sparse_mqa_prefill over the whole chunk (bitwise the same output column).
 * With inverse_frequency (contiguous FP32[32], disjoint from out), additionally apply
 * inverse rotary_tail to the last 64 features after BF16_RNE at begin+first+t.
 * This composition requires FP32 attention, D=512 and an even head count.
 */
void sparse_mqa_prefill_tile(const Tensor& query, const Tensor& old_window,
                             const Tensor& chunk_kv, std::int32_t begin, std::int32_t first,
                             const Tensor& sinks, std::int32_t window_size,
                             const Tensor* compressed, const Tensor* selected,
                             const Tensor* selected_counts, float scale, Tensor& out,
                             cudaStream_t stream,
                             SparseMqaPrecision precision = SparseMqaPrecision::fp64,
                             bool fp64_partitioned = false,
                             const Tensor* inverse_frequency = nullptr);

/** Experimental BF16 Tensor Core attention with FP32 softmax and accumulation.
 * Requires FP32 profile, D=512 and a multiple of 16 heads. Same tile, masking and
 * optional inverse rotation contract. Reduction order differs from scalar decode.
 */
void sparse_mqa_prefill_tile_mma(const Tensor& query, const Tensor& old_window,
                             const Tensor& chunk_kv, std::int32_t begin, std::int32_t first,
                             const Tensor& sinks, std::int32_t window_size,
                             const Tensor* compressed, const Tensor* selected,
                             const Tensor* selected_counts, float scale, Tensor& out,
                             cudaStream_t stream,
                             SparseMqaPrecision precision = SparseMqaPrecision::fp32,
                             bool fp64_partitioned = false,
                             const Tensor* inverse_frequency = nullptr);

}
