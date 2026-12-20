// Modified for qwengine from cinference:src/ops/kernel/sampling_device.cuh @ 383e5db. See NOTICE.
#pragma once

// Shared implementation primitives for sampling and speculative acceptance over FP32 logits.
// The ordering key is exact for finite logits (including numeric-zero ties); candidate storage is
// bounded by the semantic top-20 cap and all global staging is supplied by the caller.

#include "kernels/common/memory.cuh"
#include "kernels/common/score_id_order.cuh"
#include "kernels/head/head.h"
#include "kernels/head/sampling_workspace.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <math_constants.h>

namespace qwengine::kernels {

inline std::int32_t sampler_num_tiles(std::int32_t token_domain, std::int32_t /*cols*/) {
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    return partial_blocks < 64 ? partial_blocks : 64;
}

// Fast exact descending 32-lane bitonic warp sort and top-20 merge (zero CUB overhead).
__device__ __forceinline__ unsigned long long sampling_warp_sort32_desc(unsigned long long v,
                                                                        int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, stride);
            const bool lo_lane         = ((lane & stride) == 0);
            const bool take_max        = (lo_lane != asc);
            v                          = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}

// Inserts one candidate key into sorted descending `top20` (lanes 0..19) using 4 instructions
// (ballot + popc + shfl_up + select) instead of a 15-shuffle 32-lane bitonic sort.
__device__ __forceinline__ unsigned long long
sampling_warp_insert1_top20(unsigned long long top20, unsigned long long k_new, int lane) {
    const unsigned gt_mask           = __ballot_sync(0xffffffffu, lane < 20 && top20 > k_new);
    const int pos                    = __popc(gt_mask);
    const unsigned long long shifted = __shfl_up_sync(0xffffffffu, top20, 1);
    return (lane < pos) ? top20 : ((lane == pos) ? k_new : shifted);
}

__device__ __forceinline__ unsigned long long
sampling_warp_merge_top20_from32(unsigned long long top20, unsigned long long in_key, int cap,
                                 int lane) {
    const unsigned long long thresh = __shfl_sync(0xffffffffu, top20, cap - 1);
    unsigned int mask               = __ballot_sync(0xffffffffu, in_key > thresh);
    if (mask == 0u) return top20;
    if (__popc(mask) <= 4) {
        while (mask != 0u) {
            const int src                  = __ffs(mask) - 1;
            mask                          &= mask - 1u;
            const unsigned long long k_new = __shfl_sync(0xffffffffu, in_key, src);
            top20                          = sampling_warp_insert1_top20(top20, k_new, lane);
        }
        return top20;
    }
    if (mask & 0x00000FFFu) {
        const unsigned long long s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20) ? (lane - 20) : 0);
        top20 = sampling_warp_sort32_desc((lane < 20) ? top20 : s, lane);
    }
    if (mask & 0x00FFF000u) {
        const unsigned long long s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20) ? (lane - 8) : 0);
        top20 = sampling_warp_sort32_desc((lane < 20) ? top20 : s, lane);
    }
    if (mask & 0xFF000000u) {
        const unsigned long long s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20 && lane < 28) ? (lane + 4) : 0);
        top20 = sampling_warp_sort32_desc((lane < 20) ? top20 : ((lane < 28) ? s : 0ull), lane);
    }
    return top20;
}

__device__ __forceinline__ unsigned long long sampling_warp_merge_top20(unsigned long long top20,
                                                                        unsigned long long cand20,
                                                                        int cap, int lane) {
    const unsigned long long thresh = __shfl_sync(0xffffffffu, top20, cap - 1);
    const unsigned int mask         = __ballot_sync(0xffffffffu, lane < cap && cand20 > thresh);
    if (mask == 0u) return top20;
    const int cnt = __popc(mask);
    if (cnt <= 4) {
        for (int i = 0; i < cnt; ++i) {
            const unsigned long long k_new = __shfl_sync(0xffffffffu, cand20, i);
            top20                          = sampling_warp_insert1_top20(top20, k_new, lane);
        }
        return top20;
    }
    const unsigned long long lo12 =
        __shfl_sync(0xffffffffu, cand20, (lane >= 20) ? (lane - 20) : 0);
    top20 = sampling_warp_sort32_desc((lane < 20) ? top20 : lo12, lane);
    if (mask & 0x000FF000u) {
        const unsigned long long thresh2 = __shfl_sync(0xffffffffu, top20, cap - 1);
        const unsigned long long c12     = __shfl_sync(0xffffffffu, cand20, 12);
        if (c12 > thresh2) {
            const unsigned long long hi8 =
                __shfl_sync(0xffffffffu, cand20, (lane >= 20 && lane < 28) ? (lane - 8) : 0);
            top20 =
                sampling_warp_sort32_desc((lane < 20) ? top20 : ((lane < 28) ? hi8 : 0ull), lane);
        }
    }
    return top20;
}

template <int NumWarps>
__device__ __forceinline__ unsigned long long sampling_block_merge_top20(
    unsigned long long top20, int cap, int warp, int lane,
    unsigned long long (&smem)[NumWarps][kSamplerCandidateCap]) {
    static_assert((NumWarps & (NumWarps - 1)) == 0);
    if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
    __syncthreads();
#pragma unroll
    for (int stride = NumWarps >> 1; stride > 0; stride >>= 1) {
        if (warp < stride) {
            const unsigned long long cand =
                (lane < kSamplerCandidateCap) ? smem[warp + stride][lane] : 0ull;
            top20 = sampling_warp_merge_top20(top20, cand, cap, lane);
            if (stride > 1 && lane < kSamplerCandidateCap) smem[warp][lane] = top20;
        }
        if (stride > 1) __syncthreads();
    }
    return top20;
}

// Register-buffered exact threshold-bounded top-`cap` tile extractor (256 threads, <= 4096 elems).
// Loads <= 16 floats/thread via 4x coalesced float4 into registers, computes an exact lower bound
// `thresh_f = min_w (3rd largest thread-max in warp w)` (>= 24 >= cap elements guaranteed >= thresh_f),
// collects the ~30-40 passing keys into shared memory, and reduces them in warp 0 (skipping 8-warp
// block merge). Falls back to exact coalesced scan if > 256 elements tie at/above `thresh_f`.
template <typename AdjustFn>
__device__ __forceinline__ bool sampling_tile_top20_fast(
    const float* __restrict__ row, int t_begin, int t_end, int cap, int tid, int warp, int lane,
    bool penalties, AdjustFn&& adjust, unsigned long long& out_warp0_top20) {
    constexpr int kFastCandCap = 256;
    if (((reinterpret_cast<std::uintptr_t>(row) & 15u) != 0u) || ((t_begin & 3) != 0) ||
        (t_end - t_begin > 4096)) {
        return false;
    }

    __shared__ float s_w3[kSamplerBlock / 32];
    __shared__ int s_cnt;
    __shared__ unsigned long long s_cand[kFastCandCap];

    float reg[16];
    float my_max     = -CUDART_INF_F;
    const auto* row4 = reinterpret_cast<const float4*>(row);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int v0 = t_begin + (it * kSamplerBlock + tid) * 4;
        if (v0 + 4 <= t_end) {
            const float4 f = load_vec<float4>(row4 + (v0 >> 2));
            float x0 = f.x, x1 = f.y, x2 = f.z, x3 = f.w;
            if (penalties) {
                x0 = adjust(x0, v0);
                x1 = adjust(x1, v0 + 1);
                x2 = adjust(x2, v0 + 2);
                x3 = adjust(x3, v0 + 3);
            }
            reg[it * 4 + 0] = x0;
            reg[it * 4 + 1] = x1;
            reg[it * 4 + 2] = x2;
            reg[it * 4 + 3] = x3;
            my_max          = fmaxf(my_max, fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)));
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = v0 + j;
                if (v < t_end) {
                    const float x   = penalties ? adjust(row[v], v) : row[v];
                    reg[it * 4 + j] = x;
                    my_max          = fmaxf(my_max, x);
                } else {
                    reg[it * 4 + j] = -CUDART_INF_F;
                }
            }
        }
    }

    auto warp_argmax_lane = [&](float val) -> int {
        float bv = val;
        int bi   = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        return bi;
    };
    float m      = my_max;
    const int w0 = warp_argmax_lane(m);
    if (lane == w0) m = -CUDART_INF_F;
    const int w1 = warp_argmax_lane(m);
    if (lane == w1) m = -CUDART_INF_F;
    float m3 = m;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m3 = fmaxf(m3, __shfl_xor_sync(0xffffffffu, m3, off));
    }
    if (lane == 0) s_w3[warp] = m3;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    float thresh_f = s_w3[0];
#pragma unroll
    for (int w = 1; w < kSamplerBlock / 32; ++w) thresh_f = fminf(thresh_f, s_w3[w]);

    if (my_max >= thresh_f) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int v0 = t_begin + (it * kSamplerBlock + tid) * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = v0 + j;
                if (v < t_end && reg[it * 4 + j] >= thresh_f) {
                    const int slot = atomicAdd(&s_cnt, 1);
                    if (slot < kFastCandCap) {
                        s_cand[slot] = score_id_order_key(reg[it * 4 + j], v);
                    }
                }
            }
        }
    }
    __syncthreads();

    const int cnt = s_cnt;
    if (cnt > kFastCandCap) return false;

    if (warp == 0) {
        unsigned long long top20 = 0ull;
        for (int base = 0; base < cnt; base += 32) {
            const int idx                = base + lane;
            const unsigned long long key = (idx < cnt) ? s_cand[idx] : 0ull;
            top20                        = sampling_warp_merge_top20_from32(top20, key, cap, lane);
        }
        out_warp0_top20 = top20;
    }
    return true;
}

// Coalesced tile scanner fallback (used for > 4096-element tiles or > 256 equal-logit ties).
template <int BlockThreads, typename AdjustFn>
__device__ __forceinline__ unsigned long long sampling_scan_tile_top20(
    const float* __restrict__ row, int t_begin, int t_end, int cap, int warp, int lane,
    bool allow_prefilter, AdjustFn&& adjust) {
    unsigned long long top20 = 0ull;
    if (allow_prefilter) {
        float thresh_f = -CUDART_INF_F;
        for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += BlockThreads) {
            const int v   = chunk + lane;
            const bool in = v < t_end;
            const float x = in ? row[v] : -CUDART_INF_F;
            if (__any_sync(0xffffffffu, in && x >= thresh_f)) {
                unsigned long long key = 0ull;
                if (in && x >= thresh_f) {
                    const float adj = adjust(x, v);
                    if (adj >= thresh_f) key = score_id_order_key(adj, v);
                }
                top20 = sampling_warp_merge_top20_from32(top20, key, cap, lane);
                const unsigned long long tu = __shfl_sync(0xffffffffu, top20, cap - 1);
                thresh_f = (tu == 0ull) ? -CUDART_INF_F : score_from_order_key(tu);
            }
        }
        return top20;
    }

    for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += BlockThreads) {
        const int v            = chunk + lane;
        unsigned long long key = 0ull;
        if (v < t_end) {
            const float raw = row[v];
            key             = score_id_order_key(adjust(raw, v), v);
        }
        top20 = sampling_warp_merge_top20_from32(top20, key, cap, lane);
    }
    return top20;
}

__device__ inline unsigned long long sampling_block_max_key(unsigned long long key,
                                                            unsigned long long* warp_keys) {
    constexpr unsigned int kMask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned long long other = __shfl_down_sync(kMask, key, offset);
        if (other > key) { key = other; }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { warp_keys[warp] = key; }
    __syncthreads();
    key = (warp == 0 && lane < (blockDim.x >> 5)) ? warp_keys[lane] : 0ull;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            const unsigned long long other = __shfl_down_sync(kMask, key, offset);
            if (other > key) { key = other; }
        }
    }
    return key;
}

__host__ __device__ __forceinline__ unsigned long long sampling_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Uniform float in [0,1) from (seed, position, purpose, sub). Pure function of its inputs so it
// is safe under CUDA-graph replay (no mutable RNG state).
__host__ __device__ __forceinline__ float sampling_uniform(unsigned long long seed, int position,
                                                           int purpose, unsigned int sub) {
    unsigned long long key = seed;
    key                    = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
               0xD1B54A32D192ED03ull));
    key = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(purpose)) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1Dull));
    const unsigned int bits = static_cast<unsigned int>(key >> 40); // 24 bits
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

// Drafter proposal for one slot over N candidate scores (single thread).
// probs = softmax(scores / (temperature * scale)), then (cut < 1) only the shortest
// highest-probability set reaching `cut` mass is kept (ties: lower index) and renormalised; the
// others are 0. Returns the candidate index drawn with uniform u; never a zeroed candidate.
template <int N>
__device__ inline int draft_shaped_sample(const float* scores, float temperature, float scale,
                                          float cut, float u, float* probs) {
    float max_s = scores[0];
    for (int c = 1; c < N; ++c) max_s = fmaxf(max_s, scores[c]);
    const float inv_t = 1.0f / (temperature * scale);
    float z           = 0.0f;
    for (int c = 0; c < N; ++c) {
        probs[c] = expf((scores[c] - max_s) * inv_t);
        z += probs[c];
    }
    for (int c = 0; c < N; ++c) probs[c] /= z;
    if (cut < 1.0f) {
        bool keep[N] = {};
        float mass   = 0.0f;
        for (int k = 0; k < N && mass < cut; ++k) {
            int best = -1;
            for (int c = 0; c < N; ++c) {
                if (!keep[c] && (best < 0 || probs[c] > probs[best])) best = c;
            }
            keep[best] = true;
            mass += probs[best];
        }
        for (int c = 0; c < N; ++c) probs[c] = keep[c] ? probs[c] / mass : 0.0f;
    }
    int picked = -1;
    float cdf  = 0.0f;
    for (int c = 0; c < N; ++c) {
        if (!(probs[c] > 0.0f)) continue;
        picked = c;
        cdf += probs[c];
        if (u < cdf) break;
    }
    return picked < 0 ? 0 : picked;
}

__device__ __forceinline__ unsigned long long sampling_sort_key(float v, int idx) {
    return score_id_order_key(v, idx);
}

__device__ __forceinline__ float sampling_key_float(unsigned long long key) {
    return score_from_order_key(key);
}

__device__ __forceinline__ int sampling_key_index(unsigned long long key) {
    return id_from_order_key(key);
}

__device__ __forceinline__ int sampling_candidate_cap(const SamplingConfig& cfg,
                                                      std::int32_t vocab) {
    // top_k is clamped to the pipeline cap: top_k <= 0 (no explicit limit) or a top_k larger
    // than the cap both select the full kSamplerCandidateCap set.
    int cap = kSamplerCandidateCap;
    if (cfg.top_k > 0 && cfg.top_k < cap) { cap = cfg.top_k; }
    if (vocab < cap) { cap = vocab; }
    return cap;
}

__device__ __forceinline__ int sampling_partial_offset(const SamplingWorkspace& workspace, int col,
                                                       int partial, int j) {
    return ((col * workspace.partial_stride + partial) * kSamplerCandidateCap) + j;
}

__device__ __forceinline__ int sampling_dist_offset(int col, int j) {
    return col * kSamplerCandidateCap + j;
}

// Applies presence/frequency penalties to a raw logit. `overlay`/`overlay_len` carry a
// round-local count overlay: tokens already committed earlier in the current speculative round
// but not yet flushed to the global `token_counts`. For speculative verify column `col` the
// overlay is exactly drafts[0..col-1] (statically known, since column `col` is only consumed when
// every earlier draft was accepted), so the penalty at each column sees the same prefix a
// per-token sampler would. Non-speculative callers pass no overlay.
__device__ __forceinline__ float sampling_adjusted_logit(float raw, int v, const SamplingConfig& c,
                                                         const std::int32_t* overlay = nullptr,
                                                         int overlay_len             = 0) {
    float x = raw;
    if (c.presence_penalty == 0.0f && c.frequency_penalty == 0.0f) { return x; }
    int cnt = c.token_counts != nullptr ? c.token_counts[v] : 0;
    for (int j = 0; j < overlay_len; ++j) {
        if (overlay[j] == v) { ++cnt; }
    }
    if (cnt > 0) { x -= c.presence_penalty; }
    if (c.frequency_penalty != 0.0f) { x -= c.frequency_penalty * static_cast<float>(cnt); }
    return x;
}

// Turns the sorted candidates cand_val[0..n) into the normalized truncated support prob[0..*n).
__device__ inline void sampling_normalize_support(const SamplingConfig& cfg, float* cand_val,
                                                  int* cand_idx, float* prob, int* n_support,
                                                  int n) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        const float inv_temp = 1.0f / cfg.temperature;
        const float m        = cand_val[0] * inv_temp;
        float sum            = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float e = __expf(cand_val[j] * inv_temp - m);
            prob[j]       = e;
            sum += e;
        }
        const float e0           = prob[0];
        const float min_p_thresh = (cfg.min_p > 0.0f) ? cfg.min_p * e0 : -1.0f;
        const bool top_p_active  = (cfg.top_p < 1.0f);
        const float top_p_target = cfg.top_p * sum;
        float cum                = 0.0f;
        int support              = 0;
        for (int j = 0; j < n; ++j) {
            if (min_p_thresh >= 0.0f && prob[j] < min_p_thresh) { break; }
            cum += prob[j];
            support = j + 1;
            if (top_p_active && cum >= top_p_target) { break; }
        }
        if (support < 1) { support = 1; }
        float ssum = 0.0f;
        for (int j = 0; j < support; ++j) { ssum += prob[j]; }
        const float inv = 1.0f / ssum;
        for (int j = 0; j < support; ++j) { prob[j] *= inv; }
        *n_support = support;
    }
    __syncthreads();
}

// thread-0 helper: inverse-CDF pick over a normalized `prob[0..n-1]` support, optionally
// excluding `exclude` (a rejected draft token) and renormalizing over the remainder. `u` is a
// uniform in [0,1). Returns the chosen vocab id.
__device__ __forceinline__ int sampling_pick_from_support(const int* cand_idx, const float* prob,
                                                          int n, int exclude, float u) {
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        mass += prob[j];
    }
    if (mass <= 0.0f) {
        // Degenerate: support is only the excluded token. Return it (caller only reaches this
        // when accept probability was ~1, i.e. it will not happen).
        return cand_idx[0];
    }
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = -1;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        acc += prob[j];
        picked = cand_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

// thread-0 helper: inverse-CDF pick from the residual max(0, p - q) of speculative sampling,
// renormalized. p is `prob[0..n)` over cand_idx, q is `q_prob[0..q_n)` over q_idx (ids absent
// from q have q = 0). `u` is a uniform in [0,1). Returns the chosen vocab id.
__device__ __forceinline__ int sampling_pick_residual(const int* cand_idx, const float* prob, int n,
                                                      const std::int32_t* q_idx, const float* q_prob,
                                                      int q_n, float u) {
    float residual[kSamplerCandidateCap];
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        float q = 0.0f;
        for (int t = 0; t < q_n; ++t) {
            if (q_idx[t] == cand_idx[j]) {
                q = q_prob[t];
                break;
            }
        }
        residual[j] = prob[j] > q ? prob[j] - q : 0.0f;
        mass += residual[j];
    }
    if (mass <= 0.0f) {
        // p <= q everywhere, so p == q and a rejection has probability zero up to rounding.
        return cand_idx[0];
    }
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = cand_idx[0];
    for (int j = 0; j < n; ++j) {
        if (!(residual[j] > 0.0f)) { continue; }
        acc += residual[j];
        picked = cand_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

} // namespace qwengine::kernels
