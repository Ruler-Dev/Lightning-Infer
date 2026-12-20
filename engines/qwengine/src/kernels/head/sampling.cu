// Modified for qwengine from cinference:src/ops/kernel/sampling.cuh @ 383e5db. See NOTICE.
// (Also merges cinference:src/ops/launcher/sampling.cu.)
//
// Zero-CUB two-launch route: <= 64 tiles per column run threshold-filtered exact warp-bitonic
// top-20 over penalty-adjusted logits, then 1 CTA per column merges all tile lists, normalizes
// support, and draws the token (plus optional DraftDistribution for MTP speculative sampling).

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/pdl.cuh"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

struct DraftArgs {
    const std::int32_t* id_map   = nullptr;
    const std::int32_t* overlay  = nullptr;
    std::int32_t overlay_len     = 0;
    std::int32_t position_offset = 0;
    const std::uint32_t* draw    = nullptr;
    DraftDistribution* dist      = nullptr;
    std::int32_t count_tokens    = 1;
};

__launch_bounds__(kSamplerBlock) __global__
    void sampling_partial_topk_kernel(const float* logits, const SamplingConfig* cfg_ptr,
                                      std::int32_t token_domain, std::int32_t physical_rows,
                                      std::int32_t num_tiles, SamplingWorkspace workspace,
                                      DraftArgs draft) {
    const int col            = static_cast<int>(blockIdx.y);
    const int tile           = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = *cfg_ptr;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base  = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_len       = ((token_domain + num_tiles - 1) / num_tiles + 3) & ~3;
    const int t_begin        = tile * tile_len;
    const int t_end          = min(token_domain, t_begin + tile_len);

    pdl_wait();
    const float* row = pdl_coherent(logits) + base;

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            const float raw = row[v];
            const float x =
                penalties ? sampling_adjusted_logit(raw, draft.id_map ? draft.id_map[v] : v, cfg,
                                                    draft.overlay, draft.overlay_len)
                          : raw;
            const unsigned long long key = sampling_sort_key(x, v);
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        pdl_trigger();
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
        }
        return;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    auto adjust_fn = [&](float raw, int v) -> float {
        return penalties ? sampling_adjusted_logit(raw, draft.id_map ? draft.id_map[v] : v, cfg,
                                                   draft.overlay, draft.overlay_len)
                         : raw;
    };
    unsigned long long merged = 0ull;
    if (!sampling_tile_top20_fast(row, t_begin, t_end, cap, static_cast<int>(threadIdx.x), warp,
                                  lane, penalties, adjust_fn, merged)) {
        const bool allow_prefilter =
            !penalties || (cfg.presence_penalty >= 0.0f && cfg.frequency_penalty >= 0.0f);
        const unsigned long long top20 = sampling_scan_tile_top20<kSamplerBlock>(
            row, t_begin, t_end, cap, warp, lane, allow_prefilter, adjust_fn);
        __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
        merged = sampling_block_merge_top20<kSamplerBlock / 32>(top20, cap, warp, lane, smem);
    }
    pdl_trigger();
    if (warp == 0 && lane < cap) {
        workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void sampling_finalize_sample_kernel(
    std::int32_t* out, const SamplingConfig* cfg_ptr, const std::int32_t* logical_positions,
    std::int32_t purpose, std::int32_t token_domain, std::int32_t num_tiles,
    SamplingWorkspace workspace, DraftArgs draft) {
    const int col            = static_cast<int>(blockIdx.y);
    const int tid            = static_cast<int>(threadIdx.x);
    const SamplingConfig cfg = *cfg_ptr;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);

    pdl_wait();
    const unsigned long long* partial_keys = pdl_coherent(workspace.partial_keys);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
        unsigned long long best = 0ull;
        for (int t = tid; t < num_tiles; t += kSamplerGroupBlock) {
            const unsigned long long key =
                partial_keys[sampling_partial_offset(workspace, col, t, 0)];
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        pdl_trigger();
        if (tid == 0) {
            const int row    = sampling_key_index(best);
            const int picked = draft.id_map ? draft.id_map[row] : row;
            out[col]         = picked;
            if (draft.count_tokens && cfg.token_counts != nullptr) {
                atomicAdd(&cfg.token_counts[picked], 1);
            }
            if (draft.dist != nullptr) { draft.dist[col].n = 0; }
        }
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    unsigned long long top20 = 0ull;
    for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
        const unsigned long long cand =
            (lane < cap) ? partial_keys[sampling_partial_offset(workspace, col, t, lane)] : 0ull;
        top20 = sampling_warp_merge_top20(top20, cand, cap, lane);
    }
    __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
    const unsigned long long merged =
        sampling_block_merge_top20<kSamplerGroupBlock / 32>(top20, cap, warp, lane, smem);
    if (warp == 0 && lane < cap) {
        cand_val[lane] = sampling_key_float(merged);
        cand_idx[lane] = sampling_key_index(merged);
    }
    __syncthreads();
    pdl_trigger();

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
    if (tid == 0) {
        const int support = n_support;
        const float u     = sampling_uniform(cfg.seed, logical_positions[col] + draft.position_offset,
                                             purpose, draft.draw != nullptr ? *draft.draw : 0u);
        float acc         = 0.0f;
        int row           = cand_idx[support - 1];
        for (int j = 0; j < support; ++j) {
            acc += prob[j];
            if (u < acc) {
                row = cand_idx[j];
                break;
            }
        }
        const int picked = draft.id_map ? draft.id_map[row] : row;
        out[col]         = picked;
        if (draft.count_tokens && cfg.token_counts != nullptr) {
            atomicAdd(&cfg.token_counts[picked], 1);
        }
        if (draft.dist != nullptr) {
            DraftDistribution& q = draft.dist[col];
            q.n                  = support;
            for (int j = 0; j < support; ++j) {
                q.ids[j]   = draft.id_map ? draft.id_map[cand_idx[j]] : cand_idx[j];
                q.probs[j] = prob[j];
            }
        }
    }
}

__global__ void increment_token_counts_kernel(const std::int32_t* token_ids, std::int32_t count,
                                              std::int32_t* token_counts) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) { atomicAdd(&token_counts[token_ids[index]], 1); }
}

void check_route(std::int32_t token_domain, std::int32_t columns, const char* what) {
    if (token_domain > dims::kVocab || !sampler_route_ok(token_domain, columns)) {
        throw std::invalid_argument(std::string(what) +
                                    ": token_domain must be in (256, 248320] and columns in "
                                    "[1, 16]");
    }
}

void launch_sample(const float* logits, std::int32_t T, std::int32_t token_domain,
                   std::int32_t row_stride, const SamplingConfig* config,
                   const std::int32_t* positions, std::int32_t purpose, std::int32_t* out,
                   const DraftArgs& draft, void* workspace, std::size_t workspace_bytes,
                   cudaStream_t stream, const char* what) {
    check_route(token_domain, T, what);
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, T);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument(std::string(what) + ": workspace too small");
    }
    const std::int32_t num_tiles    = sampler_num_tiles(token_domain, T);
    const SamplingWorkspace scratch = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles), static_cast<unsigned int>(T));
    CUDA_CHECK(pdl_launch(sampling_partial_topk_kernel, partial_grid, dim3(kSamplerBlock), 0,
                          stream, logits, config, token_domain, row_stride, num_tiles, scratch,
                          draft));
    const dim3 final_grid(1u, static_cast<unsigned int>(T));
    CUDA_CHECK(pdl_launch(sampling_finalize_sample_kernel, final_grid, dim3(kSamplerGroupBlock), 0,
                          stream, out, config, positions, purpose, token_domain, num_tiles, scratch,
                          draft));
}

} // namespace

std::size_t sampling_workspace_bytes(std::int32_t token_domain, std::int32_t max_columns) {
    check_route(token_domain, max_columns, "sampling_workspace_bytes");
    return make_sampling_workspace_layout(token_domain, max_columns).bytes;
}

void sample(const float* logits, std::int32_t T, std::int32_t token_domain,
            const SamplingConfig* config, const std::int32_t* positions, std::int32_t purpose,
            std::int32_t* out, void* workspace, std::size_t workspace_bytes,
            cudaStream_t stream) {
    if (T == 0) { return; }
    launch_sample(logits, T, token_domain, dims::kVocab, config, positions, purpose, out, DraftArgs{},
                  workspace, workspace_bytes, stream, "sample");
}

void sample_drafts(const float* logits, std::int32_t rows, std::int32_t token_domain,
                   std::int32_t row_stride, const std::int32_t* id_map, const SamplingConfig* config,
                   const std::int32_t* positions, std::int32_t position_offset,
                   const std::uint32_t* draw, const std::int32_t* overlay,
                   std::int32_t overlay_len, std::int32_t* out, DraftDistribution* dist,
                   void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    if (rows == 0) { return; }
    if (row_stride < token_domain || overlay_len < 0 || (overlay_len > 0 && overlay == nullptr)) {
        throw std::invalid_argument("sample_drafts: bad row stride or overlay");
    }
    DraftArgs draft;
    draft.id_map          = id_map;
    draft.overlay         = overlay;
    draft.overlay_len     = overlay_len;
    draft.position_offset = position_offset;
    draft.draw            = draw;
    draft.dist            = dist;
    draft.count_tokens    = 0;
    launch_sample(logits, rows, token_domain, row_stride, config, positions, kSamplePurposeDraft, out,
                  draft, workspace, workspace_bytes, stream, "sample_drafts");
}

void increment_token_counts(const std::int32_t* token_ids, std::int32_t count,
                            std::int32_t* token_counts, cudaStream_t stream) {
    if (count <= 0) { return; }
    constexpr int kBlock = 256;
    increment_token_counts_kernel<<<div_up(count, kBlock), kBlock, 0, stream>>>(
        token_ids, count, token_counts);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
