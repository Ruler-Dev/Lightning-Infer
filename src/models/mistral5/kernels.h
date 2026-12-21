// Mistral 5 model-owned CUDA kernels: FP32 activations, one sequence.
//
// These are the operations no shared Lightning-Infer op has in this form (wide residual with
// static scalars, the three-update gated-delta mixer with 128 x 64 state, dense attention over
// an index-selected row list with separate key and value rows, squared ReLU, one-token products over
// the stored blocks). All pointers are device memory of the current
// device; nothing allocates. Reductions accumulate in FP64.
#pragma once

#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::models::mistral5::kernels {

// Nano routed experts as stored in safetensors, without activation quantization.
// Each matrix has row-major E2M1 pairs, E4M3 scales per 16 columns and one FP32 multiplier.
void matvec_nano_nvfp4(const std::uint8_t* codes, const std::uint8_t* scales, float multiplier,
                       int rows, int cols, const float* x, float* out, cudaStream_t stream);

// One-token matrix-vector products over the weights as stored (decode path): one warp per row.
// out[r] = sum_c W[r][c] x[c]. Q8_0: rows of cols / 32 blocks {fp16 scale, 32 x int8}.
void matvec_q8_0(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream);
// Two contiguous input vectors and two contiguous outputs, sharing one weight matrix.
void matvec_q8_0_pair(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream);
void matvec_q8_0_pair_variant(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream,
                              int variant);
// Benchmark only. Contiguous int8 codes followed by the original FP16 scales.
void matvec_q8_0_pair_planes(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream);
void matvec_q8_0_candidate(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream);
// Four rows per CTA, same summation order as the eight-row kernel.
void matvec_q8_0_short(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream);
// The one-warp-per-row form matvec_q8_0 falls back to (odd block count or unaligned matrix).
void matvec_q8_0_rows(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream);
void matvec_fp32(const float* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream);
// IQ2_XXS (66-byte blocks) and Q2_K (84-byte blocks) of 256 values; cols a multiple of 256 and
// the matrix 2-byte aligned. Weights are decoded exactly as ops/linear/gguf decodes them.
void matvec_iq2_xxs(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream);
void matvec_q2_k(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream);

// Decode only. Up and down weights are passed by value as device pointers.
// The caller supplies count * width and count * latent scratch floats.
struct DecodeExperts {
    static constexpr int limit = 10;
    const void* up[limit];
    const void* down[limit];
    float scale[limit];
    int count;
    bool nano = false; // Both projections are packed NVFP4_MUL instead of IQ2_XXS up and Q2_K down.
};
void decode_experts(DecodeExperts jobs, int latent, int width, float clamp, const float* x, float* hidden,
                    float* rows, float* sum, cudaStream_t stream);

// One job list per token. Scratch needs tokens * DecodeExperts::limit rows.
// MMA requires finite activations, 8-byte aligned x and hidden buffers,
// and 4-byte aligned packed weights and workspace.
// Optional per-stream packed residual workspace. The largest operation is
// the down projection with ten expert vectors of 4096 values per token.
constexpr std::size_t nano_mma_scratch(int tokens) {
    return static_cast<std::size_t>(tokens) * DecodeExperts::limit * 4096 * 9 / 2;
}
void nano_router_rows(const float* latent, int n, const float* scores, int m, float* host, cudaStream_t stream);
// Caller validates every job before uploading the device array.
void nano_device_jobs(const DecodeExperts* jobs, int count, int most, float clamp,
                      const float* x, float* hidden, float* rows, float* sum, cudaStream_t stream);
void nano_merge_rows(const float* remote, const float* local, const float* cpu,
                     float* result, int count, cudaStream_t stream);
void decode_nano_window(const DecodeExperts* jobs, int tokens, int latent, int width, float clamp,
                        const float* x, float* hidden, float* rows, float* sum, cudaStream_t stream, void* mma = nullptr, int terms = 8);

// ---- Token-batched kernels. Activations are token-major: value d of token t at a[t * pitch + d]
// (pitch = the vector length where none is given); `tokens` = 1 is the one-token case.

// out[t][r] = sum_c W[r][c] x[xr][c] with xr = x_rows ? x_rows[t] : t. Formats: FP32 (any shape),
// GGUF_Q8_0 (cols a multiple of 32), GGUF_IQ2_XXS and GGUF_Q2_K (cols a multiple of 256). The
// Nano NVFP4_MUL format uses row-major codes, contiguous scales and a trailing FP32 multiplier,
// with rows x cols of 4096 x 768 or 768 x 4096.
void matmat(QType format, const void* weight, int rows, int cols, const float* x, long long x_pitch,
            const std::int32_t* x_rows, float* out, long long out_pitch, int tokens, cudaStream_t stream, bool tensor = false);
// `tensor` (matmat, matmat_slices): tensor cores, 64 x 64 tiles, weights and activations rounded to
// binary16 with FP32 sums (about 5e-4 relative per product, not bit-exact); a slice then holds up
// to 64 pairs instead of 32. Needs columns in multiples of 32 and a 16-byte aligned x.
// Many matrices of one shape in one launch. A slice is up to 32 consecutive pairs that share a
// matrix: pair p = first + i reads x row (x_rows ? x_rows[p] : p - base) and writes out row
// p - base. `slices` is device memory; `aligned`: every matrix is 4-byte aligned.
struct MatmatSlice {
    const void* weight;
    std::int32_t first, count;
};
void matmat_slices(QType format, const MatmatSlice* slices, int slice_count, bool aligned, int rows, int cols,
                   const float* x, long long x_pitch, const std::int32_t* x_rows, float* out, long long out_pitch,
                   int base, cudaStream_t stream, bool tensor = false);
// y[t][d] += sum over i in [starts[t], starts[t + 1]) of weights[pairs[i]] * x[pairs[i]][d], in list
// order, for t < tokens: several pairs may name one token (scatter_axpy needs distinct rows).
void gather_axpy(float* y, long long y_pitch, const std::int32_t* starts, const std::int32_t* pairs,
                 const float* weights, const float* x, int width, int tokens, cudaStream_t stream);
// y[rows[p]][d] += weights[p] * x[p][d] for p < pairs (pair order), d < width; rows distinct.
void scatter_axpy(float* y, long long y_pitch, const std::int32_t* rows, const float* weights, const float* x,
                  int width, int pairs, cudaStream_t stream);
// out[t][d] = rms_gain( sum_s sigmoid(read[s]) * residual[t][s][d] ); `read` is host values.
void wide_read_rms(const float* residual, int streams, int width, const float* read_logits,
                   const float* gain, float eps, float* out, int tokens, cudaStream_t stream);
// residual[t][s][d] = (1 - max_forget * sigmoid(-retain[s])) * residual[t][s][d] + 2 sigmoid(write[s]) u[t][d]
void wide_write(float* residual, int streams, int width, const float* update,
                const float* write_logits, const float* retain_logits, float max_forget, int tokens,
                cudaStream_t stream);
// Per token: x = x / sqrt(mean(x^2) + eps) * gain over `groups` equal groups of `width / groups`.
void group_rms(const float* x, const float* gain, int width, int groups, float eps, float* out, int tokens,
               cudaStream_t stream, bool serial_order = false);
// Per token: out = ((x - mean) / sqrt(var + eps)) * gain + bias
void layer_norm(const float* x, const float* gain, const float* bias, int width, float eps,
                float* out, int tokens, cudaStream_t stream);
// v = clamp * tanh(x / clamp); x = v > 0 ? v * v : 0
void sqrelu(float* x, int count, float clamp, cudaStream_t stream);
// y += a * x
void axpy(float* y, const float* x, float a, int count, cudaStream_t stream);
// x *= silu(gate)
void silu_gate(float* x, const float* gate, int count, cudaStream_t stream);

// Causal conv over the last `kernel` inputs then SiLU for `tokens` new columns x[t][channels].
// `history` holds the previous kernel-1 inputs [kernel-1][channels], oldest first, and is advanced
// in place. taps: [channels][kernel], oldest tap first. Optional after_first is
// a distinct history-sized buffer for the history after consuming x[0].
void conv_silu(float* history, const float* x, const float* taps, int channels, int kernel,
               float* out, int tokens, cudaStream_t stream, float* after_first = nullptr, int snapshot_stride = 0);
// Each of `rows` rows of `dim` values: row *= scale / sqrt(sum(row^2) + 1e-6).
void l2_normalize_rows(float* data, int rows, int dim, float scale, cudaStream_t stream, int dispatch_rows = 0);

struct GdpGeometry {
    int heads = 0, key_dim = 0, value_dim = 0, steps = 0;
    float decay_lower_bound = 0;
    bool key_contiguous = false; // [head][value][key] for scan and snapshots (key_dim 128 only)
};
// `tokens` steps of the gated-delta mixer, in order. state: [heads][key_dim][value_dim], updated
// in place. Per token: q [heads][key_dim] (normalised, scaled); k [heads][steps][key_dim]
// (normalised); v [heads][steps][value_dim]; decay [heads]; beta [heads][steps];
// out [heads][value_dim].
// decay and beta are overwritten (decay factors and gates) when the register scan runs.
// For convolution and GDP, a positive snapshot_stride (floats) saves every nonfinal prefix.
// Optional after_first receives the state after token zero, separately from the final state.
void gdp_update(const GdpGeometry& geometry, float* state, const float* q, const float* k,
                const float* v, float* decay, float* beta, const float* a_log,
                const float* dt_bias, float* out, int tokens, cudaStream_t stream, float* after_first = nullptr, int snapshot_stride = 0);
// The plain form (FP64 sums, state in device memory), kept as the check for the scan above.
void gdp_update_reference(const GdpGeometry& geometry, float* state, const float* q, const float* k,
                const float* v, const float* decay, const float* beta, const float* a_log,
                const float* dt_bias, float* out, int tokens, cudaStream_t stream);

// The attention caches (keys, values, index keys) hold FP32 rows, or FP16 rows when `half`.
// out[d] = fp16(x[d])
// Nano INT8 rows contain dim signed bytes followed by a float scale.
void store_int8(const float* x, void* out, int dim, int rows, cudaStream_t stream);
void store_half(const float* x, void* out, int count, cudaStream_t stream);
// scores[j] = sum_h relu(q[h] . keys[j]) * weights[h] * scale, j < rows.
// One launch set for `tokens` consecutive tokens: token t attends to rows [0, first_count + t) of
// the caches (its own row included), through its top_k best index rows once it has more than
// top_k (ties to the earlier row). FP32 sums. Scratch: index_scores [tokens][index_pitch] (read
// only past top_k rows), selected [tokens][top_k], scores [tokens][heads][top_k].
struct AttentionBatch {
    const float* queries = nullptr;       // [tokens][heads][key_dim]
    const void* keys = nullptr;           // [rows][key_dim], FP32 or FP16
    const void* values = nullptr;         // [rows][value_dim]
    const float* index_queries = nullptr; // [tokens][index_heads][index_dim]
    const void* index_keys = nullptr;     // [rows][index_dim]
    const float* index_weights = nullptr; // [tokens][index_heads]
    bool half = false;
    bool int8 = false;
    bool nano_window = false; // distribute short Nano attention across heads
    bool tensor = false; // tensor-core products on binary16 operands where the shapes allow
    int heads = 0, key_dim = 0, value_dim = 0, index_heads = 0, index_dim = 0, top_k = 0;
    int first_count = 0, tokens = 0;
    float scale = 0, index_scale = 0;
    float* index_scores = nullptr;
    long long index_pitch = 0;
    std::int32_t* selected = nullptr;
    float* scores = nullptr;
    float* out = nullptr; // [tokens][heads][value_dim]
};
void attention_tokens(const AttentionBatch& batch, cudaStream_t stream);

void index_scores(const float* query, const void* keys, bool half, const float* weights, int heads, int dim,
                  int rows, float scale, float* scores, cudaStream_t stream);
// Softmax attention of `heads` queries over `count` rows of one shared key/value cache.
// selected: row ids (null = rows 0..count-1). scratch: [heads][count] floats.
// out[h][d] = sum_j softmax_j(q[h] . key[j] * scale) * value[j][d]
void attention(const float* query, const void* keys, const void* values, bool half, const std::int32_t* selected,
               int heads, int key_dim, int value_dim, int count, float scale, float* scratch,
               float* out, cudaStream_t stream);

} // namespace infernix::models::mistral5::kernels
