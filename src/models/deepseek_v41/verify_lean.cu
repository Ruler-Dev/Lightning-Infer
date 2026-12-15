#include "models/deepseek_v41/verify_lean.h"

#include "core/device.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {
namespace {

struct CopyArgs {
    const char* source;
    char* target;
    std::int64_t source_pitch, target_pitch, bytes;
    std::int32_t source_columns[verify_lean_max_rows];
    std::int32_t target_columns[verify_lean_max_rows];
};

template <typename Word>
__global__ void copy_columns_kernel(CopyArgs args) {
    const auto column = blockIdx.y;
    const auto* source = reinterpret_cast<const Word*>(
        args.source + std::int64_t(args.source_columns[column]) * args.source_pitch);
    auto* target = reinterpret_cast<Word*>(
        args.target + std::int64_t(args.target_columns[column]) * args.target_pitch);
    const auto words = args.bytes / std::int64_t(sizeof(Word));
    for (auto index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < words;
         index += std::int64_t(gridDim.x) * blockDim.x) {
        target[index] = source[index];
    }
}

struct CombineArgs {
    float* result;
    const float* routed;
    const float* weights;
    int hidden, columns, top_k;
    std::int32_t slots[verify_lean_max_rows];
};

__global__ void routed_combine_kernel(CombineArgs args) {
    const auto elements = std::int64_t(args.hidden) * args.columns;
    for (auto index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += std::int64_t(gridDim.x) * blockDim.x) {
        const auto column  = static_cast<int>(index / args.hidden);
        const auto feature = index % args.hidden;
        float sum = args.result[index];
        for (int rank = 0; rank < args.top_k; ++rank) {
            const auto route = column * args.top_k + rank;
            const float value =
                args.routed[std::int64_t(args.slots[route]) * args.hidden + feature];
            // manifold_hc_post(S=1, comb=1): fmaf(1, old, RN(post * x)) == RN(old + RN(post * x)).
            sum = __fadd_rn(sum, __fmul_rn(args.weights[route], value));
        }
        args.result[index] = sum;
    }
}

} // namespace

void verify_copy_columns(const void* source, std::size_t source_pitch, void* target,
                         std::size_t target_pitch, std::size_t column_bytes,
                         std::span<const std::int32_t> source_columns,
                         std::span<const std::int32_t> target_columns, cudaStream_t stream) {
    if (source_columns.size() != target_columns.size() ||
        source_columns.size() > verify_lean_max_rows || !source || !target || !column_bytes) {
        throw std::invalid_argument("DeepSeek verify lean: column copy extent");
    }
    if (source_columns.empty()) { return; }
    CopyArgs args{static_cast<const char*>(source), static_cast<char*>(target),
                  static_cast<std::int64_t>(source_pitch), static_cast<std::int64_t>(target_pitch),
                  static_cast<std::int64_t>(column_bytes), {}, {}};
    for (std::size_t index = 0; index < source_columns.size(); ++index) {
        if (source_columns[index] < 0 || target_columns[index] < 0) {
            throw std::invalid_argument("DeepSeek verify lean: negative column");
        }
        args.source_columns[index] = source_columns[index];
        args.target_columns[index] = target_columns[index];
    }
    const bool vector = column_bytes % 16 == 0 && source_pitch % 16 == 0 &&
                        target_pitch % 16 == 0 &&
                        reinterpret_cast<std::uintptr_t>(source) % 16 == 0 &&
                        reinterpret_cast<std::uintptr_t>(target) % 16 == 0;
    const auto words = static_cast<std::int64_t>(column_bytes / (vector ? 16 : 1));
    const dim3 grid(static_cast<unsigned>(std::min<std::int64_t>((words + 255) / 256, 64)),
                    static_cast<unsigned>(source_columns.size()));
    if (vector) {
        copy_columns_kernel<uint4><<<grid, 256, 0, stream>>>(args);
    } else {
        copy_columns_kernel<unsigned char><<<grid, 256, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

void verify_routed_combine(float* result, const float* routed, const float* weights,
                           std::span<const std::int32_t> slots, int hidden, int columns,
                           int top_k, cudaStream_t stream) {
    if (!result || !routed || !weights || hidden <= 0 || columns <= 0 || top_k <= 0 ||
        slots.size() != std::size_t(columns) * top_k || slots.size() > verify_lean_max_rows) {
        throw std::invalid_argument("DeepSeek verify lean: combine extent");
    }
    CombineArgs args{result, routed, weights, hidden, columns, top_k, {}};
    for (std::size_t index = 0; index < slots.size(); ++index) {
        if (slots[index] < 0) { throw std::invalid_argument("DeepSeek verify lean: empty slot"); }
        args.slots[index] = slots[index];
    }
    const auto elements = std::int64_t(hidden) * columns;
    const auto blocks = static_cast<int>(std::min<std::int64_t>((elements + 255) / 256, 4096));
    routed_combine_kernel<<<blocks, 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::models::deepseek_v41
