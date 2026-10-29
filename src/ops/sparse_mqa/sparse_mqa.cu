// MQA/window/sink mathematics adapted from NInfer deepseek_v41/kernels.cu, Apache-2.0.
#include "infernix/ops/sparse_mqa.h"

#include "ops/sparse_mqa/candidate.h"

#include "core/device.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace infernix::ops {
namespace {

void vector(const Tensor& value, DType dtype, int width) {
    if (value.data == nullptr || value.dtype != dtype || value.ne[0] != width || width <= 0 ||
        value.ne[1] != 1 || value.ne[2] != 1 || value.ne[3] != 1 || !value.is_contiguous()) {
        throw std::invalid_argument("sparse MQA: malformed vector");
    }
}

void volume(const Tensor& value, int width, int rows, int batches) {
    const auto slab = std::int64_t(width) * rows * 2;
    if (value.data == nullptr || value.dtype != DType::BF16 || width <= 0 || rows <= 0 ||
        batches <= 0 || value.ne[0] != width || value.ne[1] != rows || value.ne[2] != batches ||
        value.ne[3] != 1 || value.nb[0] != 2 || value.nb[1] != std::int64_t(width) * 2 ||
        value.nb[2] < slab || value.nb[2] % 2 != 0 ||
        value.nb[2] > (std::numeric_limits<std::int64_t>::max() - slab) / batches) {
        throw std::invalid_argument("sparse MQA: malformed BF16 volume");
    }
}

struct Attention {
    const __nv_bfloat16* query;
    const __nv_bfloat16* window;
    const __nv_bfloat16* compressed;
    const std::int32_t* positions;
    const std::int32_t* sequences;
    const std::int32_t* selected;
    const float* sinks;
    __nv_bfloat16* out;
    std::int64_t query_pitch, window_pitch, compressed_pitch, output_pitch, jobs;
    int width, heads, ring, window_size, selected_count;
    float scale;
};

__global__ void attention_fp32_kernel(Attention args, const float* query_rows, float* output) {
    const int lane = threadIdx.x % 32;
    for (auto job = std::int64_t(blockIdx.x) * 4 + threadIdx.x / 32; job < args.jobs;
         job += std::int64_t(gridDim.x) * 4) {
        const auto token = job / args.heads, head = job % args.heads;
        const auto sequence = args.sequences[token];
        const auto position = std::int64_t(args.positions[token]);
        const auto first = max(std::int64_t(0), position - args.window_size + 1);
        const auto window_count = position - first + 1;
        double query[16] = {}, accumulator[16] = {};
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            if (feature < args.width) {
                query[part] = query_rows[token * args.query_pitch + head * args.width + feature];
            }
        }
        double maximum = args.sinks[head], denominator = 1;
        for (std::int64_t index = 0; index < window_count + args.selected_count; ++index) {
            const __nv_bfloat16* key;
            if (index < window_count) {
                key = args.window + sequence * args.window_pitch +
                      ((first + index) % args.ring) * args.width;
            } else {
                const int row = args.selected[token * args.selected_count + index - window_count];
                if (row < 0) { continue; }
                key = args.compressed + sequence * args.compressed_pitch +
                      std::int64_t(row) * args.width;
            }
            double values[16] = {}, dot = 0;
            for (int part = 0; part < 16; ++part) {
                const int feature = lane + part * 32;
                if (feature < args.width) {
                    values[part] = __bfloat162float(key[feature]);
                    dot += query[part] * values[part];
                }
            }
            const double score = warp_sum(dot) * args.scale;
            const double next_maximum = fmax(maximum, score);
            const double old_mass = exp(maximum - next_maximum);
            const double new_mass = exp(score - next_maximum);
            denominator = denominator * old_mass + new_mass;
            maximum = next_maximum;
            for (int part = 0; part < 16; ++part) {
                accumulator[part] = accumulator[part] * old_mass + new_mass * values[part];
            }
        }
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            if (feature < args.width) {
                output[token * args.output_pitch + head * args.width + feature] =
                    float(accumulator[part] / denominator);
            }
        }
    }
}

template <typename Accumulation, bool UniformNormalization, int Warps = 4>
__global__ void attention_kernel(Attention args) {
    static_assert(!UniformNormalization || std::is_same_v<Accumulation, double>);
    static_assert(Warps == 1 || Warps == 4);
    const int lane = threadIdx.x % 32;
    for (auto job = std::int64_t(blockIdx.x) * Warps + threadIdx.x / 32; job < args.jobs;
         job += std::int64_t(gridDim.x) * Warps) {
        const auto token = job / args.heads, head = job % args.heads;
        const auto sequence    = args.sequences[token];
        const auto position    = std::int64_t(args.positions[token]);
        const auto first       = max(std::int64_t(0), position - args.window_size + 1);
        const int window_count = static_cast<int>(position - first + 1);
        Accumulation query[16] = {}, accumulator[16] = {};
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            if (feature < args.width) {
                query[part] = __bfloat162float(
                    args.query[token * args.query_pitch + head * args.width + feature]);
            }
        }
        Accumulation maximum = args.sinks[head], denominator = 1;
        bool uniform = UniformNormalization;
        const auto count = std::int64_t(window_count) + args.selected_count;
        for (std::int64_t index = 0; index < count; ++index) {
            const __nv_bfloat16* key;
            if (index < window_count) {
                key = args.window + sequence * args.window_pitch +
                      ((first + index) % args.ring) * args.width;
            } else {
                const int row = args.selected[token * args.selected_count + index - window_count];
                if (row < 0) { continue; }
                key = args.compressed + sequence * args.compressed_pitch +
                      std::int64_t(row) * args.width;
            }
            Accumulation values[16] = {}, dot = 0;
            for (int part = 0; part < 16; ++part) {
                const int feature = lane + part * 32;
                if (feature < args.width) {
                    values[part] = __bfloat162float(key[feature]);
                    dot += query[part] * values[part];
                }
            }
            const Accumulation score = warp_sum(dot) * args.scale;
            Accumulation old_mass = 0, new_mass = 0;
            if constexpr (UniformNormalization) {
                if (uniform) {
                    const auto reference = __shfl_sync(0xffffffffu, __double_as_longlong(score), 0);
                    if (!__all_sync(0xffffffffu, __double_as_longlong(score) == reference)) {
                        maximum = __shfl_sync(0xffffffffu, maximum, 0);
                        denominator = __shfl_sync(0xffffffffu, denominator, 0);
                        uniform = false;
                    }
                }
            }
            if (uniform) {
                if (lane == 0) {
                    const Accumulation next_maximum = fmax(maximum, score);
                    old_mass = exp(maximum - next_maximum);
                    new_mass = exp(score - next_maximum);
                    denominator = denominator * old_mass + new_mass;
                    maximum = next_maximum;
                }
                old_mass = __shfl_sync(0xffffffffu, old_mass, 0);
                new_mass = __shfl_sync(0xffffffffu, new_mass, 0);
            } else {
                const Accumulation next_maximum = fmax(maximum, score);
                old_mass = exp(maximum - next_maximum);
                new_mass = exp(score - next_maximum);
                denominator = denominator * old_mass + new_mass;
                maximum = next_maximum;
            }
            for (int part = 0; part < 16; ++part) {
                accumulator[part] = accumulator[part] * old_mass + new_mass * values[part];
            }
        }
        if (uniform) { denominator = __shfl_sync(0xffffffffu, denominator, 0); }
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            if (feature < args.width) {
                args.out[token * args.output_pitch + head * args.width + feature] =
                    __float2bfloat16_rn(float(accumulator[part] / denominator));
            }
        }
    }
}

template <int Warps, typename Accumulation = float>
__global__ void attention_partitioned_fp32_kernel(Attention args) {
    static_assert(std::is_same_v<Accumulation, float> || std::is_same_v<Accumulation, double>);
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    __shared__ Accumulation partial[Warps][512];
    __shared__ Accumulation maxima[Warps], denominators[Warps], weights[Warps];
    __shared__ Accumulation denominator;
    for (auto job = std::int64_t(blockIdx.x); job < args.jobs; job += gridDim.x) {
        const auto token = job / args.heads, head = job % args.heads;
        const auto sequence = args.sequences[token];
        const auto position = std::int64_t(args.positions[token]);
        const auto first = max(std::int64_t(0), position - args.window_size + 1);
        const auto window_count = position - first + 1;
        const auto count = window_count + args.selected_count;
        Accumulation query[16]{}, accumulator[16]{};
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            if (feature < args.width) {
                query[part] = __bfloat162float(
                    args.query[token * args.query_pitch + head * args.width + feature]);
            }
        }
        Accumulation maximum;
        if constexpr (std::is_same_v<Accumulation, float>) {
            maximum = warp == 0 ? args.sinks[head] : -CUDART_INF_F;
        } else {
            maximum = warp == 0 ? double(args.sinks[head]) : -CUDART_INF;
        }
        Accumulation mass = warp == 0 ? 1.0F : 0.0F;
        const auto begin = count * warp / Warps, end = count * (warp + 1) / Warps;
        for (auto index = begin; index < end; ++index) {
            const __nv_bfloat16* key;
            if (index < window_count) {
                key = args.window + sequence * args.window_pitch +
                      ((first + index) % args.ring) * args.width;
            } else {
                const int row = args.selected[token * args.selected_count + index - window_count];
                if (row < 0) { continue; }
                key = args.compressed + sequence * args.compressed_pitch +
                      std::int64_t(row) * args.width;
            }
            Accumulation values[16]{}, dot = 0;
            for (int part = 0; part < 16; ++part) {
                const int feature = lane + part * 32;
                if (feature < args.width) {
                    values[part] = __bfloat162float(key[feature]);
                    dot += query[part] * values[part];
                }
            }
            const Accumulation score = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * args.scale;
            Accumulation next_maximum, old_mass, new_mass;
            if constexpr (std::is_same_v<Accumulation, float>) {
                next_maximum = fmaxf(maximum, score);
                old_mass = expf(maximum - next_maximum);
                new_mass = expf(score - next_maximum);
            } else {
                next_maximum = lane == 0 ? fmax(maximum, score) : 0;
                old_mass = lane == 0 ? exp(maximum - next_maximum) : 0;
                new_mass = lane == 0 ? exp(score - next_maximum) : 0;
                next_maximum = __shfl_sync(0xffffffffu, next_maximum, 0);
                old_mass = __shfl_sync(0xffffffffu, old_mass, 0);
                new_mass = __shfl_sync(0xffffffffu, new_mass, 0);
            }
            mass = mass * old_mass + new_mass;
            maximum = next_maximum;
            for (int part = 0; part < 16; ++part) {
                accumulator[part] = accumulator[part] * old_mass + new_mass * values[part];
            }
        }
        if (lane == 0) {
            maxima[warp] = maximum;
            denominators[warp] = mass;
        }
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            if (feature < args.width) { partial[warp][feature] = accumulator[part]; }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            Accumulation maximum_all = maxima[0];
            for (int part = 1; part < Warps; ++part) {
                if constexpr (std::is_same_v<Accumulation, float>) {
                    maximum_all = fmaxf(maximum_all, maxima[part]);
                } else {
                    maximum_all = fmax(maximum_all, maxima[part]);
                }
            }
            Accumulation mass_all = 0;
            for (int part = 0; part < Warps; ++part) {
                if constexpr (std::is_same_v<Accumulation, float>) {
                    weights[part] = expf(maxima[part] - maximum_all);
                } else {
                    weights[part] = exp(maxima[part] - maximum_all);
                }
                mass_all += denominators[part] * weights[part];
            }
            denominator = mass_all;
        }
        __syncthreads();
        for (int feature = threadIdx.x; feature < args.width; feature += blockDim.x) {
            Accumulation numerator = 0;
            for (int part = 0; part < Warps; ++part) {
                numerator += partial[part][feature] * weights[part];
            }
            if constexpr (std::is_same_v<Accumulation, float>) {
                args.out[token * args.output_pitch + head * args.width + feature] =
                    __float2bfloat16_rn(numerator / denominator);
            } else {
                args.out[token * args.output_pitch + head * args.width + feature] =
                    __float2bfloat16_rn(float(numerator / denominator));
            }
        }
        __syncthreads();
    }
}

__global__ void write_kernel(const __nv_bfloat16* rows, std::int64_t row_pitch,
                             const std::int32_t* positions, const std::int32_t* sequences,
                             int width, int ring, std::int64_t bank_pitch, std::int64_t elements,
                             __nv_bfloat16* bank) {
    for (auto index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += std::int64_t(gridDim.x) * blockDim.x) {
        const auto token = index / width, feature = index % width;
        bank[std::int64_t(sequences[token]) * bank_pitch +
             std::int64_t(positions[token] % ring) * width + feature] =
            rows[token * row_pitch + feature];
    }
}

}

void detail::sparse_mqa_candidate(bool uniform_normalization, const Tensor& query,
                const Tensor& window, const Tensor& positions,
                const Tensor& sequences, const Tensor& sinks, std::int32_t window_size,
                const Tensor* compressed, const Tensor* selected, float scale, Tensor& out,
                cudaStream_t stream, bool fp32, bool partitioned_fp32, bool fp64_one_warp,
                bool fp64_partitioned) {
    if (fp64_partitioned &&
        (uniform_normalization || fp32 || partitioned_fp32 || fp64_one_warp)) {
        throw std::invalid_argument("sparse MQA: conflicting partitioned FP64 profile flags");
    }
    if (fp64_one_warp && (uniform_normalization || fp32 || partitioned_fp32)) {
        throw std::invalid_argument("sparse MQA: conflicting one-warp FP64 profile flags");
    }
    const int width = query.ne[0], heads = query.ne[1], tokens = query.ne[2];
    if (width < 1 || width > 512 || heads <= 0 || tokens <= 0 || window_size <= 0 ||
        window_size > window.ne[1] || !std::isfinite(scale) ||
        (compressed == nullptr) != (selected == nullptr)) {
        throw std::invalid_argument("sparse MQA: invalid geometry, scale or selected-bank pair");
    }
    volume(query, width, heads, tokens);
    volume(out, width, heads, tokens);
    volume(window, width, window.ne[1], window.ne[2]);
    vector(positions, DType::I32, tokens);
    vector(sequences, DType::I32, tokens);
    vector(sinks, DType::FP32, heads);
    if (compressed != nullptr) {
        volume(*compressed, width, compressed->ne[1], window.ne[2]);
        if (selected->data == nullptr || selected->dtype != DType::I32 || selected->ne[0] <= 0 ||
            selected->ne[1] != tokens || selected->ne[2] != 1 || selected->ne[3] != 1 ||
            !selected->is_contiguous()) {
            throw std::invalid_argument("sparse MQA: malformed selected row list");
        }
    }
    const auto jobs = std::int64_t(heads) * tokens;
    Attention args{static_cast<const __nv_bfloat16*>(query.data),
                   static_cast<const __nv_bfloat16*>(window.data),
                   compressed == nullptr ? nullptr
                                         : static_cast<const __nv_bfloat16*>(compressed->data),
                   static_cast<const std::int32_t*>(positions.data),
                   static_cast<const std::int32_t*>(sequences.data),
                   selected == nullptr ? nullptr : static_cast<const std::int32_t*>(selected->data),
                   static_cast<const float*>(sinks.data),
                   static_cast<__nv_bfloat16*>(out.data),
                   query.nb[2] / 2,
                   window.nb[2] / 2,
                   compressed == nullptr ? 0 : compressed->nb[2] / 2,
                   out.nb[2] / 2,
                   jobs,
                   width,
                   heads,
                   window.ne[1],
                   window_size,
                   selected == nullptr ? 0 : selected->ne[0],
                   scale};
    const auto blocks = static_cast<int>(std::min<std::int64_t>((jobs + 3) / 4, 65535));
    if (fp32 && partitioned_fp32) {
        const auto partition_blocks = static_cast<int>(std::min<std::int64_t>(jobs, 65535));
        attention_partitioned_fp32_kernel<8><<<partition_blocks, 256, 0, stream>>>(args);
    } else if (fp32) {
        attention_kernel<float, false><<<blocks, 128, 0, stream>>>(args);
    } else if (fp64_partitioned) {
        const auto partition_blocks = static_cast<int>(std::min<std::int64_t>(jobs, 65535));
        attention_partitioned_fp32_kernel<8, double><<<partition_blocks, 256, 0, stream>>>(args);
    } else if (fp64_one_warp) {
        const auto warp_blocks = static_cast<int>(std::min<std::int64_t>(jobs, 65535));
        attention_kernel<double, false, 1><<<warp_blocks, 32, 0, stream>>>(args);
    } else if (uniform_normalization) {
        attention_kernel<double, true><<<blocks, 128, 0, stream>>>(args);
    } else {
        attention_kernel<double, false><<<blocks, 128, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

void sparse_mqa(const Tensor& query, const Tensor& window, const Tensor& positions,
                const Tensor& sequences, const Tensor& sinks, std::int32_t window_size,
                const Tensor* compressed, const Tensor* selected, float scale, Tensor& out,
                cudaStream_t stream, SparseMqaPrecision precision) {
    if (precision != SparseMqaPrecision::fp64 && precision != SparseMqaPrecision::fp32) {
        throw std::invalid_argument("sparse MQA: unsupported precision");
    }
    detail::sparse_mqa_candidate(false, query, window, positions, sequences, sinks, window_size,
                               compressed, selected, scale, out, stream,
                               precision == SparseMqaPrecision::fp32, true);
}

void sparse_mqa_fp32(const Tensor& query, const Tensor& window, const Tensor& positions,
                     const Tensor& sequences, const Tensor& sinks, std::int32_t window_size,
                     const Tensor* compressed, const Tensor* selected, float scale, Tensor& out,
                     cudaStream_t stream) {
    const int width = query.ne[0], heads = query.ne[1], tokens = query.ne[2];
    if (width < 1 || width > 512 || heads <= 0 || tokens <= 0 || window_size <= 0 ||
        window_size > window.ne[1] || !std::isfinite(scale) ||
        (compressed == nullptr) != (selected == nullptr)) {
        throw std::invalid_argument("sparse MQA FP32: invalid geometry or bank pair");
    }
    const auto valid = [&](const Tensor& value) {
        const auto slab = std::int64_t(width) * heads * 4;
        return value.data && reinterpret_cast<std::uintptr_t>(value.data) % 4 == 0 &&
               value.dtype == DType::FP32 && value.ne[0] == width &&
               value.ne[1] == heads && value.ne[2] == tokens && value.ne[3] == 1 &&
               value.nb[0] == 4 && value.nb[1] == std::int64_t(width) * 4 &&
               value.nb[2] >= slab && value.nb[2] % 4 == 0 &&
               value.nb[2] <= (std::numeric_limits<std::int64_t>::max() - slab) / tokens;
    };
    if (!valid(query) || !valid(out)) {
        throw std::invalid_argument("sparse MQA FP32: malformed query or output volume");
    }
    volume(window, width, window.ne[1], window.ne[2]);
    vector(positions, DType::I32, tokens);
    vector(sequences, DType::I32, tokens);
    vector(sinks, DType::FP32, heads);
    if (compressed) {
        volume(*compressed, width, compressed->ne[1], window.ne[2]);
        if (!selected->data || selected->dtype != DType::I32 || selected->ne[0] <= 0 ||
            selected->ne[1] != tokens || selected->ne[2] != 1 || selected->ne[3] != 1 ||
            !selected->is_contiguous()) {
            throw std::invalid_argument("sparse MQA FP32: malformed selected rows");
        }
    }
    const auto jobs = std::int64_t(heads) * tokens;
    Attention args{nullptr, static_cast<const __nv_bfloat16*>(window.data),
        compressed ? static_cast<const __nv_bfloat16*>(compressed->data) : nullptr,
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(sequences.data),
        selected ? static_cast<const std::int32_t*>(selected->data) : nullptr,
        static_cast<const float*>(sinks.data), nullptr, query.nb[2] / 4, window.nb[2] / 2,
        compressed ? compressed->nb[2] / 2 : 0, out.nb[2] / 4, jobs, width, heads,
        window.ne[1], window_size, selected ? selected->ne[0] : 0, scale};
    const auto blocks = int(std::min<std::int64_t>((jobs + 3) / 4, 65535));
    attention_fp32_kernel<<<blocks, 128, 0, stream>>>(args,
        static_cast<const float*>(query.data), static_cast<float*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void mqa_ring_write(const Tensor& rows, const Tensor& positions, const Tensor& sequences,
                    Tensor& bank, cudaStream_t stream) {
    const int width = rows.ne[0], tokens = rows.ne[1];
    if (width <= 0 || tokens <= 0 || rows.data == nullptr || rows.dtype != DType::BF16 ||
        rows.ne[2] != 1 || rows.ne[3] != 1 || rows.nb[0] != 2 ||
        rows.nb[1] < std::int64_t(width) * 2 || rows.nb[1] % 2 != 0 ||
        rows.nb[1] >
            (std::numeric_limits<std::int64_t>::max() - std::int64_t(width) * 2) / tokens) {
        throw std::invalid_argument("MQA ring write: malformed BF16 rows");
    }
    volume(bank, width, bank.ne[1], bank.ne[2]);
    vector(positions, DType::I32, tokens);
    vector(sequences, DType::I32, tokens);
    const auto elements = std::int64_t(width) * tokens;
    const auto blocks   = static_cast<int>(std::min<std::int64_t>((elements + 127) / 128, 65535));
    write_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(rows.data), rows.nb[1] / 2,
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(sequences.data), width, bank.ne[1], bank.nb[2] / 2,
        elements, static_cast<__nv_bfloat16*>(bank.data));
    CUDA_CHECK(cudaGetLastError());
}

}
