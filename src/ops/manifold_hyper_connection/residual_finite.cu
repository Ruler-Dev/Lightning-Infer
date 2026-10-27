#include "ops/manifold_hyper_connection/residual_finite.h"

#include "core/device.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

__global__ void first_nonfinite_kernel(const float* __restrict__ values, std::int64_t count,
                                       std::int32_t index, std::int32_t* __restrict__ first) {
    int bad = 0;
    const std::int64_t stride = std::int64_t(gridDim.x) * blockDim.x;
    for (std::int64_t element = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         element < count; element += stride) {
        bad |= (__float_as_uint(values[element]) & 0x7f800000U) == 0x7f800000U;
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) { atomicMin(first, index); }
}

} // namespace

void record_first_nonfinite(const Tensor& values, std::int32_t index, std::int32_t* first,
                            cudaStream_t stream) {
    if (values.data == nullptr || values.dtype != DType::FP32 || !values.is_contiguous() ||
        values.numel() <= 0 || first == nullptr ||
        reinterpret_cast<std::uintptr_t>(values.data) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(first) % alignof(std::int32_t) != 0) {
        throw std::invalid_argument("DeepSeek residual guard: expected contiguous FP32 values");
    }
    constexpr int threads = 256;
    const auto count      = static_cast<std::int64_t>(values.numel());
    const auto blocks     = static_cast<int>(std::min<std::int64_t>((count + threads - 1) / threads, 128));
    first_nonfinite_kernel<<<blocks, threads, 0, stream>>>(static_cast<const float*>(values.data),
                                                           count, index, first);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
