#include "models/mistral5/kernels.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cmath>
#include <stdexcept>

namespace infernix::models::mistral5::kernels {
namespace {

// One warp per output. A warp reads 32 consecutive bytes (64 E2M1 weights)
// and the four corresponding E4M3 scales. Inputs stay FP32.
__global__ void nano_gemv(const std::uint8_t* codes, const std::uint8_t* scales,
                          float multiplier, int rows, int cols, const float* x, float* out) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) { return; }
    const int lane = threadIdx.x;
    const auto offset = static_cast<std::size_t>(row) * cols;
    float sum = 0;
    for (int col = 2 * lane; col < cols; col += 64) {
        const auto pair = ops::detail::decode_nvfp4_e2m1x2(codes[(offset + col) / 2]);
        const float scale = ops::detail::decode_nvfp4_e4m3(scales[(offset + col) / 16]);
        const float dot = fmaf(pair.x, x[col], pair.y * x[col + 1]);
        sum = fmaf(scale, dot, sum);
    }
    for (int delta = 16; delta; delta /= 2) {
        sum += __shfl_down_sync(0xffffffffU, sum, delta);
    }
    if (lane == 0) { out[row] = multiplier * sum; }
}

} // namespace

void matvec_nano_nvfp4(const std::uint8_t* codes, const std::uint8_t* scales, float multiplier,
                       int rows, int cols, const float* x, float* out, cudaStream_t stream) {
    if (!codes || !scales || !x || !out || !std::isfinite(multiplier) || multiplier < 0 ||
        !((rows == 4096 && cols == 768) || (rows == 768 && cols == 4096))) {
        throw std::invalid_argument("invalid Nano NVFP4 projection");
    }
    nano_gemv<<<rows / 4, dim3(32, 4), 0, stream>>>(codes, scales, multiplier, rows, cols, x, out);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::models::mistral5::kernels
