#include "models/deepseek_v41/cpu/gguf_projection.h"

#include <limits>
#include <stdexcept>

#if defined(__AVX__)
#    error Compile the CPU projection dispatcher for baseline x86-64 without AVX.
#endif

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#    if defined(_MSC_VER)
#        include <intrin.h>
#    endif
#endif

namespace infernix::models::deepseek_v41::cpu {
namespace detail {

void gguf_projection_tile_avx2_unchecked(QType format, std::span<const std::byte> weights,
                                         std::span<const std::uint16_t> input,
                                         std::span<float> output);

}

namespace {

bool detect_avx2() noexcept {
#if defined(_M_X64) && defined(_MSC_VER)
    int registers[4];
    __cpuid(registers, 0);
    if (registers[0] < 7) { return false; }
    __cpuidex(registers, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28);
    if ((registers[2] & required) != required || (_xgetbv(0) & 6) != 6) { return false; }
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

bool overlaps(const void* first, std::size_t first_bytes, const void* second,
              std::size_t second_bytes) {
    const auto first_address  = reinterpret_cast<std::uintptr_t>(first);
    const auto second_address = reinterpret_cast<std::uintptr_t>(second);
    return first_address <= second_address ? second_address - first_address < first_bytes
                                           : first_address - second_address < second_bytes;
}

bool supported_float_environment() noexcept {
#if defined(_M_X64) || defined(__x86_64__)
    return (_mm_getcsr() & (0x6000U | 0x8000U | 0x0040U)) == 0;
#else
    return false;
#endif
}

} // namespace

bool gguf_projection_avx2_available() noexcept {
    static const bool available = detect_avx2();
    return available;
}

void gguf_projection_tile_avx2(QType format, std::span<const std::byte> weights,
                               std::span<const std::uint16_t> input, std::span<float> output) {
    if (format != QType::GGUF_IQ1_M && format != QType::GGUF_IQ2_XXS &&
        format != QType::GGUF_IQ2_XS && format != QType::GGUF_IQ2_S &&
        format != QType::GGUF_IQ3_XXS && format != QType::GGUF_IQ3_S &&
        format != QType::GGUF_MXFP4) {
        throw std::invalid_argument(
            "CPU expert projection requires IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S or MXFP4");
    }
    const auto block   = gguf_block_shape(format);
    const auto maximum = std::numeric_limits<std::size_t>::max();
    if (input.empty() || input.size() % block.elements || output.empty() ||
        output.size() > gguf_projection_tile_rows || input.size() > maximum / sizeof(input[0]) ||
        input.size() / block.elements > maximum / block.bytes) {
        throw std::invalid_argument(
            "CPU expert projection requires K divisible by the block width and 1..8 rows");
    }
    const auto row_bytes = input.size() / block.elements * block.bytes;
    if (row_bytes > maximum / output.size() || weights.size() != row_bytes * output.size()) {
        throw std::invalid_argument("CPU expert projection requires exact contiguous GGUF rows");
    }
    if (overlaps(weights.data(), weights.size_bytes(), output.data(), output.size_bytes()) ||
        overlaps(input.data(), input.size_bytes(), output.data(), output.size_bytes()) ||
        overlaps(weights.data(), weights.size_bytes(), input.data(), input.size_bytes())) {
        throw std::invalid_argument("CPU expert projection operands must be disjoint");
    }
    if (!gguf_projection_avx2_available()) {
        throw std::runtime_error(
            "CPU expert projection requires AVX2, FMA and OS YMM state support");
    }
    if (!supported_float_environment()) {
        throw std::invalid_argument(
            "CPU expert projection requires round-to-nearest, FTZ=0 and DAZ=0");
    }
    detail::gguf_projection_tile_avx2_unchecked(format, weights, input, output);
}

} // namespace infernix::models::deepseek_v41::cpu
