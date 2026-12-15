#include "canonical_test_oracle.h"
#include "models/deepseek_v41/cpu/canonical_block_decode_avx2.h"
#include "ops/linear/gguf/blocks_cpu.h"

#include <cfenv>
#include <charconv>
#include <chrono>
#include <iostream>
#include <string_view>
#include <immintrin.h>

#if defined(_MSC_VER)
#    include <intrin.h>
#endif

#if defined(__AVX__) || defined(_M_AVX) || defined(_M_AVX2)
#    error Compile this test and the scalar decoder for baseline x86-64 without AVX.
#endif
#if defined(__FAST_MATH__)
#    error Compile this test with strict floating-point semantics.
#endif

using namespace infernix;
using namespace infernix::models::deepseek_v41::cpu::detail;
using namespace infernix::test::deepseek_canonical;

namespace {

constexpr std::size_t values_per_block = 256;
constexpr std::uint32_t canary_bits    = 0x4F123456U;
std::size_t checked_blocks            = 0;

bool avx2_available() noexcept {
#if defined(_MSC_VER)
    int registers[4];
    __cpuid(registers, 0);
    if (registers[0] < 7) { return false; }
    __cpuidex(registers, 1, 0);
    constexpr int required = (1 << 27) | (1 << 28);
    if ((registers[2] & required) != required || (_xgetbv(0) & 6) != 6) { return false; }
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
#endif
}

class SavedEnvironment {
public:
    SavedEnvironment() : mxcsr_(_mm_getcsr()) {
        require(std::fegetenv(&environment_) == 0, "cannot save floating-point environment");
    }

    ~SavedEnvironment() {
        std::fesetenv(&environment_);
        _mm_setcsr(mxcsr_);
    }

    SavedEnvironment(const SavedEnvironment&) = delete;
    SavedEnvironment& operator=(const SavedEnvironment&) = delete;

private:
    std::fenv_t environment_{};
    unsigned mxcsr_;
};

void equal_bits(float actual, float expected, QType format, std::string_view label,
                std::size_t column) {
    if (std::bit_cast<std::uint32_t>(actual) == std::bit_cast<std::uint32_t>(expected)) { return; }
    std::cerr << label << " format=" << static_cast<unsigned>(format) << " column=" << column
              << " actual=0x" << std::hex << std::bit_cast<std::uint32_t>(actual)
              << " expected=0x" << std::bit_cast<std::uint32_t>(expected) << std::dec << '\n';
    throw std::runtime_error("FP32 byte mismatch");
}

std::uint32_t stored_half(QType format, std::span<const std::byte> block) {
    if (format == QType::GGUF_MXFP4) { return 0; } // E8M0 scales: the FP64 oracle covers all 256
    if (format != QType::GGUF_IQ1_M) { return read_word(block, 0); }
    std::uint32_t result = 0;
    for (std::size_t nibble = 0; nibble < 4; ++nibble) {
        result |= (read_word(block, 48 + 2 * nibble) >> 12) << (4 * nibble);
    }
    return result;
}

void check_block(QType format, std::span<const std::byte> block, std::string_view label,
                 std::size_t output_offset = 1) {
    const auto decoder = canonical_block_decoder_avx2_unchecked(format);
    require(decoder != nullptr, "routed format has no candidate");
    require(block.size() == block_bytes_256(format), "invalid fixture block size");
    std::array<std::byte, 136> original{};
    std::copy(block.begin(), block.end(), original.begin());
    alignas(32) std::array<float, values_per_block + 16> guarded;
    guarded.fill(std::bit_cast<float>(canary_bits));
    const auto output = std::span(guarded).subspan(output_offset, values_per_block);
    std::array<float, values_per_block> baseline;
    const auto controls = _mm_getcsr() & ~0x3FU;
    decoder(block.data(), output.data());
    require((_mm_getcsr() & ~0x3FU) == controls, "candidate changed floating-point controls");
    ops::gguf::decode_blocks(format, block, baseline);
    if (std::memcmp(output.data(), baseline.data(), sizeof(baseline)) != 0) {
        for (std::size_t column = 0; column < values_per_block; ++column) {
            equal_bits(output[column], baseline[column], format, label, column);
        }
    }
    if ((stored_half(format, block) & 0x7C00U) != 0x7C00U) {
        for (std::size_t column = 0; column < values_per_block; ++column) {
            equal_bits(output[column], decode_value(format, block, column), format,
                        "independent packed-field oracle", column);
        }
    }
    for (std::size_t index = 0; index < guarded.size(); ++index) {
        if (index < output_offset || index >= output_offset + values_per_block) {
            require(std::bit_cast<std::uint32_t>(guarded[index]) == canary_bits,
                    "candidate overwrote an output canary");
        }
    }
    require(std::equal(block.begin(), block.end(), original.begin()), "encoded bytes changed");
    ++checked_blocks;
}

std::vector<std::byte> random_blocks(QType format, std::size_t count, std::uint32_t seed) {
    const auto block_bytes = block_bytes_256(format);
    std::vector<std::byte> packed(count * block_bytes);
    for (auto& value : packed) {
        seed  = seed * 1664525U + 1013904223U;
        value = std::byte(seed >> 24);
    }
    for (std::size_t index = 0; index < count; ++index) {
        set_scale(format, std::span(packed).subspan(index * block_bytes, block_bytes),
                  static_cast<std::uint16_t>(0x2801U | ((index & 1U) << 15)));
    }
    return packed;
}

void code_cases(QType format) {
    const std::size_t count = format == QType::GGUF_IQ1_M  ? 2048
                              : format == QType::GGUF_IQ2_S ? 1024
                              : format == QType::GGUF_IQ2_XS || format == QType::GGUF_IQ3_S ? 512
                                                                                             : 256;
    std::array<std::byte, 136> storage{};
    const auto block = std::span(storage).first(block_bytes_256(format));
    for (std::size_t code = 0; code < count; ++code) {
        for (unsigned variant = 0; variant < 2; ++variant) {
            if (format == QType::GGUF_MXFP4) {
                // code = E8M0 exponent of every block; all 16 FP4 codes in both nibbles.
                for (std::size_t part = 0; part < 8; ++part) {
                    block[17 * part] = std::byte(code);
                    for (std::size_t value = 0; value < 16; ++value) {
                        block[17 * part + 1 + value] = std::byte(
                            ((value + part + variant) & 15U) | (((value + 3 * part + code) & 15U) << 4));
                    }
                }
                check_block(format, block, "all E8M0 exponents and FP4 codes");
                continue;
            }
            if (format == QType::GGUF_IQ2_S) {
                for (std::size_t group = 0; group < 8; ++group) {
                    std::uint32_t high = 0;
                    for (std::size_t octet = 0; octet < 4; ++octet) {
                        const auto index = (code + 97 * octet + 389 * group * variant) & 1023U;
                        block[2 + 4 * group + octet]  = std::byte(index & 255U);
                        block[34 + 4 * group + octet] = std::byte((code + 37 * variant + 13 * octet) & 255U);
                        high |= (index >> 8) << (2 * octet);
                    }
                    block[66 + group] = std::byte(high);
                    block[74 + group] = std::byte(((code + group + variant) & 15U) |
                                                   (((code + group + variant + 1) & 15U) << 4));
                }
            } else if (format == QType::GGUF_IQ3_XXS) {
                for (std::size_t group = 0; group < 8; ++group) {
                    std::uint32_t high = ((code + group + variant) & 15U) << 28;
                    for (std::size_t octet = 0; octet < 4; ++octet) {
                        block[2 + 8 * group + 2 * octet] = std::byte(code);
                        block[3 + 8 * group + 2 * octet] = std::byte((code + 41 * octet + group) & 255U);
                        high |= ((code + 37 * variant + 13 * octet) & 127U) << (7 * octet);
                    }
                    write_word(block, 66 + 4 * group, high & 65535U);
                    write_word(block, 68 + 4 * group, high >> 16);
                }
            } else if (format == QType::GGUF_IQ3_S) {
                for (std::size_t group = 0; group < 8; ++group) {
                    std::uint32_t high = 0;
                    for (std::size_t slot = 0; slot < 8; ++slot) {
                        const auto index = (code + 131 * slot * variant + 7 * group) & 511U;
                        block[2 + 8 * group + slot] = std::byte(index & 255U);
                        high |= (index >> 8) << slot;
                    }
                    block[66 + group] = std::byte(high);
                    for (std::size_t octet = 0; octet < 4; ++octet) {
                        block[74 + 4 * group + octet] =
                            std::byte((code + 37 * variant + 13 * octet + group) & 255U);
                    }
                }
                for (std::size_t pair = 0; pair < 4; ++pair) {
                    block[106 + pair] = std::byte(((code + 2 * pair + variant) & 15U) |
                                                  (((code + 2 * pair + 1) & 15U) << 4));
                }
            } else if (format == QType::GGUF_IQ1_M) {
                for (std::size_t word = 0; word < 4; ++word) {
                    std::uint32_t local = 0;
                    for (std::size_t field = 0; field < 4; ++field) {
                        local |= ((code + 4 * word + field) & 7U) << (3 * field);
                    }
                    write_word(block, 48 + 2 * word, local);
                }
                for (std::size_t group = 0; group < 16; ++group) {
                    block[2 * group]     = std::byte(code & 255U);
                    block[2 * group + 1] = std::byte(code & 255U);
                    const auto high = (code >> 8) | (variant << 3);
                    const auto next = (code >> 8) | ((variant ^ 1U) << 3);
                    block[32 + group] = std::byte(high | (next << 4));
                }
            } else if (format == QType::GGUF_IQ2_XXS) {
                for (std::size_t group = 0; group < 8; ++group) {
                    std::uint32_t high = ((code + group + variant) & 15U) << 28;
                    for (std::size_t octet = 0; octet < 4; ++octet) {
                        block[2 + 8 * group + octet] = std::byte(code);
                        high |= ((code + 37 * variant + 13 * octet) & 127U) << (7 * octet);
                    }
                    write_word(block, 6 + 8 * group, high & 65535U);
                    write_word(block, 8 + 8 * group, high >> 16);
                }
            } else {
                for (std::size_t octet = 0; octet < 32; ++octet) {
                    const auto signs = (code + 37 * variant + 13 * octet) & 127U;
                    write_word(block, 2 + 2 * octet, code | (signs << 9));
                }
                for (std::size_t group = 0; group < 8; ++group) {
                    block[66 + group] = std::byte(((code + group + variant) & 15U) |
                                                   (((code + group + variant + 1) & 15U) << 4));
                }
            }
            set_scale(format, block, variant ? 0xBC01U : 0x3C01U);
            check_block(format, block, "all grid indices, sign fields, deltas and local scales");
        }
    }
}

void header_cases(QType format) {
    auto storage = random_blocks(format, 1, 0xD541U);
    if (format == QType::GGUF_MXFP4) {
        for (std::uint32_t exponent = 0; exponent < 256; ++exponent) {
            for (std::uint32_t other = 0; other < 256; other += 51) {
                for (std::size_t part = 0; part < 8; ++part) {
                    storage[17 * part] = std::byte(part % 2 ? other : exponent);
                }
                check_block(format, storage, "all 256 E8M0 exponents including overflow");
            }
        }
    } else {
        for (std::uint32_t half = 0; half <= 65535U; ++half) {
            set_scale(format, storage, static_cast<std::uint16_t>(half));
            check_block(format, storage, "all 65536 embedded half headers including NaNs/infinities");
        }
    }
    set_scale(format, storage, 0x3C01U);
    for (std::size_t bit = 0; bit < storage.size() * 8; ++bit) {
        storage[bit / 8] ^= std::byte(1U << (bit % 8));
        check_block(format, storage, "individual encoded bit perturbation");
        storage[bit / 8] ^= std::byte(1U << (bit % 8));
    }
}

void alignment_and_batch_cases(QType format) {
    const auto block_bytes = block_bytes_256(format);
    const auto fixture     = random_blocks(format, 1, 0xACEDU);
    for (std::size_t offset = 0; offset < 32; ++offset) {
        std::vector<std::byte> packed(offset + block_bytes, std::byte{0xA5});
        std::copy(fixture.begin(), fixture.end(), packed.begin() + offset);
        const auto original = packed;
        check_block(format, std::span(packed).subspan(offset), "unaligned exact-extent input",
                    1 + offset % 8);
        require(packed == original, "input alignment canary changed");
    }
    const auto decoder = canonical_block_decoder_avx2_unchecked(format);
    for (const std::size_t count : {1, 2, 9, 20, 513}) {
        const auto packed = random_blocks(format, count, 0x12345678U);
        std::vector<float> baseline(count * values_per_block);
        std::vector<float> actual(count * values_per_block);
        ops::gguf::decode_blocks(format, packed, baseline);
        for (std::size_t index = 0; index < count; ++index) {
            const auto block = std::span(packed).subspan(index * block_bytes, block_bytes);
            check_block(format, block, "random multi-block K=256/512/2304/5120 and long batch");
            decoder(block.data(), actual.data() + index * values_per_block);
        }
        require(std::memcmp(actual.data(), baseline.data(), actual.size() * sizeof(float)) == 0,
                "repeated single-block decode differs from scalar whole-span decode");
    }
}

float canonical_seam(const float* decoded, std::span<const std::uint16_t> input,
                     std::size_t stride) {
    std::array<float, 64> sums{};
    for (std::size_t lane = 0; lane < stride; ++lane) {
        for (std::size_t column = lane; column < values_per_block; column += stride) {
            sums[lane] = rn_add(sums[lane], rn_mul(decoded[column], bf16_value(input[column])));
        }
    }
    for (const std::size_t warp : {0, 32}) {
        for (std::size_t offset = 16; offset != 0; offset /= 2) {
            for (std::size_t lane = 0; lane < offset; ++lane) {
                sums[warp + lane] = rn_add(sums[warp + lane], sums[warp + lane + offset]);
            }
        }
    }
    return rn_add(sums[0], sums[32]);
}

void seam_cases(QType format) {
    const auto packed = random_blocks(format, 1, 0x515EAU);
    std::array<float, values_per_block> actual;
    std::array<float, values_per_block> expected;
    canonical_block_decoder_avx2_unchecked(format)(packed.data(), actual.data());
    for (std::size_t column = 0; column < values_per_block; ++column) {
        expected[column] = decode_value(format, packed, column);
    }
    constexpr std::array<std::uint16_t, 16> edges{
        0, 0x8000, 1, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080,
        0x3F80, 0xBF80, 0x3F81, 0xBF81, 0x7F7F, 0xFF7F, 0x3555, 0xB555};
    for (std::size_t column = 0; column < values_per_block; ++column) {
        std::array<std::uint16_t, values_per_block> input{};
        input[column] = edges[column % edges.size()];
        const auto oracle =
            projection_oracle(expected, input, 1, values_per_block, 1, lane_stride(format))[0];
        equal_bits(canonical_seam(actual.data(), input, lane_stride(format)), oracle, format,
                    "one-hot BF16/FP32 product and canonical reduction seam", column);
    }
    const auto input  = make_input(values_per_block, 1);
    const auto oracle =
        projection_oracle(expected, input, 1, values_per_block, 1, lane_stride(format))[0];
    const auto result = canonical_seam(actual.data(), input, lane_stride(format));
    equal_bits(result, oracle, format, "dense BF16/FP32 reduction seam", 0);
    require(bf16_round(result) == bf16_round(oracle), "downstream BF16 seam mismatch");
}

template <QType Format>
void scalar_block(const std::byte* packed, float* output) noexcept {
    ops::gguf::decode_blocks(Format, {packed, block_bytes_256(Format)}, {output, values_per_block});
}

CanonicalBlockDecoderAvx2 scalar_decoder(QType format) {
    switch (format) {
    case QType::GGUF_IQ1_M: return scalar_block<QType::GGUF_IQ1_M>;
    case QType::GGUF_IQ2_XXS: return scalar_block<QType::GGUF_IQ2_XXS>;
    case QType::GGUF_IQ2_XS: return scalar_block<QType::GGUF_IQ2_XS>;
    case QType::GGUF_IQ2_S: return scalar_block<QType::GGUF_IQ2_S>;
    case QType::GGUF_IQ3_XXS: return scalar_block<QType::GGUF_IQ3_XXS>;
    case QType::GGUF_IQ3_S: return scalar_block<QType::GGUF_IQ3_S>;
    case QType::GGUF_MXFP4: return scalar_block<QType::GGUF_MXFP4>;
    default: throw std::runtime_error("unsupported benchmark format");
    }
}

struct Timing {
    double ns_per_block;
    std::uint64_t checksum;
};

Timing measure(CanonicalBlockDecoderAvx2 decoder, std::span<const std::byte> packed,
                std::size_t block_bytes, std::size_t calls) {
    const auto count = packed.size() / block_bytes;
    alignas(32) std::array<float, values_per_block> output;
    std::uint64_t checksum = 0;
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t index = 0; index < calls; ++index) {
        decoder(packed.data() + (index & (count - 1)) * block_bytes, output.data());
        checksum += std::bit_cast<std::uint32_t>(output[(17 * index) & 255U]);
    }
    const auto elapsed = std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now() - start).count();
    return {elapsed / static_cast<double>(calls), checksum};
}

void benchmark(std::size_t calls) {
    std::cout << "synthetic single-thread CPU block decode; calls/sample=" << calls
              << "; 5 alternating-order pairs; one reused 1 KiB output; no model/GPU/I/O\n";
    for (const auto format : formats) {
        const auto candidate = canonical_block_decoder_avx2_unchecked(format);
        const auto baseline  = scalar_decoder(format);
        const auto bytes     = block_bytes_256(format);
        for (const std::size_t count : {1, 32, 1024}) {
            const auto packed = random_blocks(format, count, 0xBEEFU);
            std::array<double, 5> old_times;
            std::array<double, 5> new_times;
            const auto warm_old = measure(baseline, packed, bytes, 4096);
            const auto warm_new = measure(candidate, packed, bytes, 4096);
            require(warm_old.checksum == warm_new.checksum, "warmup checksum mismatch");
            double worst_speedup = 1.0e30;
            std::uint64_t checksum = 0;
            for (std::size_t sample = 0; sample < old_times.size(); ++sample) {
                Timing old_result;
                Timing new_result;
                if (sample % 2 == 0) {
                    old_result = measure(baseline, packed, bytes, calls);
                    new_result = measure(candidate, packed, bytes, calls);
                } else {
                    new_result = measure(candidate, packed, bytes, calls);
                    old_result = measure(baseline, packed, bytes, calls);
                }
                require(old_result.checksum == new_result.checksum, "timed checksum mismatch");
                old_times[sample] = old_result.ns_per_block;
                new_times[sample] = new_result.ns_per_block;
                worst_speedup = std::min(worst_speedup, old_times[sample] / new_times[sample]);
                checksum ^= old_result.checksum;
            }
            std::sort(old_times.begin(), old_times.end());
            std::sort(new_times.begin(), new_times.end());
            std::cout << "format=" << static_cast<unsigned>(format) << " working_blocks=" << count
                      << " scalar_ns[min,median,max]=" << old_times.front() << ',' << old_times[2]
                      << ',' << old_times.back() << " candidate_ns[min,median,max]="
                      << new_times.front() << ',' << new_times[2] << ',' << new_times.back()
                      << " median_speedup=" << old_times[2] / new_times[2]
                      << " worst_pair_speedup=" << worst_speedup << " checksum=" << checksum << '\n';
        }
    }
}

}

int main(int argc, char** argv) {
    if (!avx2_available()) {
        std::cout << "SKIP: AVX2 and OS YMM state support required\n";
        return 77;
    }
    try {
        require(argc == 1 || (argc <= 3 && std::string_view(argv[1]) == "--benchmark"),
                "usage: test_canonical_block_decode [--benchmark [calls=32768]]");
        std::size_t calls = 32768;
        if (argc == 3) {
            const std::string_view argument(argv[2]);
            const auto parsed = std::from_chars(argument.data(), argument.data() + argument.size(),
                                                calls);
            require(parsed.ec == std::errc{} && parsed.ptr == argument.data() + argument.size() &&
                        calls >= 8192 && calls <= 1048576,
                    "benchmark calls must be in 8192..1048576");
        }
        const SavedEnvironment saved;
        std::fenv_t held;
        require(std::feholdexcept(&held) == 0 && std::fesetround(FE_TONEAREST) == 0,
                "cannot establish masked round-to-nearest environment");
        _mm_setcsr(0x1F80U);
        for (std::uint32_t format = 0; format <= 65535U; ++format) {
            const auto type = static_cast<QType>(format);
            const bool supported = std::find(formats.begin(), formats.end(), type) != formats.end();
            require((canonical_block_decoder_avx2_unchecked(type) != nullptr) == supported,
                    "unsupported format did not retain null fallback");
        }
        for (const auto format : formats) {
            code_cases(format);
            header_cases(format);
            alignment_and_batch_cases(format);
            seam_cases(format);
            std::cout << "qualified format=" << static_cast<unsigned>(format) << '\n';
        }
        std::cout << "exact independent-field/original-decoder checks passed; blocks="
                  << checked_blocks << '\n';
        if (argc > 1) { benchmark(calls); }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
