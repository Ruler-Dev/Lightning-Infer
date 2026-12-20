#include "canonical_test_oracle.h"
#include "ops/linear/gguf/blocks_cpu.h"
#include "ops/moe_gates/portable_silu.h"

#include <cfenv>
#include <charconv>
#include <chrono>
#include <iostream>
#include <limits>
#include <string_view>
#include <immintrin.h>

using namespace infernix;
using namespace infernix::models::deepseek_v41::cpu;
using namespace infernix::test::deepseek_canonical;

namespace {

constexpr float canary = -123456.0F;

struct SavedEnvironment {
    std::fenv_t state;
    unsigned mxcsr = _mm_getcsr();

    SavedEnvironment() { require(std::fegetenv(&state) == 0, "cannot save test FP state"); }

    ~SavedEnvironment() {
        std::fesetenv(&state);
        _mm_setcsr(mxcsr);
    }
};

template <class Function>
void rejects(Function&& function) {
    bool rejected = false;
    try {
        function();
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "invalid operands were accepted");
}

void qualify_decoder(const PackedMatrix& matrix) {
    const auto expected = decode_matrix(matrix);
    std::vector<float> actual(expected.size());
    ops::gguf::decode_blocks(matrix.format, matrix.bytes(), actual);
    exact(actual, expected);
}

void check_projection(const PackedMatrix& matrix, std::span<const std::uint16_t> input,
                      std::size_t tokens, bool all_workers = false) {
    const auto original_weights = matrix.storage;
    const std::vector<std::uint16_t> original_input(input.begin(), input.end());
    const auto decoded  = decode_matrix(matrix);
    const auto expected = projection_oracle(decoded, input, matrix.rows, matrix.columns, tokens,
                                            lane_stride(matrix.format));
    std::vector<float> storage(matrix.rows * tokens + 2, canary);
    const auto output = std::span(storage).subspan(1, expected.size());
    canonical_projection_avx2(matrix.format, matrix.bytes(), input, output, matrix.rows,
                              matrix.columns, tokens);
    exact(output, expected);
    const unsigned maximum_workers = all_workers ? canonical_projection_max_workers : 1;
    for (const bool fast_blocks : {false, true}) {
        for (unsigned workers = 1; workers <= maximum_workers; ++workers) {
            std::fill(output.begin(), output.end(), canary);
            canonical_projection_avx2(matrix.format, matrix.bytes(), input, output, matrix.rows,
                                      matrix.columns, tokens, workers, fast_blocks);
            exact(output, expected);
            require(storage.front() == canary && storage.back() == canary,
                    "projection wrote output canary");
        }
    }
    require(storage.front() == canary && storage.back() == canary,
            "projection wrote output canary");
    require(matrix.storage == original_weights, "projection changed packed weight bytes");
    require(std::equal(input.begin(), input.end(), original_input.begin()),
            "projection changed BF16 input");
}

void projection_cases() {
    for (const auto format : formats) {
        for (const std::size_t columns : {256, 512, 2304, 5120}) {
            const auto matrix = make_matrix(format, 9, columns);
            qualify_decoder(matrix);
            for (std::size_t tokens = 1; tokens <= 7; ++tokens) {
                const auto input = make_input(columns, tokens);
                std::cout << "projection format=" << static_cast<unsigned>(format)
                          << " K=" << columns << " T=" << tokens << '\n';
                check_projection(matrix, input, tokens, true);
            }
        }
        for (const std::size_t rows : {1, 7, 8, 17, 41}) {
            const auto matrix = make_matrix(format, rows, 512);
            for (std::size_t tokens = 1; tokens <= 7; ++tokens) {
                const auto input = make_input(512, tokens);
                check_projection(matrix, input, tokens, true);
            }
        }
        const auto matrix = make_matrix(format, 9, 256);
        const auto input  = make_input(256, 13);
        check_projection(matrix, input, 13);
    }
}

void basis_and_subnormals() {
    for (const auto format : formats) {
        auto matrix = make_matrix(format, 1, 256);
        set_scale(format, matrix.bytes(), 0x3800);
        if (format == QType::GGUF_MXFP4) { // value 0 must be nonzero for the subnormal probe
            matrix.bytes()[1] = (matrix.bytes()[1] & std::byte{0xF0}) | std::byte{0x02};
        }
        for (std::size_t first = 0; first < 256; first += 6) {
            const auto count = std::min<std::size_t>(6, 256 - first);
            std::vector<std::uint16_t> input(256 * count);
            for (std::size_t token = 0; token < count; ++token) {
                input[token * 256 + first + token] = 0x3F80;
            }
            check_projection(matrix, input, count);
        }
        std::vector<std::uint16_t> input(256);
        input[0] = 1;
        check_projection(matrix, input, 1);
        std::array<float, 1> output;
        for (const bool fast_blocks : {false, true}) {
            canonical_projection_avx2(format, matrix.bytes(), input, output, 1, 256, 1, 1,
                                      fast_blocks);
            const auto bits = std::bit_cast<std::uint32_t>(output[0]) & 0x7FFFFFFFU;
            require(bits != 0 && bits < 0x00800000U, "BF16/FP32 subnormal was flushed");
        }
        input[0] = 0x8001;
        check_projection(matrix, input, 1);

        // MXFP4 codes 0 and 8 are zero: use code 2 (1.0) so every weight is the same nonzero value.
        std::fill(matrix.bytes().begin(), matrix.bytes().end(),
                  std::byte{format == QType::GGUF_MXFP4 ? std::uint8_t{0x22} : std::uint8_t{0}});
        set_scale(format, matrix.bytes(), 0x3C00);
        input.assign(256, 0);
        input[0]            = 0x3F80;
        input[32]           = 0x3080;
        input[64]           = 0xBF80;
        const auto decoded  = decode_matrix(matrix);
        const auto expected = projection_oracle(decoded, input, 1, 256, 1, lane_stride(format));
        // A 64-lane block keeps 1 and -1 in different lanes (result 2^-30 survives), whereas a
        // 32-lane association cancels them first; MXFP4's canonical order is the 32-lane one.
        std::array<float, 32> wrong_lanes{};
        for (std::size_t column = 0; column < 256; ++column) {
            wrong_lanes[column % 32] = rn_add(wrong_lanes[column % 32],
                                              rn_mul(decoded[column], bf16_value(input[column])));
        }
        if (format == QType::GGUF_MXFP4) {
            require(expected[0] == reduction_tree(wrong_lanes.data()),
                    "MXFP4 32-lane association fixture mismatch");
            const auto as_64 = projection_oracle(decoded, input, 1, 256, 1, 64);
            require(as_64[0] != expected[0], "MXFP4 64/32-lane fixture is ineffective");
        } else {
            require(expected[0] != 0, "64-lane association fixture is ineffective");
            require(reduction_tree(wrong_lanes.data()) == 0,
                    "32-lane cancellation fixture is ineffective");
        }
        check_projection(matrix, input, 1);
    }
}

void projection_rejections() {
    const auto matrix  = make_matrix(QType::GGUF_IQ2_XXS, 1, 256);
    const auto weights = matrix.bytes();
    std::vector<std::uint16_t> input(257);
    std::array<float, 2> output{canary, canary};
    const auto invoke = [&](QType format, std::span<const std::byte> packed,
                            std::span<const std::uint16_t> activations, std::span<float> result,
                            std::size_t rows, std::size_t columns, std::size_t tokens,
                            unsigned workers = 1) {
        for (const bool fast_blocks : {false, true}) {
            rejects([&] {
                canonical_projection_avx2(format, packed, activations, result, rows, columns,
                                          tokens, workers, fast_blocks);
            });
        }
        require(output[0] == canary && output[1] == canary, "rejected projection wrote output");
    };
    const auto valid_input  = std::span(input).first(256);
    const auto valid_output = std::span(output).first(1);
    for (const auto format : {QType::BF16, QType::GGUF_Q8_0, QType::GGUF_IQ1_S, QType::GGUF_IQ4_NL,
                              QType::GGUF_Q5_K, QType::GGUF_Q6_K, static_cast<QType>(65535)}) {
        invoke(format, weights, valid_input, valid_output, 1, 256, 1);
    }
    const auto format = matrix.format;
    invoke(format, weights, valid_input, valid_output, 0, 256, 1);
    invoke(format, weights, valid_input, valid_output, 1, 0, 1);
    invoke(format, weights, valid_input, valid_output, 1, 255, 1);
    invoke(format, weights, valid_input, valid_output, 1, 257, 1);
    invoke(format, weights, valid_input, valid_output, 1, 256, 0);
    invoke(format, weights, valid_input, valid_output, 1, 256, 1, 0);
    invoke(format, weights, valid_input, valid_output, 1, 256, 1,
           canonical_projection_max_workers + 1);
    invoke(format, {}, valid_input, valid_output, 1, 256, 1);
    invoke(format, weights.first(weights.size() - 1), valid_input, valid_output, 1, 256, 1);
    invoke(format, std::span(matrix.storage), valid_input, valid_output, 1, 256, 1);
    invoke(format, weights, {}, valid_output, 1, 256, 1);
    invoke(format, weights, valid_input.first(255), valid_output, 1, 256, 1);
    invoke(format, weights, input, valid_output, 1, 256, 1);
    invoke(format, weights, valid_input, {}, 1, 256, 1);
    invoke(format, weights, valid_input, output, 1, 256, 1);
    invoke(format, weights, valid_input, valid_output, std::numeric_limits<std::size_t>::max(), 256,
           1);
    invoke(format, weights, valid_input, valid_output, 1, 256,
           std::numeric_limits<std::size_t>::max());
    invoke(format, weights, valid_input, valid_output, 1,
           std::numeric_limits<std::size_t>::max() & ~std::size_t{255}, 1);

    alignas(32) std::array<std::byte, 1024> aliases{};
    const auto alias_weights = std::span<const std::byte>(aliases).first(weights.size());
    const auto alias_input = std::span(reinterpret_cast<const std::uint16_t*>(aliases.data()), 256);
    const auto alias_output = std::span(reinterpret_cast<float*>(aliases.data()), 1);
    invoke(format, alias_weights, alias_input, valid_output, 1, 256, 1);
    invoke(format, alias_weights, valid_input, alias_output, 1, 256, 1);
    invoke(format, weights, alias_input, alias_output, 1, 256, 1);
}

void float_environment_cases() {
    const auto matrix   = make_matrix(QType::GGUF_IQ2_XS, 41, 256);
    const auto input    = make_input(256, 2);
    const auto expected = projection_oracle(decode_matrix(matrix), input, 41, 256, 2);
    std::vector<float> output(expected.size());
    for (const auto rounding : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        for (const auto flush : {0U, 0x0040U, 0x8000U, 0x8040U}) {
            for (const bool fast_blocks : {false, true}) {
                for (unsigned workers = 1; workers <= canonical_projection_max_workers; ++workers) {
                    const SavedEnvironment saved;
                    require(std::fesetround(rounding) == 0, "cannot select test rounding mode");
                    std::feraiseexcept(FE_INEXACT);
                    _mm_setcsr((_mm_getcsr() & ~0x8040U) | flush);
                    const auto before_mxcsr = _mm_getcsr();
                    const auto before_flags = std::fetestexcept(FE_ALL_EXCEPT);
                    std::fill(output.begin(), output.end(), canary);
                    canonical_projection_avx2(matrix.format, matrix.bytes(), input, output, 41,
                                              256, 2, workers, fast_blocks);
                    require(_mm_getcsr() == before_mxcsr,
                            "projection did not restore complete MXCSR");
                    require(std::fegetround() == rounding,
                            "projection did not restore caller rounding");
                    require(std::fetestexcept(FE_ALL_EXCEPT) == before_flags,
                            "projection did not restore floating-point status flags");
                    exact(output, expected);
                }
            }
        }
    }
}

void activation_cases() {
    const auto halfway_even = std::bit_cast<float>(0x3F808000U);
    const auto halfway_odd  = std::bit_cast<float>(0x3F818000U);
    require(bf16_round(halfway_even) == 0x3F80 && bf16_round(halfway_odd) == 0x3F82,
            "BF16 ties-to-even oracle failure");
    for (std::uint32_t bits = 0; bits < 65536; ++bits) {
        if ((bits & 0x7F80U) == 0x7F80U) { continue; }
        const float value    = bf16_value(static_cast<std::uint16_t>(bits));
        const float actual   = ops::portable_silu(value);
        const float expected = silu_oracle(value);
        exact(std::span(&actual, 1), std::span(&expected, 1));
    }
    for (const float limit : {0.5F, 10.0F, 12.25F}) {
        const std::array gates{-100.0F,     -10.0F,   -0.0F,     0.0F,  halfway_even,
                               halfway_odd, 9.96875F, 10.03125F, 100.0F};
        const std::array ups{-100.0F,      -10.03125F, -0.0F,     0.0F,  halfway_odd,
                             halfway_even, 9.96875F,   10.03125F, 100.0F};
        const auto expected = activation_oracle(gates, ups, limit);
        for (std::size_t index = 0; index < gates.size(); ++index) {
            const auto gate = std::min(bf16_value(bf16_round(gates[index])), limit);
            const auto up   = std::clamp(bf16_value(bf16_round(ups[index])), -limit, limit);
            require(bf16_round(rn_mul(ops::portable_silu(gate), up)) == expected[index],
                    "portable SiLU/clamp/BF16 boundary mismatch");
        }
    }
}

void expert_cases() {
    for (std::size_t index = 0; index < formats.size(); ++index) {
        const auto gate = make_matrix(formats[index], 256, 256, 0x11111U);
        const auto up   = make_matrix(formats[(index + 1) % formats.size()], 256, 256, 0x22222U);
        const auto down = make_matrix(formats[(index + 2) % formats.size()], 256, 256, 0x33333U);
        const auto original_gate = gate.storage;
        const auto original_up   = up.storage;
        const auto original_down = down.storage;
        for (std::size_t tokens = 1; tokens <= 7; ++tokens) {
            const auto input = make_input(256, tokens);
            for (const float limit : {0.5F, 10.0F, 12.25F}) {
                std::cout << "expert formats=" << index << " T=" << tokens << " limit=" << limit
                          << '\n';
                const auto expected = expert_oracle(gate, up, down, input, tokens, limit);
                std::vector<float> storage(expected.size() + 2, canary);
                const auto output = std::span(storage).subspan(1, expected.size());
                canonical_expert_avx2(gate.view(), up.view(), down.view(), input, output, tokens,
                                      limit);
                exact(output, expected);
                for (const bool fast_blocks : {false, true}) {
                    for (unsigned workers = 1; workers <= canonical_projection_max_workers;
                         ++workers) {
                        const SavedEnvironment saved;
                        if (tokens == 7 && limit == 10.0F) {
                            require(std::fesetround(FE_UPWARD) == 0,
                                    "cannot select expert test rounding mode");
                            std::feraiseexcept(FE_INEXACT);
                            _mm_setcsr(_mm_getcsr() | 0x8040U);
                        }
                        const auto before_mxcsr = _mm_getcsr();
                        const auto before_round = std::fegetround();
                        const auto before_flags = std::fetestexcept(FE_ALL_EXCEPT);
                        std::fill(output.begin(), output.end(), canary);
                        canonical_expert_avx2(gate.view(), up.view(), down.view(), input, output,
                                              tokens, limit, workers, fast_blocks);
                        require(_mm_getcsr() == before_mxcsr &&
                                    std::fegetround() == before_round &&
                                    std::fetestexcept(FE_ALL_EXCEPT) == before_flags,
                                "expert did not restore caller FP environment");
                        exact(output, expected);
                        require(storage.front() == canary && storage.back() == canary,
                                "expert wrote output canary");
                    }
                }
                require(storage.front() == canary && storage.back() == canary,
                        "expert wrote output canary");
            }
            require(input == make_input(256, tokens), "expert changed input bits");
        }
        require(gate.storage == original_gate && up.storage == original_up &&
                    down.storage == original_down,
                "expert changed original packed bytes");
    }
}

void expert_rejections() {
    const auto matrix = make_matrix(QType::GGUF_IQ2_XS, 256, 256);
    const auto input  = make_input(256, 1);
    std::vector<float> output(256, canary);
    const auto valid  = matrix.view();
    const auto invoke = [&](Weight gate, Weight up, Weight down,
                            std::span<const std::uint16_t> activations, std::span<float> result,
                            std::size_t tokens, float limit = 10.0F, unsigned workers = 1) {
        for (const bool fast_blocks : {false, true}) {
            rejects([&] {
                canonical_expert_avx2(gate, up, down, activations, result, tokens, limit, workers,
                                      fast_blocks);
            });
        }
        require(
            std::all_of(output.begin(), output.end(), [](float value) { return value == canary; }),
            "rejected expert wrote output");
    };
    for (const float limit : {0.0F, -1.0F, std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN()}) {
        invoke(valid, valid, valid, input, output, 1, limit);
    }
    invoke(valid, valid, valid, input, output, 0);
    invoke(valid, valid, valid, input, output, 1, 10, 0);
    invoke(valid, valid, valid, input, output, 1, 10, canonical_projection_max_workers + 1);
    invoke(valid, valid, valid, input, output, std::numeric_limits<std::size_t>::max());
    invoke(valid, valid, valid, std::span(input).first(255), output, 1);
    invoke(valid, valid, valid, input, std::span(output).first(255), 1);
    for (unsigned mutation = 0; mutation < 12; ++mutation) {
        auto invalid = valid;
        switch (mutation) {
        case 0:
            invalid.qtype = QType::GGUF_Q6_K;
            break;
        case 1:
            invalid.layout = QuantLayout::RowSplit;
            break;
        case 2:
            invalid.payload = nullptr;
            break;
        case 3:
            invalid.qdata = nullptr;
            break;
        case 4:
            invalid.payload_bytes = 1;
            break;
        case 5:
            invalid.qdata = matrix.storage.data() + matrix.storage.size();
            break;
        case 6:
            invalid.scales = matrix.storage.data();
            break;
        case 7:
            invalid.qhigh = matrix.storage.data();
            break;
        case 8:
            invalid.n = 255;
            break;
        case 9:
            invalid.k = 255;
            break;
        case 10:
            invalid.high_plane_bytes = 1;
            break;
        case 11:
            invalid.n = -1;
            break;
        }
        invoke(invalid, valid, valid, input, output, 1);
        invoke(valid, invalid, valid, input, output, 1);
        invoke(valid, valid, invalid, input, output, 1);
    }
    invoke(valid, valid, valid,
           {reinterpret_cast<const std::uint16_t*>(output.data()), input.size()}, output, 1);
    invoke(valid, valid, valid,
           {reinterpret_cast<const std::uint16_t*>(matrix.bytes().data() + 1), input.size()},
           output, 1);
}

unsigned positive_argument(const char* argument, unsigned maximum) {
    const std::string_view text(argument);
    unsigned value    = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && value > 0 &&
                value <= maximum,
            "benchmark arguments: workers 1..11, iterations 1..20");
    return value;
}

void benchmark(unsigned workers, unsigned iterations, bool fast_blocks) {
    constexpr std::size_t hidden = 5120;
    constexpr std::size_t width  = 2304;
    const auto input             = make_input(hidden, 1);
    std::vector<float> output(hidden);
    std::cout << "synthetic original-byte CPU expert K=5120 M=2304 T=1 workers=" << workers
              << " iterations=" << iterations << " fast_blocks=" << fast_blocks
              << " (no oracle/model/GPU in timing)\n";
    for (const auto format : formats) {
        const auto gate = make_matrix(format, width, hidden, 0x11111U);
        const auto up   = make_matrix(format, width, hidden, 0x22222U);
        const auto down = make_matrix(format, hidden, width, 0x33333U);
        const auto run  = [&] {
            const auto start = std::chrono::steady_clock::now();
            canonical_expert_avx2(gate.view(), up.view(), down.view(), input, output, 1, 10.0F,
                                  workers, fast_blocks);
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                             start)
                .count();
        };
        const double first_ms = run();
        double total_ms       = 0;
        for (unsigned iteration = 0; iteration < iterations; ++iteration) { total_ms += run(); }
        std::uint64_t checksum = 1469598103934665603ULL;
        for (const auto value : output) {
            require(std::isfinite(value), "nonfinite synthetic benchmark output");
            checksum = (checksum ^ std::bit_cast<std::uint32_t>(value)) * 1099511628211ULL;
        }
        std::cout << "format=" << static_cast<unsigned>(format) << " fast_blocks=" << fast_blocks
                  << " first_ms=" << first_ms
                  << " reused_pool_mean_ms=" << total_ms / iterations
                  << " output_checksum=" << checksum << '\n';
    }
}

} // namespace

int main(int argc, char** argv) {
    if (!canonical_projection_avx2_available()) {
        std::cout << "SKIP: canonical CPU projection requires AVX2 and OS YMM state support\n";
        return 77;
    }
    try {
        const SavedEnvironment saved;
        require(std::fesetround(FE_TONEAREST) == 0, "cannot establish test RN");
        _mm_setcsr((_mm_getcsr() & ~0xE040U) | 0x1F80U);
        if (argc > 1) {
            const std::string_view command(argv[1]);
            require((command == "--benchmark" || command == "--benchmark-fast") && argc <= 4,
                    "usage: test_canonical_projection "
                    "[--benchmark|--benchmark-fast [workers=1] [iterations=1]]");
            const auto workers    = argc > 2 ? positive_argument(argv[2], canonical_projection_max_workers) : 1;
            const auto iterations = argc > 3 ? positive_argument(argv[3], 20) : 1;
            benchmark(workers, iterations, command == "--benchmark-fast");
            return 0;
        }
        projection_rejections();
        expert_rejections();
        projection_cases();
        basis_and_subnormals();
        float_environment_cases();
        activation_cases();
        expert_cases();
        std::cout << "canonical CPU projection/expert exact-oracle checks passed "
                     "for fast_blocks=false,true\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
