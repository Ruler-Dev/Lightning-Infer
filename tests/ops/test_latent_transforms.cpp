#include "core/decode_graph.h"
#include "infernix/ops/block_float_round.h"
#include "infernix/ops/rotary_tail.h"
#include "ops/op_tester.h"

#include <array>

using namespace infernix;
using namespace infernix::test;

namespace {

double rotary_ratio = 0;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("latent transform accepted malformed input");
}

template <class Callback>
void graph_replay(Callback callback) {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "create latent graph stream");
    try {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        definition.capture(stream, [&] { callback(stream); });
        executable.instantiate(definition);
        for (int repeat = 0; repeat < 3; ++repeat) { executable.launch(stream); }
        cuda_synchronize(stream);
    } catch (...) {
        (void)cudaStreamDestroy(stream);
        throw;
    }
    cuda_check(cudaStreamDestroy(stream), "destroy latent graph stream");
}

const std::array<double, 127>& fp8_codebook() {
    static const auto values = [] {
        std::array<double, 127> result{};
        for (int code = 0; code < 127; ++code) {
            const int exponent = code / 8, mantissa = code % 8;
            result[code] = exponent == 0 ? std::ldexp(double(mantissa), -9)
                                         : std::ldexp(1 + mantissa / 8.0, exponent - 7);
        }
        return result;
    }();
    return values;
}

double nearest(double value, std::span<const double> codebook) {
    const auto upper = std::lower_bound(codebook.begin(), codebook.end(), value);
    if (upper == codebook.begin()) { return codebook.front(); }
    if (upper == codebook.end()) { return codebook.back(); }
    const auto index  = static_cast<std::size_t>(upper - codebook.begin());
    const auto lower  = upper - 1;
    const double left = value - *lower, right = *upper - value;
    return left < right || (left == right && (index - 1) % 2 == 0) ? *lower : *upper;
}

float round_positive(float value, bool fp8) {
    constexpr std::array<double, 8> fp4{0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return static_cast<float>(nearest(value, fp8 ? std::span<const double>(fp8_codebook())
                                                 : std::span<const double>(fp4)));
}

float group_scale(float maximum, ops::BlockFloatRounding rounding) {
    if (rounding == ops::BlockFloatRounding::E2M1_E4M3) {
        const float bounded =
            std::min(std::max(maximum, 6.0F * std::ldexp(1.0F, -9)) / 6.0F, 448.0F);
        return round_positive(bounded, true);
    }
    const float quotient  = rounding == ops::BlockFloatRounding::E4M3_E8M0
                                ? std::max(maximum, 1e-4F) * (1.0F / 448.0F)
                                : std::max(maximum, 6.0F * std::ldexp(1.0F, -126)) * (1.0F / 6.0F);
    int exponent          = 0;
    const double fraction = std::frexp(double(quotient), &exponent);
    return static_cast<float>(std::ldexp(1.0, fraction == 0.5 ? exponent - 1 : exponent));
}

void rounding(ops::BlockFloatRounding format, int width, int tokens, bool exhaustive) {
    const int group       = format == ops::BlockFloatRounding::E2M1_E4M3 ? 16 : 32;
    const int input_pitch = width + 7, output_pitch = width + 11;
    std::vector<std::uint16_t> input(static_cast<std::size_t>(input_pitch) * tokens, 0x7fc1);
    std::uint32_t next_word = 0;
    for (int token = 0; token < tokens; ++token) {
        if (exhaustive && (next_word & 0x7f80U) == 0x7f80U) { next_word += 128; }
        for (int feature = 0; feature < width; ++feature) {
            const auto index = static_cast<std::size_t>(token) * input_pitch + feature;
            if (exhaustive) {
                input[index] = static_cast<std::uint16_t>((next_word & 0xff80U) |
                                                          ((next_word + feature * 17) & 127U));
                if (feature % 2) { input[index] ^= 0x8000; }
            } else {
                const float value = std::sin(float(index) * 0.137F) * 7.0F;
                input[index]      = f32_to_bf16(value);
            }
        }
        ++next_word;
    }
    if (!exhaustive) {
        constexpr std::array<float, 16> ties{
            0,    -0.0F, 0.25F, -0.25F, 0.75F,        -0.75F, 1.25F, 1.75F,
            2.5F, 3.5F,  5.0F,  6.0F,   0.001953125F, 0.0F,   4.0F,  -6.0F};
        for (int feature = 0; feature < width; ++feature) {
            input[feature] = f32_to_bf16(ties[feature % ties.size()]);
        }
        for (int feature = 0; feature < width; feature += group) {
            input[feature] =
                f32_to_bf16(format == ops::BlockFloatRounding::E4M3_E8M0 ? 448.0F : 6.0F);
        }
    }
    auto device_input = to_device(input);
    GuardedDeviceBuffer device_output(static_cast<std::size_t>(output_pitch) * tokens * 2);
    Tensor source(device_input.p, DType::BF16, {width, tokens});
    source.nb[1] = input_pitch * 2;
    Tensor output(device_output.data(), DType::BF16, {width, tokens});
    output.nb[1] = output_pitch * 2;
    ops::block_float_round(source, format, output, nullptr);
    cuda_synchronize();
    std::vector<std::uint16_t> actual(static_cast<std::size_t>(output_pitch) * tokens);
    device_output.copy_to_host(actual.data(), actual.size() * 2);
    for (int token = 0; token < tokens; ++token) {
        for (int start = 0; start < width; start += group) {
            float maximum = 0;
            for (int feature = 0; feature < group; ++feature) {
                maximum = std::max(
                    maximum,
                    std::abs(bf16_to_f32(
                        input[static_cast<std::size_t>(token) * input_pitch + start + feature])));
            }
            const float scale = group_scale(maximum, format);
            for (int feature = 0; feature < group; ++feature) {
                const float value = bf16_to_f32(
                    input[static_cast<std::size_t>(token) * input_pitch + start + feature]);
                const float normalized = value / scale;
                const float code =
                    std::copysign(round_positive(std::abs(normalized),
                                                 format == ops::BlockFloatRounding::E4M3_E8M0),
                                  value);
                const auto expected = f32_to_bf16(code * scale);
                const auto index = static_cast<std::size_t>(token) * output_pitch + start + feature;
                if (actual[index] != expected) {
                    std::fprintf(stderr,
                                 "rounding format=%d D=%d T=%d token=%d feature=%d input=%g "
                                 "scale=%g got=%04x expected=%04x\n",
                                 int(format), width, tokens, token, start + feature, value, scale,
                                 unsigned(actual[index]), unsigned(expected));
                    throw std::runtime_error(
                        "block float rounding differs from enumerated codebook oracle");
                }
            }
        }
        for (int feature = width; feature < output_pitch; ++feature) {
            require(actual[static_cast<std::size_t>(token) * output_pitch + feature] == 0xa5a5,
                    "block float rounding overwrote pitch padding");
        }
    }
    graph_replay(
        [&](cudaStream_t stream) { ops::block_float_round(source, format, output, stream); });
    std::vector<std::uint16_t> replay(actual.size());
    device_output.copy_to_host(replay.data(), replay.size() * 2);
    require(replay == actual, "block float rounding graph changed output");
    auto device_alias = to_device(input);
    auto alias        = source;
    alias.data        = device_alias.p;
    ops::block_float_round(alias, format, alias, nullptr);
    cuda_synchronize();
    const auto inplace = from_device<std::uint16_t>(device_alias, input.size());
    for (int token = 0; token < tokens; ++token) {
        for (int feature = 0; feature < input_pitch; ++feature) {
            const auto index = static_cast<std::size_t>(token) * input_pitch + feature;
            const auto expected =
                feature < width ? actual[static_cast<std::size_t>(token) * output_pitch + feature]
                                : input[index];
            require(inplace[index] == expected, "block float rounding in-place mismatch");
        }
    }
    require(from_device<std::uint16_t>(device_input, input.size()) == input,
            "block float rounding changed separate input");
    require(device_output.verify_guards("block float rounding") == 0,
            "block float rounding corrupted guard");
    auto invalid  = output;
    invalid.nb[1] = 1;
    rejects([&] { ops::block_float_round(source, format, invalid, nullptr); });
    rejects([&] {
        ops::block_float_round(source, static_cast<ops::BlockFloatRounding>(99), output, nullptr);
    });
    invalid = source;
    invalid.ne[0] -= 1;
    auto invalid_out = output;
    invalid_out.ne[0] -= 1;
    rejects([&] { ops::block_float_round(invalid, format, invalid_out, nullptr); });
    std::printf("block float rounding format=%d D=%d T=%d exhaustive=%d: PASS\n", int(format),
                width, tokens, exhaustive);
}

void rotary(int width, int heads, int tokens, int rotation, DType dtype, bool inverse) {
    const int input_pitch = width * heads + 7, output_pitch = width * heads + 11;
    std::vector<float> input(static_cast<std::size_t>(input_pitch) * tokens);
    fill_uniform(input, 972 + width + tokens, -4, 4);
    std::vector<std::uint16_t> input_bf16;
    if (dtype == DType::BF16) {
        round_to_bf16(input);
        input_bf16.resize(input.size());
        for (std::size_t index = 0; index < input.size(); ++index) {
            input_bf16[index] = f32_to_bf16(input[index]);
        }
    }
    auto device_input = dtype == DType::BF16 ? to_device(input_bf16) : to_device(input);
    std::vector<std::int32_t> positions(tokens);
    constexpr std::array<std::int32_t, 7> samples{0, 1, 65535, 65536, 131071, 1048575, -257};
    for (int token = 0; token < tokens; ++token) {
        positions[token] = samples[token % samples.size()];
    }
    std::vector<float> frequency(rotation / 2);
    for (std::size_t index = 0; index < frequency.size(); ++index) {
        frequency[index] = static_cast<float>(std::pow(160000.0, -2.0 * index / rotation));
    }
    auto device_positions = to_device(positions), device_frequency = to_device(frequency);
    GuardedDeviceBuffer device_output(static_cast<std::size_t>(output_pitch) * tokens * 2);
    Tensor source(device_input.p, dtype, {width, heads, tokens});
    source.nb[2] = input_pitch * static_cast<std::int64_t>(dtype_size(dtype));
    Tensor output(device_output.data(), DType::BF16, {width, heads, tokens});
    output.nb[2] = output_pitch * 2;
    Tensor pos(device_positions.p, DType::I32, {tokens});
    Tensor freq(device_frequency.p, DType::FP32, {rotation / 2});
    const auto launch = [&](cudaStream_t stream) {
        ops::rotary_tail(source, pos, freq, rotation, inverse, output, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    std::vector<std::uint16_t> actual(static_cast<std::size_t>(output_pitch) * tokens);
    device_output.copy_to_host(actual.data(), actual.size() * 2);
    for (int token = 0; token < tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            for (int feature = 0; feature < width; feature += 2) {
                const auto origin =
                    static_cast<std::size_t>(token) * input_pitch + head * width + feature;
                const auto target =
                    static_cast<std::size_t>(token) * output_pitch + head * width + feature;
                const double first  = bf16_to_f32(f32_to_bf16(input[origin]));
                const double second = bf16_to_f32(f32_to_bf16(input[origin + 1]));
                if (feature < width - rotation) {
                    require(actual[target] == f32_to_bf16(input[origin]) &&
                                actual[target + 1] == f32_to_bf16(input[origin + 1]),
                            "rotary tail changed unrotated cast");
                    continue;
                }
                float represented_angle =
                    float(positions[token]) * frequency[(feature - width + rotation) / 2];
                if (inverse) { represented_angle = -represented_angle; }
                const double angle = represented_angle;
                const std::array<double, 2> expected{
                    first * std::cos(angle) - second * std::sin(angle),
                    first * std::sin(angle) + second * std::cos(angle)};
                for (int part = 0; part < 2; ++part) {
                    const double limit = std::abs(expected[part]) / 256 +
                                         2e-6 * (1 + std::abs(first) + std::abs(second));
                    const double ratio =
                        std::abs(bf16_to_f32(actual[target + part]) - expected[part]) / limit;
                    rotary_ratio = std::max(rotary_ratio, ratio);
                    require(ratio <= 1, "rotary tail differs from independent FP64 trig oracle");
                }
            }
        }
        for (int feature = width * heads; feature < output_pitch; ++feature) {
            require(actual[static_cast<std::size_t>(token) * output_pitch + feature] == 0xa5a5,
                    "rotary tail overwrote padding");
        }
    }
    graph_replay(launch);
    std::vector<std::uint16_t> replay(actual.size());
    device_output.copy_to_host(replay.data(), replay.size() * 2);
    require(replay == actual, "rotary tail graph changed output");
    for (int token : std::array<int, 3>{0, tokens / 2, tokens - 1}) {
        auto source_column = source.slice(2, token, 1), output_column = output.slice(2, token, 1);
        auto position = pos.slice(0, token, 1);
        ops::rotary_tail(source_column, position, freq, rotation, inverse, output_column, nullptr);
        cuda_synchronize();
    }
    device_output.copy_to_host(replay.data(), replay.size() * 2);
    require(replay == actual, "rotary tail batch/column mismatch");
    if (dtype == DType::BF16) {
        auto device_alias = to_device(input_bf16);
        auto alias        = source;
        alias.data        = device_alias.p;
        ops::rotary_tail(alias, pos, freq, rotation, inverse, alias, nullptr);
        cuda_synchronize();
        const auto inplace = from_device<std::uint16_t>(device_alias, input_bf16.size());
        for (int token = 0; token < tokens; ++token) {
            for (int feature = 0; feature < input_pitch; ++feature) {
                const auto index = static_cast<std::size_t>(token) * input_pitch + feature;
                const auto expected =
                    feature < width * heads
                        ? actual[static_cast<std::size_t>(token) * output_pitch + feature]
                        : input_bf16[index];
                require(inplace[index] == expected, "rotary tail in-place mismatch");
            }
        }
    }
    require(device_output.verify_guards("rotary tail") == 0, "rotary tail guard changed");
    require(from_device<std::int32_t>(device_positions, positions.size()) == positions &&
                from_device<float>(device_frequency, frequency.size()) == frequency,
            "rotary tail changed coefficients");
    require(dtype == DType::BF16
                ? from_device<std::uint16_t>(device_input, input_bf16.size()) == input_bf16
                : from_device<float>(device_input, input.size()) == input,
            "rotary tail changed separate input");
    rejects([&] { ops::rotary_tail(source, pos, freq, rotation - 1, inverse, output, nullptr); });
    auto malformed = output;
    malformed.nb[1] += 2;
    rejects([&] { ops::rotary_tail(source, pos, freq, rotation, inverse, malformed, nullptr); });
    std::printf("rotary tail D=%d H=%d T=%d R=%d dtype=%d inverse=%d: PASS\n", width, heads, tokens,
                rotation, int(dtype), inverse);
}

}

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        const auto* selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        cuda_check(cudaSetDevice(selected ? std::stoi(selected) : 0), "select CUDA device");
        for (auto format : {ops::BlockFloatRounding::E4M3_E8M0, ops::BlockFloatRounding::E2M1_E8M0,
                            ops::BlockFloatRounding::E2M1_E4M3}) {
            const int group = format == ops::BlockFloatRounding::E2M1_E4M3 ? 16 : 32;
            rounding(format, group, 1, false);
            rounding(format, 512, 257, false);
            rounding(format, group, 65280, true);
            rounding(format, 512, 16385, false);
        }
        for (auto dtype : {DType::FP32, DType::BF16}) {
            for (bool inverse : {false, true}) {
                rotary(2, 1, 1, 2, dtype, inverse);
                rotary(128, 32, 9, 64, dtype, inverse);
                rotary(512, 64, 17, 64, dtype, inverse);
                rotary(2, 1, 65537, 2, dtype, inverse);
            }
        }
        rotary(512, 64, 513, 64, DType::BF16, false);
        std::printf("Latent transforms qualification: PASS; exact block rounding, rotary worst "
                    "criterion ratio=%.9g\n",
                    rotary_ratio);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
