#include "ops/linear/gguf/blocks_cpu.h"
#include "artifact/formats.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace infernix;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid GGUF decode was accepted");
}

void self_test() {
    std::array<std::byte, 35> input{};
    const std::uint16_t scale = 0x3800;
    std::memcpy(input.data() + 1, &scale, 2);
    for (int value = 0; value < 32; ++value) {
        input[value + 3] = static_cast<std::byte>(static_cast<std::int8_t>(value - 16));
    }
    const auto original = input;
    std::array<float, 32> output;
    const auto encoded = std::span<const std::byte>(input).subspan(1);
    ops::gguf::decode_blocks(QType::GGUF_Q8_0, encoded, output);
    for (int value = 0; value < 32; ++value) {
        require(output[value] == 0.5F * (value - 16), "Q8_0 decode changed values");
    }
    require(input == original, "GGUF decode modified source blocks");
    rejects([&] { ops::gguf::decode_blocks(QType::FP32, encoded, output); });
    rejects([&] { ops::gguf::decode_blocks(QType::GGUF_Q8_0, {}, output); });
    rejects([&] { ops::gguf::decode_blocks(QType::GGUF_Q8_0, encoded.first(33), output); });
    rejects(
        [&] { ops::gguf::decode_blocks(QType::GGUF_Q8_0, encoded, std::span(output).first(31)); });
    rejects([&] { ops::gguf::decode_blocks(QType::GGUF_Q8_0, encoded, {}); });
    std::vector<std::byte> all_scales(65536 * 34);
    std::vector<float> all_values(65536 * 32);
    for (std::uint32_t word = 0; word < 65536; ++word) {
        const auto half = static_cast<std::uint16_t>(word);
        std::memcpy(all_scales.data() + word * 34, &half, 2);
        all_scales[word * 34 + 2] = std::byte{1};
    }
    ops::gguf::decode_blocks(QType::GGUF_Q8_0, all_scales, all_values);
    for (std::uint32_t word = 0; word < 65536; ++word) {
        const auto exponent = (word >> 10) & 31U;
        const auto mantissa = word & 1023U;
        const auto value    = all_values[word * 32];
        require(std::signbit(value) == ((word & 0x8000) != 0), "half sign changed");
        if (exponent == 31) {
            require(mantissa ? std::isnan(value) : std::isinf(value), "half special changed");
        } else {
            const double exact =
                exponent ? std::ldexp(1024.0 + mantissa, static_cast<int>(exponent) - 25)
                         : std::ldexp(static_cast<double>(mantissa), -24);
            require(std::abs(value) == exact, "half decoding is not exact");
        }
    }
}

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            self_test();
            std::cout << "GGUF CPU bounds, unaligned input and all 65536 half scales: PASS\n";
            return 0;
        }
        require(argc == 4, "usage: test_gguf_blocks_cpu [FORMAT INPUT OUTPUT]");
        const auto format = artifact::parse_format(argv[1]);
        const auto block  = gguf_block_shape(format);
        require(block.bytes != 0, "expected GGUF format");
        const auto bytes = std::filesystem::file_size(argv[2]);
        require(bytes > 0 && bytes <= 64 * 1024 * 1024 && bytes % block.bytes == 0,
                "test input requires whole blocks within 64 MiB");
        std::vector<std::byte> input(bytes);
        std::ifstream source(argv[2], std::ios::binary);
        require(static_cast<bool>(source.read(reinterpret_cast<char*>(input.data()), input.size())),
                "cannot read test blocks");
        std::vector<float> output(bytes / block.bytes * block.elements);
        ops::gguf::decode_blocks(format, input, output);
        std::ofstream destination(argv[3], std::ios::binary);
        require(static_cast<bool>(destination.write(reinterpret_cast<const char*>(output.data()),
                                                    output.size() * sizeof(float))),
                "cannot write test values");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
