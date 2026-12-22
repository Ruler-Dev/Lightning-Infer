// Mistral 5 CPU expert lane against an FP64 reference over exactly decoded weights.
// Random valid IQ2_XXS (up) and Q2_K (down) blocks at the real Flash expert shape, plus FP32.
// The lane quantizes activations to Q8_K, so it is compared within a tolerance; the worker count
// must not change a single bit. Also times one decode-sized round (10 experts).
#include "models/mistral5/cpu/expert.h"
#include "models/deepseek_v41/cpu/ggml_expert.h"
#include "ops/linear/gguf/blocks_cpu.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace infernix;
using namespace infernix::models::mistral5;

namespace {

void check_q8_blocks() {
    namespace avx = infernix::models::deepseek_v41::cpu::detail;
    for (const int sign : {0, 1, -1}) {
        std::array<float, 256> input{};
        // The first absolute maximum sets the sign, even across SIMD lanes.
        input[15] = 127.0F * sign;
        input[16] = -input[15];
        input[255] = 2.5F * sign;
        alignas(32) std::array<std::byte, avx::ggml_q8_k_block_bytes> block;
        block.fill(std::byte{0x55});
        avx::ggml_quantize_block_avx2(input.data(), block.data(), nullptr);
        const float scale = static_cast<float>(-sign);
        std::array<std::int8_t, 256> codes{};
        std::array<std::int16_t, 16> sums{};
        if (sign) {
            sums[0] = codes[15] = -127;
            sums[1] = codes[16] = 127;
            sums[15] = codes[255] = -2; // ties round to even
        }
        if (std::memcmp(block.data(), &scale, sizeof(scale)) ||
            std::memcmp(block.data() + sizeof(scale), codes.data(), sizeof(codes)) ||
            std::memcmp(block.data() + sizeof(scale) + sizeof(codes), sums.data(), sizeof(sums))) {
            throw std::runtime_error("AVX2 Q8_K scale, codes or block sums differ");
        }
    }
}

constexpr std::uint16_t kHalves[] = {0x2000, 0x2400, 0x1C00, 0x2200}; // small positive FP16 scales

std::vector<std::byte> random_matrix(QType format, std::size_t rows, std::size_t columns, std::mt19937_64& rng) {
    std::vector<std::byte> bytes(rows * cpu::detail::row_bytes(format, columns));
    if (format == QType::FP32) {
        std::normal_distribution<float> normal(0.0F, 0.02F);
        for (std::size_t i = 0; i < bytes.size() / 4; ++i) {
            const float value = normal(rng);
            std::memcpy(bytes.data() + i * 4, &value, 4);
        }
        return bytes;
    }
    for (auto& byte : bytes) { byte = static_cast<std::byte>(rng() & 0xFF); }
    const std::size_t block = format == QType::GGUF_Q2_K ? 84 : 66;
    for (std::size_t offset = 0; offset < bytes.size(); offset += block) {
        const auto half = [&](std::size_t at) {
            const std::uint16_t value = kHalves[rng() % 4];
            std::memcpy(bytes.data() + offset + at, &value, 2);
        };
        if (format == QType::GGUF_Q2_K) {
            half(80), half(82);
        } else {
            half(0);
        }
    }
    return bytes;
}

std::vector<float> decoded(QType format, const std::vector<std::byte>& bytes, std::size_t elements) {
    std::vector<float> values(elements);
    if (format == QType::FP32) {
        std::memcpy(values.data(), bytes.data(), elements * 4);
    } else {
        ops::gguf::decode_blocks(format, bytes, values);
    }
    return values;
}

bool check(QType up_format, QType down_format, double tolerance) {
    constexpr std::size_t latent = 1536, width = 7168, count = 10;
    constexpr float clamp = 16.0F;
    std::mt19937_64 rng(1234 + static_cast<int>(up_format) * 7 + static_cast<int>(down_format));
    std::vector<std::vector<std::byte>> up(count), down(count);
    std::vector<cpu::ExpertView> experts;
    for (std::size_t e = 0; e < count; ++e) {
        up[e]   = random_matrix(up_format, width, latent, rng);
        down[e] = random_matrix(down_format, latent, width, rng);
        experts.push_back({up_format, down_format, up[e].data(), down[e].data(), 0.05F + 0.03F * static_cast<float>(e)});
    }
    std::vector<float> inputs(2 * latent);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (float& value : inputs) { value = normal(rng); }

    std::vector<double> want(2 * latent, 0.0);
    for (std::size_t e = 0; e < count; ++e) {
        const auto u = decoded(up_format, up[e], width * latent), d = decoded(down_format, down[e], latent * width);
        for (std::size_t offset : {std::size_t{0}, latent}) {
            std::vector<double> hidden(width);
            for (std::size_t r = 0; r < width; ++r) {
                double sum = 0;
                for (std::size_t c = 0; c < latent; ++c) { sum += static_cast<double>(u[r * latent + c]) * inputs[offset + c]; }
                const double v = clamp * std::tanh(sum / clamp);
                hidden[r]      = v > 0 ? v * v : 0;
            }
            for (std::size_t r = 0; r < latent; ++r) {
                double sum = 0;
                for (std::size_t c = 0; c < width; ++c) { sum += static_cast<double>(d[r * width + c]) * hidden[c]; }
                want[offset + r] += static_cast<double>(experts[e].weight) * sum;
            }
        }
    }
    cpu::ExpertLane lane(latent, width, clamp, count);
    std::vector<float> one(latent), many(latent);
    lane.run(experts, inputs.data(), one.data(), 1);
    lane.run(experts, inputs.data(), many.data(), 11);
    const bool stable = std::memcmp(one.data(), many.data(), latent * 4) == 0;
    std::vector<float> both(2 * latent);
    lane.run_pair(experts, experts, inputs.data(), both.data(), 11);
    if (up_format != QType::FP32) {
        // Compare separate processes so each can select its own startup-only CPU flags.
        if (const char* path = std::getenv("M5_CPU_REFERENCE")) {
            std::ifstream in(path, std::ios::binary);
            for (const auto* result : {&both, &one}) {
                std::vector<float> expected(result->size());
                const auto bytes = expected.size() * sizeof(float);
                if (!in.read(reinterpret_cast<char*>(expected.data()), static_cast<std::streamsize>(bytes)) ||
                    std::memcmp(result->data(), expected.data(), bytes) != 0) {
                    throw std::runtime_error("missing, truncated or mismatched CPU reference");
                }
            }
            if (in.peek() != std::char_traits<char>::eof()) {
                throw std::runtime_error("trailing data in CPU reference");
            }
        }
        if (const char* dump = std::getenv("M5_CPU_RESULT")) {
            std::ofstream out(dump, std::ios::binary);
            out.write(reinterpret_cast<const char*>(both.data()), both.size()*sizeof(float));
            out.write(reinterpret_cast<const char*>(one.data()), one.size()*sizeof(float));
            if (!out) { throw std::runtime_error("cannot save CPU results"); }
        }
    }
    double relative = 0;
    for (std::size_t t = 0; t < 2; ++t) {
        double error = 0, norm = 0;
        for (std::size_t r = t * latent; r < (t + 1) * latent; ++r) {
            error += (both[r] - want[r]) * (both[r] - want[r]);
            norm += want[r] * want[r];
        }
        const double l2 = std::sqrt(error / norm);
        if (!std::isfinite(l2)) { return false; }
        relative = std::max(relative, l2);
    }
    // Shared matrices can have different ranks and weights.
    auto reversed = experts;
    std::reverse(reversed.begin(), reversed.end());
    for (auto& e : reversed) { e.weight *= 0.75F; }
    const auto check_pair = [&](std::span<const cpu::ExpertView> a, std::span<const cpu::ExpertView> b) {
        std::vector<float> reference(2 * latent, 0), pair(2 * latent);
        if (!a.empty()) { lane.run(a, inputs.data(), reference.data(), 1); }
        if (!b.empty()) { lane.run(b, inputs.data() + latent, reference.data() + latent, 1); }
        for (const unsigned workers : {1U, 11U}) {
            std::fill(pair.begin(), pair.end(), -1.0F);
            lane.run_pair(a, b, inputs.data(), pair.data(), workers);
            if (std::memcmp(reference.data(), pair.data(), reference.size() * sizeof(float))) { return false; }
        }
        return true;
    };
    const auto a = std::span(experts).first(6), b = std::span(reversed).first(5);
    if (!check_pair(experts, experts) || !check_pair(experts, reversed) || !check_pair(a, b) || !check_pair(a.first(2), b) ||
        !check_pair({}, b) || !check_pair(a, {}) || !check_pair({}, {})) {
        std::cerr << "FAIL: two-token CPU lane differs from serial runs\n";
        return false;
    }
    if (up_format != QType::FP32) {
        for (int trial = 0; trial < 3; ++trial) {
            for (float& value : inputs) { value = normal(rng); }
            std::shuffle(reversed.begin(), reversed.end(), rng);
            if (!check_pair(experts, reversed)) {
                std::cerr << "FAIL: random pair differs from serial runs on trial " << trial << '\n';
                return false;
            }
        }
    }
    std::vector<double> single_times, pair_times;
    double best = 1e9, best_pair = 1e9;
    for (int repeat = 0; repeat < 20; ++repeat) {
        const auto start = std::chrono::steady_clock::now();
        lane.run(experts, inputs.data(), many.data(), 11);
        single_times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count());
        best = std::min(best, single_times.back());
        if (up_format != QType::FP32) {
            const auto pair_start = std::chrono::steady_clock::now();
            lane.run_pair(experts, experts, inputs.data(), both.data(), 11);
            const auto elapsed = std::chrono::steady_clock::now() - pair_start;
            pair_times.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
            best_pair = std::min(best_pair, pair_times.back());
        }
    }
    std::sort(single_times.begin(), single_times.end());
    std::sort(pair_times.begin(), pair_times.end());
    std::cout << "up " << static_cast<int>(up_format) << " down " << static_cast<int>(down_format)
              << ": worst pair relative L2 error " << relative << (stable ? "" : "  WORKER COUNT CHANGES BITS")
              << "; 10 experts, 11 workers: " << best << " ms";
    if (up_format != QType::FP32) { std::cout << ", all shared pair " << best_pair << " ms"; }
    std::cout << '\n';
    if (!pair_times.empty()) {
        std::cout << "median single/pair ms " << (single_times[9]+single_times[10])/2
                  << " " << (pair_times[9]+pair_times[10])/2 << '\n';
    }
    return stable && relative < tolerance;
}

} // namespace

int main() try {
    if (!cpu::available()) {
        std::cout << "SKIP: no AVX2/FMA/F16C\n";
        return 77;
    }
    check_q8_blocks();
    bool ok = check(QType::FP32, QType::FP32, 1e-5);
    ok      = check(QType::GGUF_IQ2_XXS, QType::GGUF_Q2_K, 3e-2) && ok;
    if (!ok) {
        std::cerr << "FAIL: Mistral 5 CPU expert lane\n";
        return 1;
    }
    std::cout << "PASS: Mistral 5 CPU expert lane\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
