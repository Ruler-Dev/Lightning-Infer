// Resident BF16 weights, FP32 inputs, independent scalar FP64 dot products.
#include "core/arena.h"
#include "core/device.h"
#include "models/mistral5/nano_dense.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;

namespace {

void check(int rows, int cols, int tokens, bool tensor = false) {
    std::mt19937 rng(42);
    std::vector<std::uint16_t> weights(std::size_t(rows) * cols);
    std::vector<float> x(std::size_t(tokens) * cols), y(std::size_t(tokens) * rows);
    for (auto& bits : weights) {
        // Both signs and a range of finite normal exponents and significands.
        bits = static_cast<std::uint16_t>((rng() & 0x807fU) | ((116U + rng() % 12U) << 7));
    }
    for (auto& value : x) { value = std::generate_canonical<float, 24>(rng) * 2.0F - 1.0F; }

    if (cols == 768 && rows == 256) {
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                weights[r*cols+c] = r % 23 ? weights[r*cols+c] - ((r + c/32) % 8) * 128 : 0;
        for (int t = 0; t < tokens; ++t)
            for (int c = 0; c < cols; ++c)
                x[t*cols+c] *= c < 32 ? 0.f : std::ldexp(1.f, -t*3);
    }
    DeviceBuffer w(weights.size() * sizeof(std::uint16_t));
    DeviceBuffer dx(x.size() * sizeof(float)), dy(y.size() * sizeof(float));
    w.copy_from_host(weights.data(), w.bytes);
    dx.copy_from_host(x.data(), dx.bytes);
    dy.fill(0xff); // Untouched outputs must fail the finite error check.
    models::mistral5::kernels::nano_dense(w.p, rows, cols, static_cast<const float*>(dx.p),
                                         static_cast<float*>(dy.p), tokens, nullptr, tensor, 0);
    dy.copy_to_host(y.data(), dy.bytes);
    if (cols % 256 == 0 && tokens <= 4) {
        for (int mode = 1; mode <= 4; ++mode) {
            dy.fill(0xff);
            models::mistral5::kernels::nano_dense(w.p, rows, cols, static_cast<const float*>(dx.p),
                                                 static_cast<float*>(dy.p), tokens, nullptr, tensor, mode);
            std::vector<float> other(y.size());
            dy.copy_to_host(other.data(), dy.bytes);
            if (other != y) { throw std::runtime_error("dense variant changed FP32 results"); }
        }
    }

    namespace k = models::mistral5::kernels;
    std::vector<float> approximate;
    if (cols % 32 == 0 && rows % 16 == 0 && tokens <= 4) {
        DeviceBuffer packed(k::mx8_size(rows, cols)), input(k::mx8_input_size(cols));
        k::nano_mx8_pack(w.p, rows, cols, packed.p, nullptr);
        dy.fill(0xff);
        k::nano_mx8(packed.p, rows, cols, static_cast<float*>(dx.p), static_cast<float*>(dy.p), tokens, input.p, nullptr);
        k::nano_mx8_unpack(packed.p, rows, cols, w.p, nullptr);
        std::vector<std::uint16_t> restored(weights.size());
        w.copy_to_host(restored.data(), w.bytes);
        for (size_t i = 0; i < restored.size(); ++i) {
            const float ref = std::bit_cast<float>(unsigned(weights[i]) << 16);
            const float got = std::bit_cast<float>(unsigned(restored[i]) << 16);
            if (!(std::abs(got - ref) <= 0.063 * std::abs(ref) + 0.00001))
                throw std::runtime_error("MXFP8 restoration mismatch");
        }
        approximate.resize(y.size());
        dy.copy_to_host(approximate.data(), dy.bytes);
    }
    for (int t = 0; t < tokens; ++t) {
        double error = 0, norm = 0, mx_error = 0;
        for (int r = 0; r < rows; ++r) {
            double expected = 0;
            for (int c = 0; c < cols; ++c) {
                const auto bits = std::uint32_t{weights[std::size_t(r) * cols + c]} << 16;
                expected += double(std::bit_cast<float>(bits)) * x[t * cols + c];
            }
            const double delta = expected - y[t * rows + r];
            error += delta * delta;
            if (!approximate.empty()) {
                const double difference = expected - approximate[t * rows + r];
                mx_error += difference * difference;
            }
            norm += expected * expected;
        }
        if (!approximate.empty()) {
            const double rel = std::sqrt(mx_error / norm);
            std::cout << "MXFP8 relative L2 " << rel << '\n';
            if (!(rel < 0.045)) { throw std::runtime_error("MXFP8 mismatch"); }
        }
        const double relative = std::sqrt(error / norm);
        std::cout << rows << " x " << cols << " token " << t << "/" << tokens
                  << " relative L2 " << relative << '\n';
        if (!(relative < (tensor ? 0.004 : 2e-6))) { throw std::runtime_error("Nano BF16 projection mismatch"); }
    }
}

} // namespace

int main(int argc, char** argv) try {
    CUDA_CHECK(cudaSetDevice(argc > 1 ? std::stoi(argv[1]) : 0));
    {
        constexpr int cols = 262144;
        std::vector<float> logits(cols * 4, -10.f);
        logits[cols - 1] = 4;
        logits[cols + 999] = logits[cols + 1024] = -1;
        logits[cols * 3 + 4097] = 0;
        DeviceBuffer scores(logits.size() * sizeof(float)), ids(4 * sizeof(int));
        scores.copy_from_host(logits.data(), scores.bytes);
        models::mistral5::kernels::nano_pick(static_cast<const float*>(scores.p), cols, 4,
                                            static_cast<int*>(ids.p), nullptr);
        std::vector<int> result(4);
        ids.copy_to_host(result.data(), ids.bytes);
        if (result != std::vector<int>{cols - 1, 999, 0, 4097}) { throw std::runtime_error("greedy tie break"); }
        DeviceBuffer probabilities(4 * sizeof(float));
        models::mistral5::kernels::nano_pick(static_cast<const float*>(scores.p), cols, 4,
                                            static_cast<int*>(ids.p), nullptr, static_cast<float*>(probabilities.p));
        float actual[4];
        probabilities.copy_to_host(actual, sizeof(actual));
        ids.copy_to_host(result.data(), ids.bytes);
        if (result != std::vector<int>{cols - 1, 999, 0, 4097}) throw std::runtime_error("confidence tie break");
        for (int r = 0; r < 4; ++r) {
            double sum = 0;
            for (int i = 0; i < cols; ++i)
                sum += std::exp(double(logits[r * cols + i]) - logits[r * cols + result[r]]);
            if (!(std::abs(actual[r] * sum - 1.0) < 3e-5)) throw std::runtime_error("draft probability");
        }
    }
    {
        constexpr int width = 3072;
        std::vector<std::uint16_t> matrix(width * 5), packed(width * 3);
        for (std::size_t i = 0; i < matrix.size(); ++i) { matrix[i] = static_cast<std::uint16_t>(i); }
        const int order[] = {4, 0, 3};
        DeviceBuffer weights(matrix.size() * sizeof(std::uint16_t)), map(sizeof(order));
        DeviceBuffer output(packed.size() * sizeof(std::uint16_t));
        weights.copy_from_host(matrix.data(), weights.bytes);
        map.copy_from_host(order, sizeof(order));
        models::mistral5::kernels::nano_gather(weights.p, static_cast<const int*>(map.p), 3, width, output.p, nullptr);
        output.copy_to_host(packed.data(), output.bytes);
        for (int i = 0; i < 3 * width; ++i) {
            if (packed[i] != matrix[order[i / width] * width + i % width]) {
                throw std::runtime_error("draft head row changed");
            }
        }
    }
    for (int tokens : {1, 2, 3, 4, 5}) {
        check(256, 768, tokens);
        check(7, 67, tokens);       // Partial row group, warp and token tile.
        check(24, 3072, tokens);   // GDP decay.
        check(4096, 3072, tokens); // Attention query.
    }
    check(123, 768, 71, true);
    if (argc > 2 && std::string(argv[2]) == "bench") {
        constexpr int cols = 3072, rows = 32768;
        DeviceBuffer weights(std::size_t(rows) * cols * 2), dx(4 * cols * 4), dy(4 * rows * 4);
        weights.fill(0x3c);
        dx.fill(0x3d);
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        namespace k = models::mistral5::kernels;
        DeviceBuffer packed(k::mx8_size(rows, cols)), input(k::mx8_input_size(cols));
        k::nano_mx8_pack(weights.p, rows, cols, packed.p, nullptr);
        for (int t : {1, 4}) {
            for (int mode = 0; mode <= 5; ++mode) {
                for (int i = -4; i < 50; ++i) {
                    if (!i) { CUDA_CHECK(cudaEventRecord(start)); }
                    if (mode == 5) {
                        k::nano_mx8(packed.p, rows, cols, static_cast<float*>(dx.p), static_cast<float*>(dy.p), t, input.p, nullptr);
                        continue;
                    }
                    models::mistral5::kernels::nano_dense(weights.p, rows, cols, static_cast<float*>(dx.p),
                                                          static_cast<float*>(dy.p), t, nullptr, false, mode);
                }
                CUDA_CHECK(cudaEventRecord(stop));
                CUDA_CHECK(cudaEventSynchronize(stop));
                float ms = 0;
                CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
                std::cout << "BF16-equivalent T=" << t << " mode=" << mode << " GB/s=" << weights.bytes * 50. / (ms * 1e6) << '\n';
            }
        }
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
