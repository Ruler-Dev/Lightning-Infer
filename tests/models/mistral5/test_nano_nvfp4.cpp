// Nano NVFP4 matrix-vector product against an independent scalar FP64 decoder.
// Supply a GPU ordinal and optionally a pair of raw matrices from nano_fixture.py.
#include "core/device.h"
#include "models/mistral5/nano_storage.h"
#include "models/mistral5/kernels.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <stdexcept>
#include <vector>

using namespace infernix;

namespace {

double code(unsigned nibble) {
    constexpr double levels[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return (nibble & 8 ? -1 : 1) * levels[nibble & 7];
}

double scale(unsigned value) {
    if (value == 128) { return 0; } // E4M3 negative zero
    if (value >= 127) { throw std::runtime_error("invalid NVFP4 scale"); }
    const int exponent = value >> 3;
    return std::ldexp(double((exponent ? 8 : 0) + (value & 7)), exponent ? exponent - 10 : -9);
}

void check(int rows, int cols, std::istream* input, const artifact::Reader* reader, const std::string& prefix) {
    const std::size_t n = std::size_t(rows) * cols;
    std::vector<std::uint8_t> packed(n / 2 + n / 16);
    float multiplier = 0.00390625F;
    std::mt19937 rng(42);
    if (input) {
        char part[4]{};
        std::uint32_t dims[2]{};
        input->read(part, sizeof(part));
        input->read(reinterpret_cast<char*>(dims), sizeof(dims));
        if (!*input || std::string(part, 2) != (rows == 4096 ? "w1" : "w2") ||
            dims[0] != static_cast<unsigned>(rows) || dims[1] != static_cast<unsigned>(cols)) {
            throw std::runtime_error("wrong Nano fixture matrix or dimensions");
        }
        input->read(reinterpret_cast<char*>(packed.data()), packed.size());
        input->read(reinterpret_cast<char*>(&multiplier), sizeof(multiplier));
        if (!*input || !std::isfinite(multiplier) || multiplier < 0) {
            throw std::runtime_error("invalid Nano fixture");
        }
    } else {
        for (std::size_t i = 0; i < packed.size(); ++i) {
            packed[i] = static_cast<std::uint8_t>(rng() % (i < n / 2 ? 256 : 127));
        }
    }
    if (!input) { packed[n / 2] = 128; }
    std::vector<float> x(cols), y(rows);
    for (auto& value : x) { value = std::generate_canonical<float, 24>(rng) * 2.0F - 1.0F; }
    if (reader) {
        std::vector<std::uint8_t> loaded(packed.size());
        const auto split = prefix.rfind('/');
        if (split == std::string::npos) { throw std::invalid_argument("missing Nano expert id"); }
        const models::mistral5::NanoExpertTable table(*reader, prefix.substr(0, split));
        const auto value = table.read(std::stoul(prefix.substr(split + 1)), rows == 768,
                                      std::as_writable_bytes(std::span(loaded)));
        if (value != multiplier || loaded != packed) { throw std::runtime_error("Nano artifact differs from source"); }
        packed.swap(loaded);
    }
    std::uint8_t* w = nullptr;
    float *dx = nullptr, *dy = nullptr;
    CUDA_CHECK(cudaMalloc(&w, packed.size()));
    CUDA_CHECK(cudaMalloc(&dx, cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(w, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, x.data(), cols * sizeof(float), cudaMemcpyHostToDevice));
    const auto run = [&] {
        models::mistral5::kernels::matvec_nano_nvfp4(w, w + n / 2, multiplier, rows, cols, dx, dy, nullptr);
    };
    run();
    CUDA_CHECK(cudaMemcpy(y.data(), dy, rows * sizeof(float), cudaMemcpyDeviceToHost));

    // Warm resident weights. These timings include launch gaps and may hit L2.
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    constexpr int repetitions = 128;
    std::array<float, 5> times{};
    for (auto& sample : times) {
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < repetitions; ++i) { run(); }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&sample, start, stop));
        sample *= 1000.0F / repetitions;
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::sort(times.begin(), times.end());
    CUDA_CHECK(cudaFree(w));
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));
    double error = 0, norm = 0;
    for (int r = 0; r < rows; ++r) {
        double expected = 0;
        for (int c = 0; c < cols; ++c) {
            const auto i = std::size_t(r) * cols + c;
            expected += code(packed[i / 2] >> (4 * (i % 2))) * scale(packed[n / 2 + i / 16]) * multiplier * x[c];
        }
        error += (expected - y[r]) * (expected - y[r]);
        norm += expected * expected;
    }
    const double relative = norm == 0 ? std::sqrt(error) : std::sqrt(error / norm);
    std::cout << rows << " x " << cols << " median_us " << times[2] << " relative L2 " << relative << '\n';
    if (!(relative < 2e-6)) { throw std::runtime_error("NVFP4 projection mismatch"); }
}

} // namespace

int main(int argc, char** argv) try {
    CUDA_CHECK(cudaSetDevice(argc > 1 ? std::stoi(argv[1]) : 0));
    std::ifstream input;
    if (argc > 2) { input.open(argv[2], std::ios::binary); }
    if (argc == 4 || argc > 5) { throw std::invalid_argument("expected device fixture [artifact prefix]"); }
    std::unique_ptr<artifact::Reader> reader;
    if (argc == 5) {
        const auto start = std::chrono::steady_clock::now();
        reader = std::make_unique<artifact::Reader>(argv[3]);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "directory_ms " << std::chrono::duration<double, std::milli>(elapsed).count() << '\n';
    }
    const std::string prefix = argc == 5 ? argv[4] : "";
    check(4096, 768, argc > 2 ? &input : nullptr, reader.get(), prefix);
    check(768, 4096, argc > 2 ? &input : nullptr, reader.get(), prefix);
    if (argc > 2 && input.peek() != EOF) { throw std::runtime_error("trailing bytes in fixture"); }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
