#include <algorithm>
#include "core/device.h"
#include "models/mistral5/kernels.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
namespace k = models::mistral5::kernels;

namespace {
constexpr int latent = 768, width = 4096;
constexpr int elements = latent * width;

template<class T>
T* upload(const std::vector<T>& data) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(T) * data.size()));
    CUDA_CHECK(cudaMemcpy(p, data.data(), sizeof(T) * data.size(), cudaMemcpyHostToDevice));
    return p;
}

struct Matrix {
    std::vector<std::uint8_t> bytes;
    float multiplier;
    std::uint8_t* device;

    Matrix(std::mt19937& rng, float factor) : bytes(elements * 9 / 16 + sizeof(float)), multiplier(factor) {
        for (int i = 0; i < elements * 9 / 16; ++i) {
            bytes[i] = static_cast<std::uint8_t>(rng() % (i < elements / 2 ? 256 : 127));
        }
        bytes[elements / 2] = 128;
        std::memcpy(bytes.data() + elements * 9 / 16, &factor, sizeof(float));
        device = upload(bytes);
    }
    ~Matrix() { cudaFree(device); }

    double dot(int row, int cols, const float* x) const {
        constexpr double levels[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
        double sum = 0;
        for (int c = 0; c < cols; ++c) {
            const int i = row * cols + c;
            const int code = bytes[i / 2] >> (4 * (i % 2));
            const int s = bytes[elements / 2 + i / 16] & 127;
            const int exponent = s >> 3;
            const double scale = std::ldexp(double((exponent ? 8 : 0) + (s & 7)), exponent ? exponent - 10 : -9);
            sum += (code & 8 ? -1 : 1) * levels[code & 7] * scale * x[c];
        }
        return sum * multiplier;
    }
};

void check(const float* device, const std::vector<double>& expected, double tolerance) {
    std::vector<float> actual(expected.size());
    CUDA_CHECK(cudaMemcpy(actual.data(), device, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double error = 0, norm = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double diff = expected[i] - actual[i];
        error += diff * diff;
        norm += expected[i] * expected[i];
    }
    const double relative = std::sqrt(error / norm);
    std::cout << "relative L2 " << relative << '\n';
    if (!(relative < tolerance)) { throw std::runtime_error("Nano grouped projection mismatch"); }
}
} // namespace

int main(int argc, char** argv) try {
    CUDA_CHECK(cudaSetDevice(argc > 1 ? std::stoi(argv[1]) : 0));
    std::mt19937 rng(37);
    Matrix up[] = {{rng, .00031F}, {rng, .00042F}};
    Matrix down[] = {{rng, .00021F}, {rng, .00033F}};
    std::vector<float> x(2 * latent);
    for (float& v : x) { v = std::generate_canonical<float, 24>(rng) * 2 - 1; }
    auto* dx = upload(x);
    auto* hidden = upload(std::vector<float>(65 * width));
    auto* rows = upload(std::vector<float>(40 * latent));
    auto* sum = upload(std::vector<float>(4 * latent));
    std::vector<double> expected(65 * width);
    for (int r = 0; r < width; ++r) {
        expected[r] = up[0].dot(r, latent, x.data() + latent);
        const double value = up[1].dot(r, latent, x.data());
        for (int t = 1; t <= 64; ++t) { expected[t * width + r] = value; }
    }
    for (bool tensor : {false, true}) {
        std::vector<k::MatmatSlice> slices{{up[0].device, 2, 1}, {up[1].device, 3, tensor ? 64 : 32}};
        if (!tensor) { slices.push_back({up[1].device, 35, 32}); }
        auto* jobs = upload(slices);
        std::vector<int> mapping(67);
        mapping[2] = 1;
        auto* gather = upload(mapping);
        CUDA_CHECK(cudaMemset(hidden, 0xff, expected.size() * sizeof(float)));
        k::matmat_slices(QType::NVFP4_MUL, jobs, static_cast<int>(slices.size()), true, width, latent,
                         dx, latent, gather, hidden, width, 2, nullptr, tensor);
        check(hidden, expected, tensor ? 8e-4 : 2e-6);
        CUDA_CHECK(cudaFree(gather));
        CUDA_CHECK(cudaFree(jobs));
    }

    std::vector<float> input(2 * width);
    for (float& v : input) { v = std::generate_canonical<float, 24>(rng) * 2 - 1; }
    CUDA_CHECK(cudaMemcpy(hidden, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    auto* projections = upload<k::MatmatSlice>({{down[0].device, 2, 1}, {down[1].device, 3, 1}});
    std::vector<double> projected(2 * latent);
    for (int e = 0; e < 2; ++e) {
        for (int r = 0; r < latent; ++r) {
            projected[e * latent + r] = down[e].dot(r, width, input.data() + e * width);
        }
    }
    for (bool tensor : {false, true}) {
        CUDA_CHECK(cudaMemset(rows, 0xff, projected.size() * sizeof(float)));
        k::matmat_slices(QType::NVFP4_MUL, projections, 2, false, latent, width, hidden, width,
                         nullptr, rows, latent, 2, nullptr, tensor);
        check(rows, projected, tensor ? 8e-4 : 2e-6);
    }
    CUDA_CHECK(cudaFree(projections));

    k::DecodeExperts batch{};
    batch.count = 2;
    batch.nano = true;
    std::vector<double> result(latent);
    for (int e = 0; e < 2; ++e) {
        batch.up[e] = up[e].device;
        batch.down[e] = down[e].device;
        batch.scale[e] = e ? .7F : .3F;
        std::vector<float> h(width);
        for (int r = 0; r < width; ++r) {
            const double v = 2 * std::tanh(up[e].dot(r, latent, x.data()) / 2);
            h[r] = v > 0 ? static_cast<float>(v * v) : 0;
        }
        for (int r = 0; r < latent; ++r) { result[r] += batch.scale[e] * down[e].dot(r, width, h.data()); }
    }
    k::decode_experts(batch, latent, width, 2, dx, hidden, rows, sum, nullptr);
    check(sum, result, 3e-6);
    k::DecodeExperts jobs[4]{batch, {}, batch, batch};
    std::vector<float> repeated(4 * latent);
    for (int i = 0; i < 4; ++i) { std::copy_n(x.begin(), latent, repeated.begin() + i * latent); }
    auto* all = upload(repeated);
    std::vector<double> expected_window(4 * latent);
    for (int i : {0, 2, 3}) { std::copy(result.begin(), result.end(), expected_window.begin() + i * latent); }
    k::decode_nano_window(jobs, 4, latent, width, 2, all, hidden, rows, sum, nullptr);
    check(sum, expected_window, 3e-6);
    auto* device_jobs = upload(std::vector<k::DecodeExperts>(jobs, jobs+4));
    CUDA_CHECK(cudaMemset(sum, 0xff, 4*latent*sizeof(float)));
    k::nano_device_jobs(device_jobs, 4, batch.count, 2, all, hidden, rows, sum, nullptr);
    check(sum, expected_window, 3e-6);
    CUDA_CHECK(cudaFree(device_jobs));
    // Two pinned partial sums, optional device subtotal. Check the original
    // reduction order and all combinations of empty contributor groups.
    float* pinned = nullptr;
    CUDA_CHECK(cudaHostAlloc(&pinned, 8 * latent * sizeof(float), cudaHostAllocPortable));
    std::vector<float> subtotal(4 * latent);
    std::mt19937 samples(81);
    for (int i = 0; i < 4*latent; ++i) {
        pinned[i] = float(int(samples() & 31)-16) / 8;
        pinned[4*latent+i] = float(int(samples() & 63)-32) / 16;
        subtotal[i] = float(int(samples() & 127)-64) / 32;
    }
    auto* device_sum = upload(subtotal);
    for (int mask = 0; mask < 4; ++mask) {
        std::vector<double> oracle(4 * latent);
        for (int i = 0; i < 4*latent; ++i)
            oracle[i] = double(pinned[i]) + (mask&1 ? subtotal[i] : 0) + (mask&2 ? pinned[4*latent+i] : 0);
        k::nano_merge_rows(pinned, mask&1 ? device_sum : nullptr, mask&2 ? pinned+4*latent : nullptr,
                           sum, 4*latent, nullptr);
        check(sum, oracle, 1e-8);
    }
    k::nano_router_rows(device_sum, 3*latent, device_sum+3*latent, latent, pinned, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!std::equal(subtotal.begin(), subtotal.end(), pinned)) throw std::runtime_error("router readback mismatch");
    CUDA_CHECK(cudaFree(device_sum));
    CUDA_CHECK(cudaFreeHost(pinned));
    auto* workspace = upload(std::vector<unsigned char>(k::nano_mma_scratch(4)));
    // Distinct inputs, a CPU-only token and the very last scratch slot.
    auto edge = batch;
    edge.count = k::DecodeExperts::limit;
    for (int e = 2; e < edge.count; ++e) {
        edge.up[e] = batch.up[e % 2];
        edge.down[e] = batch.down[e % 2];
        edge.scale[e] = batch.scale[e % 2];
    }
    k::DecodeExperts mixed[4]{batch, {}, batch, edge};
    std::copy_n(x.begin() + latent, latent, repeated.begin() + 2 * latent);
    std::fill_n(repeated.begin() + 2 * latent, 16, 0.f);
    for (int j = 3 * latent; j < 4 * latent; ++j) { repeated[j] *= -0.5f; }
    CUDA_CHECK(cudaMemcpy(all, repeated.data(), repeated.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::fill(expected_window.begin(), expected_window.end(), 0.);
    std::vector<double> activation[4][2];
    for (int t : {0, 2, 3}) {
        for (int e = 0; e < 2; ++e) {
            std::vector<float> h(width);
            for (int r = 0; r < width; ++r) {
                const double v = 2 * std::tanh(up[e].dot(r, latent, repeated.data() + t * latent) / 2);
                activation[t][e].push_back(v > 0 ? v * v : 0);
                h[r] = static_cast<float>(activation[t][e].back());
            }
            for (int r = 0; r < latent; ++r) {
                expected_window[t * latent + r] += (mixed[t].count / 2) * double(batch.scale[e]) * down[e].dot(r, width, h.data());
            }
        }
    }
    for (int terms : {8, 2}) {
        CUDA_CHECK(cudaMemset(workspace, 0xff, k::nano_mma_scratch(4)));
        CUDA_CHECK(cudaMemset(hidden, 0xff, 4 * k::DecodeExperts::limit * width * sizeof(float)));
        CUDA_CHECK(cudaMemset(rows, 0xff, 4 * k::DecodeExperts::limit * latent * sizeof(float)));
        CUDA_CHECK(cudaMemset(sum, 0xff, 4 * latent * sizeof(float)));
        k::decode_nano_window(mixed, 4, latent, width, 2, all, hidden, rows, sum, nullptr, workspace, terms);
        check(sum, expected_window, terms == 8 ? 4e-6 : 0.04);
        for (int t : {0, 2, 3}) {
            for (int e = 0; e < mixed[t].count; ++e) {
                check(hidden + (t * k::DecodeExperts::limit + e) * width, activation[t][e % 2], terms == 8 ? 4e-6 : 0.04);
            }
        }
    }
    for (int i = 0; i < 4; ++i) { std::copy_n(x.begin(), latent, repeated.begin() + i * latent); }
    CUDA_CHECK(cudaMemcpy(all, repeated.data(), repeated.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (int terms : {0, 2, 8}) {
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        for (int i = -10; i < 200; ++i) {
            if (!i) { CUDA_CHECK(cudaEventRecord(start)); }
            k::decode_nano_window(jobs, 4, latent, width, 2, all, hidden, rows, sum, nullptr, terms ? workspace : nullptr, terms);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        std::cout << (terms ? "MMA " : "SIMT ") << terms << " terms " << ms * 5 << " us/window\n";
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }
    CUDA_CHECK(cudaFree(workspace));
    CUDA_CHECK(cudaFree(all));
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(hidden));
    CUDA_CHECK(cudaFree(rows));
    CUDA_CHECK(cudaFree(sum));
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
