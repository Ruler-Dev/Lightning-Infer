// Mistral 5 one-token matrix-vector kernels against an FP64 product over exactly decoded weights
// (random valid Q8_0, IQ2_XXS and Q2_K blocks at Flash shapes), with timings.
//   infernix_mistral5_kernels_test [device [int8 | int8-long | pair-only]]
#include "core/device.h"
#include "models/mistral5/kernels.h"
#include "ops/linear/gguf/blocks_cpu.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <algorithm>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::models::mistral5;

namespace {

constexpr std::uint16_t kHalves[] = {0x2000, 0x2400, 0x1C00, 0x2200}; // small positive FP16 scales

struct Format {
    const char* name;
    QType type;
    std::size_t block_values, block_bytes;
    std::vector<std::size_t> halves; // byte offsets of the FP16 fields of a block
    void (*run)(const void*, int, int, const float*, float*, cudaStream_t);
};

bool check(const Format& f, int rows, int cols, std::mt19937_64& rng, bool pair_only = false) {
    const std::size_t bytes = std::size_t(rows) * cols / f.block_values * f.block_bytes;
    std::vector<std::byte> host(bytes);
    for (std::size_t at = 0; at + 8 <= bytes; at += 8) {
        const std::uint64_t word = rng();
        std::memcpy(host.data() + at, &word, 8);
    }
    for (std::size_t offset = 0; offset < bytes; offset += f.block_bytes) {
        for (const std::size_t at : f.halves) {
            const std::uint16_t value = kHalves[rng() % 4];
            std::memcpy(host.data() + offset + at, &value, 2);
        }
    }
    const bool planes = f.run == kernels::matvec_q8_0_pair_planes;
    const int tokens = planes || f.run == kernels::matvec_q8_0_pair ? 2 : 1;
    std::vector<float> x(tokens * cols), got(tokens * rows);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (float& value : x) { value = normal(rng); }
    // Oracle on a sample of rows (the whole matrix for small ones).
    const int step = rows > 4096 ? rows / 1024 : 1;
    std::vector<float> decoded(cols);
    std::vector<double> want(tokens * rows, 0.0);
    const std::size_t row_bytes = bytes / rows;
    for (int r = 0; r < rows; r += step) {
        ops::gguf::decode_blocks(f.type, std::span(host).subspan(r * row_bytes, row_bytes), decoded);
        for (int t = 0; t < tokens; ++t) {
            double sum = 0;
            for (int c = 0; c < cols; ++c) { sum += static_cast<double>(decoded[c]) * x[t * cols + c]; }
            want[t * rows + r] = sum;
        }
    }
    void *weight = nullptr, *dx = nullptr, *dout = nullptr;
    CUDA_CHECK(cudaMalloc(&weight, bytes));
    CUDA_CHECK(cudaMalloc(&dx, x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dout, got.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(weight, host.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<std::byte> packed;
    if (planes) {
        packed.resize(bytes);
        const auto count = bytes / 34;
        for (std::size_t i = 0; i < count; ++i) {
            std::memcpy(packed.data() + 32 * i, host.data() + 34 * i + 2, 32);
            std::memcpy(packed.data() + 32 * count + 2 * i, host.data() + 34 * i, 2);
        }
        CUDA_CHECK(cudaMemcpy(weight, packed.data(), bytes, cudaMemcpyHostToDevice));
    }
    f.run(weight, rows, cols, static_cast<float*>(dx), static_cast<float*>(dout), nullptr);
    CUDA_CHECK(cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double relative = 0;
    for (int t = 0; t < tokens; ++t) {
        double error = 0, norm = 0;
        for (int r = 0; r < rows; r += step) {
            const int i = t * rows + r;
            error += (got[i] - want[i]) * (got[i] - want[i]);
            norm += want[i] * want[i];
        }
        const double ratio = std::sqrt(error / norm);
        if (!std::isfinite(ratio)) { throw std::runtime_error("nonfinite matvec relative error"); }
        relative = std::max(relative, ratio);
    }
    if (f.run == kernels::matvec_q8_0_candidate || tokens == 2) {
        if (planes) { CUDA_CHECK(cudaMemcpy(weight, host.data(), bytes, cudaMemcpyHostToDevice)); }
        std::vector<float> baseline(got.size());
        for (int t = 0; t < tokens; ++t) {
            kernels::matvec_q8_0(weight, rows, cols, static_cast<float*>(dx) + t * cols,
                                 static_cast<float*>(dout) + t * rows, nullptr);
        }
        CUDA_CHECK(cudaMemcpy(baseline.data(), dout, baseline.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(baseline.data(), got.data(), got.size() * sizeof(float))) {
            throw std::runtime_error(std::string(f.name) + " differs from serial Q8_0");
        }
    }
    if (f.run == kernels::matvec_q8_0_pair && cols%256==0) {
        std::vector<float> trial(got.size());
        for (int mode = 0; mode <= 8; ++mode) {
            if (pair_only && mode != 1 && mode != 7 && mode != 8) { continue; }
            const auto run = [&] {
                kernels::matvec_q8_0_pair_variant(weight,rows,cols,static_cast<float*>(dx),static_cast<float*>(dout),nullptr,mode);
            };
            CUDA_CHECK(cudaMemset(dout, 0xff, trial.size() * sizeof(float)));
            run();
            CUDA_CHECK(cudaMemcpy(trial.data(),dout,trial.size()*sizeof(float),cudaMemcpyDeviceToHost));
            if (std::memcmp(trial.data(),got.data(),trial.size()*sizeof(float))) {
                throw std::runtime_error("Q8 pair vector load differs from verified reference");
            }
            double timing[5];
            for (double& value : timing) {
                const auto start = std::chrono::steady_clock::now();
                for (int i=0; i<20; ++i) { run(); }
                CUDA_CHECK(cudaStreamSynchronize(nullptr));
                value = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/20;
            }
            std::sort(std::begin(timing),std::end(timing));
            std::cout << "pair load " << mode << " " << rows << "x" << cols << " us " << timing[2] << '\n';
        }
    }
    if (planes) { CUDA_CHECK(cudaMemcpy(weight, packed.data(), bytes, cudaMemcpyHostToDevice)); }
    double best = 1e9;
    for (int repeat = 0; repeat < 5; ++repeat) {
        constexpr int kCalls = 20;
        const auto start = std::chrono::steady_clock::now();
        for (int call = 0; call < kCalls; ++call) {
            f.run(weight, rows, cols, static_cast<float*>(dx), static_cast<float*>(dout), nullptr);
        }
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / kCalls);
    }
    CUDA_CHECK(cudaFree(weight));
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dout));
    std::cout << f.name << ' ' << rows << " x " << cols << ": relative L2 error " << relative << ", " << best
              << " us/call, " << static_cast<double>(bytes) / best / 1e3 << " GB/s\n";
    return relative < 1e-5;
}

// Distinct stored weights per expert, a full FP64 CPU forward and the serial
// device path as a second check on the order of the final accumulation.
bool check_decode_experts(int count, int latent, int width, float clamp) {
    std::mt19937_64 rng(20261219);
    kernels::DecodeExperts jobs{};
    jobs.count = count;
    std::vector<void*> allocations;
    const auto alloc = [&](std::size_t bytes) {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        allocations.push_back(p);
        return p;
    };
    const auto floats = [&](int n) { return static_cast<float*>(alloc(n * sizeof(float))); };
    auto* dx = floats(latent);
    auto* hidden = floats(count * width);
    auto* rows = floats(count * latent);
    auto* sum = floats(latent);
    std::vector<float> x(latent), got(latent), serial(latent);
    for (auto& v : x) { v = std::uniform_real_distribution<float>(-0.1F, 0.1F)(rng); }
    CUDA_CHECK(cudaMemcpy(dx, x.data(), latent * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(sum, 0, latent * sizeof(float)));
    std::vector<double> reference(latent), input(x.begin(), x.end());
    const auto product = [&](bool up, int n, const std::vector<double>& in, const void*& device) {
        const int stride = up ? 66 : 84;
        const auto row_bytes = in.size() / 256 * stride;
        std::vector<std::byte> packed(n * row_bytes);
        for (auto& v : packed) { v = static_cast<std::byte>(rng() & 255); }
        for (std::size_t i = 0; i < packed.size(); i += stride) {
            for (int off = up ? 0 : 80; off < (up ? 2 : 84); off += 2) {
                std::memcpy(packed.data() + i + off, &kHalves[rng() % 4], 2);
            }
        }
        void* dest = alloc(packed.size());
        device = dest;
        CUDA_CHECK(cudaMemcpy(dest, packed.data(), packed.size(), cudaMemcpyHostToDevice));
        std::vector<float> decoded(in.size());
        std::vector<double> out(n);
        for (int r = 0; r < n; ++r) {
            ops::gguf::decode_blocks(up ? QType::GGUF_IQ2_XXS : QType::GGUF_Q2_K,
                                     std::span(packed).subspan(r * row_bytes, row_bytes), decoded);
            out[r] = std::inner_product(in.begin(), in.end(), decoded.begin(), 0.0);
        }
        return out;
    };
    std::vector<float> serial_hidden(count * width), serial_rows(count * latent);
    for (int e = 0; e < count; ++e) {
        jobs.scale[e] = 0.75F / (e + 1);
        auto h = product(true, width, input, jobs.up[e]);
        for (double& v : h) {
            if (clamp > 0) { v = clamp * std::tanh(v / clamp); }
            v = v > 0 ? v * v : 0;
        }
        auto y = product(false, latent, h, jobs.down[e]);
        for (int r = 0; r < latent; ++r) { reference[r] += jobs.scale[e] * y[r]; }
        kernels::matvec_iq2_xxs(jobs.up[e], width, latent, dx, hidden, nullptr);
        kernels::sqrelu(hidden, width, clamp, nullptr);
        kernels::matvec_q2_k(jobs.down[e], latent, width, hidden, rows, nullptr);
        kernels::axpy(sum, rows, jobs.scale[e], latent, nullptr);
        CUDA_CHECK(cudaMemcpy(serial_hidden.data() + e * width, hidden, width * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(serial_rows.data() + e * latent, rows, latent * sizeof(float), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaMemcpy(serial.data(), sum, latent * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemset(hidden, 0xff, serial_hidden.size() * sizeof(float)));
    CUDA_CHECK(cudaMemset(rows, 0xff, serial_rows.size() * sizeof(float)));
    kernels::decode_experts(jobs, latent, width, clamp, dx, hidden, rows, sum, nullptr);
    CUDA_CHECK(cudaMemcpy(got.data(), sum, latent * sizeof(float), cudaMemcpyDeviceToHost));
    const auto matches = [](const std::vector<float>& expected, const float* device) {
        std::vector<float> actual(expected.size());
        const auto bytes = expected.size() * sizeof(float);
        CUDA_CHECK(cudaMemcpy(actual.data(), device, bytes, cudaMemcpyDeviceToHost));
        return std::memcmp(expected.data(), actual.data(), bytes) == 0;
    };
    const bool hidden_equal = matches(serial_hidden, hidden);
    const bool rows_equal = matches(serial_rows, rows);
    if (width == 7168) {
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        for (int trial=0; trial<5; ++trial) {
            CUDA_CHECK(cudaEventRecord(start));
            for (int k=0; k<100; ++k) { kernels::decode_experts(jobs, latent, width, clamp, dx, hidden, rows, sum, nullptr); }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            std::cout << "decode grouped us " << 10*ms << '\n';
        }
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }
    for (void* p : allocations) { CUDA_CHECK(cudaFree(p)); }
    double err = 0, norm = 0;
    for (int i = 0; i < latent; ++i) {
        const double delta = got[i] - reference[i];
        err += delta * delta;
        norm += reference[i] * reference[i];
    }
    const double relative = std::sqrt(err / norm);
    const bool equal = std::memcmp(serial.data(), got.data(), latent * sizeof(float)) == 0;
    std::cout << "grouped experts " << count << " relative L2 " << relative << " serial equal " << equal
              << " hidden equal " << hidden_equal << " rows equal " << rows_equal << '\n';
    return relative < 1e-5 && equal && hidden_equal && rows_equal;
}

// The batched attention at Flash's geometry: tensor-core forms against the FP32 ones, and the
// FP32 selection against a host top-k.
bool check_attention(bool half, int first_count, int tokens, std::mt19937_64& rng) {
    const int heads = 32, key_dim = 256, value_dim = 256, index_heads = 8, index_dim = 128, top_k = 2048;
    const int rows = first_count + tokens - 1;
    std::normal_distribution<float> normal(0.0F, 1.0F);
    const auto filled = [&](std::size_t count, float scale) {
        std::vector<float> values(count);
        for (float& value : values) { value = scale * normal(rng); }
        return values;
    };
    const auto device = [](const void* host, std::size_t bytes) {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        if (host) { CUDA_CHECK(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice)); }
        return p;
    };
    const auto cache = [&](std::size_t count, float scale) {
        const auto values = filled(count, scale);
        void* fp32        = device(values.data(), count * 4);
        if (!half) { return fp32; }
        void* fp16 = device(nullptr, count * 2);
        kernels::store_half(static_cast<float*>(fp32), fp16, static_cast<int>(count), nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(fp32));
        return fp16;
    };
    const auto queries = filled(std::size_t(tokens) * heads * key_dim, 0.6F);
    const auto index_queries = filled(std::size_t(tokens) * index_heads * index_dim, 1.0F);
    const auto index_weights = filled(std::size_t(tokens) * index_heads, 1.0F);
    kernels::AttentionBatch batch;
    batch.keys = cache(std::size_t(rows) * key_dim, 1.0F), batch.values = cache(std::size_t(rows) * value_dim, 1.0F);
    batch.index_keys = cache(std::size_t(rows) * index_dim, 1.0F);
    batch.queries       = static_cast<float*>(device(queries.data(), queries.size() * 4));
    batch.index_queries = static_cast<float*>(device(index_queries.data(), index_queries.size() * 4));
    batch.index_weights = static_cast<float*>(device(index_weights.data(), index_weights.size() * 4));
    batch.half = half, batch.heads = heads, batch.key_dim = key_dim, batch.value_dim = value_dim;
    batch.index_heads = index_heads, batch.index_dim = index_dim, batch.top_k = top_k;
    batch.first_count = first_count, batch.tokens = tokens;
    batch.scale = 1.0F / 16.0F, batch.index_scale = 1.0F / 32.0F;
    batch.index_pitch  = rows;
    batch.index_scores = static_cast<float*>(device(nullptr, std::size_t(tokens) * rows * 4));
    batch.selected     = static_cast<std::int32_t*>(device(nullptr, std::size_t(tokens) * top_k * 4));
    batch.scores       = static_cast<float*>(device(nullptr, std::size_t(tokens) * heads * top_k * 4));
    batch.out          = static_cast<float*>(device(nullptr, std::size_t(tokens) * heads * value_dim * 4));
    std::vector<float> out[2], scores(std::size_t(tokens) * rows);
    std::vector<std::int32_t> selected[2];
    double micro[2] = {};
    for (int which = 0; which < 2; ++which) {
        batch.tensor = which == 1;
        kernels::attention_tokens(batch, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto start = std::chrono::steady_clock::now();
        kernels::attention_tokens(batch, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        micro[which] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        out[which].resize(std::size_t(tokens) * heads * value_dim), selected[which].resize(std::size_t(tokens) * top_k);
        CUDA_CHECK(cudaMemcpy(out[which].data(), batch.out, out[which].size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(selected[which].data(), batch.selected, selected[which].size() * 4, cudaMemcpyDeviceToHost));
        if (which == 0) { CUDA_CHECK(cudaMemcpy(scores.data(), batch.index_scores, scores.size() * 4, cudaMemcpyDeviceToHost)); }
    }
    // The FP32 selection is the host top-k of the FP32 scores (ties to the earlier row).
    std::size_t wrong = 0, moved = 0, picked = 0;
    for (int t = 0; t < tokens; ++t) {
        const int count = first_count + t, used = std::min(count, top_k);
        std::vector<std::int32_t> order(count);
        std::iota(order.begin(), order.end(), 0);
        if (count > top_k) {
            const float* s = scores.data() + std::size_t(t) * rows;
            std::nth_element(order.begin(), order.begin() + top_k, order.end(),
                             [&](std::int32_t l, std::int32_t r) { return s[l] > s[r] || (s[l] == s[r] && l < r); });
            order.resize(top_k);
            std::sort(order.begin(), order.end());
        }
        const std::int32_t* exact  = selected[0].data() + std::size_t(t) * top_k;
        const std::int32_t* tensor = selected[1].data() + std::size_t(t) * top_k;
        for (int i = 0; i < used; ++i) { wrong += exact[i] != order[i]; }
        std::vector<std::int32_t> common;
        std::set_intersection(exact, exact + used, tensor, tensor + used, std::back_inserter(common));
        moved += used - common.size(), picked += used;
    }
    double error = 0, norm = 0;
    for (std::size_t i = 0; i < out[0].size(); ++i) {
        error += (static_cast<double>(out[1][i]) - out[0][i]) * (static_cast<double>(out[1][i]) - out[0][i]);
        norm += static_cast<double>(out[0][i]) * out[0][i];
    }
    const double relative = std::sqrt(error / norm);
    for (const void* p : {batch.keys, batch.values, batch.index_keys}) { CUDA_CHECK(cudaFree(const_cast<void*>(p))); }
    for (const float* p : {batch.queries, batch.index_queries, batch.index_weights}) { CUDA_CHECK(cudaFree(const_cast<float*>(p))); }
    for (float* p : {batch.index_scores, batch.scores, batch.out}) { CUDA_CHECK(cudaFree(p)); }
    CUDA_CHECK(cudaFree(batch.selected));
    std::cout << "attention " << (half ? "FP16" : "FP32") << " caches, rows " << first_count << "+" << tokens
              << ": selection errors " << wrong << ", tensor picks moved " << moved << " of " << picked
              << ", tensor output " << relative << " relative; FP32 " << micro[0] / tokens << " us/token, tensor "
              << micro[1] / tokens << " us/token\n";
    return wrong == 0 && relative < 5e-3 && moved * 10000 <= picked;
}

// ---- INT8 attention caches. A row is `dim` signed bytes, then an FP32 scale = max|x| / 127.

struct DeviceBytes {
    void* p = nullptr;
    explicit DeviceBytes(std::size_t bytes) {
        CUDA_CHECK(cudaMalloc(&p, bytes));
        CUDA_CHECK(cudaMemset(p, 0xFF, bytes)); // FP32 NaN, row id -1: an output left unwritten fails
    }
    DeviceBytes(const void* host, std::size_t bytes) : DeviceBytes(bytes) {
        CUDA_CHECK(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice));
    }
    ~DeviceBytes() { (void)cudaFree(p); }
    DeviceBytes(const DeviceBytes&)            = delete;
    DeviceBytes& operator=(const DeviceBytes&) = delete;
    float* floats() const { return static_cast<float*>(p); }
};

// A cache encoded by the test, so the attention oracle does not depend on store_int8.
struct Int8Rows {
    int dim = 0;
    std::vector<signed char> bytes;
    Int8Rows(int dim_, int rows) : dim(dim_), bytes(stride() * rows) {}
    std::size_t stride() const { return static_cast<std::size_t>(dim) + sizeof(float); }
    const signed char* codes(int row) const { return bytes.data() + row * stride(); }
    double scale(int row) const {
        float value;
        std::memcpy(&value, codes(row) + dim, sizeof(value));
        return value;
    }
    void set(int row, const float* x) {
        double peak = 0;
        for (int d = 0; d < dim; ++d) { peak = std::max(peak, std::abs(static_cast<double>(x[d]))); }
        const float factor = static_cast<float>(peak / 127.0);
        signed char* out   = bytes.data() + row * stride();
        for (int d = 0; d < dim; ++d) {
            const double code = factor > 0 ? std::nearbyint(x[d] / static_cast<double>(factor)) : 0.0;
            out[d]            = static_cast<signed char>(std::clamp(code, -127.0, 127.0));
        }
        std::memcpy(out + dim, &factor, sizeof(factor));
    }
    // query . row in FP64 over the exactly decoded values.
    double dot(const float* query, int row) const {
        const signed char* code = codes(row);
        double sum              = 0;
        for (int d = 0; d < dim; ++d) { sum += static_cast<double>(query[d]) * code[d]; }
        return sum * scale(row);
    }
};

// store_int8 against the exact format, appended in two calls. Rows of very different magnitude sit
// side by side, a non-finite row must have a NaN scale and zero codes and leave its neighbours alone.
bool check_int8_codec(int dim, int rows, std::mt19937_64& rng) {
    constexpr std::size_t kGuard = 256;
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN(), kInf = std::numeric_limits<float>::infinity();
    const std::size_t stride = static_cast<std::size_t>(dim) + sizeof(float), bytes = stride * rows;
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> x(static_cast<std::size_t>(rows) * dim);
    for (int r = 0; r < rows; ++r) {
        float* row = x.data() + static_cast<std::size_t>(r) * dim;
        for (int d = 0; d < dim; ++d) { row[d] = normal(rng); }
        const auto scaled = [&](float factor) { for (int d = 0; d < dim; ++d) { row[d] *= factor; } };
        switch (r % 12) { // row 0 is an ordinary one
        case 1: scaled(0.0F); break;
        case 2: row[dim - 1] = -9.0F; break; // the peak is negative, in the last column
        case 3: scaled(1e-20F); break;
        case 4: scaled(1e20F); break;
        case 5: scaled(0.0F), row[0] = 3.0F; break;
        case 6: row[dim / 2] = kNan; break;
        case 7: row[0] = kNan; break;
        case 8: row[dim - 1] = kInf; break;
        case 9: row[1] = -kInf; break;
        case 10: std::fill_n(row, dim, kNan); break;
        default: break;
        }
    }
    const DeviceBytes input(x.data(), x.size() * sizeof(float)), output(bytes + 2 * kGuard);
    auto* target    = static_cast<std::byte*>(output.p) + kGuard;
    const int first = std::max(1, rows / 3);
    std::vector<signed char> got(bytes + 2 * kGuard);
    const auto fetch = [&] { CUDA_CHECK(cudaMemcpy(got.data(), output.p, got.size(), cudaMemcpyDeviceToHost)); };
    const auto untouched = [&](std::size_t begin, std::size_t end) {
        return std::all_of(got.begin() + begin, got.begin() + end, [](signed char v) { return v == -1; });
    };
    kernels::store_int8(input.floats(), target, dim, first, nullptr);
    fetch();
    bool guards = untouched(0, kGuard) && untouched(kGuard + first * stride, got.size());
    if (first < rows) {
        kernels::store_int8(input.floats() + static_cast<std::size_t>(first) * dim, target + first * stride, dim,
                            rows - first, nullptr);
        fetch();
        guards = guards && untouched(0, kGuard) && untouched(kGuard + bytes, got.size());
    }
    int wrong_scale = 0, wrong_code = 0, lost_nan = 0;
    for (int r = 0; r < rows; ++r) {
        const float* row        = x.data() + static_cast<std::size_t>(r) * dim;
        const signed char* code = got.data() + kGuard + r * stride;
        float scale;
        std::memcpy(&scale, code + dim, sizeof(scale));
        if (!std::all_of(row, row + dim, [](float v) { return std::isfinite(v); })) {
            lost_nan += !std::isnan(scale) || !std::all_of(code, code + dim, [](signed char v) { return v == 0; });
            continue;
        }
        double peak = 0;
        for (int d = 0; d < dim; ++d) { peak = std::max(peak, std::abs(static_cast<double>(row[d]))); }
        wrong_scale += scale != static_cast<float>(peak / 127.0);
        for (int d = 0; d < dim; ++d) {
            // Half a step, plus the FP32 rounding of the scale and of the quotient.
            const double error = std::abs(static_cast<double>(code[d]) * scale - row[d]);
            wrong_code += code[d] == -128 || !(error <= 0.50002 * scale);
        }
    }
    const bool ok = guards && !wrong_scale && !wrong_code && !lost_nan;
    std::cout << "INT8 codec " << rows << " x " << dim << ": wrong scales " << wrong_scale << ", wrong codes " << wrong_code
              << ", non-finite rows not marked " << lost_nan << ", guards " << (guards ? "intact" : "OVERWRITTEN")
              << (ok ? "" : " FAIL") << '\n';
    return ok;
}

// The batched attention over INT8 caches at Flash's geometry, both forms against FP64 over the
// exactly decoded rows: every index score, the picks, every head of every token. The rows past the
// context hold NaN scales (lent expert bytes in the program) and must not be read.
// `ties`: index rows repeat five patterns, so the cut at top_k falls among equal scores.
bool check_attention_int8(int first_count, int tokens, std::mt19937_64& rng, bool ties = false) {
    constexpr int heads = 32, key_dim = 256, value_dim = 256, index_heads = 8, index_dim = 128, top_k = 2048;
    constexpr int kForeignRows   = 64;
    constexpr double kIndexError = 1e-5; // absolute, scores of order one
    struct Criterion { double relative, peak; }; // L2 error / L2 norm, largest error / RMS; per token
    constexpr Criterion criteria[] = {{1e-5, 1e-4}, {1e-3, 1e-2}}; // FP32, tensor cores (binary16)
    const int rows = first_count + tokens - 1;
    std::normal_distribution<float> normal(0.0F, 1.0F);
    const auto filled = [&](std::size_t count, float scale) {
        std::vector<float> values(count);
        for (float& value : values) { value = scale * normal(rng); }
        return values;
    };
    const auto cache = [&](int dim) {
        Int8Rows made(dim, rows + kForeignRows);
        for (int r = 0; r < rows; ++r) {
            made.set(r, filled(dim, r == 5 ? 0.0F : 0.5F * static_cast<float>(1 + r % 3)).data());
        }
        std::fill(made.bytes.begin() + rows * made.stride(), made.bytes.end(), static_cast<signed char>(-1));
        return made;
    };
    const Int8Rows keys = cache(key_dim), values = cache(value_dim);
    Int8Rows index_keys = cache(index_dim);
    const auto queries  = filled(std::size_t(tokens) * heads * key_dim, 0.6F);
    auto index_queries  = filled(std::size_t(tokens) * index_heads * index_dim, 1.0F);
    auto index_weights  = filled(std::size_t(tokens) * index_heads, 1.0F);
    if (ties) {
        // One direction at five magnitudes; head 0 looks along it, so the five scores are far apart.
        const auto base = filled(index_dim, 1.0F);
        for (int r = 0; r < rows; ++r) {
            auto row = base;
            for (float& value : row) { value *= 0.2F * static_cast<float>(1 + r % 5); }
            index_keys.set(r, row.data());
        }
        for (float& weight : index_weights) { weight = std::abs(weight); }
        for (int t = 0; t < tokens; ++t) {
            index_weights[std::size_t(t) * index_heads] = 1.0F;
            for (int d = 0; d < index_dim; ++d) {
                index_queries[std::size_t(t) * index_heads * index_dim + d] = 0.25F * base[d];
            }
        }
    }
    const DeviceBytes dk(keys.bytes.data(), keys.bytes.size()), dv(values.bytes.data(), values.bytes.size());
    const DeviceBytes di(index_keys.bytes.data(), index_keys.bytes.size());
    const DeviceBytes dq(queries.data(), queries.size() * 4), diq(index_queries.data(), index_queries.size() * 4);
    const DeviceBytes dw(index_weights.data(), index_weights.size() * 4);
    kernels::AttentionBatch batch;
    batch.keys = dk.p, batch.values = dv.p, batch.index_keys = di.p, batch.int8 = true;
    batch.queries = dq.floats(), batch.index_queries = diq.floats(), batch.index_weights = dw.floats();
    batch.heads = heads, batch.key_dim = key_dim, batch.value_dim = value_dim;
    batch.index_heads = index_heads, batch.index_dim = index_dim, batch.top_k = top_k;
    batch.first_count = first_count, batch.tokens = tokens;
    batch.scale = 1.0F / 16.0F, batch.index_scale = 1.0F / 32.0F, batch.index_pitch = rows;

    // FP64 index scores of the tokens that select.
    std::vector<std::vector<double>> want_scores(tokens);
    for (int t = 0; t < tokens; ++t) {
        const int count = first_count + t;
        if (count <= top_k) { continue; }
        want_scores[t].resize(count);
        for (int r = 0; r < count; ++r) {
            double score = 0;
            for (int h = 0; h < index_heads; ++h) {
                const std::size_t at = std::size_t(t) * index_heads + h;
                score += std::max(0.0, index_keys.dot(index_queries.data() + at * index_dim, r)) * index_weights[at];
            }
            want_scores[t][r] = score * batch.index_scale;
        }
    }
    // FP64 softmax attention of one token over the given rows: [heads][value_dim].
    const auto attend = [&](int t, const std::int32_t* picks, int used) {
        std::vector<double> out(std::size_t(heads) * value_dim), logits(used);
        for (int h = 0; h < heads; ++h) {
            const float* query = queries.data() + (std::size_t(t) * heads + h) * key_dim;
            for (int i = 0; i < used; ++i) { logits[i] = keys.dot(query, picks[i]) * batch.scale; }
            const double top  = *std::max_element(logits.begin(), logits.end());
            double* sum       = out.data() + std::size_t(h) * value_dim;
            double total      = 0;
            for (int i = 0; i < used; ++i) {
                const double weight = std::exp(logits[i] - top), scaled = weight * values.scale(picks[i]);
                const signed char* code = values.codes(picks[i]);
                total += weight;
                for (int d = 0; d < value_dim; ++d) { sum[d] += scaled * code[d]; }
            }
            for (int d = 0; d < value_dim; ++d) { sum[d] /= total; }
        }
        return out;
    };

    bool ok = true;
    std::vector<std::vector<std::int32_t>> known_picks(tokens);
    std::vector<std::vector<double>> known(tokens);
    for (const bool tensor : {false, true}) {
        const DeviceBytes scores(std::size_t(tokens) * rows * 4), picked(std::size_t(tokens) * top_k * 4);
        const DeviceBytes scratch(std::size_t(tokens) * heads * top_k * 4), out(std::size_t(tokens) * heads * value_dim * 4);
        batch.tensor       = tensor;
        batch.index_scores = scores.floats(), batch.scores = scratch.floats(), batch.out = out.floats();
        batch.selected     = static_cast<std::int32_t*>(picked.p);
        kernels::attention_tokens(batch, nullptr);
        std::vector<float> got_scores(std::size_t(tokens) * rows), got(std::size_t(tokens) * heads * value_dim);
        std::vector<std::int32_t> selected(std::size_t(tokens) * top_k);
        CUDA_CHECK(cudaMemcpy(got_scores.data(), scores.p, got_scores.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(selected.data(), picked.p, selected.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got.data(), out.p, got.size() * 4, cudaMemcpyDeviceToHost));

        std::size_t wrong_scores = 0, wrong_picks = 0, nonfinite = 0;
        double score_error = 0, relative = 0, peak = 0; // worst token
        for (int t = 0; t < tokens; ++t) {
            const int count = first_count + t, used = std::min(count, top_k);
            const std::int32_t* picks = selected.data() + std::size_t(t) * top_k;
            // Distinct, ascending, causal rows; without an index, all of them.
            std::size_t invalid = 0;
            for (int i = 0; i < used; ++i) {
                invalid += picks[i] < 0 || picks[i] >= count || (i && picks[i] <= picks[i - 1]) || (count <= top_k && picks[i] != i);
            }
            if (invalid) {
                wrong_picks += invalid;
                continue; // no oracle for rows that do not exist
            }
            if (count > top_k) {
                const auto& want = want_scores[t];
                for (int r = 0; r < count; ++r) {
                    const double error = std::abs(got_scores[std::size_t(t) * rows + r] - want[r]);
                    wrong_scores += !(error <= kIndexError);
                    score_error = std::max(score_error, error);
                }
                if (ties) {
                    std::vector<std::int32_t> order(count);
                    std::iota(order.begin(), order.end(), 0);
                    std::stable_sort(order.begin(), order.end(), [&](std::int32_t l, std::int32_t r) { return want[l] > want[r]; });
                    order.resize(top_k);
                    std::sort(order.begin(), order.end());
                    for (int i = 0; i < top_k; ++i) { wrong_picks += picks[i] != order[i]; }
                } else {
                    // Two scores within the index error of the oracle may swap, no others.
                    double lowest = std::numeric_limits<double>::infinity();
                    for (int i = 0; i < top_k; ++i) { lowest = std::min(lowest, want[picks[i]]); }
                    for (int r = 0, i = 0; r < count; ++r) {
                        if (i < top_k && picks[i] == r) { ++i; }
                        else { wrong_picks += want[r] > lowest + 2 * kIndexError; }
                    }
                }
            }
            // The output is judged over the rows the kernel picked, which passed or failed above.
            if (known_picks[t].empty() || !std::equal(known_picks[t].begin(), known_picks[t].end(), picks)) {
                known_picks[t].assign(picks, picks + used);
                known[t] = attend(t, picks, used);
            }
            double error = 0, norm = 0, largest = 0;
            for (std::size_t i = 0; i < known[t].size(); ++i) {
                const float value = got[std::size_t(t) * heads * value_dim + i];
                if (!std::isfinite(value)) { ++nonfinite; continue; }
                const double difference = std::abs(value - known[t][i]);
                error += difference * difference, norm += known[t][i] * known[t][i];
                largest = std::max(largest, difference);
            }
            if (norm > 0) {
                relative = std::max(relative, std::sqrt(error / norm));
                peak     = std::max(peak, largest / std::sqrt(norm / static_cast<double>(known[t].size())));
            }
        }
        const Criterion& limit = criteria[tensor];
        const bool pass = !wrong_scores && !wrong_picks && !nonfinite && relative <= limit.relative && peak <= limit.peak;
        std::cout << "attention INT8 " << (tensor ? "tensor" : "FP32") << (ties ? " ties" : "") << ", rows " << first_count
                  << "+" << tokens << ": index scores off " << wrong_scores << " (largest error " << score_error
                  << "), wrong picks " << wrong_picks << ", non-finite outputs " << nonfinite << ", worst token relative L2 "
                  << relative << ", largest error / RMS " << peak << (pass ? "" : " FAIL") << '\n';
        ok = pass && ok;
    }
    return ok;
}

bool check_int8_caches(std::mt19937_64& rng) {
    bool ok = true;
    for (const int dim : {128, 256}) {
        for (const int rows : {1, 71}) { ok = check_int8_codec(dim, rows, rng) && ok; }
    }
    // One row, partial tiles, both sides of the index threshold, a batch across it, long context.
    const int shapes[][2] = {{1, 1}, {1, 70}, {2047, 1}, {2048, 1}, {2049, 1}, {2049, 9}, {2040, 20}, {30000, 64}};
    for (const auto& shape : shapes) { ok = check_attention_int8(shape[0], shape[1], rng) && ok; }
    return check_attention_int8(4099, 3, rng, true) && ok;
}

bool check_conv_history(int tokens, int kernel, std::mt19937_64& rng) {
    constexpr int channels = 259;
    const int history_size = (kernel - 1) * channels;
    std::vector<float> sequence(history_size + tokens * channels), taps(kernel * channels);
    std::uniform_real_distribution<float> sample(-1, 1);
    for (auto& x : sequence) { x = sample(rng); }
    for (auto& x : taps) { x = sample(rng); }
    // Keep x separate from the rolling history logically, but adjacent in memory.
    float* buffer = nullptr;
    CUDA_CHECK(cudaMalloc(&buffer, (sequence.size() + taps.size() + history_size + tokens * channels) * sizeof(float)));
    auto* weights = buffer + sequence.size();
    auto* snap = weights + taps.size();
    auto* out = snap + history_size;
    CUDA_CHECK(cudaMemcpy(buffer, sequence.data(), sequence.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(weights, taps.data(), taps.size() * sizeof(float), cudaMemcpyHostToDevice));
    kernels::conv_silu(buffer, buffer + history_size, weights, channels, kernel, out, tokens, nullptr, snap);
    std::vector<float> first(history_size), last(history_size), values(tokens * channels);
    CUDA_CHECK(cudaMemcpy(first.data(), snap, history_size * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(last.data(), buffer, history_size * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(values.data(), out, values.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(buffer));
    bool ok = std::equal(first.begin(), first.end(), sequence.begin() + channels) &&
              std::equal(last.begin(), last.end(), sequence.begin() + tokens * channels);
    for (int i = 0; i < tokens * channels; ++i) {
        double sum = 0;
        for (int j = 0; j < kernel; ++j) {
            sum += double(sequence[i + j * channels]) * taps[(i % channels) * kernel + j];
        }
        ok = ok && std::abs(values[i] - sum / (1.0 + std::exp(-sum))) < 1e-6;
    }
    std::cout << "conv history, " << tokens << " tokens, " << kernel << " taps: " << (ok ? "PASS" : "FAIL") << '\n';
    return ok;
}

// The register scan of the recurrent mixer against the plain kernel, Flash's geometry.
bool check_gdp(int tokens, std::mt19937_64& rng, int key_dim = 128) {
    const kernels::GdpGeometry g{40, key_dim, 64, 3, -0.05F};
    std::normal_distribution<float> normal(0.0F, 1.0F);
    const auto filled = [&](std::size_t count, float scale) {
        std::vector<float> values(count);
        for (float& value : values) { value = scale * normal(rng); }
        return values;
    };
    const std::size_t T = tokens, H = g.heads;
    const auto state0 = filled(H * g.key_dim * g.value_dim, 0.5F), q = filled(T * H * g.key_dim, 0.1F);
    const auto k = filled(T * H * g.steps * g.key_dim, 0.09F), v = filled(T * H * g.steps * g.value_dim, 1.0F);
    const auto decay = filled(T * H, 1.0F), beta = filled(T * H * g.steps, 1.0F), a_log = filled(H, 0.5F), dt = filled(H, 0.5F);
    const auto device = [](const std::vector<float>& host) {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, host.size() * 4));
        CUDA_CHECK(cudaMemcpy(p, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
        return static_cast<float*>(p);
    };
    float *dq = device(q), *dk = device(k), *dv = device(v), *dd = device(decay), *db = device(beta), *da = device(a_log),
          *dt_ = device(dt);
    std::vector<float> out[2], state[2];
    std::vector<float> first;
    float* snapshot = tokens == 2 ? device(state0) : nullptr;
    double micro[2] = {};
    for (int which = 0; which < 2; ++which) {
        float* ds   = device(state0);
        float* dout = device(std::vector<float>(T * H * g.value_dim));
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto start = std::chrono::steady_clock::now();
        if (which) {
            kernels::gdp_update(g, ds, dq, dk, dv, dd, db, da, dt_, dout, tokens, nullptr, snapshot);
        } else {
            kernels::gdp_update_reference(g, ds, dq, dk, dv, dd, db, da, dt_, dout, tokens, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        micro[which] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        out[which].resize(T * H * g.value_dim), state[which].resize(state0.size());
        CUDA_CHECK(cudaMemcpy(out[which].data(), dout, out[which].size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(state[which].data(), ds, state0.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(ds));
        CUDA_CHECK(cudaFree(dout));
    }
    bool exact = true;
    if (snapshot) {
        first.resize(state0.size());
        CUDA_CHECK(cudaMemcpy(first.data(), snapshot, first.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(snapshot));
        CUDA_CHECK(cudaMemcpy(dd, decay.data(), decay.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, beta.data(), beta.size() * sizeof(float), cudaMemcpyHostToDevice));
        auto* ds = device(state0);
        auto* dout = device(std::vector<float>(H * g.value_dim));
        std::vector<float> serial(state0.size()), row(H * g.value_dim);
        for (int t = 0; t < 2; ++t) {
            kernels::gdp_update(g, ds, dq + t * H * g.key_dim, dk + t * H * g.steps * g.key_dim,
                                dv + t * H * g.steps * g.value_dim, dd + t * H, db + t * H * g.steps,
                                da, dt_, dout, 1, nullptr);
            CUDA_CHECK(cudaMemcpy(serial.data(), ds, serial.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(row.data(), dout, row.size() * sizeof(float), cudaMemcpyDeviceToHost));
            exact = exact && serial == (t ? state[1] : first) && std::equal(row.begin(), row.end(), out[1].begin() + t * row.size());
        }
        CUDA_CHECK(cudaFree(ds));
        CUDA_CHECK(cudaFree(dout));
        // Independent double-precision recurrence for the checkpointed row.
        double err = 0, norm = 0;
        for (int h = 0; h < g.heads; ++h) {
            const double log_decay = -std::exp(double(a_log[h])) * std::log1p(std::exp(double(decay[h]) + dt[h]));
            const double scale = std::exp(std::max(double(g.decay_lower_bound), log_decay));
            for (int j = 0; j < g.value_dim; ++j) {
                std::vector<double> column(g.key_dim);
                const auto at = [&](int i) { return (h * g.key_dim + i) * g.value_dim + j; };
                for (int i = 0; i < g.key_dim; ++i) { column[i] = scale * state0[at(i)]; }
                for (int step = 0; step < g.steps; ++step) {
                    const int u = h * g.steps + step;
                    const auto key = k.begin() + u * g.key_dim;
                    const double dot = std::inner_product(column.begin(), column.end(), key, 0.0);
                    const double correction = (v[u * g.value_dim + j] - dot) / (1 + std::exp(-double(beta[u])));
                    for (int i = 0; i < g.key_dim; ++i) { column[i] += key[i] * correction; }
                }
                for (int i = 0; i < g.key_dim; ++i) {
                    const double diff = column[i] - first[at(i)];
                    err += diff * diff;
                    norm += column[i] * column[i];
                }
            }
        }
        std::cout << "GDP checkpoint dim " << g.key_dim << " serial equal " << exact
                  << ", FP64 relative " << std::sqrt(err / norm) << '\n';
        exact = exact && std::sqrt(err / norm) < 1e-5;
    }
    for (float* p : {dq, dk, dv, dd, db, da, dt_}) { CUDA_CHECK(cudaFree(p)); }
    const auto relative = [](const std::vector<float>& a, const std::vector<float>& b) {
        double error = 0, norm = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            error += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
            norm += static_cast<double>(b[i]) * b[i];
        }
        return std::sqrt(error / norm);
    };
    const double eo = relative(out[1], out[0]), es = relative(state[1], state[0]);
    std::cout << "recurrent scan, " << tokens << " tokens: output " << eo << ", state " << es << " relative; plain "
              << micro[0] / tokens << " us/token, scan " << micro[1] / tokens << " us/token\n";
    return exact && eo < 1e-4 && es < 1e-4;
}

// The token-batched product with a row indirection: out[t] = W x[rows[t]].
// `direct`: tokens read their own rows of x (no index table), the dense projections' call.
bool check_tokens(const Format& f, int rows, int cols, int tokens, std::mt19937_64& rng, bool tensor = false,
                  bool direct = false) {
    const std::size_t bytes = std::size_t(rows) * cols / f.block_values * f.block_bytes;
    std::vector<std::byte> host(bytes);
    for (std::size_t at = 0; at + 8 <= bytes; at += 8) {
        const std::uint64_t word = rng();
        std::memcpy(host.data() + at, &word, 8);
    }
    for (std::size_t offset = 0; offset < bytes; offset += f.block_bytes) {
        for (const std::size_t at : f.halves) {
            const std::uint16_t value = kHalves[rng() % 4];
            std::memcpy(host.data() + offset + at, &value, 2);
        }
    }
    const int sources = tokens + 3;
    std::vector<float> x(std::size_t(sources) * cols), got(std::size_t(tokens) * rows);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (float& value : x) { value = normal(rng); }
    std::vector<std::int32_t> index(tokens);
    for (auto& value : index) { value = static_cast<std::int32_t>(rng() % sources); }
    if (direct) { std::iota(index.begin(), index.end(), 0); }
    void *weight = nullptr, *dx = nullptr, *dout = nullptr, *dindex = nullptr;
    CUDA_CHECK(cudaMalloc(&weight, bytes));
    CUDA_CHECK(cudaMalloc(&dx, x.size() * 4));
    CUDA_CHECK(cudaMalloc(&dout, got.size() * 4));
    CUDA_CHECK(cudaMalloc(&dindex, index.size() * 4));
    CUDA_CHECK(cudaMemcpy(weight, host.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dindex, index.data(), index.size() * 4, cudaMemcpyHostToDevice));
    const auto run = [&] {
        kernels::matmat(f.type, weight, rows, cols, static_cast<float*>(dx), cols,
                        direct ? nullptr : static_cast<std::int32_t*>(dindex),
                        static_cast<float*>(dout), rows, tokens, nullptr, tensor);
    };
    run();
    CUDA_CHECK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
    // The same call must give the same bits every time.
    std::vector<float> again(got.size());
    int unstable = 0;
    for (int repeat = 0; repeat < (tokens <= 70 ? 300 : 3); ++repeat) {
        run();
        CUDA_CHECK(cudaMemcpy(again.data(), dout, again.size() * 4, cudaMemcpyDeviceToHost));
        unstable += std::memcmp(again.data(), got.data(), got.size() * 4) != 0;
    }
    if (unstable) { std::cout << "UNSTABLE: " << unstable << " repeats differ\n"; }
    const int step = rows > 512 ? rows / 128 : 1;
    std::vector<float> decoded(cols);
    const std::size_t row_bytes = bytes / rows;
    double error = 0, norm = 0;
    for (int r = 0; r < rows; r += step) {
        ops::gguf::decode_blocks(f.type, std::span(host).subspan(r * row_bytes, row_bytes), decoded);
        for (int t = 0; t < tokens; ++t) {
            const float* xt = x.data() + std::size_t(index[t]) * cols;
            double sum = 0;
            for (int c = 0; c < cols; ++c) { sum += static_cast<double>(decoded[c]) * xt[c]; }
            const double difference = got[std::size_t(t) * rows + r] - sum;
            error += difference * difference;
            norm += sum * sum;
        }
    }
    const double relative = std::sqrt(error / norm);
    double best = 1e9;
    for (int repeat = 0; repeat < 3; ++repeat) {
        const auto start = std::chrono::steady_clock::now();
        for (int call = 0; call < 4; ++call) { run(); }
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 4);
    }
    CUDA_CHECK(cudaFree(weight));
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dout));
    CUDA_CHECK(cudaFree(dindex));
    std::cout << (tensor ? "tensor " : "") << (direct ? "direct " : "") << f.name << ' ' << rows << " x " << cols << " x " << tokens
              << " tokens: relative L2 error " << relative
              << ", " << best << " us/call, " << best / tokens << " us/token, "
              << static_cast<double>(rows) * cols * tokens / best / 1e6 << " T products/s\n";
    return relative < (tensor ? 2e-3 : 1e-5) && unstable == 0;
}

} // namespace

int main(int argc, char** argv) try {
    const std::string only = argc > 2 ? argv[2] : "";
    const bool pair_only = only == "pair-only";
    std::size_t parsed = 0;
    const int device = argc > 1 ? std::stoi(argv[1], &parsed) : 0;
    if (argc > 3 || (argc > 1 && (parsed != std::strlen(argv[1]) || device < 0)) ||
        (argc > 2 && !pair_only && only != "int8" && only != "int8-long")) {
        throw std::invalid_argument("usage: infernix_mistral5_kernels_test [device [int8 | int8-long | pair-only]]");
    }
    CUDA_CHECK(cudaSetDevice(device));
    const Format wide{"Q8_0", QType::GGUF_Q8_0, 32, 34, {0}, kernels::matvec_q8_0};
    const Format planes{"Q8_0 planes", QType::GGUF_Q8_0, 32, 34, {0}, kernels::matvec_q8_0_pair_planes};
    const Format pair{"Q8_0 pair", QType::GGUF_Q8_0, 32, 34, {0}, kernels::matvec_q8_0_pair};
    const Format candidate{"Q8_0 vector", QType::GGUF_Q8_0, 32, 34, {0}, kernels::matvec_q8_0_candidate};
    const Format four{"Q8_0 (four rows)", QType::GGUF_Q8_0, 32, 34, {0}, kernels::matvec_q8_0_short};
    const Format narrow{"Q8_0 (one warp per row)", QType::GGUF_Q8_0, 32, 34, {0}, kernels::matvec_q8_0_rows};
    const Format iq2{"IQ2_XXS", QType::GGUF_IQ2_XXS, 256, 66, {0}, kernels::matvec_iq2_xxs};
    const Format q2k{"Q2_K", QType::GGUF_Q2_K, 256, 84, {80, 82}, kernels::matvec_q2_k};
    std::mt19937_64 rng(20261219);
    bool ok = true;
    std::mt19937_64 int8_rng(20261221); // its own stream: the other checks keep their data
    if (only == "int8" || only == "int8-long") {
        // int8-long: the last rows of Flash's full context.
        ok = only == "int8" ? check_int8_caches(int8_rng) : check_attention_int8(262141, 4, int8_rng);
        std::cout << (ok ? "PASS" : "FAIL") << ": Mistral 5 INT8 caches\n";
        return ok ? 0 : 1;
    }
    if (!pair_only) { ok = check_int8_caches(int8_rng) && ok; }
    // Flash: square projections, mixer keys, hidden up/down, latent maps, a slice of the head,
    // and an odd block count (falls back to one warp per row).
    const int shapes[][2] = {{5632, 5632}, {768, 5632}, {7168, 5632}, {5632, 7168}, {1536, 5632},
                             {5632, 1536}, {128, 5632}, {32768, 5632}, {512, 96}};
    for (const auto& shape : shapes) {
        if (pair_only) {
            ok = check(pair, shape[0], shape[1], rng, true) && ok;
            continue;
        }
        auto planar = rng;
        if (shape[1] % 64 == 0) { ok = check(planes, shape[0], shape[1], planar) && ok; }
        auto paired = rng;
        ok = check(pair, shape[0], shape[1], paired) && ok;
        auto same = rng;
        auto copy = rng;
        ok = check(candidate, shape[0], shape[1], copy) && ok;
        ok = check(four, shape[0], shape[1], same) && ok;
        ok = check(wide, shape[0], shape[1], rng) && ok;
        ok = check(narrow, shape[0], shape[1], rng) && ok;
    }
    auto extra = rng;
    ok = check(pair, 769, 1536, extra, pair_only) && ok;   // partial output tile
    ok = check(pair, 5632, 22528, extra, pair_only) && ok; // several logical groups per warp
    if (pair_only) {
        std::cout << (ok ? "PASS" : "FAIL") << ": Mistral 5 Q8 pair\n";
        return ok ? 0 : 1;
    }
    ok = check(candidate, 71, 5632, rng) && ok;
    ok = check(iq2, 7168, 1536, rng) && ok;
    ok = check_decode_experts(1, 256, 512, 0) && ok;
    ok = check_decode_experts(3, 1536, 7168, 7.0F) && ok;
    ok = check_decode_experts(10, 512, 256, 4.0F) && ok;
    ok = check(q2k, 1536, 7168, rng) && ok;
    for (const int tokens : {1, 7, 512, 2048}) { ok = check_gdp(tokens, rng) && ok; }
    auto snapshot_rng = rng;
    for (const int dim : {32, 64, 128}) { ok = check_gdp(2, snapshot_rng, dim) && ok; }
    for (const int tokens : {1, 2, 16, 17}) {
        for (const int kernel : {2, 4}) { ok = check_conv_history(tokens, kernel, snapshot_rng) && ok; }
    }
    ok = check_attention(true, 1, 70, rng) && ok;
    ok = check_attention(false, 1500, 61, rng) && ok;
    ok = check_attention(true, 2040, 200, rng) && ok;
    ok = check_attention(true, 30000, 256, rng) && ok;
    for (const int tokens : {5, 64, 512}) {
        ok = check_tokens(wide, 5632, 5632, tokens, rng) && ok;
        ok = check_tokens(iq2, 7168, 1536, tokens, rng) && ok;
        ok = check_tokens(q2k, 1536, 7168, tokens, rng) && ok;
    }
    ok = check_tokens(wide, 512, 96, 40, rng) && ok; // odd block count: byte-wise blocks
    for (const int tokens : {5, 70, 512, 4096}) {
        ok = check_tokens(wide, 5632, 5632, tokens, rng, true) && ok;
        ok = check_tokens(wide, 5632, 5632, tokens, rng, true, true) && ok;
        ok = check_tokens(iq2, 7168, 1536, tokens, rng, true) && ok;
        ok = check_tokens(q2k, 1536, 7168, tokens, rng, true) && ok;
    }
    ok = check_tokens(wide, 520, 96, 40, rng, true) && ok;
    ok = check_tokens(wide, 1100, 7168, 130, rng, true, true) && ok;
    ok = check_tokens(wide, 15360, 5632, 2048, rng, true, true) && ok;
    ok = check_tokens(wide, 70, 128, 9, rng, true, true) && ok;
    for (const int tokens : {4, 6, 11}) {
        ok = check_tokens(wide, 48, 64, tokens, rng, true) && ok;
        ok = check_tokens(wide, 200, 32, tokens, rng, true) && ok;
        ok = check_tokens(iq2, 96, 256, tokens, rng, true) && ok;
        ok = check_tokens(q2k, 40, 256, tokens, rng, true) && ok;
    }
    {
        // Host to device transfer rate, pageable and pinned (what an expert upload costs here).
        const std::size_t bytes = std::size_t{1} << 30;
        void *device_buffer = nullptr, *pinned = nullptr;
        CUDA_CHECK(cudaMalloc(&device_buffer, bytes));
        CUDA_CHECK(cudaMallocHost(&pinned, bytes));
        std::vector<std::byte> pageable(bytes, std::byte{1});
        std::memset(pinned, 1, bytes);
        const auto rate = [&](const void* source) {
            double best = 0;
            for (int repeat = 0; repeat < 3; ++repeat) {
                const auto start = std::chrono::steady_clock::now();
                CUDA_CHECK(cudaMemcpy(device_buffer, source, bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaDeviceSynchronize());
                best = std::max(best, 1.0 / std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            }
            return best;
        };
        std::cout << "host to device: pageable " << rate(pageable.data()) << " GiB/s, pinned " << rate(pinned)
                  << " GiB/s\n";
        const auto start = std::chrono::steady_clock::now();
        std::memcpy(pinned, pageable.data(), bytes);
        std::cout << "host memcpy (one thread): "
                  << 1.0 / std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " GiB/s\n";
        CUDA_CHECK(cudaFree(device_buffer));
        CUDA_CHECK(cudaFreeHost(pinned));
    }
    {
        // What one small kernel launch costs on this device and driver model.
        void* y = nullptr;
        CUDA_CHECK(cudaMalloc(&y, 2 * 1536 * 4));
        CUDA_CHECK(cudaMemset(y, 0, 2 * 1536 * 4));
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto start = std::chrono::steady_clock::now();
            for (int call = 0; call < 2000; ++call) {
                kernels::axpy(static_cast<float*>(y), static_cast<float*>(y) + 1536, 1.0F, 1536, nullptr);
            }
            const double queued = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            const double done = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            std::cout << "2000 small launches: " << queued / 2000 << " us each to queue, " << done / 2000
                      << " us each until done\n";
        }
        cudaStream_t stream{};
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int node = 0; node < 11; ++node) {
            kernels::axpy(static_cast<float*>(y), static_cast<float*>(y) + 1536, 1.0F, 1536, stream);
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto start = std::chrono::steady_clock::now();
            for (int call = 0; call < 2000; ++call) { CUDA_CHECK(cudaGraphLaunch(exec, stream)); }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            std::cout << "11-node graph: " << us / 2000 << " us until done per graph\n";
        }
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(stream));
        CUDA_CHECK(cudaFree(y));
    }
    if (!ok) {
        std::cerr << "FAIL: Mistral 5 matvec kernels\n";
        return 1;
    }
    std::cout << "PASS: Mistral 5 matvec kernels\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
