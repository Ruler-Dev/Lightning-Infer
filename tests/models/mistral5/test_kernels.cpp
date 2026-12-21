// Mistral 5 one-token matrix-vector kernels against an FP64 product over exactly decoded weights
// (random valid Q8_0, IQ2_XXS and Q2_K blocks at Flash shapes), with timings.
//   infernix_mistral5_kernels_test [device]
#include "core/arena.h"
#include "core/kv_expert_slots.h"
#include "core/device.h"
#include "models/mistral5/kernels.h"
#include "ops/linear/gguf/blocks_cpu.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <algorithm>
#include <iterator>
#include <random>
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

bool check(const Format& f, int rows, int cols, std::mt19937_64& rng) {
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
        for (int mode=0; mode<=6; ++mode) {
            const auto run = [&] {
                kernels::matvec_q8_0_pair_variant(weight,rows,cols,static_cast<float*>(dx),static_cast<float*>(dout),nullptr,mode);
            };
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
    }
    CUDA_CHECK(cudaMemcpy(serial.data(), sum, latent * sizeof(float), cudaMemcpyDeviceToHost));
    kernels::decode_experts(jobs, latent, width, clamp, dx, hidden, rows, sum, nullptr);
    CUDA_CHECK(cudaMemcpy(got.data(), sum, latent * sizeof(float), cudaMemcpyDeviceToHost));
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
    std::cout << "grouped experts " << count << " relative L2 " << relative << " serial equal " << equal << '\n';
    return relative < 1e-5 && equal;
}

// The batched attention at Flash's geometry: tensor-core forms against the FP32 ones, and the
// FP32 selection against a host top-k.
bool check_attention(bool half, int first_count, int tokens, std::mt19937_64& rng, bool nano = false, bool int8 = false, bool tc8 = false) {
    const int heads = nano ? 16 : 32, key_dim = 256, value_dim = 256, index_heads = nano ? 4 : 8, index_dim = 128, top_k = 2048;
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
    std::vector<std::vector<float>> reference;
    const auto cache = [&](std::size_t count, float scale) {
        auto values = filled(count, scale);
        if (int8) std::fill_n(values.begin(), count / rows, 0.f);
        void* fp32        = device(values.data(), count * 4);
        if (int8) {
            const int dim = int(count / rows);
            const size_t stride = dim + sizeof(float);
            void* packed = device(nullptr, stride * rows);
            kernels::store_int8(static_cast<float*>(fp32), packed, dim, 1, nullptr);
            kernels::store_int8(static_cast<float*>(fp32) + dim, static_cast<char*>(packed) + stride, dim, rows - 1, nullptr);
            std::vector<signed char> host(stride * rows);
            CUDA_CHECK(cudaMemcpy(host.data(), packed, host.size(), cudaMemcpyDeviceToHost));
            for (int r = 0; r < rows; ++r) {
                double peak = 0;
                for (int d = 0; d < dim; ++d) peak = std::max(peak, std::abs(double(values[r*dim+d])));
                float factor;
                std::memcpy(&factor, host.data() + r*stride + dim, sizeof(float));
                if (factor != float(peak / 127.0)) throw std::runtime_error("INT8 row scale");
                for (int d = 0; d < dim; ++d) {
                    const double decoded = double(host[r*stride+d]) * factor;
                    if (!(std::abs(decoded - values[r*dim+d]) <= factor * 0.50002))
                        throw std::runtime_error("INT8 cache reconstruction");
                    values[r*dim+d] = float(decoded);
                }
            }
            reference.push_back(std::move(values));
            CUDA_CHECK(cudaFree(fp32));
            return packed;
        }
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
    batch.int8 = int8;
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
        batch.tensor = (!nano || tc8) && which == 1;
        batch.nano_window = nano && which == 1;
        CUDA_CHECK(cudaMemset(batch.out, 0xff, std::size_t(tokens) * heads * value_dim * 4));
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
    if (nano) {
        if (!tc8 && out[0] != out[1]) { throw std::runtime_error("Nano attention changed FP32 results"); }
        // Independent double precision attention for the chosen rows of the first head.
        if (!half) {
            std::vector<float> keys(rows * key_dim), values(rows * value_dim);
            if (int8) {
                keys = reference[0];
                values = reference[1];
                if (rows > top_k) for (int r = 0; r < rows; ++r) {
                    double score = 0;
                    for (int h = 0; h < index_heads; ++h) {
                        double dot = 0;
                        for (int d = 0; d < index_dim; ++d)
                            dot += double(index_queries[((tokens-1)*index_heads+h)*index_dim+d]) * reference[2][r*index_dim+d];
                        score += std::max(0.0, dot) * index_weights[(tokens-1)*index_heads+h] * batch.index_scale;
                    }
                    if (!(std::abs(score - scores[(tokens-1)*rows+r]) < 1e-5)) throw std::runtime_error("INT8 index score");
                }
            } else {
                CUDA_CHECK(cudaMemcpy(keys.data(), batch.keys, keys.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(values.data(), batch.values, values.size() * 4, cudaMemcpyDeviceToHost));
            }
            for (int t = 0; t < tokens; ++t) {
                std::vector<double> sum(value_dim);
                double denominator = 0;
                for (int i = 0; i < std::min(first_count + t, top_k); ++i) {
                    const int row = selected[0][t * top_k + i];
                    if (row < 0 || row >= first_count + t) { throw std::runtime_error("invalid attention row"); }
                    double dot = 0;
                    for (int d = 0; d < key_dim; ++d) {
                        dot += double(queries[t * heads * key_dim + d]) * keys[row * key_dim + d];
                    }
                    const double w = std::exp(dot * batch.scale);
                    denominator += w;
                    for (int d = 0; d < value_dim; ++d) { sum[d] += w * values[row * value_dim + d]; }
                }
                for (int d = 0; d < value_dim; ++d) {
                    if (!(std::abs(sum[d] / denominator - out[1][t * heads * value_dim + d]) < (tc8 ? 2e-4 : 2e-6))) {
                        throw std::runtime_error("Nano attention FP64 mismatch");
                    }
                }
            }
        }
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
    std::cout << "attention " << (int8 ? "INT8" : half ? "FP16" : "FP32") << " caches, rows " << first_count << "+" << tokens
              << ": selection errors " << wrong << ", tensor picks moved " << moved << " of " << picked
              << ", tensor output " << relative << " relative; FP32 " << micro[0] / tokens << (nano ? " us/token, window " : " us/token, tensor ")
              << micro[1] / tokens << " us/token\n";
    return wrong == 0 && relative < 5e-3 && moved * 10000 <= picked;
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
    if (g.key_dim == 128 && tokens <= 4) {
        auto layout = g;
        layout.key_contiguous = true;
        std::vector<float> packed(state0.size()), actual(out[1].size());
        const auto transpose = [&](const std::vector<float>& src) {
            for (int h = 0; h < g.heads; ++h) {
                for (int k = 0; k < g.key_dim; ++k) {
                    for (int j = 0; j < g.value_dim; ++j) {
                        packed[(h * g.value_dim + j) * g.key_dim + k] = src[(h * g.key_dim + k) * g.value_dim + j];
                    }
                }
            }
        };
        transpose(state0);
        auto* ds = device(packed);
        auto* dy = device(actual);
        auto* decay_copy = device(decay);
        auto* beta_copy = device(beta);
        kernels::gdp_update(layout, ds, dq, dk, dv, decay_copy, beta_copy, da, dt_, dy, tokens, nullptr);
        CUDA_CHECK(cudaMemcpy(actual.data(), dy, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (actual != out[1]) { throw std::runtime_error("GDP layout changed output"); }
        transpose(state[1]);
        actual.resize(packed.size());
        CUDA_CHECK(cudaMemcpy(actual.data(), ds, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (actual != packed) { throw std::runtime_error("GDP layout changed state"); }
        for (auto* ptr : {ds, dy, decay_copy, beta_copy}) { CUDA_CHECK(cudaFree(ptr)); }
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
    CUDA_CHECK(cudaSetDevice(argc > 1 ? std::stoi(argv[1]) : 0));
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
    if (argc > 2 && std::string(argv[2]) == "int8-long")
        return check_attention(false, 1048573, 4, rng, true, true) ? 0 : 1;
    for (int n : {1, 2, 3, 4}) {
        ok = check_gdp(n, rng) && ok;
        ok = check_attention(false, 2047, n, rng, true) && ok;
        ok = check_attention(true, 12288, n, rng, true) && ok;
    }
    {
        using namespace infernix;
        std::vector<std::byte> data(260 * 139);
        std::vector<KvExpertSlot> slots;
        append_kv_slots(slots, data.data(), data.size(), 260, 4096);
        rank_kv_slots(slots, 7);
        if (slots.size() != 7) throw std::runtime_error("KV slot capacity");
        size_t end = data.size();
        for (const auto& slot : slots) {
            const size_t start = slot.address - data.data();
            if (start % 256 || start + 4096 > end || slot.safe_rows * 260 > start ||
                (slot.safe_rows + 1) * 260 <= start) throw std::runtime_error("overlapping KV slot");
            end = start;
        }
        size_t retired = 0;
        const auto retire = [&](const KvExpertSlot&) { ++retired; };
        const auto boundary = slots.back().safe_rows;
        reserve_kv_rows(slots, boundary, retire);
        if (retired) throw std::runtime_error("premature KV reclamation");
        reserve_kv_rows(slots, boundary + 1, retire);
        if (retired != 1) throw std::runtime_error("missed first KV reclamation");
        reserve_kv_rows(slots, 139, retire);
        if (retired != 7 || !slots.empty()) throw std::runtime_error("incomplete KV reclamation");
    }
    {
        float input[256]{};
        input[0] = std::numeric_limits<float>::quiet_NaN();
        input[129] = std::numeric_limits<float>::infinity();
        float packed[66]{};
        DeviceBuffer source(sizeof(input)), target(sizeof(packed));
        source.copy_from_host(input, sizeof(input));
        kernels::store_int8(static_cast<const float*>(source.p), target.p, 128, 2, nullptr);
        target.copy_to_host(packed, sizeof(packed));
        if (!std::isnan(packed[32]) || !std::isnan(packed[65])) throw std::runtime_error("INT8 nonfinite scale");
    }
    auto cache_rng = rng;
    for (int n : {1, 2, 3, 4}) ok = check_attention(false, 12288, n, cache_rng, true, true) && ok;
    ok = check_attention(false, 2047, 16, cache_rng, true, true, true) && ok;
    if (argc > 2 && std::string(argv[2]) == "windows") { return ok ? 0 : 1; }
    // Flash: square projections, mixer keys, hidden up/down, latent maps, a slice of the head,
    // and an odd block count (falls back to one warp per row).
    const int shapes[][2] = {{5632, 5632}, {768, 5632}, {7168, 5632}, {5632, 7168}, {1536, 5632},
                             {5632, 1536}, {128, 5632}, {32768, 5632}, {512, 96}};
    for (const auto& shape : shapes) {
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
    ok = check(pair, 769, 1536, extra) && ok;   // partial output tile
    ok = check(pair, 5632, 22528, extra) && ok; // several logical groups per warp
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
