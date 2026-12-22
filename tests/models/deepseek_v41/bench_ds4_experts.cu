// Routed-expert microbenchmark: Infernix ExpertBlock (GEMV v2 / fast projection, exact FP32)
// vs the ds4-imported Q8_1 integer-dot kernels (models/deepseek_v41/ds4_experts.h), with
// DeepSeek V4.1 1214 shapes (hidden 5120, expert width 2304, top-6) on synthetic, valid GGUF
// blocks. Decode (T=1) and DSpark verify batches (T=4, 6; disjoint or shared experts).
// Also reports numerics of the ds4 path against ExpertBlock (max rel error, cosine).
//
//   infernix_deepseek_v41_ds4_experts_bench [--device N] [--iterations N] [--pool-mb M]
#include "models/deepseek_v41/ds4_experts.h"
#include "models/deepseek_v41/expert.h"
#include "infernix/ops/manifold_hyper_connection.h"

#include "ds4/ds4_routed_experts.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::models::deepseek_v41;
namespace k = infernix::third_party::ds4;

namespace {

constexpr int kHidden = 5120, kWidth = 2304, kTopK = 6;
constexpr float kLimit = 10.0F;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e)); }
}

// Q2_K has no Infernix QType: use a sentinel (ds4 path only).
constexpr int kQ2K = 1000;

struct Fmt {
    int id; // QType value or kQ2K
    const char* name;
    int elements, bytes;
};
Fmt fmt(int id) {
    switch (id) {
    case int(QType::GGUF_IQ1_M): return {id, "IQ1_M", 256, 56};
    case int(QType::GGUF_IQ2_XXS): return {id, "IQ2_XXS", 256, 66};
    case int(QType::GGUF_IQ2_XS): return {id, "IQ2_XS", 256, 74};
    case int(QType::GGUF_Q8_0): return {id, "Q8_0", 32, 34};
    case kQ2K: return {id, "Q2_K", 256, 84};
    }
    throw std::invalid_argument("format");
}
std::size_t matrix_bytes(const Fmt& f, int rows, int cols) {
    return std::size_t(rows) * (cols / f.elements) * f.bytes;
}

std::uint16_t scale16(std::mt19937& r) {
    // finite FP16 in [2^-12, 2^-11), random sign
    return std::uint16_t(0x0C00U | (r() & 0x03FFU) | ((r() & 1U) << 15));
}

// Random but valid blocks: every code byte random, FP16 scales finite and moderate.
std::vector<std::uint8_t> make_blocks(const Fmt& f, int rows, int cols, unsigned seed) {
    const std::size_t count = std::size_t(rows) * (cols / f.elements);
    std::vector<std::uint8_t> bytes(count * f.bytes);
    std::mt19937 r(seed);
    for (auto& b : bytes) { b = std::uint8_t(r()); }
    for (std::size_t i = 0; i < count; ++i) {
        auto* d = bytes.data() + i * f.bytes;
        const std::uint16_t s = scale16(r);
        if (f.id == int(QType::GGUF_IQ1_M)) {
            for (int part = 0; part < 4; ++part) {
                unsigned word = d[48 + 2 * part] | (unsigned(d[49 + 2 * part]) << 8);
                word = (word & 4095U) | (((s >> (4 * part)) & 15U) << 12);
                d[48 + 2 * part] = std::uint8_t(word & 255U);
                d[49 + 2 * part] = std::uint8_t(word >> 8);
            }
        } else if (f.id == kQ2K) {
            const std::uint16_t m = std::uint16_t(scale16(r) & 0x7FFF);
            std::memcpy(d + 80, &s, 2);
            std::memcpy(d + 82, &m, 2);
        } else {
            std::memcpy(d, &s, 2);
        }
    }
    return bytes;
}

Weight view(void* base, std::size_t bytes, const void* data, QType q, int rows, int cols) {
    Weight w;
    w.payload = base;
    w.payload_bytes = bytes;
    w.qdata = data;
    w.qtype = q;
    w.layout = QuantLayout::GgufBlocks;
    w.n = rows;
    w.k = cols;
    w.ndim = 2;
    w.shape[0] = w.padded_shape[0] = rows;
    w.shape[1] = w.padded_shape[1] = cols;
    return w;
}

struct Pool {
    Fmt gf, df;
    int experts = 0;
    std::size_t gate_bytes = 0, down_bytes = 0, per = 0;
    void* base = nullptr;
    std::size_t total = 0;
    std::vector<Weight> gate, up, down;
    Pool(const Fmt& g, const Fmt& d, std::size_t pool_bytes) : gf(g), df(d) {
        gate_bytes = (matrix_bytes(gf, kWidth, kHidden) + 255) & ~std::size_t(255);
        down_bytes = (matrix_bytes(df, kHidden, kWidth) + 255) & ~std::size_t(255);
        per = 2 * gate_bytes + down_bytes;
        experts = int(std::max<std::size_t>(72, pool_bytes / per));
        total = per * experts;
        check(cudaMalloc(&base, total), "pool");
        // 6 distinct host experts, replicated (content does not matter for bandwidth)
        for (int e = 0; e < experts; ++e) {
            auto* p = static_cast<std::uint8_t*>(base) + std::size_t(e) * per;
            if (e < 6) {
                auto gb = make_blocks(gf, kWidth, kHidden, 11 + 3 * e);
                auto ub = make_blocks(gf, kWidth, kHidden, 12 + 3 * e);
                auto db = make_blocks(df, kHidden, kWidth, 13 + 3 * e);
                check(cudaMemcpy(p, gb.data(), gb.size(), cudaMemcpyHostToDevice), "g");
                check(cudaMemcpy(p + gate_bytes, ub.data(), ub.size(), cudaMemcpyHostToDevice), "u");
                check(cudaMemcpy(p + 2 * gate_bytes, db.data(), db.size(), cudaMemcpyHostToDevice), "d");
            } else {
                check(cudaMemcpy(p, static_cast<std::uint8_t*>(base) + std::size_t(e % 6) * per, per,
                                 cudaMemcpyDeviceToDevice), "rep");
            }
            const auto gq = gf.id == kQ2K ? QType::GGUF_Q8_0 : QType(gf.id);
            const auto dq = df.id == kQ2K ? QType::GGUF_Q8_0 : QType(df.id);
            gate.push_back(view(base, total, p, gq, kWidth, kHidden));
            up.push_back(view(base, total, p + gate_bytes, gq, kWidth, kHidden));
            down.push_back(view(base, total, p + 2 * gate_bytes, dq, kHidden, kWidth));
        }
    }
    ~Pool() { cudaFree(base); }
    std::size_t expert_bytes() const {
        return 2 * matrix_bytes(gf, kWidth, kHidden) + matrix_bytes(df, kHidden, kWidth);
    }
};

struct Ev {
    cudaEvent_t e{};
    Ev() { check(cudaEventCreate(&e), "event"); }
    ~Ev() { cudaEventDestroy(e); }
};

template <typename Run> float time_us(cudaStream_t s, int iterations, Run&& run) {
    for (int i = 0; i < 5; ++i) { run(i); }
    check(cudaStreamSynchronize(s), "warm");
    std::vector<float> samples(5);
    for (int sample = 0; sample < 5; ++sample) {
        Ev a, b;
        check(cudaEventRecord(a.e, s), "rec");
        for (int i = 0; i < iterations; ++i) { run(i * 7 + sample * 131 + 5); }
        check(cudaEventRecord(b.e, s), "rec");
        check(cudaEventSynchronize(b.e), "sync");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, a.e, b.e), "elapsed");
        samples[sample] = ms * 1000.0F / iterations;
    }
    std::sort(samples.begin(), samples.end());
    return samples[2];
}

// Q2_K: direct kernel launch (no QType); mirrors ds4_routed_experts.
void ds4_raw_q2k_down(const Pool& pool, const std::vector<int>& ids, int tokens, const void* input,
                      const float* weights, void* ws, float* out, cudaStream_t s) {
    k::Assignments a{};
    for (std::size_t i = 0; i < ids.size(); ++i) {
        a.gate[i] = pool.gate[ids[i]].qdata;
        a.up[i] = pool.up[ids[i]].qdata;
        a.down[i] = pool.down[ids[i]].qdata;
    }
    auto* xq = static_cast<block_q8_1*>(ws);
    auto* midq = reinterpret_cast<block_q8_1*>(static_cast<std::byte*>(ws) +
                                               ((std::size_t(tokens) * (kHidden / 32) * 36 + 255) & ~std::size_t(255)));
    k::quantize_bf16_q8_1<<<dim3((kHidden + 255) / 256, tokens), 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(input), xq, kHidden);
    k::gate_up_mid_q8_1<k::Format::IQ2_XXS><<<dim3(kWidth / 64, unsigned(ids.size())), 256, 0, s>>>(
        a, xq, weights, midq, nullptr, kHidden, kWidth, kTopK, kLimit);
    k::down_sum_q8_1<k::Format::Q2_K, 8><<<dim3(kHidden / 64, tokens), 128, 0, s>>>(a, midq, out, kHidden,
                                                                                   kWidth, kTopK);
}

std::uint16_t bf16(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, 4);
    return std::uint16_t((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

void run_combo(int gate_id, int down_id, std::size_t pool_bytes, int iterations, const char* gpu) {
    const Fmt gf = fmt(gate_id), df = fmt(down_id);
    const bool ours_ok = down_id != kQ2K;
    Pool pool(gf, df, pool_bytes);
    cudaStream_t s{};
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    constexpr int kMaxT = 6;
    void *input{}, *gate_up{}, *act{}, *routed{}, *result{}, *ds4_out{}, *weights{}, *ws{}, *one{};
    check(cudaMalloc(&input, kHidden * 2 * kMaxT), "in");
    check(cudaMalloc(&gate_up, 2 * kWidth * 4 * kMaxT), "gu");
    check(cudaMalloc(&act, kWidth * 2 * kMaxT), "act");
    check(cudaMalloc(&routed, std::size_t(kHidden) * 4 * kMaxT * kTopK), "routed");
    check(cudaMalloc(&result, kHidden * 4 * kMaxT), "result");
    check(cudaMalloc(&ds4_out, kHidden * 4 * kMaxT), "out");
    check(cudaMalloc(&weights, 4 * kMaxT * kTopK), "w");
    check(cudaMalloc(&one, 4), "one");
    const std::size_t ws_bytes = ds4_experts_workspace_bytes(kHidden, kWidth, kMaxT, kTopK);
    check(cudaMalloc(&ws, ws_bytes), "ws");
    {
        std::mt19937 r(7);
        std::normal_distribution<float> n(0.0F, 1.0F);
        std::vector<std::uint16_t> x(kHidden * kMaxT);
        for (auto& v : x) { v = bf16(n(r)); }
        check(cudaMemcpy(input, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "x");
        std::vector<float> w(kMaxT * kTopK);
        for (std::size_t i = 0; i < w.size(); ++i) { w[i] = 0.05F + 0.1F * float((i * 7) % 6); }
        check(cudaMemcpy(weights, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "w");
        const float o = 1.0F;
        check(cudaMemcpy(one, &o, 4, cudaMemcpyHostToDevice), "one");
    }
    // Pool replication and input copies were issued on the default stream.
    check(cudaStreamSynchronize(nullptr), "fixture ready");
    const auto ids_for = [&](int tokens, bool shared, int iteration) {
        std::vector<int> ids(tokens * kTopK);
        const int span = tokens * kTopK;
        const int base = (iteration * span) % (pool.experts - span + 1);
        for (int t = 0; t < tokens; ++t) {
            for (int sl = 0; sl < kTopK; ++sl) {
                ids[t * kTopK + sl] = shared ? base + sl : base + t * kTopK + sl;
            }
        }
        return ids;
    };
    const auto ds4_call = [&](int tokens, const std::vector<int>& ids, bool single = false) {
        if (single) { // one call per expert (ExpertBlock-level switch), unweighted
            for (int id : ids) {
                const Ds4ExpertWeights e{&pool.gate[id], &pool.up[id], &pool.down[id]};
                Tensor in(input, DType::BF16, {kHidden, 1});
                Tensor out(ds4_out, DType::FP32, {kHidden, 1});
                if (!ds4_routed_experts(in, std::span<const Ds4ExpertWeights>(&e, 1), 1, nullptr, kLimit,
                                        ws, ws_bytes, out, s)) {
                    throw std::runtime_error("ds4 single declined");
                }
            }
            return;
        }
        if (down_id == kQ2K) {
            ds4_raw_q2k_down(pool, ids, tokens, input, static_cast<float*>(weights), ws,
                             static_cast<float*>(ds4_out), s);
            return;
        }
        std::vector<Ds4ExpertWeights> e(ids.size());
        for (std::size_t i = 0; i < ids.size(); ++i) {
            e[i] = {&pool.gate[ids[i]], &pool.up[ids[i]], &pool.down[ids[i]]};
        }
        Tensor in(input, DType::BF16, {kHidden, tokens});
        Tensor out(ds4_out, DType::FP32, {kHidden, tokens});
        if (!ds4_routed_experts(in, e, kTopK, static_cast<float*>(weights), kLimit, ws, ws_bytes, out, s)) {
            throw std::runtime_error("ds4 declined");
        }
    };
    // Ours as in the engine: per expert ExpertBlock::execute (T columns that share the expert),
    // plus one manifold_hc_post per (token, slot) for decode.
    const auto ours_call = [&](int tokens, bool shared, const std::vector<int>& ids, int mode, bool post) {
        if (tokens == 1 || !shared) {
            for (std::size_t i = 0; i < ids.size(); ++i) {
                const int t = int(i) / kTopK;
                ExpertBlock b(pool.gate[ids[i]], pool.up[ids[i]], pool.down[ids[i]], kLimit, true);
                Tensor in(static_cast<std::byte*>(input) + std::size_t(t) * kHidden * 2, DType::BF16, {kHidden, 1});
                Tensor gu(gate_up, DType::FP32, {2 * kWidth, 1});
                Tensor ac(act, DType::BF16, {kWidth, 1});
                Tensor ro(static_cast<float*>(routed) + i * kHidden, DType::FP32, {kHidden, 1});
                b.execute(in, gu, ac, ro, s, mode);
                if (post) {
                    Tensor sc(static_cast<float*>(weights) + i, DType::FP32, {1, 1});
                    Tensor on(one, DType::FP32, {1, 1});
                    Tensor re(static_cast<float*>(result) + std::size_t(t) * kHidden, DType::FP32, {kHidden, 1});
                    ops::manifold_hc_post(ro, sc, on, 1, re, s);
                }
            }
            return;
        }
        for (int sl = 0; sl < kTopK; ++sl) {
            ExpertBlock b(pool.gate[ids[sl]], pool.up[ids[sl]], pool.down[ids[sl]], kLimit, true);
            Tensor in(input, DType::BF16, {kHidden, tokens});
            Tensor gu(gate_up, DType::FP32, {2 * kWidth, tokens});
            Tensor ac(act, DType::BF16, {kWidth, tokens});
            Tensor ro(static_cast<float*>(routed) + std::size_t(sl) * kHidden * tokens, DType::FP32, {kHidden, tokens});
            b.execute(in, gu, ac, ro, s, mode);
        }
    };

    // Compare the public launch to both specializations in this process, before
    // timing. Keep the weighted sum and the Engine's unweighted columns distinct.
    const auto check_iq2 = [&]<bool Sum>(const std::vector<int>& ids, float* output) {
        if (gate_id != int(QType::GGUF_IQ2_XXS) ||
            (down_id != int(QType::GGUF_IQ2_XXS) && down_id != int(QType::GGUF_IQ1_M))) {
            return;
        }
        const int tokens = int(ids.size()) / kTopK;
        k::Assignments a{};
        for (std::size_t i = 0; i < ids.size(); ++i) {
            a.gate[i] = pool.gate[ids[i]].qdata;
            a.up[i] = pool.up[ids[i]].qdata;
            a.down[i] = pool.down[ids[i]].qdata;
            if constexpr (!Sum) { a.out[i] = output + i * kHidden; }
        }
        const std::size_t x_bytes = tokens * (kHidden / 32) * sizeof(block_q8_1);
        auto* mid = reinterpret_cast<block_q8_1*>(static_cast<std::byte*>(ws) +
                                                  ((x_bytes + 255) & ~std::size_t(255)));
        const auto mid_bytes = ids.size() * (kWidth / 32) * sizeof(block_q8_1);
        const auto out_bytes = (Sum ? tokens : ids.size()) * kHidden * sizeof(float);
        const auto snapshot = [&] {
            std::vector<std::byte> bytes(mid_bytes + out_bytes);
            check(cudaMemcpyAsync(bytes.data(), mid, mid_bytes, cudaMemcpyDeviceToHost, s), "IQ2 mid");
            check(cudaMemcpyAsync(bytes.data() + mid_bytes, output, out_bytes,
                                  cudaMemcpyDeviceToHost, s), "IQ2 output");
            check(cudaStreamSynchronize(s), "IQ2 parity");
            for (std::size_t offset = mid_bytes; offset < bytes.size(); offset += sizeof(float)) {
                float value;
                std::memcpy(&value, bytes.data() + offset, sizeof(value));
                if (!std::isfinite(value)) { throw std::runtime_error("IQ2 nonfinite output"); }
            }
            return bytes;
        };
        const auto actual = snapshot();
        const auto compare = [&]<bool PackedSigns>() {
            check(cudaMemsetAsync(mid, 0xFF, mid_bytes, s), "IQ2 poison mid");
            check(cudaMemsetAsync(output, 0xFF, out_bytes, s), "IQ2 poison out");
            k::gate_up_mid_q8_1<k::Format::IQ2_XXS, PackedSigns>
                <<<dim3(kWidth / 64, unsigned(ids.size())), 256, 0, s>>>(
                    a, static_cast<block_q8_1*>(ws), Sum ? static_cast<float*>(weights) : nullptr,
                    mid, nullptr, kHidden, kWidth, kTopK, kLimit);
            const dim3 grid(kHidden / 8, tokens);
            float* summed = Sum ? output : nullptr;
            if (down_id == int(QType::GGUF_IQ2_XXS)) {
                k::down_sum_q8_1<k::Format::IQ2_XXS, 1, Sum, PackedSigns>
                    <<<grid, 128, 0, s>>>(a, mid, summed, kHidden, kWidth, kTopK);
            } else {
                k::down_sum_q8_1<k::Format::IQ1_M, 1, Sum>
                    <<<grid, 128, 0, s>>>(a, mid, summed, kHidden, kWidth, kTopK);
            }
            check(cudaGetLastError(), "IQ2 parity launch");
            if (snapshot() != actual) { throw std::runtime_error("IQ2 Q8_1/FP32 bit mismatch"); }
        };
        compare.template operator()<false>();
        compare.template operator()<true>();
    };

    struct Scenario { int tokens; bool shared; };
    for (Scenario sc : {Scenario{1, false}, Scenario{2, false}, Scenario{3, false}, Scenario{4, false},
                        Scenario{4, true}, Scenario{5, false}, Scenario{6, false}, Scenario{6, true}}) {
        const int T = sc.tokens;
        const bool iq2 = gate_id == int(QType::GGUF_IQ2_XXS) && ours_ok;
        if (!iq2 && (T == 2 || T == 3 || T == 5)) { continue; }
        if (iq2) {
            const auto ids = ids_for(T, sc.shared, 3);
            ds4_call(T, ids);
            check_iq2.template operator()<true>(ids, static_cast<float*>(ds4_out));
        }
        const int assignments = T * kTopK;
        const int distinct = sc.shared ? kTopK : assignments;
        const double bytes = double(pool.expert_bytes()) * distinct;
        const float ds4 = time_us(s, iterations, [&](int it) { ds4_call(T, ids_for(T, sc.shared, it)); });
        float single = -1;
        if (T == 1 && down_id != kQ2K) {
            single = time_us(s, iterations, [&](int it) { ds4_call(1, ids_for(1, false, it), true); });
        }
        float v2 = -1, fast = -1;
        if (ours_ok) {
            v2 = time_us(s, iterations, [&](int it) { ours_call(T, sc.shared, ids_for(T, sc.shared, it), 1, T == 1); });
            fast = time_us(s, iterations, [&](int it) { ours_call(T, sc.shared, ids_for(T, sc.shared, it), 0, T == 1); });
        }
        // numerics (decode-like: weighted sum per token) vs ExpertBlock GEMV v2
        double max_rel = -1, cosine = -1, rel_l2 = -1;
        if (ours_ok) {
            const auto ids = ids_for(T, sc.shared, 3);
            ds4_call(T, ids);
            std::vector<float> d(std::size_t(kHidden) * T), w(assignments);
            check(cudaMemcpyAsync(d.data(), ds4_out, d.size() * 4, cudaMemcpyDeviceToHost, s), "d");
            check(cudaMemcpyAsync(w.data(), weights, w.size() * 4, cudaMemcpyDeviceToHost, s), "w");
            std::vector<double> ref(std::size_t(kHidden) * T, 0.0);
            std::vector<float> ro(kHidden);
            for (int i = 0; i < assignments; ++i) {
                const int t = i / kTopK;
                ours_call(1, false, std::vector<int>{ids[i]}, 1, false);
                check(cudaMemcpyAsync(ro.data(), routed, kHidden * 4, cudaMemcpyDeviceToHost, s), "ro");
                check(cudaStreamSynchronize(s), "sync");
                (void)t;
                // ours_call with a single id uses input column 0: recompute for column t
                if (t != 0) {
                    ExpertBlock b(pool.gate[ids[i]], pool.up[ids[i]], pool.down[ids[i]], kLimit, true);
                    Tensor in(static_cast<std::byte*>(input) + std::size_t(t) * kHidden * 2, DType::BF16, {kHidden, 1});
                    Tensor gu(gate_up, DType::FP32, {2 * kWidth, 1});
                    Tensor ac(act, DType::BF16, {kWidth, 1});
                    Tensor rt(routed, DType::FP32, {kHidden, 1});
                    b.execute(in, gu, ac, rt, s, 1);
                    check(cudaMemcpyAsync(ro.data(), routed, kHidden * 4, cudaMemcpyDeviceToHost, s), "ro");
                    check(cudaStreamSynchronize(s), "sync");
                }
                for (int h = 0; h < kHidden; ++h) { ref[std::size_t(t) * kHidden + h] += double(w[i]) * ro[h]; }
            }
            double dot = 0, nr = 0, nd = 0, err2 = 0, amax = 0;
            for (std::size_t i = 0; i < ref.size(); ++i) { amax = std::max(amax, std::fabs(ref[i])); }
            max_rel = 0;
            for (std::size_t i = 0; i < ref.size(); ++i) {
                const double e = std::fabs(double(d[i]) - ref[i]);
                max_rel = std::max(max_rel, e / std::max(std::fabs(ref[i]), 1e-2 * amax));
                dot += d[i] * ref[i];
                nr += ref[i] * ref[i];
                nd += double(d[i]) * d[i];
                err2 += e * e;
            }
            cosine = dot / std::sqrt(nr * nd);
            rel_l2 = std::sqrt(err2 / nr);
        }
        // Column mode (program.cpp run_resident_gpus): T=1, 6 experts, one unweighted column each.
        double cols_us = -1, cols_cos_min = -1, cols_rel_max = -1;
        if (T == 1 && ours_ok) {
            std::vector<Ds4ExpertWeights> e(kTopK);
            std::vector<Tensor> slots;
            std::vector<Tensor*> cols;
            for (int i = 0; i < kTopK; ++i) {
                slots.emplace_back(static_cast<float*>(routed) + std::size_t(i) * kHidden, DType::FP32,
                                   std::initializer_list<std::int32_t>{kHidden, 1});
            }
            for (auto& t : slots) { cols.push_back(&t); }
            Tensor in(input, DType::BF16, {kHidden, 1});
            const auto columns_call = [&](const std::vector<int>& ids) {
                for (int i = 0; i < kTopK; ++i) { e[i] = {&pool.gate[ids[i]], &pool.up[ids[i]], &pool.down[ids[i]]}; }
                if (!ds4_expert_columns(in, e, cols, kLimit, ws, ws_bytes, s)) { throw std::runtime_error("cols declined"); }
            };
            const auto ids = ids_for(1, false, 3);
            columns_call(ids);
            check_iq2.template operator()<false>(ids, static_cast<float*>(routed));
            cols_us = time_us(s, iterations, [&](int it) { columns_call(ids_for(1, false, it)); });
            columns_call(ids);
            std::vector<float> got(std::size_t(kHidden) * kTopK), ref(kHidden);
            check(cudaMemcpyAsync(got.data(), routed, got.size() * 4, cudaMemcpyDeviceToHost, s), "got");
            check(cudaStreamSynchronize(s), "sync");
            cols_cos_min = 1;
            cols_rel_max = 0;
            for (int i = 0; i < kTopK; ++i) {
                ExpertBlock b(pool.gate[ids[i]], pool.up[ids[i]], pool.down[ids[i]], kLimit, true);
                Tensor gu(gate_up, DType::FP32, {2 * kWidth, 1});
                Tensor ac(act, DType::BF16, {kWidth, 1});
                Tensor rt(result, DType::FP32, {kHidden, 1});
                b.execute(in, gu, ac, rt, s, 1);
                check(cudaMemcpyAsync(ref.data(), result, kHidden * 4, cudaMemcpyDeviceToHost, s), "ref");
                check(cudaStreamSynchronize(s), "sync");
                double dot = 0, nr = 0, nd = 0, e2 = 0;
                for (int h = 0; h < kHidden; ++h) {
                    const double g = got[std::size_t(i) * kHidden + h], r = ref[h];
                    dot += g * r; nr += r * r; nd += g * g; e2 += (g - r) * (g - r);
                }
                cols_cos_min = std::min(cols_cos_min, dot / std::sqrt(nr * nd));
                cols_rel_max = std::max(cols_rel_max, std::sqrt(e2 / nr));
            }
        }
        std::printf("{\"cols_us\":%.1f,\"cols_cos_min\":%.7f,\"cols_rel_l2_max\":%.4g}\n", cols_us,
                    cols_cos_min, cols_rel_max);
        std::printf("{\"gpu\":\"%s\",\"gate_up\":\"%s\",\"down\":\"%s\",\"T\":%d,\"experts\":\"%s\","
                    "\"distinct_experts\":%d,\"bytes_MB\":%.2f,"
                    "\"ds4_us\":%.1f,\"ds4_us_per_expert\":%.2f,\"ds4_GBps\":%.0f,\"ds4_single_us\":%.1f,"
                    "\"ours_v2_us\":%.1f,\"ours_v2_us_per_expert\":%.2f,\"ours_v2_GBps\":%.0f,"
                    "\"ours_fast_us\":%.1f,\"ours_fast_GBps\":%.0f,"
                    "\"speedup_vs_v2\":%.2f,\"max_rel\":%.4g,\"rel_l2\":%.4g,\"cosine\":%.7f}\n",
                    gpu, gf.name, df.name, T, sc.shared ? "shared" : "disjoint", distinct, bytes / 1e6,
                    ds4, ds4 / distinct, bytes / (ds4 * 1e3), single, v2, v2 / distinct,
                    v2 > 0 ? bytes / (v2 * 1e3) : 0.0, fast, fast > 0 ? bytes / (fast * 1e3) : 0.0,
                    v2 > 0 ? v2 / ds4 : 0.0, max_rel, rel_l2, cosine);
        std::fflush(stdout);
    }
    for (void* p : {input, gate_up, act, routed, result, ds4_out, weights, ws, one}) { cudaFree(p); }
    cudaStreamDestroy(s);
}

} // namespace

int main(int argc, char** argv) {
    try {
        int device = 0, iterations = 30, only = -1;
        std::size_t pool_mb = 1200;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--device" && i + 1 < argc) { device = std::stoi(argv[++i]); }
            else if (a == "--iterations" && i + 1 < argc) { iterations = std::stoi(argv[++i]); }
            else if (a == "--pool-mb" && i + 1 < argc) { pool_mb = std::stoul(argv[++i]); }
            else if (a == "--combo" && i + 1 < argc) { only = std::stoi(argv[++i]); }
        }
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= device) {
            std::puts("no CUDA device");
            return 77;
        }
        check(cudaSetDevice(device), "device");
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, device), "prop");
        std::printf("{\"device\":%d,\"name\":\"%s\",\"sms\":%d,\"l2_MB\":%.0f}\n", device, prop.name,
                    prop.multiProcessorCount, prop.l2CacheSize / 1048576.0);
        std::printf("{\"ds4_iq2_packed_signs\":%d,\"timing\":\"median_5\"}\n",
                    int(k::iq2_packed_signs_enabled()));
        const int IQ1M = int(QType::GGUF_IQ1_M), XXS = int(QType::GGUF_IQ2_XXS),
                  XS = int(QType::GGUF_IQ2_XS), Q8 = int(QType::GGUF_Q8_0);
        const int combos[][2] = {{XXS, IQ1M}, {XXS, XXS}, {IQ1M, IQ1M}, {XS, IQ1M}, {XS, XS}, {XXS, kQ2K}, {Q8, Q8}};
        for (int c = 0; c < int(std::size(combos)); ++c) {
            if (only < 0 || only == c) { run_combo(combos[c][0], combos[c][1], pool_mb << 20, iterations, prop.name); }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
