// Decode-layer microbenchmark (attention + HC "pre" + route + combine) with DeepSeek V4.1 1214
// shapes (ref-official config.json) and synthetic, valid weights in the GSQ-RCO IQ2_XXS formats
// (q_a/kv Q8_0, q_b/o_a/o_b Q5_K, HC/router/indexer/compressor FP32, Engram Q5_K). It issues the
// same op sequence as Program::run_layer_range for one decode token (ATTENTION_FP32=1, GEMV_V2=1,
// FAST_DENSE=1) and reports:
//   * per-op GPU time (events around every op, as PROFILE_ATTENTION_OPS=1 does),
//   * whole-layer GPU time without per-op events, host enqueue time, CUDA-graph replay time,
//   * a weighted per-layer average for each segment (layers 0-23 / 24-39 of the 1214 split).
// --dump DIR writes the outputs of one deterministic layer pass; --compare DIR compares the
// current kernels against such a dump (bitwise count, max abs/rel error, cosine).
// --fast 1: the FAST_LAYER kernels (decode_layer_fast.h, exact); --fused 1: FUSED_ATTENTION.
//
//   infernix_deepseek_v41_decode_layer_bench [--device N] [--iterations N] [--position P]
//       [--dump DIR | --compare DIR] [--fused 0|1] [--fast 0|1]
#include "models/deepseek_v41/compressor.h"
#include "models/deepseek_v41/decode_layer_fast.h"
#include "models/deepseek_v41/prefill_gemm.h"
#include "ops/gguf_decode_fast/gemv_v2.h"
#include "ops/gguf_decode_fast/projection.h"
#include "infernix/ops/block_float_round.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/latent_compress.h"
#include "infernix/ops/manifold_hyper_connection.h"
#include "infernix/ops/moe_gates.h"
#include "infernix/ops/normalized_key_gate.h"
#include "infernix/ops/prefix_topk.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/rotary_tail.h"
#include "infernix/ops/scalar.h"
#include "infernix/ops/sparse_mqa.h"
#include "infernix/ops/sparse_mqa_prefill.h"
#include "infernix/ops/weighted_relu_scores.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <functional>
#include <map>
#include <tuple>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::models::deepseek_v41;

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

// ---- shapes (ref-official config.json, text_config) ------------------------------------------
constexpr int kHidden = 5120, kHc = 4, kMixes = (2 + kHc) * kHc, kHeads = 64, kHeadDim = 512,
              kRope = 64, kQLora = 1280, kOLora = 1024, kOGroups = 8, kWindow = 128,
              kIndexHeads = 32, kIndexDim = 128, kTopK = 512, kExperts = 384, kRouteK = 6,
              kBlock = 8, kCandidateBlocks = 2048, kEngramColumns = 24, kEngramDim = 256;
constexpr int kSinkhorn = 20;
constexpr float kEps = 1e-6F, kHcEps = 1e-6F, kRouteScale = 1.5F;

std::uint16_t f16_scale(std::mt19937& r) {
    // finite FP16 in [2^-14, 2^-13), positive
    return std::uint16_t(0x0400U | (r() & 0x03FFU));
}

std::uint16_t bf16(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFU + ((u >> 16) & 1U);
    return std::uint16_t(u >> 16);
}

struct Device {
    std::vector<void*> blocks;
    ~Device() {
        for (auto* p : blocks) { (void)cudaFree(p); }
    }
    void* get(std::size_t bytes) {
        void* p = nullptr;
        check(cudaMalloc(&p, (bytes + 255) & ~std::size_t(255)), "cudaMalloc");
        check(cudaMemset(p, 0, (bytes + 255) & ~std::size_t(255)), "cudaMemset");
        blocks.push_back(p);
        return p;
    }
};

Weight gguf_weight(Device& d, QType q, int rows, int cols, unsigned seed) {
    int elements = 0, bytes = 0;
    if (q == QType::GGUF_Q8_0) {
        elements = 32, bytes = 34;
    } else if (q == QType::GGUF_Q5_K) {
        elements = 256, bytes = 176;
    } else {
        throw std::invalid_argument("bench: format");
    }
    const std::size_t count = std::size_t(rows) * (cols / elements);
    std::vector<std::uint8_t> host(count * bytes);
    std::mt19937 r(seed);
    for (auto& b : host) { b = std::uint8_t(r()); }
    for (std::size_t i = 0; i < count; ++i) {
        auto* p = host.data() + i * bytes;
        const std::uint16_t s = f16_scale(r);
        std::memcpy(p, &s, 2);
        if (q == QType::GGUF_Q5_K) {
            const std::uint16_t m = f16_scale(r);
            std::memcpy(p + 2, &m, 2);
        }
    }
    void* base = d.get(host.size());
    check(cudaMemcpy(base, host.data(), host.size(), cudaMemcpyHostToDevice), "upload");
    Weight w;
    w.payload       = base;
    w.payload_bytes = host.size();
    w.qdata         = base;
    w.qtype         = q;
    w.layout        = QuantLayout::GgufBlocks;
    w.n             = rows;
    w.k             = cols;
    w.ndim          = 2;
    w.shape[0] = w.padded_shape[0] = rows;
    w.shape[1] = w.padded_shape[1] = cols;
    return w;
}

std::vector<float> random_floats(std::size_t n, float scale, float offset, unsigned seed) {
    std::mt19937 r(seed);
    std::normal_distribution<float> g(0.0F, 1.0F);
    std::vector<float> v(n);
    for (auto& x : v) { x = offset + scale * g(r); }
    return v;
}

void* upload(Device& d, const void* data, std::size_t bytes) {
    void* p = d.get(bytes);
    check(cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice), "upload");
    return p;
}

Weight fp32_weight(Device& d, int rows, int cols, float scale, unsigned seed) {
    const auto host = random_floats(std::size_t(rows) * cols, scale, 0, seed);
    void* p = upload(d, host.data(), host.size() * 4);
    Weight w;
    w.payload       = p;
    w.payload_bytes = host.size() * 4;
    w.qdata         = p;
    w.qtype         = QType::FP32;
    w.layout        = QuantLayout::Contiguous;
    w.n             = rows;
    w.k             = cols;
    w.ndim          = 2;
    w.shape[0] = w.padded_shape[0] = rows;
    w.shape[1] = w.padded_shape[1] = cols;
    return w;
}

Tensor vec(Device& d, int n, float scale, float offset, unsigned seed) {
    const auto host = random_floats(n, scale, offset, seed);
    return Tensor(upload(d, host.data(), host.size() * 4), DType::FP32, {n, 1});
}

Tensor col(void* p, DType t, int n) { return Tensor(p, t, {n, 1}); }

// ---- real weights (raw GGUF tensor payloads written by gguf_extract.py) ---------------------
std::vector<std::uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { return {}; }
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(f), {});
}

bool real_gguf(Device& d, const std::string& path, QType q, int rows, int cols, Weight& w) {
    const auto host = read_file(path);
    if (host.empty()) { return false; }
    const std::size_t block = q == QType::GGUF_Q8_0 ? 32 : 256, bytes = q == QType::GGUF_Q8_0 ? 34 : 176;
    if (host.size() != std::size_t(rows) * (cols / block) * bytes) {
        throw std::runtime_error("bench: size mismatch " + path);
    }
    void* base = upload(d, host.data(), host.size());
    w               = Weight{};
    w.payload       = base;
    w.payload_bytes = host.size();
    w.qdata         = base;
    w.qtype         = q;
    w.layout        = QuantLayout::GgufBlocks;
    w.n = rows, w.k = cols, w.ndim = 2;
    w.shape[0] = w.padded_shape[0] = rows;
    w.shape[1] = w.padded_shape[1] = cols;
    return true;
}

// FP32 (or BF16 widened to FP32, as the engine does on load) [rows, cols] matrix.
bool real_f32(Device& d, const std::string& path, int rows, int cols, Weight& w) {
    const auto host = read_file(path);
    if (host.empty()) { return false; }
    const auto count = std::size_t(rows) * cols;
    std::vector<float> values(count);
    if (host.size() == count * 4) {
        std::memcpy(values.data(), host.data(), count * 4);
    } else if (host.size() == count * 2) {
        for (std::size_t i = 0; i < count; ++i) {
            const std::uint32_t u = std::uint32_t(host[2 * i] | (host[2 * i + 1] << 8)) << 16;
            std::memcpy(&values[i], &u, 4);
        }
    } else {
        throw std::runtime_error("bench: size mismatch " + path);
    }
    void* p = upload(d, values.data(), count * 4);
    w               = Weight{};
    w.payload       = p;
    w.payload_bytes = count * 4;
    w.qdata         = p;
    w.qtype         = QType::FP32;
    w.layout        = QuantLayout::Contiguous;
    w.n = rows, w.k = cols, w.ndim = 2;
    w.shape[0] = w.padded_shape[0] = rows;
    w.shape[1] = w.padded_shape[1] = cols;
    return true;
}

bool real_vec(Device& d, const std::string& path, int n, Tensor& t) {
    const auto host = read_file(path);
    if (host.empty()) { return false; }
    if (host.size() != std::size_t(n) * 4) { throw std::runtime_error("bench: size mismatch " + path); }
    t = Tensor(upload(d, host.data(), host.size()), DType::FP32, {n, 1});
    return true;
}

// Activation-like values: normal(0, scale) with ~0.3% outliers (x30..x300) and ~1% zeros.
std::vector<float> heavy_floats(std::size_t n, float scale, unsigned seed) {
    std::mt19937 r(seed);
    std::normal_distribution<float> g(0.0F, 1.0F);
    std::uniform_real_distribution<float> u(0.0F, 1.0F);
    std::vector<float> v(n);
    for (auto& x : v) {
        const float p = u(r);
        x = p < 0.01F ? 0.0F : p < 0.013F ? scale * g(r) * (30.0F + 270.0F * u(r)) : scale * g(r);
    }
    return v;
}

// Holds the GPU for `nanoseconds` so that the host can enqueue a whole layer behind it: the
// measured ops then run back to back, without host-enqueue gaps (pure GPU time).
__global__ void hold_kernel(unsigned long long nanoseconds) {
    unsigned long long start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        __nanosleep(1000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - start < nanoseconds);
}

void hold(cudaStream_t stream, unsigned long long nanoseconds) {
    hold_kernel<<<1, 1, 0, stream>>>(nanoseconds);
    check(cudaGetLastError(), "hold");
    (void)cudaStreamQuery(stream); // flush (WDDM batching)
}

// ---- op profile -----------------------------------------------------------------------------
struct Profile {
    bool enabled = false;
    cudaStream_t stream{};
    struct Sample {
        std::string label;
        cudaEvent_t begin, end;
    };
    std::vector<Sample> pending;
    std::vector<cudaEvent_t> pool;
    std::map<std::string, std::pair<double, std::uint64_t>> totals;
    std::vector<std::string> order;
    cudaEvent_t event() {
        if (pool.empty()) {
            cudaEvent_t e;
            check(cudaEventCreate(&e), "event");
            return e;
        }
        auto e = pool.back();
        pool.pop_back();
        return e;
    }
    // Per-op GPU time: the op is captured `repeat` times into one CUDA graph that is replayed
    // `replays` times (no host-enqueue gaps, no event commands between kernels), then run once
    // normally so that the layer's data flow continues. Nested measures inside a capture run
    // plainly (they are measured by their own pass).
    int repeat = 10, replays = 10;
    bool capturing = false;
    int* set_index = nullptr;
    int set_count  = 1;
    void next_set() {
        if (set_index) { *set_index = (*set_index + 1) % set_count; }
    }
    template <class F>
    void measure(const std::string& label, F&& f) {
        if (!enabled || capturing) {
            f();
            return;
        }
        capturing = true;
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "op capture");
        for (int r = 0; r < repeat; ++r) {
            next_set();
            f();
        }
        check(cudaStreamEndCapture(stream, &graph), "op capture end");
        capturing = false;
        check(cudaGraphInstantiate(&exec, graph, 0), "op instantiate");
        check(cudaGraphLaunch(exec, stream), "op launch");
        Sample s{label, event(), event()};
        check(cudaEventRecord(s.begin, stream), "record");
        for (int r = 0; r < replays; ++r) { check(cudaGraphLaunch(exec, stream), "op launch"); }
        check(cudaEventRecord(s.end, stream), "record");
        check(cudaEventSynchronize(s.end), "op sync");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, s.begin, s.end), "elapsed");
        auto [it, inserted] = totals.try_emplace(label, 0.0, 0);
        if (inserted) { order.push_back(label); }
        it->second.first += ms / (repeat * replays);
        it->second.second += 1;
        pool.push_back(s.begin);
        pool.push_back(s.end);
        (void)cudaGraphExecDestroy(exec);
        (void)cudaGraphDestroy(graph);
        f();
    }
    void collect() {
        check(cudaStreamSynchronize(stream), "sync");
        for (auto& s : pending) {
            float ms = 0;
            check(cudaEventElapsedTime(&ms, s.begin, s.end), "elapsed");
            auto [it, inserted] = totals.try_emplace(s.label, 0.0, 0);
            if (inserted) { order.push_back(s.label); }
            it->second.first += ms;
            it->second.second += 1;
            pool.push_back(s.begin);
            pool.push_back(s.end);
        }
        pending.clear();
    }
};

// ---- one decode layer (Program::run_layer_range for one token) --------------------------------
struct LayerKind {
    const char* name;
    int compress_ratio;   // 0, 1, 2
    bool kv_source;       // compressor runs
    bool index_source;    // indexer runs
    bool candidate_source;
    bool candidate_mask;  // layer > candidate_source
    bool engram;
};

struct Bench {
    cudaStream_t stream{};
    Device d;
    int device = 0, position = 1630, capacity = 4096, weight_sets = 4;
    int fused = 0;    // rounding-changing fusions (FUSED_ATTENTION)
    int fast = 0;     // exact fast kernels (FAST_LAYER, decode_layer_fast.h)
    int batched = 0;  // --prefill: PREFILL_ATTENTION_BATCHED (gguf_gemm + tile HC launches)
    unsigned mask = 0xFFFFFFFFu; // FAST_LAYER_MASK bits (FastLayerBit), with fast
    int v2 = 1;       // GEMV v2 (Fused) for the reference attention projections (gemv_v2_mode)
    int realistic = 0; // 1: activations with outliers / large dynamic range, -1 selected rows;
                       // 2: as 1 with four identical residual streams (layer-0 embedding)
    int no_previous = 0; // attention input norm without a mix (first layer of segment 0)
    std::string weights_dir; // real dense weights of one layer (gguf_extract.py output)
    bool F(unsigned bit) const { return fast && (mask & bit) != 0; }
    Profile profile;

    // weights
    // Several weight sets, rotated per op replay / per layer, so that the timed GEMVs stream
    // from DRAM as in a 40-layer step instead of hitting a warm L2 (sets[0] for exactness runs).
    struct WeightSet {
        Weight q_a, kv, q_b, o_a, o_b, hc_attn_fn, hc_ffn_fn, router, idx_query, idx_weights,
            comp_kv, comp_gate, idx_key, engram_kv;
    };
    std::vector<WeightSet> sets;
    int current = 0;
    WeightSet& W() { return sets[current]; }
    Tensor attn_norm, ffn_norm, q_norm, kv_norm, sinks, hc_attn_scale, hc_attn_base, hc_ffn_scale,
        hc_ffn_base, router_bias, comp_norm, key_norm, freq, engram_gate;
    // state
    Tensor residual, previous, window, latents, keys, tail_values, tail_logits, topk, candidates;
    Tensor position_t, sequence_t, count_t, group_position_t, compressed_position_t, source_row_t,
        one_t;
    std::vector<float> residual0, previous0;
    std::vector<std::uint16_t> window0, latents0, keys0;
    std::vector<std::int32_t> topk0;
    // scratch (fixed, so the graph capture sees stable pointers)
    std::map<std::string, void*> scratch;

    void* buffer(const std::string& name, std::size_t bytes) {
        auto it = scratch.find(name);
        if (it != scratch.end()) { return it->second; }
        auto* p = d.get(bytes);
        scratch[name] = p;
        return p;
    }
    Tensor f32(const std::string& n, int w) { return col(buffer(n, std::size_t(w) * 4), DType::FP32, w); }
    Tensor b16(const std::string& n, int w) { return col(buffer(n, std::size_t(w) * 2), DType::BF16, w); }
    Tensor i32(const std::string& n, int w) { return col(buffer(n, std::size_t(w) * 4), DType::I32, w); }

    void init() {
        check(cudaSetDevice(device), "set device");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        profile.stream = stream;
        unsigned seed = 1;
        sets.resize(weight_sets);
        for (auto& w : sets) {
            w.q_a = gguf_weight(d, QType::GGUF_Q8_0, kQLora, kHidden, seed++);
            w.kv = gguf_weight(d, QType::GGUF_Q8_0, kHeadDim, kHidden, seed++);
            w.q_b = gguf_weight(d, QType::GGUF_Q5_K, kHeads * kHeadDim, kQLora, seed++);
            w.o_a = gguf_weight(d, QType::GGUF_Q5_K, kOGroups * kOLora, kHeads * kHeadDim / kOGroups, seed++);
            w.o_b = gguf_weight(d, QType::GGUF_Q5_K, kHidden, kOGroups * kOLora, seed++);
            w.engram_kv = gguf_weight(d, QType::GGUF_Q5_K, (kHc + 1) * kHidden, kEngramColumns * kEngramDim, seed++);
            w.hc_attn_fn = fp32_weight(d, kMixes, kHc * kHidden, 0.01F, seed++);
            w.hc_ffn_fn = fp32_weight(d, kMixes, kHc * kHidden, 0.01F, seed++);
            w.router = fp32_weight(d, kExperts, kHidden, 0.02F, seed++);
            w.idx_query = fp32_weight(d, kIndexHeads * kIndexDim, kQLora, 0.03F, seed++);
            w.idx_weights = fp32_weight(d, kIndexHeads, kHidden, 0.02F, seed++);
            w.comp_kv = fp32_weight(d, kHeadDim, kHidden, 0.02F, seed++);
            w.comp_gate = fp32_weight(d, kHeadDim, kHidden, 0.02F, seed++);
            w.idx_key = fp32_weight(d, kIndexDim, kHeadDim, 0.05F, seed++);
        }
        attn_norm = vec(d, kHidden, 0.1F, 1.0F, seed++);
        ffn_norm  = vec(d, kHidden, 0.1F, 1.0F, seed++);
        q_norm    = vec(d, kQLora, 0.1F, 1.0F, seed++);
        kv_norm   = vec(d, kHeadDim, 0.1F, 1.0F, seed++);
        sinks     = vec(d, kHeads, 0.5F, 0.0F, seed++);
        hc_attn_scale = vec(d, 3, 0.1F, 1.0F, seed++);
        hc_attn_base  = vec(d, kMixes, 0.5F, 0.0F, seed++);
        hc_ffn_scale  = vec(d, 3, 0.1F, 1.0F, seed++);
        hc_ffn_base   = vec(d, kMixes, 0.5F, 0.0F, seed++);
        router_bias   = vec(d, kExperts, 0.1F, 0.0F, seed++);
        comp_norm     = vec(d, kHeadDim, 0.1F, 1.0F, seed++);
        key_norm      = vec(d, kIndexDim, 0.1F, 1.0F, seed++);
        engram_gate   = vec(d, kHc * kHidden, 0.1F, 1.0F, seed++);
        if (!weights_dir.empty()) {
            const auto at = [&](const char* name) { return weights_dir + "/" + name + ".bin"; };
            auto& w = sets[0];
            int loaded = 0;
            loaded += real_gguf(d, at("attn_q_a.weight"), QType::GGUF_Q8_0, kQLora, kHidden, w.q_a);
            loaded += real_gguf(d, at("attn_kv.weight"), QType::GGUF_Q8_0, kHeadDim, kHidden, w.kv);
            loaded += real_gguf(d, at("attn_q_b.weight"), QType::GGUF_Q5_K, kHeads * kHeadDim, kQLora, w.q_b);
            loaded += real_gguf(d, at("attn_output_a.weight"), QType::GGUF_Q5_K, kOGroups * kOLora,
                                kHeads * kHeadDim / kOGroups, w.o_a);
            loaded += real_gguf(d, at("attn_output_b.weight"), QType::GGUF_Q5_K, kHidden, kOGroups * kOLora, w.o_b);
            loaded += real_gguf(d, at("engram_kv.weight"), QType::GGUF_Q5_K, (kHc + 1) * kHidden,
                                kEngramColumns * kEngramDim, w.engram_kv);
            loaded += real_f32(d, at("hc_attn_fn.weight"), kMixes, kHc * kHidden, w.hc_attn_fn);
            loaded += real_f32(d, at("hc_ffn_fn.weight"), kMixes, kHc * kHidden, w.hc_ffn_fn);
            loaded += real_f32(d, at("ffn_gate_inp.weight"), kExperts, kHidden, w.router);
            loaded += real_f32(d, at("indexer.attn_q_b.weight"), kIndexHeads * kIndexDim, kQLora, w.idx_query);
            loaded += real_f32(d, at("indexer.proj.weight"), kIndexHeads, kHidden, w.idx_weights);
            loaded += real_f32(d, at("attn_compressor_kv.weight"), kHeadDim, kHidden, w.comp_kv);
            loaded += real_f32(d, at("attn_compressor_gate.weight"), kHeadDim, kHidden, w.comp_gate);
            loaded += real_f32(d, at("indexer.attn_k.weight"), kIndexDim, kHeadDim, w.idx_key);
            loaded += real_vec(d, at("attn_norm.weight"), kHidden, attn_norm);
            loaded += real_vec(d, at("ffn_norm.weight"), kHidden, ffn_norm);
            loaded += real_vec(d, at("attn_q_a_norm.weight"), kQLora, q_norm);
            loaded += real_vec(d, at("attn_kv_a_norm.weight"), kHeadDim, kv_norm);
            loaded += real_vec(d, at("attn_sinks.weight"), kHeads, sinks);
            loaded += real_vec(d, at("hc_attn_scale.weight"), 3, hc_attn_scale);
            loaded += real_vec(d, at("hc_attn_base.weight"), kMixes, hc_attn_base);
            loaded += real_vec(d, at("hc_ffn_scale.weight"), 3, hc_ffn_scale);
            loaded += real_vec(d, at("hc_ffn_base.weight"), kMixes, hc_ffn_base);
            loaded += real_vec(d, at("exp_probs_b.bias"), kExperts, router_bias);
            loaded += real_vec(d, at("attn_compressor_norm.weight"), kHeadDim, comp_norm);
            loaded += real_vec(d, at("indexer.k_norm.weight"), kIndexDim, key_norm);
            loaded += real_vec(d, at("engram_gate.weight"), kHc * kHidden, engram_gate);
            for (auto& other : sets) { other = sets[0]; }
            std::printf("real weights: %d tensors from %s\n", loaded, weights_dir.c_str());
        }
        {
            std::vector<float> f(kRope / 2);
            for (int i = 0; i < kRope / 2; ++i) { f[i] = std::pow(10000.0F, -2.0F * i / kRope); }
            freq = Tensor(upload(d, f.data(), f.size() * 4), DType::FP32, {kRope / 2});
        }
        residual0 = random_floats(std::size_t(kHc) * kHidden, 1.0F, 0, seed++);
        previous0 = {0.3F, 0.2F, 0.25F, 0.25F};
        if (realistic) {
            // per-stream scales over three decades, outliers, zeros
            residual0 = heavy_floats(std::size_t(kHc) * kHidden, 1.0F, seed++);
            const float stream_scale[kHc] = {0.02F, 0.7F, 3.0F, 25.0F};
            for (int s = 0; s < kHc; ++s) {
                for (int f = 0; f < kHidden; ++f) { residual0[std::size_t(s) * kHidden + f] *= stream_scale[s]; }
            }
            previous0 = {0.91F, 0.047F, 0.031F, 0.012F};
            if (realistic == 2) {
                for (int s = 1; s < kHc; ++s) {
                    std::copy_n(residual0.begin(), kHidden, residual0.begin() + std::size_t(s) * kHidden);
                }
            }
        }
        residual  = Tensor(d.get(residual0.size() * 4), DType::FP32, {kHc * kHidden, 1});
        previous  = Tensor(d.get(16), DType::FP32, {kHc, 1});
        auto bf = [&](std::size_t n, float s, unsigned sd) {
            const auto f = realistic ? heavy_floats(n, s, sd) : random_floats(n, s, 0, sd);
            std::vector<std::uint16_t> out(n);
            for (std::size_t i = 0; i < n; ++i) { out[i] = bf16(f[i]); }
            return out;
        };
        window0  = bf(std::size_t(kHeadDim) * kWindow, 0.5F, seed++);
        latents0 = bf(std::size_t(kHeadDim) * capacity, 0.5F, seed++);
        keys0    = bf(std::size_t(kIndexDim) * capacity, 0.5F, seed++);
        window  = Tensor(d.get(window0.size() * 2), DType::BF16, {kHeadDim, kWindow, 1});
        latents = Tensor(d.get(latents0.size() * 2), DType::BF16, {kHeadDim, capacity, 1});
        keys    = Tensor(d.get(keys0.size() * 2), DType::BF16, {kIndexDim, capacity, 1});
        tail_values = Tensor(d.get(kHeadDim * 2 * 4), DType::FP32, {kHeadDim, 2, 1});
        tail_logits = Tensor(d.get(kHeadDim * 2 * 4), DType::FP32, {kHeadDim, 2, 1});
        topk0.resize(kTopK);
        {
            std::mt19937 r(seed++);
            const int rows = std::min(capacity, position + 1);
            for (auto& t : topk0) { t = int(r() % rows); }
            if (realistic) {
                for (auto& t : topk0) {
                    if (r() % 4 == 0) { t = -1; }
                }
            }
        }
        topk = Tensor(d.get(kTopK * 4), DType::I32, {kTopK, 1});
        const int blocks = (capacity + kBlock - 1) / kBlock;
        candidates = Tensor(d.get(((blocks + 31) / 32) * 4), DType::I32, {(blocks + 31) / 32, 1});
        check(cudaMemset(candidates.data, 0xFF, candidates.bytes()), "candidates");
        auto* words = static_cast<std::int32_t*>(d.get(64));
        position_t            = Tensor(words + 1, DType::I32, {1});
        sequence_t            = Tensor(words + 2, DType::I32, {1});
        count_t               = Tensor(words + 3, DType::I32, {1});
        group_position_t      = Tensor(words + 4, DType::I32, {1});
        compressed_position_t = Tensor(words + 5, DType::I32, {1});
        source_row_t          = Tensor(words + 6, DType::I32, {1});
        one_t                 = Tensor(words + 7, DType::FP32, {1, 1});
        std::array<std::int32_t, 16> initial{};
        initial[1] = position;
        const float unit = 1;
        std::memcpy(&initial[7], &unit, 4);
        check(cudaMemcpy(words, initial.data(), sizeof(initial), cudaMemcpyHostToDevice), "meta");
        {
            // synthetic expert outputs, shared expert output and Engram rows
            const auto routed_h = realistic ? heavy_floats(std::size_t(kHidden) * kRouteK, 0.05F, seed++)
                                            : random_floats(std::size_t(kHidden) * kRouteK, 0.05F, 0, seed++);
            const auto shared_h = realistic ? heavy_floats(kHidden, 0.05F, seed++)
                                            : random_floats(kHidden, 0.05F, 0, seed++);
            check(cudaMemcpy(f32("routed", kHidden * kRouteK).data, routed_h.data(), routed_h.size() * 4,
                             cudaMemcpyHostToDevice), "routed");
            check(cudaMemcpy(f32("shared", kHidden).data, shared_h.data(), shared_h.size() * 4,
                             cudaMemcpyHostToDevice), "shared");
            const auto rows_h = realistic ? heavy_floats(std::size_t(kEngramColumns) * kEngramDim, 0.5F, seed++)
                                          : random_floats(std::size_t(kEngramColumns) * kEngramDim, 0.5F, 0, seed++);
            std::vector<std::uint16_t> rows_b(rows_h.size());
            for (std::size_t i = 0; i < rows_h.size(); ++i) { rows_b[i] = bf16(rows_h[i]); }
            check(cudaMemcpy(b16("e_rows", kEngramColumns * kEngramDim).data, rows_b.data(), rows_b.size() * 2,
                             cudaMemcpyHostToDevice), "rows");
        }
        reset_state();
    }

    void reset_state() {
        check(cudaMemcpy(residual.data, residual0.data(), residual0.size() * 4, cudaMemcpyHostToDevice), "r");
        check(cudaMemcpy(previous.data, previous0.data(), 16, cudaMemcpyHostToDevice), "p");
        check(cudaMemcpy(window.data, window0.data(), window0.size() * 2, cudaMemcpyHostToDevice), "w");
        check(cudaMemcpy(latents.data, latents0.data(), latents0.size() * 2, cudaMemcpyHostToDevice), "l");
        check(cudaMemcpy(keys.data, keys0.data(), keys0.size() * 2, cudaMemcpyHostToDevice), "k");
        check(cudaMemcpy(topk.data, topk0.data(), topk0.size() * 4, cudaMemcpyHostToDevice), "t");
        check(cudaMemset(tail_values.data, 0, tail_values.bytes()), "tv");
        check(cudaMemset(tail_logits.data, 0, tail_logits.bytes()), "tl");
        check(cudaDeviceSynchronize(), "reset");
    }

    // Program::project
    void project(const Tensor& input, const Weight& w, Tensor& out, bool v2) {
        if (v2 && this->v2 &&
            ops::detail::try_gguf_gemv_v2(input, w, out, stream, ops::detail::GemvV2Mode::Fused)) {
            return;
        }
        if (input.dtype == DType::BF16 && is_gguf(w.qtype) &&
            ops::detail::try_gguf_projection_fp32(input, w, out, stream, false)) {
            return;
        }
        ops::projection_fp32(input, w, out, stream);
    }
    Tensor normalize(const Tensor& input, const Tensor& weight, const std::string& name,
                     Tensor* wide, const Tensor* mix, int streams) {
        auto result = b16(name, weight.ne[0]);
        ops::manifold_hc_pre_norm(input, mix, weight, streams, kEps, result, wide, stream);
        return result;
    }
    struct Coefficients {
        Tensor pre, post, comb;
    };
    // HC coefficients; with fast, also the sublayer norm (norm_* non-null) in the same launch.
    Coefficients coefficients(const Weight& fn, const Tensor& scale, const Tensor& base,
                              const std::string& site, const Tensor* norm_mix = nullptr,
                              const Tensor* norm_weight = nullptr, Tensor* norm_out = nullptr,
                              Tensor* norm_out_f32 = nullptr) {
        Coefficients c{f32(site + "pre", kHc), f32(site + "post", kHc), f32(site + "comb", kHc * kHc)};
        auto mixes = f32(site + "mixes", kMixes);
        if (F(1)) {
            if (!fast::hc_pre(residual, fn, scale, base, kHc, kEps, kHcEps, kSinkhorn, mixes, c.pre,
                              c.post, c.comb, norm_mix, norm_weight, kEps, norm_out, norm_out_f32,
                              buffer(site + "scratch", fast::kHcScratchBytes), stream)) {
                throw std::runtime_error("bench: hc_pre not served");
            }
            return c;
        }
        ops::projection_fp32(residual, fn, mixes, stream);
        ops::manifold_hc_coefficients(residual, mixes, scale, base, kHc, kEps, kHcEps, kSinkhorn,
                                      c.pre, c.post, c.comb, stream);
        return c;
    }
    void rotate(Tensor& values, int heads, bool inverse = false) {
        Tensor shaped(values.data, values.dtype, {values.ne[0] / heads, heads, 1});
        ops::rotary_tail(shaped, position_t, freq, kRope, inverse, shaped, stream);
    }
    // cast_fp32_to_bf16 + rotate; fast: rotary_tail reads the FP32 input directly (same bits).
    void cast_rotate(const Tensor& raw, Tensor& out, int heads) {
        if (F(8)) {
            Tensor in(raw.data, raw.dtype, {raw.ne[0] / heads, heads, 1});
            Tensor shaped(out.data, out.dtype, {out.ne[0] / heads, heads, 1});
            ops::rotary_tail(in, position_t, freq, kRope, false, shaped, stream);
            return;
        }
        ops::cast_fp32_to_bf16(raw, out, stream);
        rotate(out, heads);
    }
    void dense_f32(const Tensor& input, const Weight& w, Tensor& out) {
        if (F(32) && fast::projection_f32(input, w, out, stream)) { return; }
        ops::projection_fp32(input, w, out, stream);
    }
    void round(Tensor& values, ops::BlockFloatRounding type) {
        ops::block_float_round(values, type, values, stream);
    }

    void compress(const LayerKind& kind, const Tensor& input) {
        const int ratio = kind.compress_ratio;
        auto values = f32("c_values", kHeadDim), logits = f32("c_logits", kHeadDim),
             latent = b16("c_latent", kHeadDim);
        if (F(32)) {
            dense_f32(input, W().comp_kv, values);
            if (ratio == 2) { dense_f32(input, W().comp_gate, logits); }
            ops::latent_compress(values, ratio == 2 ? &logits : nullptr, comp_norm, position_t,
                                 sequence_t, ratio, ratio == 2 ? &tail_values : nullptr,
                                 ratio == 2 ? &tail_logits : nullptr, kEps, latent, stream);
        } else {
            const CompressorBlock compressor(W().comp_kv, ratio == 2 ? &W().comp_gate : nullptr, comp_norm,
                                             ratio, kEps);
            compressor.execute(input, position_t, sequence_t, ratio == 2 ? &tail_values : nullptr,
                               ratio == 2 ? &tail_logits : nullptr, values,
                               ratio == 2 ? &logits : nullptr, latent, stream);
        }
        if (ratio == 2) {
            ops::paired_ring_write(values, logits, position_t, sequence_t, source_row_t, tail_values,
                                   tail_logits, stream);
        }
        if ((position + 1) % ratio != 0) { return; }
        auto key_raw = f32("c_key_raw", kIndexDim);
        dense_f32(latent, W().idx_key, key_raw);
        auto key = normalize(key_raw, key_norm, "c_key", nullptr, nullptr, 1);
        const int row = (position + 1) / ratio - 1;
        ops::set_i32_scalar(group_position_t, row * ratio, stream);
        ops::set_i32_scalar(compressed_position_t, row, stream);
        Tensor shaped_key(key.data, key.dtype, {kIndexDim, 1, 1});
        ops::rotary_tail(shaped_key, group_position_t, freq, kRope, false, shaped_key, stream);
        round(key, ops::BlockFloatRounding::E2M1_E8M0);
        Tensor shaped_latent(latent.data, latent.dtype, {kHeadDim, 1, 1});
        ops::rotary_tail(shaped_latent, group_position_t, freq, kRope, false, shaped_latent, stream);
        round(latent, ops::BlockFloatRounding::E2M1_E4M3);
        ops::mqa_ring_write(key, compressed_position_t, sequence_t, keys, stream);
        ops::mqa_ring_write(latent, compressed_position_t, sequence_t, latents, stream);
    }

    void index(const LayerKind& kind, const Tensor& qr32, const Tensor& input32) {
        auto query_raw = f32("i_query_raw", kIndexHeads * kIndexDim),
             weights = f32("i_weights", kIndexHeads), scores = f32("i_scores", capacity);
        auto query = b16("i_query", kIndexHeads * kIndexDim);
        profile.measure("indexer_query", [&] { dense_f32(qr32, W().idx_query, query_raw); });
        cast_rotate(query_raw, query, kIndexHeads);
        round(query, ops::BlockFloatRounding::E2M1_E8M0);
        profile.measure("indexer_weights", [&] { dense_f32(input32, W().idx_weights, weights); });
        const int ratio = kind.compress_ratio;
        const int count = (position + 1) / ratio;
        ops::set_i32_scalar(count_t, count, stream);
        const auto shaped = query.reshape({kIndexDim, kIndexHeads, 1});
        profile.measure("weighted_relu_scores", [&] {
            ops::weighted_relu_scores(shaped, weights, keys, count_t, sequence_t,
                                      1 / std::sqrt(float(kIndexDim)) / std::sqrt(float(kIndexHeads)),
                                      kind.candidate_mask ? &candidates : nullptr, kBlock, scores,
                                      stream, count);
        });
        if (kind.candidate_source) {
            auto scratch_t = f32("i_scratch", (capacity + kBlock - 1) / kBlock);
            profile.measure("prefix_block_candidates", [&] {
                ops::prefix_block_candidates(scores, count_t, kBlock, kCandidateBlocks, candidates,
                                             scratch_t, stream);
            });
        }
        profile.measure("prefix_topk", [&] { ops::prefix_topk(scores, count_t, topk, stream); });
    }

    void engram() {
        // Engram (layers 1, 14): rows gather (skipped: host staged), projection, key gate.
        auto rows = b16("e_rows", kEngramColumns * kEngramDim);
        auto keys_values = f32("e_kv", (kHc + 1) * kHidden);
        profile.measure("engram_projection", [&] {
            if (F(128) && ops::detail::try_gguf_gemv_v2(rows, W().engram_kv, keys_values, stream,
                                                      ops::detail::GemvV2Mode::Fused)) {
                return;
            }
            ops::projection_fp32(rows, W().engram_kv, keys_values, stream);
        });
        profile.measure("engram_gate", [&] {
            ops::normalized_key_gate(keys_values, engram_gate, kHc, kEps, residual, stream);
        });
    }

    void layer(const LayerKind& kind) {
        // pre: Engram + HC attention coefficients (fast: + attention input norm)
        if (kind.engram) { engram(); }
        Coefficients attention_c;
        auto input32 = f32("input32", kHidden);
        Tensor input = b16("input", kHidden);
        profile.measure(F(1) ? "pre_hc_attention+input_norm" : "pre_hc_attention", [&] {
            attention_c = F(1) ? coefficients(W().hc_attn_fn, hc_attn_scale, hc_attn_base, "ca_",
                                              no_previous ? nullptr : &previous, &attn_norm, &input, &input32)
                               : coefficients(W().hc_attn_fn, hc_attn_scale, hc_attn_base, "ca_");
        });
        // ---- attention_input
        if (!F(1)) {
            profile.measure("input_norm", [&] {
                input = normalize(residual, attn_norm, "input", &input32,
                                  no_previous ? nullptr : &previous, kHc);
            });
        }
        auto query_a = f32("query_a", kQLora), kv_raw = f32("kv_raw", kHeadDim);
        auto qr32 = f32("qr32", kQLora);
        Tensor qr = b16("qr", kQLora), kvn = b16("kvn", kHeadDim), query;
        if (F(2) && v2) {
            profile.measure("query_a+kv", [&] {
                const ops::detail::GgufGemvProblem problems[2] = {{&W().q_a, &input, &query_a},
                                                                  {&W().kv, &input, &kv_raw}};
                if (!ops::detail::try_gguf_gemv_v2_grouped(problems, stream,
                                                           ops::detail::GemvV2Mode::Fused)) {
                    throw std::runtime_error("bench: grouped q_a+kv not served");
                }
            });
        } else {
            profile.measure("query_a", [&] { project(input, W().q_a, query_a, true); });
            profile.measure("kv_projection", [&] { project(input, W().kv, kv_raw, true); });
        }
        if (F(4)) {
            profile.measure("qkv_norm+rope+round+window", [&] {
                if (!fast::query_kv_norm(query_a, q_norm, kv_raw, kv_norm, kEps, position_t,
                                         sequence_t, freq, kRope, qr, qr32, kvn, window, stream)) {
                    throw std::runtime_error("bench: query_kv_norm not served");
                }
            });
        } else {
            profile.measure("query_kv_norm", [&] {
                qr  = normalize(query_a, q_norm, "qr", &qr32, nullptr, 1);
                kvn = normalize(kv_raw, kv_norm, "kvn", nullptr, nullptr, 1);
            });
            profile.measure("kv_rope_round", [&] {
                rotate(kvn, 1);
                round(kvn, ops::BlockFloatRounding::E4M3_E8M0);
            });
            profile.measure("window_write", [&] { ops::mqa_ring_write(kvn, position_t, sequence_t, window, stream); });
        }
        auto query_raw = f32("query_raw", kHeads * kHeadDim);
        query = b16("query", kHeads * kHeadDim);
        profile.measure("query_b", [&] { project(qr, W().q_b, query_raw, true); });
        profile.measure("query_rope_cast", [&] { cast_rotate(query_raw, query, kHeads); });
        if (kind.kv_source) { profile.measure("compressor", [&] { compress(kind, input); }); }
        if (kind.index_source) { profile.measure("indexer_total", [&] { index(kind, qr32, input32); }); }
        // ---- sparse attention
        const int selected_count = kind.compress_ratio
                                       ? std::min(kTopK, (position + 1) / kind.compress_ratio)
                                       : 0;
        Tensor selected_rows;
        if (selected_count) { selected_rows = Tensor(topk.data, DType::I32, {selected_count, 1}); }
        auto output = b16("attn_output", kHeads * kHeadDim);
        const auto shaped_query = query.reshape({kHeadDim, kHeads, 1});
        auto shaped_output      = output.reshape({kHeadDim, kHeads, 1});
        profile.measure(F(16) ? "sparse_mqa+out_rope_round" : "sparse_mqa", [&] {
            if (F(16) &&
                fast::sparse_mqa_fp32(shaped_query, window, position_t, sequence_t, sinks, kWindow,
                                      selected_count ? &latents : nullptr,
                                      selected_count ? &selected_rows : nullptr,
                                      1 / std::sqrt(float(kHeadDim)), shaped_output, &freq, kRope,
                                      stream)) {
                return;
            }
            if (F(16)) { throw std::runtime_error("bench: fast sparse_mqa not served"); }
            ops::sparse_mqa(shaped_query, window, position_t, sequence_t, sinks, kWindow,
                            selected_count ? &latents : nullptr,
                            selected_count ? &selected_rows : nullptr,
                            1 / std::sqrt(float(kHeadDim)), shaped_output, stream,
                            ops::SparseMqaPrecision::fp32);
        });
        // ---- attention_output
        if (!F(16)) {
            profile.measure("output_rope_round", [&] {
                rotate(output, kHeads, true);
                round(output, ops::BlockFloatRounding::E4M3_E8M0);
            });
        }
        auto latent = f32("latent", kOGroups * kOLora);
        const int group_width = kHeads * kHeadDim / kOGroups;
        profile.measure("output_a", [&] {
            std::array<Weight, 8> weights;
            std::array<Tensor, 8> inputs, outputs;
            std::array<ops::detail::GgufGemvProblem, 8> problems;
            const auto row_bytes = W().o_a.payload_bytes / W().o_a.n;
            for (int group = 0; group < kOGroups; ++group) {
                auto& part = weights[group];
                part       = W().o_a;
                part.qdata = static_cast<const std::byte*>(W().o_a.qdata) + group * kOLora * row_bytes;
                part.n = part.shape[0] = part.padded_shape[0] = kOLora;
                inputs[group]  = Tensor(static_cast<std::uint16_t*>(output.data) + group * group_width,
                                        DType::BF16, {group_width, 1});
                outputs[group] = col(static_cast<float*>(latent.data) + group * kOLora, DType::FP32, kOLora);
                problems[group] = {&part, &inputs[group], &outputs[group]};
            }
            if (!v2) {
                for (int group = 0; group < kOGroups; ++group) {
                    project(inputs[group], weights[group], outputs[group], false);
                }
                return;
            }
            if (!ops::detail::try_gguf_gemv_v2_grouped(std::span(problems).first(kOGroups), stream,
                                                       ops::detail::GemvV2Mode::Fused)) {
                throw std::runtime_error("bench: grouped output_a not served");
            }
        });
        auto latent16 = b16("latent16", kOGroups * kOLora);
        auto result   = f32("attn_result", kHidden);
        profile.measure("output_b", [&] {
            ops::cast_fp32_to_bf16(latent, latent16, stream);
            project(latent16, W().o_b, result, true);
        });
        profile.measure("hc_post", [&] {
            ops::manifold_hc_post(result, attention_c.post, attention_c.comb, kHc, residual, stream);
        });
        // ---- HC ffn coefficients (fast: + ffn norm, mixed with this layer's attention pre)
        Coefficients ffn_c;
        auto ffn32 = f32("ffn32", kHidden);
        Tensor normalized = b16("ffn_in", kHidden);
        profile.measure(F(1) ? "pre_hc_ffn+route_norm" : "pre_hc_ffn", [&] {
            ffn_c = F(1) ? coefficients(W().hc_ffn_fn, hc_ffn_scale, hc_ffn_base, "cf_", &attention_c.pre,
                                        &ffn_norm, &normalized, &ffn32)
                         : coefficients(W().hc_ffn_fn, hc_ffn_scale, hc_ffn_base, "cf_");
        });
        // ---- route (ffn_pipelined gpu_route scope)
        auto logits = f32("logits", kExperts);
        auto ids = i32("ids", kRouteK);
        auto weights = f32("route_w", kRouteK);
        if (!F(1)) {
            profile.measure("route_norm", [&] {
                normalized = normalize(residual, ffn_norm, "ffn_in", &ffn32, &attention_c.pre, kHc);
            });
        }
        profile.measure("route_router", [&] { dense_f32(ffn32, W().router, logits); });
        profile.measure("route_topk", [&] {
            ops::sqrt_softplus_topk(logits, router_bias, kRouteK, kRouteScale, ids, weights, stream);
        });
        // ---- combine (6 routed contributions + hc_post); expert outputs are synthetic columns,
        // `ffn_result` holds the shared expert output (here: a fixed synthetic column)
        auto routed = f32("routed", kHidden * kRouteK);
        auto ffn_result = f32("ffn_result", kHidden);
        auto shared = f32("shared", kHidden);
        check(cudaMemcpyAsync(ffn_result.data, shared.data, ffn_result.bytes(), cudaMemcpyDeviceToDevice,
                              stream), "shared");
        profile.measure("combine", [&] {
            if (F(64)) {
                const float* columns[kRouteK];
                for (int route = 0; route < kRouteK; ++route) {
                    columns[route] = static_cast<const float*>(routed.data) + route * kHidden;
                }
                if (!fast::routed_combine(columns, kRouteK, weights, one_t, ffn_result, ffn_c.post,
                                          ffn_c.comb, kHc, residual, stream)) {
                    throw std::runtime_error("bench: routed_combine not served");
                }
                return;
            }
            for (int route = 0; route < kRouteK; ++route) {
                const auto scale = col(static_cast<float*>(weights.data) + route, DType::FP32, 1);
                auto contribution = col(static_cast<float*>(routed.data) + route * kHidden, DType::FP32, kHidden);
                ops::manifold_hc_post(contribution, scale, one_t, 1, ffn_result, stream);
            }
            ops::manifold_hc_post(ffn_result, ffn_c.post, ffn_c.comb, kHc, residual, stream);
        });
        profile.measure("previous_copy", [&] {
            check(cudaMemcpyAsync(previous.data, ffn_c.pre.data, previous.bytes(),
                                  cudaMemcpyDeviceToDevice, stream), "copy");
        });
    }


    // ---- prefill attention (Program::attention_prompt, ATTENTION_PREFILL_BATCH=1) ----------
    // One layer of the batched prompt attention for `columns` columns starting at `begin`,
    // op groups timed with a device sync around each (wall = host enqueue + GPU time).
    std::map<std::string, double> prefill_ms;
    template <class F> void timed_group(const std::string& name, F&& f) {
        check(cudaStreamSynchronize(stream), "sync");
        const auto t0 = std::chrono::steady_clock::now();
        f();
        check(cudaStreamSynchronize(stream), "sync");
        prefill_ms[name] += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
    void set_position(int p) {
        position = p;
        ops::set_i32_scalar(position_t, p, stream);
    }
    void prefill_project(const Tensor& input, const Weight& weight, Tensor& out) {
        if (batched && prefill::gguf_gemm(input, weight, out, stream, true)) { return; }
        ops::projection_fp32(input, weight, out, stream);
    }
    void prefill_layer(const LayerKind& kind, int begin, int columns) {
        constexpr int tile = 128;
        Tensor tile_residual(buffer("p_resid", std::size_t(kHc) * kHidden * tile * 4), DType::FP32,
                             {kHc * kHidden, tile});
        auto* hc_scratch = static_cast<float*>(buffer("p_hc", std::size_t(64) * tile * 4));
        const int query_width = kHeads * kHeadDim;
        const std::size_t carry_bytes = std::size_t(kHc) * kHidden * 4 + 64 * 1024;
        void* carry = buffer("p_carry", carry_bytes);
        void* frame = buffer("p_frame", carry_bytes * 2048);
        auto qbuf = b16("p_query", query_width * columns), obuf = b16("p_output", query_width * columns);
        auto kvbuf = b16("p_kv", kHeadDim * columns);
        auto pre = f32("p_pre", kHc * columns), coeffs = f32("p_coeffs", (2 * kHc + kHc * kHc) * columns);
        std::vector<std::int32_t> meta(std::size_t(columns) * 3);
        for (int i = 0; i < columns; ++i) {
            meta[i] = begin + i;
            meta[columns + i] = kind.compress_ratio ? std::min(kTopK, (begin + i + 1) / kind.compress_ratio) : 0;
            meta[2 * columns + i] = 0;
        }
        auto* meta_d = static_cast<std::int32_t*>(buffer("p_meta", std::size_t(columns) * 12));
        check(cudaMemcpy(meta_d, meta.data(), meta.size() * 4, cudaMemcpyHostToDevice), "meta");
        auto column_copy = [&](int column, bool store) {
            auto* address = static_cast<std::byte*>(frame) + std::size_t(column) * carry_bytes;
            check(cudaMemcpyAsync(store ? address : carry, store ? carry : address, carry_bytes,
                                  cudaMemcpyDeviceToDevice, stream), "carry");
        };
        for (int first = 0; first < columns; first += tile) {
            const int n = std::min(tile, columns - first);
            auto input = Tensor(buffer("p_in", std::size_t(kHidden) * tile * 2), DType::BF16, {kHidden, n});
            auto input32 = Tensor(buffer("p_in32", std::size_t(kHidden) * tile * 4), DType::FP32, {kHidden, n});
            if (batched) timed_group("front batched(engram/col + hc + norm)", [&] {
                for (int local = 0; local < n && kind.engram; ++local) {
                    set_position(begin + first + local);
                    column_copy(first + local, false);
                    engram();
                    column_copy(first + local, true);
                }
                auto R = tile_residual.slice(1, 0, n);
                check(cudaMemcpy2DAsync(R.data, std::size_t(kHc) * kHidden * 4, static_cast<std::byte*>(frame) + std::size_t(first) * carry_bytes, carry_bytes,
                                        std::size_t(kHc) * kHidden * 4, n, cudaMemcpyDeviceToDevice,
                                        stream), "gather");
                Tensor mixes(hc_scratch, DType::FP32, {kMixes, n});
                Tensor mix(hc_scratch + 24 * tile, DType::FP32, {kHc, n});
                Tensor post(hc_scratch + 28 * tile, DType::FP32, {kHc, n});
                Tensor comb(hc_scratch + 32 * tile, DType::FP32, {kHc * kHc, n});
                Tensor pre_t(static_cast<float*>(pre.data) + std::size_t(first) * kHc, DType::FP32, {kHc, n});
                check(cudaMemcpy2DAsync(mix.data, kHc * 4, static_cast<std::byte*>(frame) + std::size_t(first) * carry_bytes, carry_bytes, kHc * 4, n,
                                        cudaMemcpyDeviceToDevice, stream), "mix");
                ops::projection_fp32(R, W().hc_attn_fn, mixes, stream);
                ops::manifold_hc_coefficients(R, mixes, hc_attn_scale, hc_attn_base, kHc, kEps, kHcEps,
                                              kSinkhorn, pre_t, post, comb, stream);
                ops::manifold_hc_pre_norm(R, &mix, attn_norm, kHc, kEps, input, &input32, stream);
                auto* saved = static_cast<float*>(coeffs.data) + std::size_t(first) * (2 * kHc + kHc * kHc);
                const std::size_t cw = (2 * kHc + kHc * kHc) * 4;
                check(cudaMemcpy2DAsync(saved, cw, pre_t.data, kHc * 4, kHc * 4, n, cudaMemcpyDeviceToDevice, stream), "i");
                check(cudaMemcpy2DAsync(saved + kHc, cw, post.data, kHc * 4, kHc * 4, n, cudaMemcpyDeviceToDevice, stream), "i");
                check(cudaMemcpy2DAsync(saved + 2 * kHc, cw, comb.data, kHc * kHc * 4, kHc * kHc * 4, n, cudaMemcpyDeviceToDevice, stream), "i");
            });
            if (!batched) timed_group("front_per_column(engram+hc+norm)", [&] {
                for (int local = 0; local < n; ++local) {
                    set_position(begin + first + local);
                    column_copy(first + local, false);
                    if (kind.engram) { engram(); }
                    auto c = coefficients(W().hc_attn_fn, hc_attn_scale, hc_attn_base, "pa_");
                    auto in_c = input.slice(1, local, 1);
                    auto in32_c = input32.slice(1, local, 1);
                    ops::manifold_hc_pre_norm(residual, &previous, attn_norm, kHc, kEps, in_c, &in32_c, stream);
                    auto* saved = static_cast<float*>(coeffs.data) + std::size_t(first + local) * (2 * kHc + kHc * kHc);
                    check(cudaMemcpyAsync(saved, c.pre.data, 16, cudaMemcpyDeviceToDevice, stream), "c");
                    check(cudaMemcpyAsync(saved + kHc, c.post.data, 16, cudaMemcpyDeviceToDevice, stream), "c");
                    check(cudaMemcpyAsync(saved + 2 * kHc, c.comb.data, 64, cudaMemcpyDeviceToDevice, stream), "c");
                    check(cudaMemcpyAsync(static_cast<float*>(pre.data) + std::size_t(first + local) * kHc,
                                          c.pre.data, 16, cudaMemcpyDeviceToDevice, stream), "c");
                    column_copy(first + local, true);
                }
            });
            auto query_a = Tensor(buffer("p_qa", std::size_t(kQLora) * tile * 4), DType::FP32, {kQLora, n});
            auto kv_raw = Tensor(buffer("p_kvr", std::size_t(kHeadDim) * tile * 4), DType::FP32, {kHeadDim, n});
            auto qr = Tensor(buffer("p_qr", std::size_t(kQLora) * tile * 2), DType::BF16, {kQLora, n});
            auto qr32 = Tensor(buffer("p_qr32", std::size_t(kQLora) * tile * 4), DType::FP32, {kQLora, n});
            auto query_raw = Tensor(buffer("p_qraw", std::size_t(query_width) * tile * 4), DType::FP32, {query_width, n});
            auto kv = Tensor(static_cast<std::uint16_t*>(kvbuf.data) + std::size_t(first) * kHeadDim, DType::BF16, {kHeadDim, n});
            auto query = Tensor(static_cast<std::uint16_t*>(qbuf.data) + std::size_t(first) * query_width, DType::BF16, {query_width, n});
            Tensor positions(meta_d + first, DType::I32, {n});
            timed_group("query_a+kv projection", [&] {
                prefill_project(input, W().q_a, query_a);
                prefill_project(input, W().kv, kv_raw);
            });
            timed_group("qkv norm+rope+round", [&] {
                ops::manifold_hc_pre_norm(query_a, nullptr, q_norm, 1, kEps, qr, &qr32, stream);
                ops::manifold_hc_pre_norm(kv_raw, nullptr, kv_norm, 1, kEps, kv, nullptr, stream);
                auto shaped = kv.reshape({kHeadDim, 1, n});
                ops::rotary_tail(shaped, positions, freq, kRope, false, shaped, stream);
                round(kv, ops::BlockFloatRounding::E4M3_E8M0);
            });
            timed_group("query_b projection", [&] { prefill_project(qr, W().q_b, query_raw); });
            timed_group("query cast+rope", [&] {
                ops::cast_fp32_to_bf16(query_raw, query, stream);
                auto shaped = query.reshape({kHeadDim, kHeads, n});
                ops::rotary_tail(shaped, positions, freq, kRope, false, shaped, stream);
            });
            if (kind.kv_source || kind.index_source) {
                timed_group("compressor+indexer per column", [&] {
                    for (int local = 0; local < n; ++local) {
                        set_position(begin + first + local);
                        column_copy(first + local, false);
                        if (kind.kv_source) { compress(kind, input.slice(1, local, 1)); }
                        if (kind.index_source) {
                            auto qr32_c = qr32.slice(1, local, 1);
                            auto in32_c = input32.slice(1, local, 1);
                            index(kind, qr32_c, in32_c);
                        }
                        column_copy(first + local, true);
                    }
                });
            }
        }
        // sparse attention over all columns
        auto query = Tensor(qbuf.data, DType::BF16, {kHeadDim, kHeads, columns});
        auto output = Tensor(obuf.data, DType::BF16, {kHeadDim, kHeads, columns});
        auto chunk_kv = Tensor(kvbuf.data, DType::BF16, {kHeadDim, columns});
        auto sel = i32("p_sel", kTopK * columns);
        {
            std::vector<std::int32_t> rows(std::size_t(kTopK) * columns);
            std::mt19937 r(7);
            for (int i = 0; i < columns; ++i) {
                const int count = std::max(1, meta[columns + i] ? (begin + i + 1) / std::max(1, kind.compress_ratio) : 1);
                for (int k = 0; k < kTopK; ++k) { rows[std::size_t(i) * kTopK + k] = int(r() % count); }
            }
            check(cudaMemcpy(sel.data, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice), "sel");
        }
        Tensor selected(sel.data, DType::I32, {kTopK, columns});
        Tensor counts(meta_d + columns, DType::I32, {columns});
        timed_group("sparse_mqa_prefill", [&] {
            ops::sparse_mqa_prefill(query, window, chunk_kv, begin, sinks, kWindow,
                                    kind.compress_ratio ? &latents : nullptr,
                                    kind.compress_ratio ? &selected : nullptr,
                                    kind.compress_ratio ? &counts : nullptr,
                                    1 / std::sqrt(float(kHeadDim)), output, stream,
                                    ops::SparseMqaPrecision::fp32, false);
        });
        timed_group("window_write", [&] {
            const int retained = std::min(columns, kWindow), first = columns - retained;
            auto suffix = chunk_kv.slice(1, first, retained);
            Tensor positions(meta_d + first, DType::I32, {retained});
            Tensor sequences(meta_d + 2 * columns, DType::I32, {retained});
            ops::mqa_ring_write(suffix, positions, sequences, window, stream);
        });
        const int group_width = query_width / kOGroups, latent_width = kOGroups * kOLora;
        for (int first = 0; first < columns; first += tile) {
            const int n = std::min(tile, columns - first);
            Tensor out(static_cast<std::uint16_t*>(obuf.data) + std::size_t(first) * query_width, DType::BF16, {query_width, n});
            Tensor positions(meta_d + first, DType::I32, {n});
            timed_group("output rope+round", [&] {
                auto shaped = out.reshape({kHeadDim, kHeads, n});
                ops::rotary_tail(shaped, positions, freq, kRope, true, shaped, stream);
                round(out, ops::BlockFloatRounding::E4M3_E8M0);
            });
            Tensor packed(buffer("p_packed", std::size_t(group_width) * tile * 2), DType::BF16, {group_width, n});
            Tensor group_result(buffer("p_gr", std::size_t(kOLora) * tile * 4), DType::FP32, {kOLora, n});
            Tensor latent(buffer("p_lat", std::size_t(latent_width) * tile * 4), DType::FP32, {latent_width, n});
            timed_group("output_a projection", [&] {
                if (batched && prefill::grouped_output_a(out, W().o_a, latent, stream)) {
                    return;
                }
                const auto row_bytes = W().o_a.payload_bytes / W().o_a.n;
                for (int group = 0; group < kOGroups; ++group) {
                    check(cudaMemcpy2DAsync(packed.data, std::size_t(group_width) * 2,
                        static_cast<std::uint16_t*>(out.data) + std::size_t(group) * group_width,
                        std::size_t(query_width) * 2, std::size_t(group_width) * 2, n,
                        cudaMemcpyDeviceToDevice, stream), "pack");
                    auto part = W().o_a;
                    part.qdata = static_cast<const std::byte*>(W().o_a.qdata) + std::size_t(group) * kOLora * row_bytes;
                    part.n = part.shape[0] = part.padded_shape[0] = kOLora;
                    prefill_project(packed, part, group_result);
                    check(cudaMemcpy2DAsync(static_cast<float*>(latent.data) + std::size_t(group) * kOLora,
                        std::size_t(latent_width) * 4, group_result.data, std::size_t(kOLora) * 4,
                        std::size_t(kOLora) * 4, n, cudaMemcpyDeviceToDevice, stream), "unpack");
                }
            });
            Tensor latent16(buffer("p_lat16", std::size_t(latent_width) * tile * 2), DType::BF16, {latent_width, n});
            Tensor result(buffer("p_res", std::size_t(kHidden) * tile * 4), DType::FP32, {kHidden, n});
            timed_group("output_b projection", [&] {
                ops::cast_fp32_to_bf16(latent, latent16, stream);
                prefill_project(latent16, W().o_b, result);
            });
            if (batched) timed_group("hc_post batched", [&] {
                const std::size_t width = std::size_t(kHc) * kHidden * 4, cw = (2 * kHc + kHc * kHc) * 4;
                auto R = tile_residual.slice(1, 0, n);
                check(cudaMemcpy2DAsync(R.data, width, static_cast<std::byte*>(frame) + std::size_t(first) * carry_bytes, carry_bytes, width, n, cudaMemcpyDeviceToDevice, stream), "g");
                Tensor post(hc_scratch + 28 * tile, DType::FP32, {kHc, n});
                Tensor comb(hc_scratch + 32 * tile, DType::FP32, {kHc * kHc, n});
                auto* saved = static_cast<float*>(coeffs.data) + std::size_t(first) * (2 * kHc + kHc * kHc);
                check(cudaMemcpy2DAsync(post.data, kHc * 4, saved + kHc, cw, kHc * 4, n, cudaMemcpyDeviceToDevice, stream), "p");
                check(cudaMemcpy2DAsync(comb.data, kHc * kHc * 4, saved + 2 * kHc, cw, kHc * kHc * 4, n, cudaMemcpyDeviceToDevice, stream), "p");
                ops::manifold_hc_post(result, post, comb, kHc, R, stream);
                check(cudaMemcpy2DAsync(static_cast<std::byte*>(frame) + std::size_t(first) * carry_bytes, carry_bytes, R.data, width, width, n, cudaMemcpyDeviceToDevice, stream), "s");
            });
            if (!batched) timed_group("hc_post per column", [&] {
                for (int local = 0; local < n; ++local) {
                    column_copy(first + local, false);
                    auto* saved = static_cast<float*>(coeffs.data) + std::size_t(first + local) * (2 * kHc + kHc * kHc);
                    auto post = col(saved + kHc, DType::FP32, kHc);
                    auto comb = col(saved + 2 * kHc, DType::FP32, kHc * kHc);
                    auto rc = result.slice(1, local, 1);
                    ops::manifold_hc_post(rc, post, comb, kHc, residual, stream);
                    column_copy(first + local, true);
                }
            });
        }
    }

    // Tensors compared by --dump/--compare after one deterministic pass of each kind.
    std::vector<std::pair<std::string, Tensor>> outputs() {
        return {{"residual", residual},
                {"previous", previous},
                {"window", window},
                {"query", b16("query", kHeads * kHeadDim)},
                {"attn_output", b16("attn_output", kHeads * kHeadDim)},
                {"attn_result", f32("attn_result", kHidden)},
                {"ca_pre", f32("ca_pre", kHc)},
                {"ca_post", f32("ca_post", kHc)},
                {"ca_comb", f32("ca_comb", kHc * kHc)},
                {"cf_comb", f32("cf_comb", kHc * kHc)},
                {"input32", f32("input32", kHidden)},
                {"qr32", f32("qr32", kQLora)},
                {"logits", f32("logits", kExperts)},
                {"input", b16("input", kHidden)},
                {"qr", b16("qr", kQLora)},
                {"kvn", b16("kvn", kHeadDim)},
                {"latent", f32("latent", kOGroups * kOLora)},
                {"ffn_in", b16("ffn_in", kHidden)},
                {"ffn32", f32("ffn32", kHidden)},
                {"ffn_result", f32("ffn_result", kHidden)},
                {"route_w", f32("route_w", kRouteK)},
                {"ids", i32("ids", kRouteK)},
                {"i_query", b16("i_query", kIndexHeads * kIndexDim)},
                {"i_weights", f32("i_weights", kIndexHeads)},
                {"c_latent", b16("c_latent", kHeadDim)},
                {"e_kv", f32("e_kv", (kHc + 1) * kHidden)},
                {"latents", latents},
                {"keys", keys},
                {"topk", topk}};
    }
};

std::vector<float> to_float(const Tensor& t) {
    std::vector<float> out(t.numel());
    if (t.dtype == DType::BF16) {
        std::vector<std::uint16_t> h(t.numel());
        check(cudaMemcpy(h.data(), t.data, h.size() * 2, cudaMemcpyDeviceToHost), "dl");
        for (std::size_t i = 0; i < h.size(); ++i) {
            const std::uint32_t u = std::uint32_t(h[i]) << 16;
            std::memcpy(&out[i], &u, 4);
        }
    } else if (t.dtype == DType::I32) {
        std::vector<std::int32_t> h(t.numel());
        check(cudaMemcpy(h.data(), t.data, h.size() * 4, cudaMemcpyDeviceToHost), "dl");
        for (std::size_t i = 0; i < h.size(); ++i) { out[i] = float(h[i]); }
    } else {
        check(cudaMemcpy(out.data(), t.data, out.size() * 4, cudaMemcpyDeviceToHost), "dl");
    }
    return out;
}

const LayerKind kKinds[] = {
    // name                ratio source index cand_src cand_mask engram
    {"plain(L0)", 0, false, false, false, false, false},
    {"plain+engram(L1)", 0, false, false, false, false, true},
    {"r2_src_idx(L2,8)", 2, true, true, false, false, false},
    {"r2_src_idx_engram(L14)", 2, true, true, false, false, true},
    {"r2(L3-19)", 2, false, false, false, false, false},
    {"r1_src_idx_cand(L20)", 1, true, true, true, false, false},
    {"r1(L21-39)", 1, false, false, false, false, false},
    {"r1_idx_mask(L24,28,32,36)", 1, false, true, false, true, false},
};

// layer -> kind index
int kind_of(int layer) {
    if (layer == 0) { return 0; }
    if (layer == 1) { return 1; }
    if (layer == 2 || layer == 8) { return 2; }
    if (layer == 14) { return 3; }
    if (layer < 20) { return 4; }
    if (layer == 20) { return 5; }
    if (layer == 24 || layer == 28 || layer == 32 || layer == 36) { return 7; }
    return 6;
}

// --replay DIR: one sparse_mqa call dumped by INFERNIX_DEEPSEEK_FAST_LAYER_CHECK_DUMP, run
// through the reference (sparse_mqa FP32 + inverse rope + E4M3 round) and the fast kernel.
int replay(const std::string& dir, int device) {
    check(cudaSetDevice(device), "set device");
    std::map<std::string, long long> meta;
    {
        std::ifstream f(dir + "/meta.txt");
        std::string key;
        long long value;
        while (f >> key >> value) { meta[key] = value; }
    }
    const int heads = int(meta["heads"]), width = int(meta["width"]), ring = int(meta["ring"]),
              selected_count = int(meta["selected"]), capacity = int(meta["capacity"]),
              rotary = int(meta["rotary_dim"]), window_size = int(meta["window_size"]);
    Device d;
    auto load = [&](const char* name) { return read_file(dir + "/" + name); };
    auto up = [&](const std::vector<std::uint8_t>& h) { return upload(d, h.data(), h.size()); };
    const auto q_h = load("query.bin"), w_h = load("window.bin"), l_h = load("latents.bin"),
               s_h = load("selected.bin"), k_h = load("sinks.bin"), f_h = load("freq.bin");
    Tensor query(up(q_h), DType::BF16, {width, heads, 1});
    Tensor window(up(w_h), DType::BF16, {width, ring, 1});
    Tensor latents, selected;
    if (selected_count) {
        latents  = Tensor(up(l_h), DType::BF16, {width, capacity, 1});
        selected = Tensor(up(s_h), DType::I32, {selected_count, 1});
    }
    Tensor sinks(up(k_h), DType::FP32, {heads});
    Tensor freq(up(f_h), DType::FP32, {rotary / 2});
    std::array<std::int32_t, 2> pos_seq{int(meta["position"]), int(meta["sequence"])};
    auto* words = static_cast<std::int32_t*>(upload(d, pos_seq.data(), 8));
    Tensor position(words, DType::I32, {1}), sequence(words + 1, DType::I32, {1});
    auto make = [&] { return Tensor(d.get(std::size_t(heads) * width * 2), DType::BF16, {width, heads, 1}); };
    auto reference = make(), bare_reference = make(), fast_out = make(), bare_fast = make();
    const float scale = 1 / std::sqrt(float(width));
    cudaStream_t stream{};
    check(cudaStreamCreate(&stream), "stream");
    ops::sparse_mqa(query, window, position, sequence, sinks, window_size,
                    selected_count ? &latents : nullptr, selected_count ? &selected : nullptr,
                    scale, reference, stream, ops::SparseMqaPrecision::fp32);
    check(cudaMemcpyAsync(bare_reference.data, reference.data, reference.bytes(),
                          cudaMemcpyDeviceToDevice, stream), "copy");
    ops::rotary_tail(reference, position, freq, rotary, true, reference, stream);
    Tensor flat(reference.data, DType::BF16, {width * heads, 1});
    ops::block_float_round(flat, ops::BlockFloatRounding::E4M3_E8M0, flat, stream);
    if (!fast::sparse_mqa_fp32(query, window, position, sequence, sinks, window_size,
                               selected_count ? &latents : nullptr,
                               selected_count ? &selected : nullptr, scale, fast_out, &freq,
                               rotary, stream) ||
        !fast::sparse_mqa_fp32(query, window, position, sequence, sinks, window_size,
                               selected_count ? &latents : nullptr,
                               selected_count ? &selected : nullptr, scale, bare_fast, nullptr,
                               rotary, stream)) {
        std::printf("replay: fast kernel not served\n");
        return 1;
    }
    check(cudaStreamSynchronize(stream), "sync");
    auto host = [&](const Tensor& t) {
        std::vector<std::uint16_t> v(t.numel());
        check(cudaMemcpy(v.data(), t.data, v.size() * 2, cudaMemcpyDeviceToHost), "down");
        return v;
    };
    auto file16 = [&](const char* name) {
        const auto b = load(name);
        std::vector<std::uint16_t> v(b.size() / 2);
        std::memcpy(v.data(), b.data(), v.size() * 2);
        return v;
    };
    const auto ref = host(reference), bref = host(bare_reference), fst = host(fast_out),
               bfst = host(bare_fast);
    auto report = [&](const char* what, const std::vector<std::uint16_t>& a,
                      const std::vector<std::uint16_t>& b) {
        std::size_t differ = 0, first = a.size();
        for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
            if (a[i] != b[i]) { ++differ; first = std::min(first, i); }
        }
        std::printf("%-34s differ=%zu", what, differ);
        if (differ) {
            std::printf(" first=%zu head=%zu feature=%zu a=0x%04x b=0x%04x", first, first / width,
                        first % width, a[first], b[first]);
        }
        std::printf("\n");
    };
    std::printf("replay %s: position %lld selected %d ring %d capacity %d\n", dir.c_str(),
                meta["position"], selected_count, ring, capacity);
    report("fast vs reference (here)", fst, ref);
    report("bare fast vs bare reference (here)", bfst, bref);
    report("reference here vs dumped", ref, file16("reference.bin"));
    report("fast here vs dumped", fst, file16("fast.bin"));
    report("bare ref here vs dumped", bref, file16("bare_reference.bin"));
    report("bare fast here vs dumped", bfst, file16("bare_fast.bin"));
    return 0;
}

}  // namespace

// ---- L2 prefetch study (--l2 1) ---------------------------------------------------------------
// Can the GPU use a lane-gate wait (device idle, waiting for the CPU experts) to pull the next
// layer's first weights into L2? Per weight: T=1 GEMV (GEMV v2 fused, as the engine) cold (after
// streaming a 512 MiB flush buffer), after an L2 prefetch of exactly its bytes, and hot (repeat);
// then the decode-order chain hc_fn + q_a + kv + q_b cold vs prefetched as one group.
__global__ void l2_prefetch_kernel(const char* base, std::size_t bytes) {
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x * 128;
    for (std::size_t offset = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 128;
         offset < bytes; offset += stride) {
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(base + offset));
    }
}

__global__ void flush_kernel(const float4* data, std::size_t count, float* sink) {
    float4 sum{};
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += std::size_t(gridDim.x) * blockDim.x) {
        const auto v = data[i];
        sum.x += v.x + v.y + v.z + v.w;
    }
    if (sum.x == 12345.678F) { *sink = sum.x; }
}

void l2_study(Bench& bench, int iterations) {
    auto& w   = bench.sets[0];
    auto& d   = bench.d;
    auto st   = bench.stream;
    const std::size_t flush_bytes = 512ULL << 20;
    auto* flush = static_cast<const float4*>(d.get(flush_bytes));
    check(cudaMemsetAsync(const_cast<float4*>(flush), 0, flush_bytes, st), "m");
    auto* sink = static_cast<float*>(d.get(4));
    const auto do_flush = [&] {
        flush_kernel<<<1024, 256, 0, st>>>(flush, flush_bytes / 16, sink);
        check(cudaGetLastError(), "flush");
    };
    const auto prefetch = [&](const Weight& weight) {
        l2_prefetch_kernel<<<256, 256, 0, st>>>(static_cast<const char*>(weight.payload),
                                                weight.payload_bytes);
        check(cudaGetLastError(), "prefetch");
    };
    auto oa = w.o_a;
    oa.n = oa.shape[0] = oa.padded_shape[0] = kOLora;
    struct Item { const char* name; Weight* weight; };
    std::vector<Item> list = {{"hc_attn_fn", &w.hc_attn_fn}, {"q_a", &w.q_a}, {"kv", &w.kv},
                              {"q_b", &w.q_b}, {"o_a(group)", &oa}, {"o_b", &w.o_b},
                              {"engram_kv", &w.engram_kv}, {"router", &w.router}};
    cudaEvent_t e0, e1, e2;
    check(cudaEventCreate(&e0), "e");
    check(cudaEventCreate(&e1), "e");
    check(cudaEventCreate(&e2), "e");
    std::map<const Weight*, std::pair<Tensor, Tensor>> io;
    for (auto& item : list) {
        const auto& weight = *item.weight;
        std::vector<std::uint16_t> in(std::size_t(weight.k), bf16(0.5F));
        io.emplace(item.weight,
                   std::pair{Tensor(upload(d, in.data(), in.size() * 2), DType::BF16, {weight.k, 1}),
                             Tensor(d.get(std::size_t(weight.n) * 4), DType::FP32, {weight.n, 1})});
    }
    const auto gemv = [&](const Weight* weight) {
        auto& [input, output] = io.at(weight);
        if (!ops::detail::try_gguf_gemv_v2(input, *weight, output, st, ops::detail::GemvV2Mode::Fused)) {
            ops::projection_fp32(input, *weight, output, st);
        }
    };
    const auto elapsed = [&](cudaEvent_t a, cudaEvent_t b) {
        float ms = 0;
        check(cudaEventElapsedTime(&ms, a, b), "t");
        return double(ms);
    };
    // Each case: flush, [prefetch], gemv list; events around the prefetch and the GEMVs.
    const auto run = [&](const std::vector<const Weight*>& weights, int mode) {
        // mode 0 cold, 1 prefetched, 2 hot (run twice, time the second)
        double gemv_ms = 0, prefetch_ms = 0;
        for (int it = 0; it < iterations; ++it) {
            do_flush();
            if (mode == 2) { for (auto* x : weights) { gemv(x); } }
            check(cudaEventRecord(e0, st), "r");
            if (mode == 1) { for (auto* x : weights) { prefetch(*x); } }
            check(cudaEventRecord(e1, st), "r");
            for (auto* x : weights) { gemv(x); }
            check(cudaEventRecord(e2, st), "r");
            check(cudaEventSynchronize(e2), "s");
            prefetch_ms += elapsed(e0, e1);
            gemv_ms += elapsed(e1, e2);
        }
        return std::pair{gemv_ms / iterations, prefetch_ms / iterations};
    };
    std::printf("l2 study (%d iterations, GEMV v2 fused, T=1): weight MB cold_ms prefetched_ms hot_ms prefetch_ms\n",
                iterations);
    for (auto& item : list) {
        const auto cold = run({item.weight}, 0), pre = run({item.weight}, 1), hot = run({item.weight}, 2);
        std::printf("  %-11s %7.2f MB  cold %.4f  prefetched %.4f  hot %.4f  prefetch %.4f ms\n", item.name,
                    item.weight->payload_bytes / 1048576.0, cold.first, pre.first, hot.first, pre.second);
    }
    const std::vector<std::vector<const Weight*>> chains = {
        {&w.hc_attn_fn, &w.q_a, &w.kv, &w.q_b},
        {&w.hc_attn_fn, &w.q_a, &w.kv, &w.q_b, &oa},
        {&w.engram_kv}};
    for (const auto& chain : chains) {
        double bytes = 0;
        for (auto* x : chain) { bytes += x->payload_bytes; }
        const auto cold = run(chain, 0), pre = run(chain, 1), hot = run(chain, 2);
        std::printf("  chain of %zu (%.1f MB): cold %.4f  prefetched %.4f  hot %.4f  prefetch %.4f ms  saved %.4f ms\n",
                    chain.size(), bytes / 1048576.0, cold.first, pre.first, hot.first, pre.second,
                    cold.first - pre.first);
    }
}

int main(int argc, char** argv) {
    try {
        // Same CUDA ordinals as the engine (PCI bus order: 0 = RTX PRO 4000, 1 = RTX 5080).
        if (!std::getenv("CUDA_DEVICE_ORDER")) { _putenv("CUDA_DEVICE_ORDER=PCI_BUS_ID"); }
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
            std::printf("SKIP: no CUDA device\n");
            return 77;
        }
        Bench bench;
        int iterations = 100;
        unsigned long long hold_ns = 3000000;
        std::string dump, compare, replay_dir;
        int prefill_columns = 0, gemm_columns = 0, l2_mode = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + a); }
                return argv[++i];
            };
            if (a == "--device") {
                bench.device = std::stoi(next());
            } else if (a == "--iterations") {
                iterations = std::stoi(next());
            } else if (a == "--position") {
                bench.position = std::stoi(next());
            } else if (a == "--dump") {
                dump = next();
            } else if (a == "--compare") {
                compare = next();
            } else if (a == "--fused") {
                bench.fused = std::stoi(next());
            } else if (a == "--fast") {
                bench.fast = std::stoi(next());
            } else if (a == "--mask") {
                bench.mask = unsigned(std::stoul(next(), nullptr, 0));
            } else if (a == "--v2") {
                bench.v2 = std::stoi(next());
            } else if (a == "--batched") {
                bench.batched = std::stoi(next());
            } else if (a == "--gemm") {
                gemm_columns = std::stoi(next());
            } else if (a == "--prefill") {
                prefill_columns = std::stoi(next());
            } else if (a == "--replay") {
                replay_dir = next();
            } else if (a == "--no-previous") {
                bench.no_previous = std::stoi(next());
            } else if (a == "--realistic") {
                bench.realistic = std::stoi(next());
            } else if (a == "--weights") {
                bench.weights_dir = next();
            } else if (a == "--l2") {
                l2_mode = std::stoi(next());
            } else {
                throw std::invalid_argument("unknown argument " + a);
            }
        }
        if (!replay_dir.empty()) { return replay(replay_dir, bench.device); }
        bench.init();
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, bench.device), "props");
        std::printf("device %d: %s, %d SMs; position %d; fast=%d fused=%d\n", bench.device,
                    prop.name, prop.multiProcessorCount, bench.position, bench.fast, bench.fused);
        if (l2_mode) {
            std::printf("L2 %d MiB, persisting max %d MiB\n", prop.l2CacheSize >> 20,
                        prop.persistingL2CacheMaxSize >> 20);
            l2_study(bench, std::min(iterations, 20));
            return 0;
        }

        if (gemm_columns > 0) {
            // exact multi-column GGUF projection vs projection_fp32 (linear_dispatch)
            const int T = gemm_columns;
            auto& w = bench.sets[0];
            auto oa = w.o_a;
            oa.n = oa.shape[0] = oa.padded_shape[0] = kOLora;
            const std::pair<const char*, Weight*> list[] = {{"q_a", &w.q_a}, {"kv", &w.kv}, {"q_b", &w.q_b},
                                                            {"o_a(group)", &oa}, {"o_b", &w.o_b},
                                                            {"engram_kv", &w.engram_kv}};
            cudaEvent_t e0, e1;
            check(cudaEventCreate(&e0), "e");
            check(cudaEventCreate(&e1), "e");
            for (auto& [name, weight] : list) {
                const auto in_h = heavy_floats(std::size_t(weight->k) * T, 1.0F, 99);
                std::vector<std::uint16_t> in_b(in_h.size());
                for (std::size_t i = 0; i < in_h.size(); ++i) { in_b[i] = bf16(in_h[i]); }
                Tensor input(upload(bench.d, in_b.data(), in_b.size() * 2), DType::BF16, {weight->k, T});
                Tensor ref(bench.d.get(std::size_t(weight->n) * T * 4), DType::FP32, {weight->n, T});
                Tensor got(bench.d.get(std::size_t(weight->n) * T * 4), DType::FP32, {weight->n, T});
                Tensor ref2(bench.d.get(std::size_t(weight->n) * T * 4), DType::FP32, {weight->n, T});
                // Device::get zeroes memory on the default stream. Finish before
                // the non-blocking benchmark stream touches the new buffers.
                check(cudaStreamSynchronize(nullptr), "projection initialization");
                float ref_ms = 0, got_ms = 0;
                check(cudaEventRecord(e0, bench.stream), "r");
                ops::projection_fp32(input, *weight, ref, bench.stream);
                check(cudaEventRecord(e1, bench.stream), "r");
                check(cudaEventSynchronize(e1), "s");
                check(cudaEventElapsedTime(&ref_ms, e0, e1), "t");
                ops::projection_fp32(input, *weight, ref2, bench.stream);
                if (!prefill::gguf_gemm(input, *weight, got, bench.stream, true)) { throw std::runtime_error("gemm not served"); }
                check(cudaEventRecord(e0, bench.stream), "r");
                for (int rep = 0; rep < 5; ++rep) { (void)prefill::gguf_gemm(input, *weight, got, bench.stream, true); }
                check(cudaEventRecord(e1, bench.stream), "r");
                check(cudaEventSynchronize(e1), "s");
                check(cudaEventElapsedTime(&got_ms, e0, e1), "t");
                got_ms /= 5;
                std::vector<float> a(std::size_t(weight->n) * T), b(a.size());
                check(cudaMemcpy(a.data(), ref.data, a.size() * 4, cudaMemcpyDeviceToHost), "d");
                check(cudaMemcpy(b.data(), got.data, b.size() * 4, cudaMemcpyDeviceToHost), "d");
                std::size_t differ = 0, unstable = 0, first_bad = SIZE_MAX;
                std::vector<float> a2(a.size());
                check(cudaMemcpy(a2.data(), ref2.data, a2.size() * 4, cudaMemcpyDeviceToHost), "d");
                for (std::size_t i = 0; i < a.size(); ++i) {
                    const bool bad = std::memcmp(&a[i], &b[i], 4) != 0;
                    differ += bad;
                    if (bad && first_bad == SIZE_MAX) { first_bad = i; }
                    unstable += std::memcmp(&a[i], &a2[i], 4) != 0;
                }
                std::printf("   ref-vs-ref2 unstable=%zu", unstable);
                if (first_bad != SIZE_MAX) {
                    std::printf(" first diff #%zu (token %zu row %zu): ref %.9g ref2 %.9g got %.9g", first_bad,
                                first_bad / weight->n, first_bad % weight->n, a[first_bad], a2[first_bad], b[first_bad]);
                }
                std::printf("\n");
                std::printf("gemm %-11s N=%6d K=%6d T=%d  differ=%zu  linear_dispatch %.3f ms  gemm %.3f ms (%.1f us/col)\n",
                            name, weight->n, weight->k, T, differ, ref_ms, got_ms, got_ms * 1e3 / T);
                if (differ || unstable) { throw std::runtime_error("projection bit mismatch"); }
            }
            if (T <= 128) {
                constexpr int width = kHeads * kHeadDim, rows = kOGroups * kOLora;
                const auto host = heavy_floats(std::size_t(width) * T, 1.0F, 103);
                std::vector<std::uint16_t> bits(host.size());
                for (std::size_t i = 0; i < bits.size(); ++i) { bits[i] = bf16(host[i]); }
                Tensor x(upload(bench.d, bits.data(), bits.size() * 2), DType::BF16, {width, T});
                Tensor got(bench.d.get(rows * T * 4), DType::FP32, {rows, T});
                Tensor ref(bench.d.get(rows * T * 4), DType::FP32, {rows, T});
                Tensor packed(bench.d.get(oa.k * T * 2), DType::BF16, {oa.k, T});
                Tensor part(bench.d.get(kOLora * T * 4), DType::FP32, {kOLora, T});
                check(cudaStreamSynchronize(nullptr), "grouped initialization");
                if (!prefill::grouped_output_a(x, w.o_a, got, bench.stream)) {
                    throw std::runtime_error("grouped output_a not served");
                }
                // Time all eight groups together, excluding reference pack/scatter.
                check(cudaEventRecord(e0, bench.stream), "grouped start");
                for (int rep = 0; rep < 5; ++rep) {
                    (void)prefill::grouped_output_a(x, w.o_a, got, bench.stream);
                }
                check(cudaEventRecord(e1, bench.stream), "grouped stop");
                for (int g = 0; g < kOGroups; ++g) {
                    auto slice = oa;
                    slice.qdata = static_cast<const std::byte*>(w.o_a.qdata) +
                                  g * (w.o_a.payload_bytes / kOGroups);
                    check(cudaMemcpy2DAsync(packed.data, oa.k * 2,
                        static_cast<std::uint16_t*>(x.data) + g * oa.k, width * 2,
                        oa.k * 2, T, cudaMemcpyDeviceToDevice, bench.stream), "pack reference");
                    ops::projection_fp32(packed, slice, part, bench.stream);
                    check(cudaMemcpy2DAsync(static_cast<float*>(ref.data) + g * kOLora, rows * 4,
                        part.data, kOLora * 4, kOLora * 4, T, cudaMemcpyDeviceToDevice,
                        bench.stream), "scatter reference");
                }
                check(cudaStreamSynchronize(bench.stream), "output_a reference");
                std::vector<float> a(rows * T), b(rows * T);
                check(cudaMemcpy(a.data(), ref.data, a.size() * 4, cudaMemcpyDeviceToHost), "ref");
                check(cudaMemcpy(b.data(), got.data, b.size() * 4, cudaMemcpyDeviceToHost), "got");
                if (std::memcmp(a.data(), b.data(), a.size() * 4)) {
                    throw std::runtime_error("grouped output_a bit mismatch");
                }
                float grouped_ms = 0;
                check(cudaEventElapsedTime(&grouped_ms, e0, e1), "grouped timing");
                std::printf("gemm o_a(all)    N=%6d K=%6d T=%d  differ=0  gemm %.3f ms (%.1f us/col)\n",
                            rows, oa.k, T, grouped_ms / 5, grouped_ms * 200 / T);
            }
            // exact multi-column native FP32-weight projection vs the direct kernel; the input is
            // FP32 or BF16 with pitched columns (as the prompt slices)
            const std::tuple<const char*, Weight*, DType> direct[] = {
                {"hc_fn", &w.hc_attn_fn, DType::FP32}, {"idx_query", &w.idx_query, DType::FP32},
                {"idx_weights", &w.idx_weights, DType::FP32}, {"comp_kv", &w.comp_kv, DType::BF16},
                {"comp_gate", &w.comp_gate, DType::BF16}, {"idx_key", &w.idx_key, DType::BF16}};
            for (auto& [name, weight, dtype] : direct) {
                if (!weight->qdata) { continue; }
                const int pitch = weight->k + 64;
                const auto in_h = heavy_floats(std::size_t(pitch) * T, 1.0F, 77);
                std::vector<std::uint16_t> in_b(in_h.size());
                for (std::size_t i = 0; i < in_h.size(); ++i) { in_b[i] = bf16(in_h[i]); }
                const std::size_t es = dtype == DType::FP32 ? 4 : 2;
                Tensor input(dtype == DType::FP32 ? upload(bench.d, in_h.data(), in_h.size() * 4)
                                                  : upload(bench.d, in_b.data(), in_b.size() * 2),
                             dtype, {weight->k, T});
                input.nb[1] = std::int64_t(pitch) * es;
                Tensor ref(bench.d.get(std::size_t(weight->n) * T * 4), DType::FP32, {weight->n, T});
                Tensor got(bench.d.get(std::size_t(weight->n) * T * 4), DType::FP32, {weight->n, T});
                Tensor ref2(bench.d.get(std::size_t(weight->n) * T * 4), DType::FP32, {weight->n, T});
                // Device::get zeroes memory on the default stream. Finish before
                // the non-blocking benchmark stream touches the new buffers.
                check(cudaStreamSynchronize(nullptr), "projection initialization");
                float ref_ms = 0, got_ms = 0;
                check(cudaEventRecord(e0, bench.stream), "r");
                ops::projection_fp32(input, *weight, ref, bench.stream);
                check(cudaEventRecord(e1, bench.stream), "r");
                check(cudaEventSynchronize(e1), "s");
                check(cudaEventElapsedTime(&ref_ms, e0, e1), "t");
                ops::projection_fp32(input, *weight, ref2, bench.stream);
                if (!prefill::direct_gemm(input, *weight, got, bench.stream)) {
                    std::printf("direct %-11s not served (qtype %d)\n", name, int(weight->qtype));
                    continue;
                }
                check(cudaEventRecord(e0, bench.stream), "r");
                for (int rep = 0; rep < 5; ++rep) { (void)prefill::direct_gemm(input, *weight, got, bench.stream); }
                check(cudaEventRecord(e1, bench.stream), "r");
                check(cudaEventSynchronize(e1), "s");
                check(cudaEventElapsedTime(&got_ms, e0, e1), "t");
                got_ms /= 5;
                std::vector<float> a(std::size_t(weight->n) * T), b(a.size());
                check(cudaMemcpy(a.data(), ref.data, a.size() * 4, cudaMemcpyDeviceToHost), "d");
                check(cudaMemcpy(b.data(), got.data, b.size() * 4, cudaMemcpyDeviceToHost), "d");
                std::size_t differ = 0, unstable = 0, first_bad = SIZE_MAX;
                std::vector<float> a2(a.size());
                check(cudaMemcpy(a2.data(), ref2.data, a2.size() * 4, cudaMemcpyDeviceToHost), "d");
                for (std::size_t i = 0; i < a.size(); ++i) {
                    const bool bad = std::memcmp(&a[i], &b[i], 4) != 0;
                    differ += bad;
                    if (bad && first_bad == SIZE_MAX) { first_bad = i; }
                    unstable += std::memcmp(&a[i], &a2[i], 4) != 0;
                }
                std::printf("   ref-vs-ref2 unstable=%zu", unstable);
                if (first_bad != SIZE_MAX) {
                    std::printf(" first diff #%zu (token %zu row %zu): ref %.9g ref2 %.9g got %.9g", first_bad,
                                first_bad / weight->n, first_bad % weight->n, a[first_bad], a2[first_bad], b[first_bad]);
                }
                std::printf("\n");
                std::printf("direct %-11s N=%6d K=%6d T=%d in=%s differ=%zu  direct %.3f ms  gemm %.3f ms (%.1f us/col)\n",
                            name, weight->n, weight->k, T, dtype == DType::FP32 ? "f32" : "bf16", differ,
                            ref_ms, got_ms, got_ms * 1e3 / T);
                if (differ || unstable) { throw std::runtime_error("projection bit mismatch"); }
            }
            return 0;
        }
        if (prefill_columns > 0) {
            const int begin = bench.position;
            std::map<std::string, double> per_kind_total[std::size(kKinds)];
            for (int k = 0; k < int(std::size(kKinds)); ++k) {
                bench.prefill_ms.clear();
                bench.prefill_layer(kKinds[k], begin, prefill_columns); // warm-up
                bench.prefill_ms.clear();
                bench.prefill_layer(kKinds[k], begin, prefill_columns);
                per_kind_total[k] = bench.prefill_ms;
                double total = 0;
                for (auto& [name, ms] : bench.prefill_ms) { total += ms; }
                std::printf("prefill kind=%s columns=%d begin=%d layer_ms=%.2f us_per_column=%.1f\n",
                            kKinds[k].name, prefill_columns, begin, total, total * 1e3 / prefill_columns);
                for (auto& [name, ms] : bench.prefill_ms) {
                    std::printf("    %-36s %9.3f ms  %8.1f us/col\n", name.c_str(), ms, ms * 1e3 / prefill_columns);
                }
            }
            std::map<std::string, double> model;
            for (int layer = 0; layer < 40; ++layer) {
                for (auto& [name, ms] : per_kind_total[kind_of(layer)]) { model[name] += ms; }
            }
            double total = 0;
            for (auto& [name, ms] : model) { total += ms; }
            std::printf("40-layer prefill attention: %.1f ms for %d columns = %.2f ms/token\n", total,
                        prefill_columns, total / prefill_columns);
            for (auto& [name, ms] : model) {
                std::printf("    %-36s %8.3f ms/token\n", name.c_str(), ms / prefill_columns);
            }
            return 0;
        }
        // ---- exactness: one deterministic pass per kind, dump or compare ----
        if (!dump.empty() || !compare.empty()) {
            int bitwise_total = 0, tensors = 0;
            for (int k = 0; k < int(std::size(kKinds)); ++k) {
                bench.reset_state();
                bench.current = 0;
                bench.layer(kKinds[k]);
                check(cudaStreamSynchronize(bench.stream), "sync");
                for (auto& [name, t] : bench.outputs()) {
                    const auto values = to_float(t);
                    const auto path = (dump.empty() ? compare : dump) + "/k" + std::to_string(k) + "_" + name + ".bin";
                    if (!dump.empty()) {
                        std::ofstream f(path, std::ios::binary);
                        f.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size() * 4));
                        continue;
                    }
                    std::ifstream f(path, std::ios::binary);
                    std::vector<float> ref(values.size());
                    if (!f.read(reinterpret_cast<char*>(ref.data()), std::streamsize(ref.size() * 4))) {
                        throw std::runtime_error("compare: cannot read " + path);
                    }
                    double max_abs = 0, max_rel = 0, dot = 0, na = 0, nb = 0;
                    std::size_t differ = 0;
                    for (std::size_t i = 0; i < ref.size(); ++i) {
                        if (std::memcmp(&ref[i], &values[i], 4) != 0) { ++differ; }
                        const double a = ref[i], b = values[i], e = std::fabs(a - b);
                        max_abs = std::max(max_abs, e);
                        if (std::fabs(a) > 1e-3) { max_rel = std::max(max_rel, e / std::fabs(a)); }
                        dot += a * b, na += a * a, nb += b * b;
                    }
                    const double cosine = na > 0 && nb > 0 ? dot / std::sqrt(na * nb) : 1.0;
                    ++tensors;
                    if (!differ) { ++bitwise_total; }
                    if (differ) {
                        std::printf("compare kind=%s tensor=%s differ=%zu/%zu max_abs=%.3e max_rel=%.3e cos=%.9f\n",
                                    kKinds[k].name, name.c_str(), differ, ref.size(), max_abs, max_rel, cosine);
                    }
                }
            }
            if (!compare.empty()) {
                std::printf("compare: %d/%d tensors bitwise identical\n", bitwise_total, tensors);
            } else {
                std::printf("dumped %zu kinds to %s\n", std::size(kKinds), dump.c_str());
            }
            return 0;
        }

        // ---- per-op profile per kind ----
        std::vector<std::map<std::string, double>> per_kind(std::size(kKinds));
        std::vector<double> layer_ms(std::size(kKinds)), host_us(std::size(kKinds)), graph_ms(std::size(kKinds));
        std::vector<std::string> order;
        for (int k = 0; k < int(std::size(kKinds)); ++k) {
            const auto& kind = kKinds[k];
            bench.reset_state();
            // warm-up
            for (int i = 0; i < 5; ++i) { bench.layer(kind); }
            check(cudaStreamSynchronize(bench.stream), "sync");
            // per-op events
            bench.profile = Profile{};
            bench.profile.stream = bench.stream;
            bench.profile.enabled = true;
            bench.profile.set_index = &bench.current;
            bench.profile.set_count = bench.weight_sets;
            for (int i = 0; i < 3; ++i) {
                bench.layer(kind);
                bench.profile.collect();
            }
            for (auto& [label, v] : bench.profile.totals) {
                per_kind[k][label] = v.first / double(v.second);
            }
            for (auto& label : bench.profile.order) {
                if (std::find(order.begin(), order.end(), label) == order.end()) { order.push_back(label); }
            }
            bench.profile.enabled = false;
            // whole layer without per-op events
            cudaEvent_t b, e;
            check(cudaEventCreate(&b), "ev");
            check(cudaEventCreate(&e), "ev");
            // host enqueue time (GPU free-running) and whole-layer GPU time behind a hold
            double host = 0;
            for (int i = 0; i < iterations; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                bench.current = i % bench.weight_sets;
                bench.layer(kind);
                host += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            }
            check(cudaStreamSynchronize(bench.stream), "sync");
            host_us[k] = host / iterations;
            const int batch = 8; // layers per hold
            float total = 0;
            for (int i = 0; i < iterations; i += batch) {
                hold(bench.stream, hold_ns * batch);
                check(cudaEventRecord(b, bench.stream), "rec");
                for (int j = 0; j < batch; ++j) {
                    bench.current = j % bench.weight_sets;
                    bench.layer(kind);
                }
                check(cudaEventRecord(e, bench.stream), "rec");
                (void)cudaStreamQuery(bench.stream);
                check(cudaEventSynchronize(e), "sync");
                float ms = 0;
                check(cudaEventElapsedTime(&ms, b, e), "el");
                total += ms;
            }
            layer_ms[k] = total / (((iterations + batch - 1) / batch) * batch);
            float ms = 0;
            // CUDA graph replay of the whole layer
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            check(cudaStreamBeginCapture(bench.stream, cudaStreamCaptureModeThreadLocal), "capture");
            for (int j = 0; j < bench.weight_sets; ++j) {
                bench.current = j;
                bench.layer(kind);
            }
            check(cudaStreamEndCapture(bench.stream, &graph), "end capture");
            check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
            check(cudaGraphLaunch(exec, bench.stream), "launch");
            check(cudaEventRecord(b, bench.stream), "rec");
            for (int i = 0; i < iterations; ++i) { check(cudaGraphLaunch(exec, bench.stream), "launch"); }
            check(cudaEventRecord(e, bench.stream), "rec");
            check(cudaEventSynchronize(e), "sync");
            check(cudaEventElapsedTime(&ms, b, e), "el");
            graph_ms[k] = ms / (iterations * bench.weight_sets);
            (void)cudaGraphExecDestroy(exec);
            (void)cudaGraphDestroy(graph);
            (void)cudaEventDestroy(b);
            (void)cudaEventDestroy(e);
        }
        // table: ops x kinds (us)
        std::printf("\nper-op GPU time, us (each op replayed in a CUDA graph; LAYER rows: whole layer)\n%-26s", "op");
        for (auto& kind : kKinds) { std::printf(" %13.13s", kind.name); }
        std::printf(" %9s %9s\n", "seg0/L", "seg1/L");
        auto segment_avg = [&](const std::function<double(int)>& value, int begin, int end) {
            double s = 0;
            for (int layer = begin; layer < end; ++layer) { s += value(kind_of(layer)); }
            return s / (end - begin);
        };
        for (auto& label : order) {
            std::printf("%-26s", label.c_str());
            for (int k = 0; k < int(std::size(kKinds)); ++k) {
                auto it = per_kind[k].find(label);
                if (it == per_kind[k].end()) {
                    std::printf(" %13s", "-");
                } else {
                    std::printf(" %13.1f", it->second * 1000);
                }
            }
            auto value = [&](int k) {
                auto it = per_kind[k].find(label);
                return it == per_kind[k].end() ? 0.0 : it->second * 1000;
            };
            std::printf(" %9.1f %9.1f\n", segment_avg(value, 0, 24), segment_avg(value, 24, 40));
        }
        auto row = [&](const char* name, const std::vector<double>& v, double scale) {
            std::printf("%-26s", name);
            for (auto x : v) { std::printf(" %13.1f", x * scale); }
            std::printf(" %9.1f %9.1f\n", segment_avg([&](int k) { return v[k] * scale; }, 0, 24),
                        segment_avg([&](int k) { return v[k] * scale; }, 24, 40));
        };
        std::vector<double> sum_ops(std::size(kKinds), 0.0);
        for (int k = 0; k < int(std::size(kKinds)); ++k) {
            for (auto& [label, v] : per_kind[k]) {
                // nested scopes: indexer_* are inside indexer_total
                if (label == "indexer_query" || label == "indexer_weights" || label == "weighted_relu_scores" ||
                    label == "prefix_block_candidates" || label == "prefix_topk") {
                    continue;
                }
                sum_ops[k] += v;
            }
        }
        row("SUM(top-level ops)", sum_ops, 1000);
        row("LAYER (no op events)", layer_ms, 1000);
        row("LAYER (CUDA graph)", graph_ms, 1000);
        row("host enqueue", host_us, 1);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
