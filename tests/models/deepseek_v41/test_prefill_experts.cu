// Expert-major prefill kernels (models/deepseek_v41/prefill_experts.h) on synthetic, valid GGUF
// blocks with DeepSeek V4.1 1214 shapes (hidden 5120, expert width 2304):
//   - every row of the grouped gate/up/down kernels equals ds4_routed_experts on that expert's
//     rows (bitwise), for tile 4/8 and down rows 1/2/4, mixed row counts, several formats;
//   - prefill_gather_columns copies exactly;
//   - prefill_routed_combine equals the manifold_hc_post(contribution, weight, 1, 1) sequence;
//   - --bench: microseconds per row / per expert of the grouped kernels (64 distinct experts).
//
//   infernix_deepseek_v41_prefill_experts_gpu_test [--device N] [--bench]
#include "models/deepseek_v41/ds4_experts.h"
#include "models/deepseek_v41/prefill_experts.h"
#include "infernix/ops/manifold_hyper_connection.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::models::deepseek_v41;

namespace {

constexpr int kHidden = 5120, kWidth = 2304;
constexpr float kLimit = 10.0F;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

struct Fmt {
    QType q;
    const char* name;
    int elements, bytes;
};
Fmt fmt(QType q) {
    switch (q) {
    case QType::GGUF_IQ1_M: return {q, "IQ1_M", 256, 56};
    case QType::GGUF_IQ2_XXS: return {q, "IQ2_XXS", 256, 66};
    case QType::GGUF_IQ2_XS: return {q, "IQ2_XS", 256, 74};
    case QType::GGUF_Q8_0: return {q, "Q8_0", 32, 34};
    default: throw std::invalid_argument("format");
    }
}
std::size_t matrix_bytes(const Fmt& f, int rows, int cols) {
    return std::size_t(rows) * (cols / f.elements) * f.bytes;
}

std::uint16_t scale16(std::mt19937& r) {
    return std::uint16_t(0x0C00U | (r() & 0x03FFU) | ((r() & 1U) << 15));
}

std::vector<std::uint8_t> make_blocks(const Fmt& f, int rows, int cols, unsigned seed) {
    const std::size_t count = std::size_t(rows) * (cols / f.elements);
    std::vector<std::uint8_t> bytes(count * f.bytes);
    std::mt19937 r(seed);
    for (auto& b : bytes) { b = std::uint8_t(r()); }
    for (std::size_t i = 0; i < count; ++i) {
        auto* d             = bytes.data() + i * f.bytes;
        const std::uint16_t s = scale16(r);
        if (f.q == QType::GGUF_IQ1_M) {
            for (int part = 0; part < 4; ++part) {
                unsigned word = d[48 + 2 * part] | (unsigned(d[49 + 2 * part]) << 8);
                word          = (word & 4095U) | (((s >> (4 * part)) & 15U) << 12);
                d[48 + 2 * part] = std::uint8_t(word & 255U);
                d[49 + 2 * part] = std::uint8_t(word >> 8);
            }
        } else {
            std::memcpy(d, &s, 2);
        }
    }
    return bytes;
}

Weight view(void* base, std::size_t bytes, const void* data, QType q, int rows, int cols) {
    Weight w;
    w.payload       = base;
    w.payload_bytes = bytes;
    w.qdata         = data;
    w.qtype         = q;
    w.layout        = QuantLayout::GgufBlocks;
    w.n             = rows;
    w.k             = cols;
    w.ndim          = 2;
    w.shape[0] = w.padded_shape[0] = rows;
    w.shape[1] = w.padded_shape[1] = cols;
    return w;
}

struct Buffer {
    void* p = nullptr;
    explicit Buffer(std::size_t bytes) { check(cudaMalloc(&p, std::max<std::size_t>(bytes, 256)), "malloc"); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&)            = delete;
    Buffer& operator=(const Buffer&) = delete;
    template <typename T> T* as() const { return static_cast<T*>(p); }
};

// `distinct` experts with their own random blocks (content distinct so a wrong pointer shows).
struct Experts {
    Fmt gf, df;
    std::size_t gate_bytes = 0, down_bytes = 0, per = 0;
    std::unique_ptr<Buffer> pool;
    std::vector<Weight> gate, up, down;
    Experts(QType g, QType d, int distinct, int copies, unsigned seed) : gf(fmt(g)), df(fmt(d)) {
        gate_bytes = (matrix_bytes(gf, kWidth, kHidden) + 255) & ~std::size_t(255);
        down_bytes = (matrix_bytes(df, kHidden, kWidth) + 255) & ~std::size_t(255);
        per        = 2 * gate_bytes + down_bytes;
        const int total = distinct * copies;
        pool            = std::make_unique<Buffer>(per * total);
        for (int e = 0; e < total; ++e) {
            auto* p = pool->as<std::uint8_t>() + std::size_t(e) * per;
            if (e < distinct) {
                const auto gb = make_blocks(gf, kWidth, kHidden, seed + 3 * e);
                const auto ub = make_blocks(gf, kWidth, kHidden, seed + 3 * e + 1);
                const auto db = make_blocks(df, kHidden, kWidth, seed + 3 * e + 2);
                check(cudaMemcpy(p, gb.data(), gb.size(), cudaMemcpyHostToDevice), "g");
                check(cudaMemcpy(p + gate_bytes, ub.data(), ub.size(), cudaMemcpyHostToDevice), "u");
                check(cudaMemcpy(p + 2 * gate_bytes, db.data(), db.size(), cudaMemcpyHostToDevice),
                      "d");
            } else {
                check(cudaMemcpy(p, pool->as<std::uint8_t>() + std::size_t(e % distinct) * per, per,
                                 cudaMemcpyDeviceToDevice),
                      "copy");
            }
            gate.push_back(view(pool->p, per * total, p, gf.q, kWidth, kHidden));
            up.push_back(view(pool->p, per * total, p + gate_bytes, gf.q, kWidth, kHidden));
            down.push_back(view(pool->p, per * total, p + 2 * gate_bytes, df.q, kHidden, kWidth));
        }
    }
};

std::uint16_t bf16(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, 4);
    return std::uint16_t((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

template <typename T> T* upload(const std::vector<T>& values, std::vector<std::unique_ptr<Buffer>>& keep) {
    keep.push_back(std::make_unique<Buffer>(values.size() * sizeof(T)));
    if (!values.empty()) {
        check(cudaMemcpy(keep.back()->p, values.data(), values.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              "upload");
    }
    return keep.back()->as<T>();
}

struct Grouped {
    std::vector<std::int32_t> tile_expert, tile_row, tile_rows;
};
Grouped tiles_for(const std::vector<int>& first, const std::vector<int>& rows, int tile) {
    Grouped g;
    for (std::size_t e = 0; e < rows.size(); ++e) {
        for (int row = 0; row < rows[e]; row += tile) {
            g.tile_expert.push_back(int(e));
            g.tile_row.push_back(first[e] + row);
            g.tile_rows.push_back(std::min(tile, rows[e] - row));
        }
    }
    return g;
}

int exactness(QType gq, QType dq, cudaStream_t stream) {
    const int distinct = 6, columns = 41;
    const std::vector<int> counts{1, 2, 5, 8, 9, 23};
    Experts experts(gq, dq, distinct, 1, 1000 + unsigned(gq) * 7 + unsigned(dq));
    std::mt19937 random(4242);
    std::normal_distribution<float> normal(0.0F, 0.6F);
    std::vector<std::uint16_t> input(std::size_t(columns) * kHidden);
    for (auto& value : input) { value = bf16(normal(random)); }
    std::vector<int> first, rows;
    std::vector<std::int32_t> row_column;
    for (int e = 0; e < distinct; ++e) {
        first.push_back(int(row_column.size()));
        rows.push_back(counts[e]);
        std::vector<int> picked(columns);
        for (int c = 0; c < columns; ++c) { picked[c] = c; }
        std::shuffle(picked.begin(), picked.end(), random);
        picked.resize(counts[e]);
        std::sort(picked.begin(), picked.end());
        for (const auto c : picked) { row_column.push_back(c); }
    }
    const int total = int(row_column.size());
    std::vector<std::unique_ptr<Buffer>> keep;
    auto* d_input  = upload(input, keep);
    auto* d_column = upload(row_column, keep);
    std::vector<const void*> gate, up, down;
    for (int e = 0; e < distinct; ++e) {
        gate.push_back(experts.gate[e].qdata);
        up.push_back(experts.up[e].qdata);
        down.push_back(experts.down[e].qdata);
    }
    auto* d_gate = upload(gate, keep);
    auto* d_up   = upload(up, keep);
    auto* d_down = upload(down, keep);
    // Reference: ds4_routed_experts per expert on its rows (packed input).
    std::vector<float> reference(std::size_t(total) * kHidden);
    {
        Buffer packed(std::size_t(48) * kHidden * 2), out(std::size_t(48) * kHidden * 4);
        Buffer workspace(ds4_experts_workspace_bytes(kHidden, kWidth, 48, 1));
        for (int e = 0; e < distinct; ++e) {
            for (int r = 0; r < rows[e]; ++r) {
                check(cudaMemcpy(packed.as<std::uint16_t>() + std::size_t(r) * kHidden,
                                 d_input + std::size_t(row_column[first[e] + r]) * kHidden,
                                 kHidden * 2, cudaMemcpyDeviceToDevice),
                      "pack");
            }
            Tensor in(packed.p, DType::BF16, {kHidden, rows[e]});
            Tensor result(out.p, DType::FP32, {kHidden, rows[e]});
            const Ds4ExpertWeights one{&experts.gate[e], &experts.up[e], &experts.down[e]};
            std::vector<Ds4ExpertWeights> list(std::size_t(rows[e]), one);
            if (!ds4_routed_experts(in, list, 1, nullptr, kLimit, workspace.p,
                                    ds4_experts_workspace_bytes(kHidden, kWidth, 48, 1), result,
                                    stream)) {
                throw std::runtime_error("reference ds4 path refused");
            }
            check(cudaStreamSynchronize(stream), "reference");
            check(cudaMemcpy(reference.data() + std::size_t(first[e]) * kHidden, out.p,
                             std::size_t(rows[e]) * kHidden * 4, cudaMemcpyDeviceToHost),
                  "reference out");
        }
    }
    int failures = 0;
    Buffer xq(prefill_q8_bytes(kHidden, columns)), mid(prefill_mid_bytes(kWidth, total));
    Buffer out(std::size_t(total) * kHidden * 4);
    prefill_quantize_input(d_input, kHidden, columns, xq.p, stream);
    for (const int tile : {4, 8}) {
        for (const int down_rows : {1, 2, 4}) {
            const auto g          = tiles_for(first, rows, tile);
            std::vector<std::unique_ptr<Buffer>> tiles;
            PrefillGroupedLaunch launch;
            launch.tile_expert = upload(g.tile_expert, tiles);
            launch.tile_row    = upload(g.tile_row, tiles);
            launch.tile_rows   = upload(g.tile_rows, tiles);
            launch.row_column  = d_column;
            launch.gate        = d_gate;
            launch.up          = d_up;
            launch.down        = d_down;
            launch.tiles       = std::int32_t(g.tile_expert.size());
            launch.gate_format = gq;
            launch.down_format = dq;
            check(cudaMemset(out.p, 0xFF, std::size_t(total) * kHidden * 4), "poison");
            // Two launches over halves of the tile list (tile_begin) cover the same rows.
            auto first_half  = launch;
            first_half.tiles = launch.tiles / 2;
            auto second_half = launch;
            second_half.tile_begin = first_half.tiles;
            second_half.tiles      = launch.tiles - first_half.tiles;
            prefill_grouped_experts(first_half, xq.p, mid.p, out.as<float>(), kHidden, kWidth,
                                    kLimit, tile, down_rows, stream);
            prefill_grouped_experts(second_half, xq.p, mid.p, out.as<float>(), kHidden, kWidth,
                                    kLimit, tile, down_rows, stream);
            check(cudaStreamSynchronize(stream), "grouped");
            std::vector<float> got(std::size_t(total) * kHidden);
            check(cudaMemcpy(got.data(), out.p, got.size() * 4, cudaMemcpyDeviceToHost), "got");
            std::size_t mismatches = 0;
            double worst           = 0;
            for (std::size_t i = 0; i < got.size(); ++i) {
                if (std::memcmp(&got[i], &reference[i], 4) != 0) {
                    ++mismatches;
                    worst = std::max(worst, double(std::fabs(got[i] - reference[i])));
                }
            }
            std::printf("grouped %s/%s tile=%d down_rows=%d rows=%d mismatches=%zu max_abs=%g %s\n",
                        experts.gf.name, experts.df.name, tile, down_rows, total, mismatches, worst,
                        mismatches ? "FAIL" : "ok");
            failures += mismatches ? 1 : 0;
        }
    }
    // Gather: exact copies of the selected columns.
    {
        Buffer gathered(std::size_t(total) * kHidden * 2);
        prefill_gather_columns(d_input, kHidden * 2, gathered.p, kHidden * 2, kHidden * 2, d_column,
                               total, stream);
        check(cudaStreamSynchronize(stream), "gather");
        std::vector<std::uint16_t> got(std::size_t(total) * kHidden);
        check(cudaMemcpy(got.data(), gathered.p, got.size() * 2, cudaMemcpyDeviceToHost), "g");
        bool same = true;
        for (int r = 0; r < total && same; ++r) {
            same = std::memcmp(got.data() + std::size_t(r) * kHidden,
                               input.data() + std::size_t(row_column[r]) * kHidden, kHidden * 2) == 0;
        }
        std::printf("gather rows=%d %s\n", total, same ? "ok" : "FAIL");
        failures += same ? 0 : 1;
    }
    return failures;
}

int combine_exactness(cudaStream_t stream) {
    const int columns = 37, top_k = 6, rows = columns * top_k;
    std::mt19937 random(99);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> contributions(std::size_t(rows) * kHidden), result(std::size_t(columns) * kHidden);
    std::vector<float> weights(std::size_t(columns) * top_k);
    for (auto& v : contributions) { v = normal(random); }
    for (auto& v : result) { v = normal(random); }
    for (auto& v : weights) { v = std::fabs(normal(random)) * 0.3F; }
    std::vector<std::int32_t> slots(static_cast<std::size_t>(rows));
    for (int i = 0; i < rows; ++i) { slots[i] = i; }
    std::shuffle(slots.begin(), slots.end(), random);
    std::vector<std::unique_ptr<Buffer>> keep;
    auto* d_rows    = upload(contributions, keep);
    auto* d_weights = upload(weights, keep);
    auto* d_slots   = upload(slots, keep);
    auto* expected  = upload(result, keep);
    auto* got       = upload(result, keep);
    const std::vector<float> one_value{1.0F};
    auto* one = upload(one_value, keep);
    for (int column = 0; column < columns; ++column) {
        Tensor sum(expected + std::size_t(column) * kHidden, DType::FP32, {kHidden, 1});
        for (int rank = 0; rank < top_k; ++rank) {
            const auto route = column * top_k + rank;
            Tensor contribution(d_rows + std::size_t(slots[route]) * kHidden, DType::FP32,
                                {kHidden, 1});
            Tensor scale(d_weights + route, DType::FP32, {1, 1});
            Tensor comb(one, DType::FP32, {1, 1});
            ops::manifold_hc_post(contribution, scale, comb, 1, sum, stream);
        }
    }
    prefill_routed_combine(got, d_rows, d_weights, d_slots, kHidden, columns, top_k, stream);
    check(cudaStreamSynchronize(stream), "combine");
    std::vector<float> a(result.size()), b(result.size());
    check(cudaMemcpy(a.data(), expected, a.size() * 4, cudaMemcpyDeviceToHost), "a");
    check(cudaMemcpy(b.data(), got, b.size() * 4, cudaMemcpyDeviceToHost), "b");
    const bool same = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    std::printf("combine columns=%d %s\n", columns, same ? "ok" : "FAIL");
    return same ? 0 : 1;
}

void bench(cudaStream_t stream) {
    const int experts_count = 64, columns = 2048;
    for (const auto& [gq, dq] : {std::pair{QType::GGUF_IQ2_XXS, QType::GGUF_IQ1_M},
                                 std::pair{QType::GGUF_IQ2_XS, QType::GGUF_IQ1_M}}) {
        Experts experts(gq, dq, 4, experts_count / 4, 77);
        std::vector<std::unique_ptr<Buffer>> keep;
        std::vector<std::uint16_t> input(std::size_t(columns) * kHidden);
        std::mt19937 random(5);
        std::normal_distribution<float> normal(0.0F, 0.6F);
        for (auto& v : input) { v = bf16(normal(random)); }
        auto* d_input = upload(input, keep);
        std::vector<const void*> gate, up, down;
        for (int e = 0; e < experts_count; ++e) {
            gate.push_back(experts.gate[e].qdata);
            up.push_back(experts.up[e].qdata);
            down.push_back(experts.down[e].qdata);
        }
        auto* d_gate = upload(gate, keep);
        auto* d_up   = upload(up, keep);
        auto* d_down = upload(down, keep);
        Buffer xq(prefill_q8_bytes(kHidden, columns));
        prefill_quantize_input(d_input, kHidden, columns, xq.p, stream);
        for (const int per_expert : {1, 2, 4, 8, 16, 32}) {
            const int total = per_expert * experts_count;
            std::vector<int> first, rows;
            std::vector<std::int32_t> row_column;
            for (int e = 0; e < experts_count; ++e) {
                first.push_back(e * per_expert);
                rows.push_back(per_expert);
                for (int r = 0; r < per_expert; ++r) {
                    row_column.push_back(std::int32_t((e * 37 + r * 11) % columns));
                }
            }
            auto* d_column = upload(row_column, keep);
            Buffer mid(prefill_mid_bytes(kWidth, total)), out(std::size_t(total) * kHidden * 4);
            for (const int tile : {4, 8}) {
                for (const int down_rows : {1, 4}) {
                    const auto g = tiles_for(first, rows, tile);
                    std::vector<std::unique_ptr<Buffer>> tiles;
                    PrefillGroupedLaunch launch;
                    launch.tile_expert = upload(g.tile_expert, tiles);
                    launch.tile_row    = upload(g.tile_row, tiles);
                    launch.tile_rows   = upload(g.tile_rows, tiles);
                    launch.row_column  = d_column;
                    launch.gate        = d_gate;
                    launch.up          = d_up;
                    launch.down        = d_down;
                    launch.tiles       = std::int32_t(g.tile_expert.size());
                    launch.gate_format = gq;
                    launch.down_format = dq;
                    const auto run = [&] {
                        prefill_grouped_experts(launch, xq.p, mid.p, out.as<float>(), kHidden,
                                                kWidth, kLimit, tile, down_rows, stream);
                    };
                    run();
                    check(cudaStreamSynchronize(stream), "warm");
                    cudaEvent_t a, b;
                    check(cudaEventCreate(&a), "ev");
                    check(cudaEventCreate(&b), "ev");
                    float best = 1e30F;
                    for (int sample = 0; sample < 3; ++sample) {
                        check(cudaEventRecord(a, stream), "rec");
                        for (int i = 0; i < 5; ++i) { run(); }
                        check(cudaEventRecord(b, stream), "rec");
                        check(cudaEventSynchronize(b), "sync");
                        float ms = 0;
                        check(cudaEventElapsedTime(&ms, a, b), "elapsed");
                        best = std::min(best, ms / 5);
                    }
                    cudaEventDestroy(a);
                    cudaEventDestroy(b);
                    std::printf("bench %s/%s rows_per_expert=%d experts=%d tile=%d down_rows=%d "
                                "ms=%.3f us_per_row=%.2f us_per_expert=%.1f weight_gbps=%.0f\n",
                                experts.gf.name, experts.df.name, per_expert, experts_count, tile,
                                down_rows, best, best * 1000.0 / total,
                                best * 1000.0 / experts_count,
                                double(experts.per) * experts_count / (best * 1e-3) / 1e9);
                }
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    int only = -1;
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--device" && i + 1 < argc) {
            only = std::atoi(argv[++i]);
        } else if (arg == "--bench") {
            run_bench = true;
        } else {
            std::fprintf(stderr, "usage: %s [--device N] [--bench]\n", argv[0]);
            return 2;
        }
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    int failures = 0;
    try {
        for (int device = 0; device < devices; ++device) {
            if (only >= 0 && device != only) { continue; }
            check(cudaSetDevice(device), "device");
            cudaDeviceProp props{};
            check(cudaGetDeviceProperties(&props, device), "props");
            std::printf("device %d: %s\n", device, props.name);
            cudaStream_t stream;
            check(cudaStreamCreate(&stream), "stream");
            failures += exactness(QType::GGUF_IQ2_XXS, QType::GGUF_IQ1_M, stream);
            failures += exactness(QType::GGUF_IQ2_XS, QType::GGUF_IQ1_M, stream);
            failures += exactness(QType::GGUF_IQ1_M, QType::GGUF_IQ2_XXS, stream);
            failures += exactness(QType::GGUF_Q8_0, QType::GGUF_Q8_0, stream);
            failures += combine_exactness(stream);
            if (run_bench) { bench(stream); }
            check(cudaStreamDestroy(stream), "stream");
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    std::printf("failures=%d\n", failures);
    return failures ? 1 : 0;
}
