// Expert-major prefill kernels (models/deepseek_v41/prefill_experts.h) on synthetic, valid GGUF
// blocks with DeepSeek V4.1 1214 shapes (hidden 5120, expert width 2304):
//   - every row of the grouped gate/up/down kernels equals ds4_routed_experts on that expert's
//     rows (bitwise), for tile 4/8 and down rows 1/2/4, mixed row counts, several formats;
//   - prefill_gather_columns copies exactly;
//   - prefill_routed_combine equals the manifold_hc_post(contribution, weight, 1, 1) sequence;
//   - --bench: grouped microseconds per row / per expert (64 addresses, four weight sets).
//   - --bench-stages: also time gate/up and down separately with the one-row dp4a control.
//
//   infernix_deepseek_v41_prefill_experts_gpu_test [--device N] [--bench|--bench-stages]
#include "models/deepseek_v41/ds4_experts.h"
#include "models/deepseek_v41/prefill_experts.h"
#include "infernix/ops/manifold_hyper_connection.h"

#include "ds4/ds4_grouped_experts.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::models::deepseek_v41;

namespace k = infernix::third_party::ds4;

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

// Independent scalar IQ2_XXS decoder. Only the unsigned GGUF codebook is shared.
int signed_byte(std::uint64_t grid, unsigned seven, int i) {
    unsigned parity = 0;
    for (int bit = 0; bit < 7; ++bit) { parity ^= (seven >> bit) & 1U; }
    const int magnitude = int((grid >> (8 * i)) & 255U);
    return ((i == 7 ? parity : seven >> i) & 1U) ? -magnitude : magnitude;
}

__global__ void decode_octets(uint4* result) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto g = iq2xxs_grid[i & 255U];
    // Bit 7 belongs to the next field, including scale bit 0 for the final octet.
    // Exercise both zero and nonzero upper fields for every grid/sign pair.
    const unsigned field = (i >> 8) | ((i & 0x10000U) ? 0xFFFFFF00U : 0U);
    const auto grid = make_uint2(unsigned(g), unsigned(g >> 32));
    const auto control = k::iq2_signed_grid<false>(grid, field);
    const auto candidate = k::iq2_signed_grid<true>(grid, field);
    result[i] = make_uint4(unsigned(control.x), unsigned(control.y),
                           unsigned(candidate.x), unsigned(candidate.y));
}

void iq2_oracle(cudaStream_t stream) {
    std::uint64_t grid[256];
    check(cudaMemcpyFromSymbol(grid, iq2xxs_grid, sizeof(grid)), "unsigned IQ2 grid");
    constexpr int codes = 2 * 256 * 256;
    Buffer packed(codes * sizeof(uint4));
    decode_octets<<<codes / 256, 256, 0, stream>>>(packed.as<uint4>());
    check(cudaGetLastError(), "IQ2 packed signs launch");
    check(cudaStreamSynchronize(stream), "IQ2 packed signs");
    std::vector<std::int8_t> bytes(codes * sizeof(uint4));
    check(cudaMemcpy(bytes.data(), packed.p, bytes.size(), cudaMemcpyDeviceToHost), "octets");
    for (int code = 0; code < codes; ++code) {
        for (int i = 0; i < 8; ++i) {
            const int v = signed_byte(grid[code & 255], (code >> 8) & 127, i);
            if (v == 0 || bytes[code * 16 + i] != v || bytes[code * 16 + 8 + i] != v) {
                throw std::runtime_error("IQ2 sign mismatch at code " + std::to_string(code) +
                                         " byte " + std::to_string(i));
            }
        }
    }
}

// Return the mathematical dot and the represented DS4 dot before FP16 scales.
// Parse the packed GGUF bytes independently, including IQ1_M split scale bits.
struct DotReference {
    double scale, dot, represented;
};

std::uint16_t word_at(const std::uint8_t* p) {
    return std::uint16_t(unsigned(p[0]) | (unsigned(p[1]) << 8));
}

DotReference reference_dot(QType type, const std::uint8_t* block, int j, const std::int8_t* x,
                           const std::uint64_t* grid, const std::uint32_t* grid1) {
    std::uint16_t bits = word_at(block);
    double halves[2]{};
    if (type == QType::GGUF_IQ1_M) {
        bits = 0;
        for (int i = 0; i < 4; ++i) {
            bits |= (word_at(block + 48 + 2 * i) >> 12) << (4 * i);
        }
    }
    __half scale;
    std::memcpy(&scale, &bits, 2);
    const double d = __half2float(scale);
    const auto* group = type == QType::GGUF_IQ1_M ? nullptr : block + 2 + j * 8;
    for (int oct = 0; oct < 4; ++oct) {
        if (type == QType::GGUF_IQ1_M) {
            const unsigned h = (block[32 + 2 * j + oct / 2] >> (4 * (oct % 2))) & 15;
            const auto code = grid1[block[4 * j + oct] + 256 * (h & 7)];
            for (int i = 0; i < 8; ++i) {
                const int v = int((code >> (8 * (i % 4) + 4 * (i / 4))) & 15) - 1;
                halves[oct / 2] += (v + (h & 8 ? -0.125 : 0.125)) * x[8 * oct + i];
            }
        } else {
            const unsigned meta = word_at(group + 4) | (unsigned(word_at(group + 6)) << 16);
            const unsigned xs = word_at(group + 2 * oct);
            const bool xxs = type == QType::GGUF_IQ2_XXS;
            const unsigned index = xxs ? group[oct] : xs & 511;
            const unsigned signs = xxs ? (meta >> (7 * oct)) & 127 : xs >> 9;
            for (int i = 0; i < 8; ++i) {
                halves[oct / 2] += double(signed_byte(grid[index], signs, i)) * x[8 * oct + i];
            }
        }
    }
    if (type == QType::GGUF_IQ1_M) {
        const int scales = word_at(block + 48 + 2 * (j / 2)) >> (6 * (j % 2));
        const double dot = halves[0] * (2 * (scales & 7) + 1) +
                           halves[1] * (2 * ((scales >> 3) & 7) + 1);
        return {d, dot, dot};
    }
    if (type == QType::GGUF_IQ2_XS) {
        const int scales = block[66 + j];
        const double weighted = halves[0] * (scales & 15) + halves[1] * (scales >> 4);
        const double correction = (halves[0] + halves[1]) / 2;
        return {d, (weighted + correction) / 4, std::trunc((weighted + std::trunc(correction)) / 4)};
    }
    const double dot = (halves[0] + halves[1]) * (2 * (group[7] >> 4) + 1) / 8;
    return {d, dot, std::trunc(dot)};
}

template <k::Format F> void projection_oracle(QType type, cudaStream_t stream) {
    std::uint64_t grid[512]{};
    std::uint32_t grid1[2048]{};
    if constexpr (F == k::Format::IQ1_M) {
        check(cudaMemcpyFromSymbol(grid1, iq1s_grid_gpu, sizeof(grid1)), "IQ1 grid");
    } else if constexpr (F == k::Format::IQ2_XS) {
        check(cudaMemcpyFromSymbol(grid, iq2xs_grid, sizeof(grid)), "XS grid");
    } else {
        check(cudaMemcpyFromSymbol(grid, iq2xxs_grid, sizeof(iq2xxs_grid)), "XXS grid");
    }
    const auto format = fmt(type);
    // Both projection lengths, including the odd tail of nine 256-element blocks.
    for (const int cols : {kHidden, kWidth}) {
        const int rows = cols == kHidden ? kWidth : kHidden;
        const auto weights = make_blocks(format, rows, cols, 902);
        struct Q8 {
            __half scale, sum;
            std::int8_t qs[32];
        };
        static_assert(sizeof(Q8) == sizeof(block_q8_1));
        std::vector<Q8> x(cols / 32);
        std::mt19937 rng(37);
        for (auto& b : x) {
            int sum = 0;
            for (auto& q : b.qs) {
                q = std::int8_t(int(rng() % 255) - 127);
                sum += q;
            }
            const float scale = (1 + rng() % 31) / 1024.0F;
            b.scale = __float2half(scale);
            b.sum = __float2half(scale * sum);
        }
        std::vector<std::unique_ptr<Buffer>> keep;
        k::Assignments a{};
        a.down[0] = upload(weights, keep);
        const auto* d_x = reinterpret_cast<const block_q8_1*>(upload(x, keep));
        Buffer out(rows * sizeof(float));
        std::vector<float> control(rows), candidate(rows);
        const auto project = [&]<bool PackedSigns>(std::vector<float>& y) {
            check(cudaMemsetAsync(out.p, 0xFF, rows * sizeof(float), stream), "dp4a poison");
            k::down_sum_q8_1<F, 1, true, PackedSigns>
                <<<rows / 8, 128, 0, stream>>>(a, d_x, out.as<float>(), rows, cols, 1);
            check(cudaGetLastError(), "dp4a projection launch");
            check(cudaStreamSynchronize(stream), "dp4a projection");
            check(cudaMemcpy(y.data(), out.p, rows * sizeof(float), cudaMemcpyDeviceToHost), "dp4a out");
        };
        project.template operator()<false>(control);
        if constexpr (F == k::Format::IQ2_XXS) {
            project.template operator()<true>(candidate);
            if (std::memcmp(control.data(), candidate.data(), rows * sizeof(float))) {
                throw std::runtime_error("IQ2 projection bits");
            }
        }
        // A single real row exercises all seven padding columns. Poison the output first.
        const auto* zero = upload(std::vector<int>{0}, keep);
        const auto* one = upload(std::vector<int>{1}, keep);
        const auto* down = upload(std::vector<const void*>{a.down[0]}, keep);
        k::GroupedArgs args{zero, zero, one, nullptr, nullptr, nullptr, down, 0};
        check(cudaMemsetAsync(out.p, 0xFF, rows * sizeof(float), stream), "IMMA poison");
        k::imma_grouped<F, false><<<rows / 32, 256, 0, stream>>>(
            args, d_x, nullptr, out.as<float>(), cols, rows, 0.0F);
        check(cudaGetLastError(), "IMMA launch");
        check(cudaStreamSynchronize(stream), "IMMA projection");
        check(cudaMemcpy(candidate.data(), out.p, rows * sizeof(float), cudaMemcpyDeviceToHost), "IMMA out");
        if (std::memcmp(control.data(), candidate.data(), rows * sizeof(float))) {
            throw std::runtime_error(std::string(format.name) + " IMMA projection bits K=" +
                                     std::to_string(cols));
        }
        double worst = 0;
        for (int row = 0; row < rows; ++row) {
            double ref = 0, magnitude = 0, truncation = 0;
            for (int j = 0; j < cols / 32; ++j) {
                const auto* block = weights.data() + (row * (cols / 256) + j / 8) * format.bytes;
                const auto v = reference_dot(type, block, j % 8, x[j].qs, grid, grid1);
                const double d = v.scale * __half2float(x[j].scale);
                ref += d * v.dot;
                magnitude += std::abs(d * v.represented);
                truncation += std::abs(d * (v.dot - v.represented));
            }
            // <=10 lane additions, one product and four half-warp additions. FP16
            // scales multiply exactly in FP32 for this fixture. Allow 16 roundings.
            const double bound = truncation + magnitude * (16.0 / (16777216.0 - 16.0));
            const double error = std::abs(double(candidate[row]) - ref);
            if (!(error <= bound)) { throw std::runtime_error("IMMA FP64 projection bound"); }
            if (bound > 0) { worst = std::max(worst, error / bound); }
        }
        std::printf("IMMA %s rows=%d K=%d FP64_max_fraction=%g bitwise=ok\n",
                    format.name, rows, cols, worst);
    }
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

// Isolated stages always use the competitive FULL_DOT=3 / down_rows=1
// control at tile 4, or ordinary dp4a / IMMA at tile 8. The end-to-end
// grouped measurement below goes through the actual environment dispatch.
template <bool GateUp>
void iq_stage(QType type, const k::GroupedArgs& args, int tiles, int tile, bool imma,
              const Buffer& xq, const Buffer& mid, const Buffer& out, cudaStream_t stream) {
    const auto run = [&]<k::Format F, bool PackedSigns = false>() {
        const auto* input = GateUp ? xq.as<block_q8_1>() : mid.as<block_q8_1>();
        auto* quantized = GateUp ? mid.as<block_q8_1>() : nullptr;
        auto* result = GateUp ? nullptr : out.as<float>();
        if (imma) {
            const int channels = GateUp ? kWidth : kHidden;
            k::imma_grouped<F, GateUp, PackedSigns>
                <<<dim3(channels / 32, tiles), 256, 0, stream>>>(
                    args, input, quantized, result, GateUp ? kHidden : kWidth, channels, kLimit);
        } else if constexpr (GateUp) {
            const dim3 grid(kWidth / 64, tiles);
            if (tile == 4) {
                k::gate_up_grouped<F, 4, true, PackedSigns><<<grid, 256, 0, stream>>>(
                    args, input, quantized, kHidden, kWidth, kLimit);
            } else {
                k::gate_up_grouped<F, 8, false, PackedSigns><<<grid, 256, 0, stream>>>(
                    args, input, quantized, kHidden, kWidth, kLimit);
            }
        } else {
            const dim3 grid(kHidden / 8, tiles);
            if (tile == 4) {
                k::down_grouped<F, 1, 4, true, PackedSigns><<<grid, 128, 0, stream>>>(
                    args, input, result, kHidden, kWidth);
            } else {
                k::down_grouped<F, 1, 8, false, PackedSigns><<<grid, 128, 0, stream>>>(
                    args, input, result, kHidden, kWidth);
            }
        }
    };
    switch (type) {
    case QType::GGUF_IQ2_XXS: k::dispatch_iq2_xxs(run); break;
    case QType::GGUF_IQ2_XS: run.template operator()<k::Format::IQ2_XS>(); break;
    case QType::GGUF_IQ1_M: run.template operator()<k::Format::IQ1_M>(); break;
    default: throw std::invalid_argument("IMMA test format");
    }
    check(cudaGetLastError(), "IQ stage");
}

int exactness(QType gq, QType dq, cudaStream_t stream) {
    const int columns = 41;
    constexpr int counts[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 24, 31, 32};
    constexpr int experts_count = int(std::size(counts));
    static_assert(experts_count % 5 == 0);
    // Five independent weight sets, replicated at distinct addresses to cover
    // every partial tile and both sides of the 8/16/32-token boundaries.
    Experts experts(gq, dq, 5, experts_count / 5, 1000 + unsigned(gq) * 7 + unsigned(dq));
    std::mt19937 random(4242);
    std::normal_distribution<float> normal(0.0F, 0.6F);
    std::vector<std::uint16_t> input(std::size_t(columns) * kHidden);
    for (auto& value : input) { value = bf16(normal(random)); }
    std::fill_n(input.begin(), kHidden, std::uint16_t(0));
    std::vector<int> first, rows;
    std::vector<std::int32_t> row_column;
    for (int e = 0; e < experts_count; ++e) {
        first.push_back(int(row_column.size()));
        rows.push_back(counts[e]);
        std::vector<int> picked(columns);
        for (int c = 0; c < columns; ++c) { picked[c] = c; }
        std::shuffle(picked.begin(), picked.end(), random);
        picked.resize(counts[e]);
        if (e == 5) { picked.back() = picked.front(); }
        if (e == experts_count - 1) { picked.front() = 0; }
        std::sort(picked.begin(), picked.end());
        for (const auto c : picked) { row_column.push_back(c); }
    }
    const int total = int(row_column.size());
    std::vector<std::unique_ptr<Buffer>> keep;
    auto* d_input  = upload(input, keep);
    auto* d_column = upload(row_column, keep);
    std::vector<const void*> gate, up, down;
    for (int e = 0; e < experts_count; ++e) {
        gate.push_back(experts.gate[e].qdata);
        up.push_back(experts.up[e].qdata);
        down.push_back(experts.down[e].qdata);
    }
    auto* d_gate = upload(gate, keep);
    auto* d_up   = upload(up, keep);
    auto* d_down = upload(down, keep);
    // Reference: ds4_routed_experts per expert on its rows (packed input).
    std::vector<float> reference(std::size_t(total) * kHidden);
    std::vector<std::byte> reference_mid(prefill_mid_bytes(kWidth, total));
    {
        Buffer packed(std::size_t(48) * kHidden * 2), out(std::size_t(48) * kHidden * 4);
        Buffer workspace(ds4_experts_workspace_bytes(kHidden, kWidth, 48, 1));
        for (int e = 0; e < experts_count; ++e) {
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
            const auto offset = (prefill_q8_bytes(kHidden, rows[e]) + 255) & ~std::size_t(255);
            check(cudaMemcpy(reference_mid.data() + prefill_mid_bytes(kWidth, first[e]),
                             workspace.as<std::byte>() + offset, prefill_mid_bytes(kWidth, rows[e]),
                             cudaMemcpyDeviceToHost), "reference Q8_1");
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
            check(cudaMemsetAsync(mid.p, 0xFF, reference_mid.size(), stream), "poison mid");
            check(cudaMemsetAsync(out.p, 0xFF, std::size_t(total) * kHidden * 4, stream), "poison");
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
            std::vector<std::byte> got_mid(reference_mid.size());
            check(cudaMemcpy(got_mid.data(), mid.p, got_mid.size(), cudaMemcpyDeviceToHost), "mid");
            if (got_mid != reference_mid) { throw std::runtime_error("grouped Q8_1 mismatch"); }
            std::vector<float> got(std::size_t(total) * kHidden);
            check(cudaMemcpy(got.data(), out.p, got.size() * 4, cudaMemcpyDeviceToHost), "got");
            if (tile == 8 && down_rows == 1 && gq != QType::GGUF_Q8_0 && dq != QType::GGUF_Q8_0) {
                const k::GroupedArgs args{launch.tile_expert, launch.tile_row, launch.tile_rows,
                                          d_column, d_gate, d_up, d_down, 0};
                for (const bool imma : {false, true}) {
                    check(cudaMemsetAsync(mid.p, 0xFF, got_mid.size(), stream), "poison mid");
                    check(cudaMemsetAsync(out.p, 0xFF, got.size() * 4, stream), "poison out");
                    iq_stage<true>(gq, args, launch.tiles, tile, imma, xq, mid, out, stream);
                    iq_stage<false>(dq, args, launch.tiles, tile, imma, xq, mid, out, stream);
                    check(cudaStreamSynchronize(stream), "IQ stage parity");
                    std::vector<float> other(got.size());
                    check(cudaMemcpy(got_mid.data(), mid.p, got_mid.size(), cudaMemcpyDeviceToHost), "mid");
                    check(cudaMemcpy(other.data(), out.p, other.size() * 4, cudaMemcpyDeviceToHost), "out");
                    if (got_mid != reference_mid || std::memcmp(got.data(), other.data(), got.size() * 4)) {
                        throw std::runtime_error(std::string(imma ? "IMMA " : "dp4a ") +
                                                 experts.gf.name + "/" + experts.df.name + " mismatch");
                    }
                }
            }
            // Exercise both grouped variants even when the process switch is off.
            // Compare each to the dispatched result on identical ragged tiles.
            if (gq == QType::GGUF_IQ2_XXS && dq == QType::GGUF_IQ2_XXS && down_rows == 1) {
                const k::GroupedArgs args{launch.tile_expert, launch.tile_row, launch.tile_rows,
                                          d_column, d_gate, d_up, d_down, 0};
                const auto compare = [&]<int NC, bool Full, bool PackedSigns>() {
                    check(cudaMemsetAsync(mid.p, 0xFF, got_mid.size(), stream), "IQ2 poison mid");
                    check(cudaMemsetAsync(out.p, 0xFF, got.size() * 4, stream), "IQ2 poison out");
                    k::gate_up_grouped<k::Format::IQ2_XXS, NC, Full, PackedSigns>
                        <<<dim3(kWidth / 64, launch.tiles), 256, 0, stream>>>(
                            args, xq.as<block_q8_1>(), mid.as<block_q8_1>(), kHidden, kWidth, kLimit);
                    k::down_grouped<k::Format::IQ2_XXS, 1, NC, Full, PackedSigns>
                        <<<dim3(kHidden / 8, launch.tiles), 128, 0, stream>>>(
                            args, mid.as<block_q8_1>(), out.as<float>(), kHidden, kWidth);
                    check(cudaGetLastError(), "IQ2 grouped launch");
                    check(cudaStreamSynchronize(stream), "IQ2 grouped");
                    std::vector<float> other(got.size());
                    check(cudaMemcpy(got_mid.data(), mid.p, got_mid.size(), cudaMemcpyDeviceToHost), "mid");
                    check(cudaMemcpy(other.data(), out.p, other.size() * 4, cudaMemcpyDeviceToHost), "out");
                    if (got_mid != reference_mid || std::memcmp(got.data(), other.data(), got.size() * 4)) {
                        throw std::runtime_error("IQ2 grouped bit mismatch");
                    }
                };
                if (tile == 4) {
                    compare.template operator()<4, false, false>();
                    compare.template operator()<4, false, true>();
                    compare.template operator()<4, true, false>();
                    compare.template operator()<4, true, true>();
                } else {
                    compare.template operator()<8, false, false>();
                    compare.template operator()<8, false, true>();
                }
            }
            std::size_t mismatches = 0;
            double worst           = 0;
            for (std::size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i]) || std::memcmp(&got[i], &reference[i], 4) != 0) {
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

template <typename Run> float median_ms(cudaStream_t stream, const Run& run) {
    run();
    check(cudaStreamSynchronize(stream), "warm");
    cudaEvent_t a, b;
    check(cudaEventCreate(&a), "ev");
    check(cudaEventCreate(&b), "ev");
    std::vector<float> samples(5);
    for (auto& sample : samples) {
        check(cudaEventRecord(a, stream), "rec");
        for (int i = 0; i < 5; ++i) { run(); }
        check(cudaEventRecord(b, stream), "rec");
        check(cudaEventSynchronize(b), "sync");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, a, b), "elapsed");
        sample = ms / 5;
    }
    std::sort(samples.begin(), samples.end());
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return samples[2];
}

void bench(cudaStream_t stream, bool stages) {
    const int experts_count = 64, columns = 2048;
    for (const auto& [gq, dq] : {std::pair{QType::GGUF_IQ2_XXS, QType::GGUF_IQ1_M},
                                 std::pair{QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS},
                                 std::pair{QType::GGUF_IQ2_XS, QType::GGUF_IQ1_M},
                                 std::pair{QType::GGUF_IQ2_XS, QType::GGUF_IQ2_XS},
                                 std::pair{QType::GGUF_IQ1_M, QType::GGUF_IQ1_M}}) {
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
        for (const int per_expert : {1, 2, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32}) {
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
                    const bool imma = tile == 8 && k::imma_enabled();
                    if ((imma || stages) && down_rows != 1) { continue; }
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
                    const float median = median_ms(stream, run);
                    if (stages) {
                        const k::GroupedArgs args{launch.tile_expert, launch.tile_row, launch.tile_rows,
                                                  d_column, d_gate, d_up, d_down, 0};
                        const float gate_ms = median_ms(stream, [&] {
                            iq_stage<true>(gq, args, launch.tiles, tile, imma, xq, mid, out, stream);
                        });
                        const float down_ms = median_ms(stream, [&] {
                            iq_stage<false>(dq, args, launch.tiles, tile, imma, xq, mid, out, stream);
                        });
                        std::printf("stages %s/%s rows_per_expert=%d tile=%d path=%s "
                                    "gate_up_ms=%.4f down_ms=%.4f\n",
                                    experts.gf.name, experts.df.name, per_expert, tile,
                                    imma ? "imma8" : (tile == 4 ? "dp4a4full" : "dp4a8"),
                                    gate_ms, down_ms);
                    }
                    std::printf("bench %s/%s rows_per_expert=%d experts=%d tile=%d down_rows=%d "
                                "ms=%.3f us_per_row=%.2f us_per_expert=%.1f weight_gbps=%.0f\n",
                                experts.gf.name, experts.df.name, per_expert, experts_count, tile,
                                down_rows, median, median * 1000.0 / total,
                                median * 1000.0 / experts_count,
                                double(experts.per) * experts_count / (median * 1e-3) / 1e9);
                }
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    int only = -1;
    bool run_bench = false, stages = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--device" && i + 1 < argc) {
            only = std::atoi(argv[++i]);
        } else if (arg == "--bench" || arg == "--bench-stages") {
            run_bench = true;
            stages = stages || arg == "--bench-stages";
        } else {
            std::fprintf(stderr, "usage: %s [--device N] [--bench|--bench-stages]\n", argv[0]);
            return 2;
        }
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    if (only < -1 || only >= devices) {
        std::fprintf(stderr, "invalid GPU index %d\n", only);
        return 2;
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
            std::printf("DS4_IQ2_PACKED_SIGNS=%d\n", int(k::iq2_packed_signs_enabled()));
            std::printf("EM_IMMA=%d (IQ formats, tile 8)\n", int(k::imma_enabled()));
            iq2_oracle(stream);
            projection_oracle<k::Format::IQ2_XXS>(QType::GGUF_IQ2_XXS, stream);
            projection_oracle<k::Format::IQ2_XS>(QType::GGUF_IQ2_XS, stream);
            projection_oracle<k::Format::IQ1_M>(QType::GGUF_IQ1_M, stream);
            failures += exactness(QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS, stream);
            failures += exactness(QType::GGUF_IQ2_XXS, QType::GGUF_IQ1_M, stream);
            failures += exactness(QType::GGUF_IQ2_XS, QType::GGUF_IQ1_M, stream);
            failures += exactness(QType::GGUF_IQ1_M, QType::GGUF_IQ2_XXS, stream);
            failures += exactness(QType::GGUF_IQ2_XS, QType::GGUF_IQ2_XS, stream);
            failures += exactness(QType::GGUF_IQ1_M, QType::GGUF_IQ1_M, stream);
            failures += exactness(QType::GGUF_Q8_0, QType::GGUF_IQ1_M, stream);
            failures += exactness(QType::GGUF_IQ2_XXS, QType::GGUF_Q8_0, stream);
            failures += exactness(QType::GGUF_Q8_0, QType::GGUF_Q8_0, stream);
            failures += combine_exactness(stream);
            if (run_bench && failures == 0) { bench(stream, stages); }
            check(cudaStreamDestroy(stream), "stream");
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    std::printf("failures=%d\n", failures);
    return failures ? 1 : 0;
}
