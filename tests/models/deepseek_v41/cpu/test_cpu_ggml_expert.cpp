// ggml CPU expert path (INFERNIX_DEEPSEEK_CPU_GGML=1, ggml_expert.h): Q8_K/Q8_0 activations and the
// llama.cpp AVX2 integer dot kernels on the original GGUF weights, against the canonical FP32 path.
// The ggml path is not bitwise canonical, so projections and experts are compared by cosine
// similarity and relative L2 error (default suite, synthetic weights with realistic scales, the
// model's shapes gate/up 5120 -> 2304 and down 2304 -> 5120, all six formats). Bitwise checks:
// the vectorized Q8_K quantizer equals ggml's quantize_row_q8_K_ref, results do not depend on the
// worker count or on batching. Formats: IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, MXFP4.
//   --real <shards...>  original expert bytes from the GGUF shards (one expert per format triple)
//   --bench [--workers 10,11] [--pool-mb 1100] [--classes name,...] [--kernels fused,ggml]
//           cold-weight ms/expert and GB/s for real-shaped experts (pool larger than the L3)

#include "canonical_test_oracle.h"
#include "ggml_x86_iq_kernels.h"
#include "models/deepseek_v41/cpu/canonical_team.h"
#include "models/deepseek_v41/cpu/canonical_expert.h"
#include "models/deepseek_v41/cpu/ggml_expert.h"

#include <cfenv>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <string_view>
#include <immintrin.h>

using namespace infernix;
using namespace infernix::models::deepseek_v41::cpu;
using namespace infernix::test::deepseek_canonical;

namespace {

struct SavedEnvironment {
    std::fenv_t state;
    unsigned mxcsr = _mm_getcsr();

    SavedEnvironment() { require(std::fegetenv(&state) == 0, "cannot save test FP state"); }

    ~SavedEnvironment() {
        std::fesetenv(&state);
        _mm_setcsr(mxcsr);
    }
};

std::uint64_t next(std::uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

std::uint16_t round_bf16(float value) {
    auto bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

// Activations like a normalized hidden state: approximately Gaussian (sum of four uniforms, unit
// variance) with a few fixed outlier channels (1 in 128, 8x). outlier_scale = 0 disables them.
std::vector<std::uint16_t> realistic_input(std::size_t columns, std::size_t tokens,
                                           std::uint64_t seed, float outlier_scale = 8.0F) {
    std::vector<std::uint16_t> result(columns * tokens);
    for (std::size_t index = 0; index < result.size(); ++index) {
        float sum = 0;
        for (int part = 0; part < 4; ++part) {
            sum += static_cast<float>(next(seed) >> 40) / static_cast<float>(1ULL << 24) - 0.5F;
        }
        float value          = sum * 1.7320508F;
        const auto channel   = index % columns;
        if (outlier_scale > 0 && (channel * 2654435761U >> 7) % 128 == 0) { value *= outlier_scale; }
        result[index] = round_bf16(value);
    }
    return result;
}

// Random packed blocks with realistic FP16 block scales (2^-8 .. 2^-6), as in the fused bench.
PackedMatrix realistic_matrix(QType format, std::size_t rows, std::size_t columns,
                              std::uint64_t seed) {
    const auto block_bytes = block_bytes_256(format);
    PackedMatrix matrix{format, rows, columns,
                        std::vector<std::byte>(rows * columns / 256 * block_bytes + 2)};
    auto bytes = matrix.bytes();
    for (auto& value : bytes) { value = std::byte(next(seed) >> 56); }
    for (std::size_t block = 0; block < bytes.size() / block_bytes; ++block) {
        set_scale(format, bytes.subspan(block * block_bytes, block_bytes),
                  static_cast<std::uint16_t>(0x1C00 + (block * 2654435761U >> 20) % 0x0800));
    }
    return matrix;
}

struct Agreement {
    double cosine = 1, relative = 0;
};

Agreement compare(std::span<const float> actual, std::span<const float> expected) {
    require(actual.size() == expected.size(), "comparison shape mismatch");
    double dot = 0, actual_norm = 0, expected_norm = 0, error = 0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const double a = actual[index], e = expected[index];
        require(std::isfinite(a), "ggml result is not finite");
        dot += a * e;
        actual_norm += a * a;
        expected_norm += e * e;
        error += (a - e) * (a - e);
    }
    if (expected_norm == 0) { return {actual_norm == 0 ? 1.0 : 0.0, std::sqrt(error)}; }
    return {dot / std::sqrt(actual_norm * expected_norm), std::sqrt(error / expected_norm)};
}

const char* format_name(QType format) {
    switch (format) {
    case QType::GGUF_IQ1_M: return "IQ1_M";
    case QType::GGUF_IQ2_XXS: return "IQ2_XXS";
    case QType::GGUF_IQ2_XS: return "IQ2_XS";
    case QType::GGUF_IQ2_S: return "IQ2_S";
    case QType::GGUF_IQ3_XXS: return "IQ3_XXS";
    case QType::GGUF_IQ3_S: return "IQ3_S";
    case QType::GGUF_MXFP4: return "MXFP4";
    default: return "?";
    }
}

constexpr std::array ggml_formats{QType::GGUF_IQ1_M,   QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XS,
                                  QType::GGUF_IQ2_S,   QType::GGUF_IQ3_XXS, QType::GGUF_IQ3_S,
                                  QType::GGUF_MXFP4};

std::vector<float> run_expert(const PackedMatrix& gate, const PackedMatrix& up,
                              const PackedMatrix& down, std::span<const std::uint16_t> input,
                              std::size_t tokens, CanonicalCpuKernel kernel, unsigned workers) {
    std::vector<float> output(input.size(), -1.0F);
    const CanonicalExpertJob job{gate.view(), up.view(), down.view(), input, output};
    canonical_experts_avx2({&job, 1}, tokens, 10.0F, {workers, false, kernel});
    return output;
}

// ---- Q8_K quantizer: bitwise equal to ggml's quantize_row_q8_K_ref. ----

void quantizer_cases() {
    std::uint64_t seed = 0x9E3779B97F4A7C15ULL;
    std::vector<float> values(256);
    std::vector<std::byte> expected(detail::ggml_q8_k_block_bytes);
    std::vector<std::byte> actual(detail::ggml_q8_k_block_bytes);
    std::vector<std::byte> q80_expected(8 * detail::ggml_q8_0_block_bytes);
    std::vector<std::byte> q80_actual(8 * detail::ggml_q8_0_block_bytes);
    for (std::size_t trial = 0; trial < 20000; ++trial) {
        for (auto& value : values) {
            const auto bits = next(seed);
            const float uniform = static_cast<float>(bits >> 40) / static_cast<float>(1ULL << 24);
            value = (uniform - 0.5F) * std::ldexp(1.0F, static_cast<int>(trial % 40) - 20);
            if (trial % 7 == 3) { value = std::nearbyint(value * 4.0F); } // ties and zeros
            if (trial % 11 == 5 && (bits & 3U) == 0) { value = 0; }
        }
        if (trial % 13 == 0) { values[(trial / 13) % 256] *= -1000.0F; } // outlier max
        if (trial % 17 == 0) { std::fill(values.begin(), values.end(), 0.0F); }
        if (trial % 19 == 0) { // equal magnitudes of both signs: the first one wins
            values[3]  = -8.0F;
            values[9]  = 8.0F;
        }
        // The reference leaves bsums untouched for an all-zero block; ours writes zeros.
        std::fill(expected.begin(), expected.end(), std::byte{0});
        infernix_ggml_quantize_row_q8_K(values.data(), expected.data(), 256);
        infernix_ggml_quantize_row_q8_0(values.data(), q80_expected.data(), 256);
        detail::ggml_quantize_block_avx2(values.data(), actual.data(), q80_actual.data());
        if (std::memcmp(actual.data(), expected.data(), expected.size()) != 0) {
            std::size_t byte = 0;
            while (actual[byte] == expected[byte]) { ++byte; }
            std::printf("trial %zu: first differing byte %zu (%d vs %d)\n", trial, byte,
                        int(actual[byte]), int(expected[byte]));
            require(false, "vectorized Q8_K block differs from quantize_row_q8_K_ref");
        }
        require(std::memcmp(q80_actual.data(), q80_expected.data(), q80_expected.size()) == 0,
                "Q8_0 blocks differ from quantize_row_q8_0");
    }
    // BF16 entry point = widen then quantize.
    const auto bf16 = realistic_input(256, 1, 77);
    std::vector<float> widened(256);
    for (std::size_t index = 0; index < 256; ++index) {
        widened[index] = std::bit_cast<float>(std::uint32_t{bf16[index]} << 16);
    }
    detail::ggml_quantize_block_avx2(widened.data(), expected.data(), nullptr);
    detail::ggml_quantize_block_bf16_avx2(bf16.data(), actual.data(), nullptr);
    require(std::memcmp(actual.data(), expected.data(), expected.size()) == 0,
            "BF16 quantizer entry point differs");
    std::cout << "Q8_K quantizer bitwise equal to quantize_row_q8_K_ref on 20000 blocks\n";
}

// ---- Projections: ggml rows vs the canonical fused projection, per format and K. ----

double projection_case(QType format, std::size_t rows, std::size_t columns, std::size_t tokens) {
    const auto matrix = realistic_matrix(format, rows, columns, 0xA11CE + columns + rows);
    const auto input  = realistic_input(columns, tokens, 0x5EED + tokens);
    std::vector<float> canonical(rows * tokens);
    canonical_projection_fused_avx2(format, matrix.bytes(), input, canonical, rows, columns,
                                    tokens, 4);
    const auto row_bytes = columns / 256 * block_bytes_256(format);
    const detail::FusedMatrixView view{format, matrix.bytes().data(), columns, row_bytes};
    const auto stride = detail::ggml_quantized_row_bytes(columns);
    std::vector<std::byte> quantized(stride * tokens);
    for (std::size_t token = 0; token < tokens; ++token) {
        for (std::size_t block = 0; block < columns / 256; ++block) {
            auto* q = quantized.data() + token * stride;
            detail::ggml_quantize_block_bf16_avx2(
                input.data() + token * columns + block * 256,
                q + block * detail::ggml_q8_k_block_bytes,
                q + columns / 256 * detail::ggml_q8_k_block_bytes +
                    block * 8 * detail::ggml_q8_0_block_bytes);
        }
    }
    std::vector<float> ggml(rows * tokens);
    detail::ggml_projection_rows_avx2(view, quantized.data(), stride, tokens, 0, rows,
                                      ggml.data(), rows);
    // Row slices give the same bits.
    std::vector<float> sliced(rows * tokens);
    for (std::size_t first = 0; first < rows; first += 7) {
        detail::ggml_projection_rows_avx2(view, quantized.data(), stride, tokens, first,
                                          std::min(rows, first + 7), sliced.data(), rows);
    }
    exact(sliced, ggml);
    // Single-row entry point.
    require(std::bit_cast<std::uint32_t>(detail::ggml_row_dot_avx2(view, rows - 1, quantized.data())) ==
                std::bit_cast<std::uint32_t>(ggml[rows - 1]),
            "single-row dot differs");
    const auto agreement = compare(ggml, canonical);
    std::printf("projection %-8s K=%zu rows=%zu T=%zu cosine=%.7f rel_l2=%.3e\n",
                format_name(format), columns, rows, tokens, agreement.cosine, agreement.relative);
    require(agreement.cosine > 0.999, "ggml projection disagrees with the canonical projection");
    return agreement.cosine;
}

void projection_cases() {
    for (const auto format : ggml_formats) {
        projection_case(format, 256, 5120, 1);
        projection_case(format, 128, 2304, 3);
    }
}

// ---- Full experts: ggml vs the canonical fused kernel. ----

// Two Q8 activation roundings (input and SwiGLU output). Random synthetic weights give heavier
// tailed SwiGLU activations (and so coarser Q8 steps) than real experts: measured 0.997-0.9999
// here versus >= 0.9995 for original expert bytes (--real, threshold 0.999).
constexpr double expert_cosine_threshold = 0.995;

struct ExpertClass {
    const char* name;
    std::array<QType, 3> formats;
};

// The six uniform classes and the format triples of the DeepSeek-V4.1-Flash-1214 UD-Q2_K_XL file.
const std::vector<ExpertClass>& expert_classes() {
    static const std::vector<ExpertClass> classes{
        {"iq2xxs", {QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS}},
        {"iq2xs", {QType::GGUF_IQ2_XS, QType::GGUF_IQ2_XS, QType::GGUF_IQ2_XS}},
        {"iq2s", {QType::GGUF_IQ2_S, QType::GGUF_IQ2_S, QType::GGUF_IQ2_S}},
        {"iq3xxs", {QType::GGUF_IQ3_XXS, QType::GGUF_IQ3_XXS, QType::GGUF_IQ3_XXS}},
        {"iq3s", {QType::GGUF_IQ3_S, QType::GGUF_IQ3_S, QType::GGUF_IQ3_S}},
        {"mxfp4", {QType::GGUF_MXFP4, QType::GGUF_MXFP4, QType::GGUF_MXFP4}},
        {"xxs_xxs_iq3xxs", {QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS, QType::GGUF_IQ3_XXS}},
        {"xs_xs_mxfp4", {QType::GGUF_IQ2_XS, QType::GGUF_IQ2_XS, QType::GGUF_MXFP4}},
        {"s_s_iq3s", {QType::GGUF_IQ2_S, QType::GGUF_IQ2_S, QType::GGUF_IQ3_S}},
        {"iq3xxs_iq3xxs_mxfp4", {QType::GGUF_IQ3_XXS, QType::GGUF_IQ3_XXS, QType::GGUF_MXFP4}},
        // AtomicChat GSQ-RCO IQ2_XXS triples (IQ1_M down / IQ1_M gate-up).
        {"iq1m", {QType::GGUF_IQ1_M, QType::GGUF_IQ1_M, QType::GGUF_IQ1_M}},
        {"xxs_xxs_iq1m", {QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS, QType::GGUF_IQ1_M}},
        {"xs_xs_iq1m", {QType::GGUF_IQ2_XS, QType::GGUF_IQ2_XS, QType::GGUF_IQ1_M}},
        {"iq1m_iq1m_xxs", {QType::GGUF_IQ1_M, QType::GGUF_IQ1_M, QType::GGUF_IQ2_XXS}},
        {"xxs_xxs_xs", {QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XS}},
    };
    return classes;
}

void expert_cases() {
    double worst = 1;
    for (const auto& expert_class : expert_classes()) {
        const auto gate = realistic_matrix(expert_class.formats[0], 2304, 5120, 11);
        const auto up   = realistic_matrix(expert_class.formats[1], 2304, 5120, 12);
        const auto down = realistic_matrix(expert_class.formats[2], 5120, 2304, 13);
        for (const std::size_t tokens : {1, 2}) {
            const auto input = realistic_input(5120, tokens, 0xC0FFEE + tokens);
            const auto canonical =
                run_expert(gate, up, down, input, tokens, CanonicalCpuKernel::fused, 11);
            const auto ggml = run_expert(gate, up, down, input, tokens, CanonicalCpuKernel::ggml, 11);
            for (const unsigned workers : {1U, 4U}) {
                exact(run_expert(gate, up, down, input, tokens, CanonicalCpuKernel::ggml, workers),
                      ggml);
            }
            // Row split per item (including sizes that do not divide 256 or the width).
            const auto saved_rows = ggml_cpu_rows();
            for (const auto rows : {GgmlCpuRows{1, 1}, GgmlCpuRows{24, 100}, GgmlCpuRows{300, 4096},
                                    GgmlCpuRows{64, 128}}) {
                if (tokens == 2 && rows.gate_up != 24) { continue; }
                set_ggml_cpu_rows(rows);
                exact(run_expert(gate, up, down, input, tokens, CanonicalCpuKernel::ggml, 7), ggml);
            }
            set_ggml_cpu_rows(saved_rows);
            const auto agreement = compare(ggml, canonical);
            std::printf("expert %-20s T=%zu cosine=%.7f rel_l2=%.3e\n", expert_class.name, tokens,
                        agreement.cosine, agreement.relative);
            std::fflush(stdout);
            worst = std::min(worst, agreement.cosine);
        }
    }
    require(worst > expert_cosine_threshold, "ggml expert disagrees with the canonical expert");
}

// Batches (shared and distinct inputs) equal one-expert calls; IQ1_M falls back to fused; the
// default kernel switch reaches canonical_expert_avx2.
void batch_and_default_cases() {
    std::vector<PackedMatrix> matrices;
    const std::array<std::array<QType, 3>, 3> triples{
        std::array{QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS, QType::GGUF_MXFP4},
        std::array{QType::GGUF_IQ3_XXS, QType::GGUF_IQ2_S, QType::GGUF_IQ3_S},
        std::array{QType::GGUF_MXFP4, QType::GGUF_IQ2_XS, QType::GGUF_IQ3_XXS}};
    for (std::size_t job = 0; job < triples.size(); ++job) {
        matrices.push_back(realistic_matrix(triples[job][0], 512, 1024, 100 + job));
        matrices.push_back(realistic_matrix(triples[job][1], 512, 1024, 200 + job));
        matrices.push_back(realistic_matrix(triples[job][2], 1024, 512, 300 + job));
    }
    for (const std::size_t tokens : {1, 3, 9}) {
        const auto shared = realistic_input(1024, tokens, 1);
        const auto other  = realistic_input(1024, tokens, 2);
        std::vector<std::vector<float>> single;
        for (std::size_t job = 0; job < 3; ++job) {
            single.push_back(run_expert(matrices[3 * job], matrices[3 * job + 1],
                                        matrices[3 * job + 2], job == 2 ? other : shared, tokens,
                                        CanonicalCpuKernel::ggml, 3));
        }
        std::vector<std::vector<float>> outputs(3, std::vector<float>(shared.size()));
        std::vector<CanonicalExpertJob> jobs;
        for (std::size_t job = 0; job < 3; ++job) {
            jobs.push_back({matrices[3 * job].view(), matrices[3 * job + 1].view(),
                            matrices[3 * job + 2].view(), job == 2 ? std::span(other) : std::span(shared),
                            outputs[job]});
        }
        canonical_experts_avx2(jobs, tokens, 10.0F, {7, false, CanonicalCpuKernel::ggml});
        for (std::size_t job = 0; job < 3; ++job) { exact(outputs[job], single[job]); }
    }
    // IQ1_M runs the ggml kernel too (no fallback): close to fused, not bitwise.
    const auto gate  = realistic_matrix(QType::GGUF_IQ1_M, 256, 512, 5);
    const auto up    = realistic_matrix(QType::GGUF_IQ2_XXS, 256, 512, 6);
    const auto down  = realistic_matrix(QType::GGUF_IQ1_M, 512, 256, 7);
    const auto input = realistic_input(512, 2, 3);
    const auto iq1m_ggml  = run_expert(gate, up, down, input, 2, CanonicalCpuKernel::ggml, 4);
    const auto iq1m_fused = run_expert(gate, up, down, input, 2, CanonicalCpuKernel::fused, 4);
    require(std::memcmp(iq1m_ggml.data(), iq1m_fused.data(), iq1m_ggml.size() * sizeof(float)) != 0,
            "IQ1_M expert did not take the ggml kernel");
    require(compare(iq1m_ggml, iq1m_fused).cosine > expert_cosine_threshold, "IQ1_M small expert");
    // Default-kernel switch (process-wide, used by program.cpp through canonical_expert_avx2).
    const auto saved   = canonical_cpu_default_kernel();
    const auto g2      = realistic_matrix(QType::GGUF_IQ2_S, 256, 512, 8);
    const auto d2      = realistic_matrix(QType::GGUF_MXFP4, 512, 256, 9);
    std::vector<float> output(input.size());
    set_canonical_cpu_default_kernel(CanonicalCpuKernel::ggml);
    require(canonical_cpu_default_kernel() == CanonicalCpuKernel::ggml, "ggml default ignored");
    canonical_expert_avx2(g2.view(), g2.view(), d2.view(), input, output, 2, 10.0F, 4);
    exact(output, run_expert(g2, g2, d2, input, 2, CanonicalCpuKernel::ggml, 2));
    set_canonical_cpu_default_kernel(CanonicalCpuKernel::fused);
    canonical_expert_avx2(g2.view(), g2.view(), d2.view(), input, output, 2, 10.0F, 4);
    exact(output, run_expert(g2, g2, d2, input, 2, CanonicalCpuKernel::fused, 2));
    set_canonical_cpu_default_kernel(saved);
    std::cout << "batches, IQ1_M small expert and default-kernel switch checked\n";
}

// ---- Original expert bytes from the GGUF shards. ----

struct GgufTensor {
    std::string path;
    std::uint64_t offset = 0;
    std::vector<std::uint64_t> dims;
    std::uint32_t type = 0;
};

std::map<std::string, GgufTensor> gguf_tensors(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    require(file.good(), "cannot open GGUF shard");
    const auto read = [&](void* data, std::size_t bytes) {
        file.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
        require(file.good(), "truncated GGUF header");
    };
    const auto u32 = [&] {
        std::uint32_t v;
        read(&v, 4);
        return v;
    };
    const auto u64 = [&] {
        std::uint64_t v;
        read(&v, 8);
        return v;
    };
    const auto text = [&] {
        const auto length = u64();
        require(length < (1ULL << 24), "GGUF string too long");
        std::string value(length, '\0');
        if (length) { read(value.data(), length); }
        return value;
    };
    const auto scalar_size = [](std::uint32_t type) -> std::size_t {
        switch (type) {
        case 0:
        case 1:
        case 7: return 1;
        case 2:
        case 3: return 2;
        case 4:
        case 5:
        case 6: return 4;
        case 10:
        case 11:
        case 12: return 8;
        default: throw std::runtime_error("unknown GGUF scalar type");
        }
    };
    require(u32() == 0x46554747U, "not a GGUF file");
    require(u32() == 3, "unsupported GGUF version");
    const auto tensors      = u64();
    const auto values       = u64();
    std::uint64_t alignment = 32;
    for (std::uint64_t index = 0; index < values; ++index) {
        const auto key  = text();
        const auto type = u32();
        if (type == 8) {
            text();
        } else if (type == 9) {
            const auto element = u32();
            const auto count   = u64();
            if (element == 8) {
                for (std::uint64_t item = 0; item < count; ++item) { text(); }
            } else {
                file.seekg(static_cast<std::streamoff>(count * scalar_size(element)),
                           std::ios::cur);
            }
        } else {
            std::uint64_t value = 0;
            read(&value, scalar_size(type));
            if (key == "general.alignment") { alignment = value; }
        }
    }
    std::vector<GgufTensor> list;
    std::vector<std::string> names;
    for (std::uint64_t index = 0; index < tensors; ++index) {
        GgufTensor tensor;
        names.push_back(text());
        const auto dims = u32();
        for (std::uint32_t dim = 0; dim < dims; ++dim) { tensor.dims.push_back(u64()); }
        tensor.type   = u32();
        tensor.offset = u64();
        tensor.path   = path;
        list.push_back(tensor);
    }
    const auto header = static_cast<std::uint64_t>(file.tellg());
    const auto data   = (header + alignment - 1) / alignment * alignment;
    std::map<std::string, GgufTensor> result;
    for (std::size_t index = 0; index < list.size(); ++index) {
        list[index].offset += data;
        result.emplace(names[index], list[index]);
    }
    return result;
}

QType ggml_type(std::uint32_t type) {
    switch (type) {
    case 16: return QType::GGUF_IQ2_XXS;
    case 17: return QType::GGUF_IQ2_XS;
    case 18: return QType::GGUF_IQ3_XXS;
    case 21: return QType::GGUF_IQ3_S;
    case 22: return QType::GGUF_IQ2_S;
    case 29: return QType::GGUF_IQ1_M;
    case 39: return QType::GGUF_MXFP4;
    default: throw std::runtime_error("unexpected expert tensor type");
    }
}

PackedMatrix read_expert_matrix(const GgufTensor& tensor, std::size_t expert) {
    const auto format    = ggml_type(tensor.type);
    const auto columns   = static_cast<std::size_t>(tensor.dims.at(0));
    const auto rows      = static_cast<std::size_t>(tensor.dims.at(1));
    const auto row_bytes = columns / 256 * block_bytes_256(format);
    require(expert < tensor.dims.at(2), "expert outside tensor");
    PackedMatrix matrix{format, rows, columns, std::vector<std::byte>(rows * row_bytes + 2)};
    std::ifstream file(tensor.path, std::ios::binary);
    file.seekg(static_cast<std::streamoff>(tensor.offset + expert * rows * row_bytes));
    file.read(reinterpret_cast<char*>(matrix.bytes().data()),
              static_cast<std::streamsize>(rows * row_bytes));
    require(file.good(), "cannot read expert bytes");
    return matrix;
}

void real_cases(std::span<char*> paths) {
    std::map<std::string, GgufTensor> tensors;
    for (char* path : paths) { tensors.merge(gguf_tensors(path)); }
    std::map<std::string, std::string> first_layer; // format triple -> layer
    for (const auto& [name, tensor] : tensors) {
        const auto end = name.find(".ffn_gate_exps.weight");
        if (name.rfind("blk.", 0) != 0 || end == std::string::npos) { continue; }
        const auto layer = name.substr(4, end - 4);
        const auto up    = tensors.find("blk." + layer + ".ffn_up_exps.weight");
        const auto down  = tensors.find("blk." + layer + ".ffn_down_exps.weight");
        if (up == tensors.end() || down == tensors.end()) { continue; }
        const auto key = std::string(format_name(ggml_type(tensor.type))) + "/" +
                         format_name(ggml_type(up->second.type)) + "/" +
                         format_name(ggml_type(down->second.type));
        first_layer.try_emplace(key, layer);
    }
    require(!first_layer.empty(), "no complete expert layers in the given shards");
    double worst = 1;
    for (const auto& [key, layer] : first_layer) {
        const auto& gate_tensor  = tensors.at("blk." + layer + ".ffn_gate_exps.weight");
        const std::size_t expert = (7 + 61 * std::stoul(layer)) % gate_tensor.dims.at(2);
        const auto gate = read_expert_matrix(gate_tensor, expert);
        const auto up   = read_expert_matrix(tensors.at("blk." + layer + ".ffn_up_exps.weight"), expert);
        const auto down =
            read_expert_matrix(tensors.at("blk." + layer + ".ffn_down_exps.weight"), expert);
        for (const std::size_t tokens : {1, 2}) {
            const auto input = realistic_input(gate.columns, tokens, 0xBEEF + tokens);
            const auto canonical =
                run_expert(gate, up, down, input, tokens, CanonicalCpuKernel::fused, 11);
            const auto ggml = run_expert(gate, up, down, input, tokens, CanonicalCpuKernel::ggml, 11);
            const auto agreement = compare(ggml, canonical);
            worst                = std::min(worst, agreement.cosine);
            std::printf("real layer=%s expert=%zu formats=%s T=%zu cosine=%.7f rel_l2=%.3e\n",
                        layer.c_str(), expert, key.c_str(), tokens, agreement.cosine,
                        agreement.relative);
            std::fflush(stdout);
            require(agreement.cosine > 0.999, "ggml real expert disagrees with canonical");
        }
        // Projection-level agreement per format on the original rows (gate and down).
        for (const auto* matrix : {&gate, &down}) {
            const auto input = realistic_input(matrix->columns, 1, 0xF00D);
            std::vector<float> canonical(matrix->rows);
            canonical_projection_fused_avx2(matrix->format, matrix->bytes(), input, canonical,
                                            matrix->rows, matrix->columns, 1, 11);
            const auto stride = detail::ggml_quantized_row_bytes(matrix->columns);
            std::vector<std::byte> q(stride);
            for (std::size_t block = 0; block < matrix->columns / 256; ++block) {
                detail::ggml_quantize_block_bf16_avx2(
                    input.data() + block * 256, q.data() + block * detail::ggml_q8_k_block_bytes,
                    q.data() + matrix->columns / 256 * detail::ggml_q8_k_block_bytes +
                        block * 8 * detail::ggml_q8_0_block_bytes);
            }
            std::vector<float> ggml(matrix->rows);
            const detail::FusedMatrixView view{matrix->format, matrix->bytes().data(),
                                               matrix->columns,
                                               matrix->columns / 256 * block_bytes_256(matrix->format)};
            detail::ggml_projection_rows_avx2(view, q.data(), stride, 1, 0, matrix->rows,
                                              ggml.data(), matrix->rows);
            const auto agreement = compare(ggml, canonical);
            std::printf("real projection layer=%s %-8s K=%zu cosine=%.7f rel_l2=%.3e\n",
                        layer.c_str(), format_name(matrix->format), matrix->columns,
                        agreement.cosine, agreement.relative);
            require(agreement.cosine > 0.999, "ggml real projection disagrees with canonical");
        }
    }
    std::printf("real GGUF experts: %zu format triples, worst expert cosine %.7f\n",
                first_layer.size(), worst);
}

// ---- Cold-weight benchmark (real shapes, real format triples). ----

std::vector<unsigned> parse_list(std::string_view text) {
    std::vector<unsigned> result;
    while (!text.empty()) {
        const auto comma  = text.find(',');
        const auto item   = text.substr(0, comma);
        unsigned value    = 0;
        const auto parsed = std::from_chars(item.data(), item.data() + item.size(), value);
        require(parsed.ec == std::errc{} && parsed.ptr == item.data() + item.size(),
                "invalid number list");
        result.push_back(value);
        text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
    }
    return result;
}

struct BenchPool {
    std::vector<std::byte> storage;
    std::vector<std::array<Weight, 3>> experts;
    std::size_t expert_bytes = 0;
};

BenchPool make_pool(const std::array<QType, 3>& classes, std::size_t pool_bytes) {
    BenchPool pool;
    const std::array<std::pair<std::size_t, std::size_t>, 3> shapes{
        std::pair{std::size_t{2304}, std::size_t{5120}},
        std::pair{std::size_t{2304}, std::size_t{5120}},
        std::pair{std::size_t{5120}, std::size_t{2304}}};
    std::array<std::size_t, 3> bytes{};
    for (std::size_t role = 0; role < 3; ++role) {
        bytes[role] = shapes[role].first * shapes[role].second / 256 * block_bytes_256(classes[role]);
        pool.expert_bytes += bytes[role];
    }
    const auto count = std::max<std::size_t>(1, (pool_bytes + pool.expert_bytes - 1) / pool.expert_bytes);
    pool.storage.resize(count * pool.expert_bytes);
    std::uint64_t state = 0x243F6A8885A308D3ULL;
    auto* words         = reinterpret_cast<std::uint64_t*>(pool.storage.data());
    for (std::size_t index = 0; index < pool.storage.size() / 8; ++index) { words[index] = next(state); }
    std::size_t offset = 0;
    for (std::size_t expert = 0; expert < count; ++expert) {
        std::array<Weight, 3> weights;
        for (std::size_t role = 0; role < 3; ++role) {
            const auto block_bytes = block_bytes_256(classes[role]);
            auto span              = std::span(pool.storage).subspan(offset, bytes[role]);
            for (std::size_t block = 0; block < bytes[role] / block_bytes; ++block) {
                set_scale(classes[role], span.subspan(block * block_bytes, block_bytes),
                          static_cast<std::uint16_t>(0x1C00 + (block * 2654435761U >> 20) % 0x0800));
            }
            Weight& weight       = weights[role];
            weight.payload       = pool.storage.data();
            weight.payload_bytes = pool.storage.size();
            weight.qdata         = span.data();
            weight.qtype         = classes[role];
            weight.layout        = QuantLayout::GgufBlocks;
            weight.n             = static_cast<std::int32_t>(shapes[role].first);
            weight.k             = static_cast<std::int32_t>(shapes[role].second);
            offset += bytes[role];
        }
        pool.experts.push_back(weights);
    }
    return pool;
}

void benchmark(int argc, char** argv) {
    const auto rows = ggml_cpu_rows();
    std::printf("ggml rows per item: gate/up %zu, down %zu\n", rows.gate_up, rows.down);
    std::vector<unsigned> worker_counts{10, 11};
    std::size_t pool_mb     = 1100;
    std::size_t iterations  = 0;
    std::size_t tokens      = 1;
    std::size_t experts     = 1;  // --experts: routes per layer call
    std::size_t batched     = 0;  // --batched 1: one canonical_experts_avx2 call for all routes
    std::size_t gap_us      = 0;  // --gap-us: idle gap between layer calls (busy wait)
    std::string classes_arg = "xxs_xxs_iq3xxs,xs_xs_mxfp4,s_s_iq3s,iq3xxs_iq3xxs_mxfp4,iq1m,"
                              "xxs_xxs_iq1m,xs_xs_iq1m,iq1m_iq1m_xxs";
    std::string kernels_arg = "fused,ggml";
    for (int index = 2; index + 1 < argc; index += 2) {
        const std::string_view key(argv[index]);
        const std::string_view value(argv[index + 1]);
        if (key == "--workers") {
            worker_counts = parse_list(value);
        } else if (key == "--pool-mb") {
            pool_mb = parse_list(value).at(0);
        } else if (key == "--iterations") {
            iterations = parse_list(value).at(0);
        } else if (key == "--tokens") {
            tokens = parse_list(value).at(0);
        } else if (key == "--fast-dot") {
            detail::set_ggml_cpu_fast_dot(parse_list(value).at(0) != 0);
        } else if (key == "--experts") {
            experts = parse_list(value).at(0);
        } else if (key == "--batched") {
            batched = parse_list(value).at(0);
        } else if (key == "--gap-us") {
            gap_us = parse_list(value).at(0);
        } else if (key == "--classes") {
            classes_arg = value;
        } else if (key == "--kernels") {
            kernels_arg = value;
        } else {
            throw std::runtime_error("unknown benchmark option");
        }
    }
    const auto team = canonical_team_options();
    std::printf("cold-weight CPU expert benchmark K=5120 M=2304 T=%zu pool>=%zu MB pin=%d "
                "spin_us=%u experts/call=%zu batched=%zu gap_us=%zu\n",
                tokens, pool_mb, int(team.pin), team.spin_us, experts, batched, gap_us);
    const auto input = realistic_input(5120, tokens, 0x1234);
    std::vector<float> output(5120 * tokens * experts);
    for (const auto& expert_class : expert_classes()) {
        if (classes_arg != "all" &&
            ("," + classes_arg + ",").find(std::string(",") + expert_class.name + ",") ==
                std::string::npos) {
            continue;
        }
        const auto pool  = make_pool(expert_class.formats, pool_mb << 20);
        const auto count = pool.experts.size();
        if (kernels_arg.find("prefetch") != std::string::npos) {
            // Read-only streaming of the same cold experts (canonical_experts_prefetch): the
            // memory bound of the team's access pattern.
            for (const auto workers : worker_counts) {
                const auto calls = iterations ? iterations : std::max<std::size_t>(2 * count, 16);
                std::vector<double> samples;
                std::size_t cursor = 0;
                for (std::size_t call = 0; call < calls + 2; ++call) {
                    std::vector<CanonicalExpertWeights> list;
                    for (std::size_t e = 0; e < experts; ++e) {
                        const auto& weights = pool.experts[cursor++ % count];
                        list.push_back({weights[0], weights[1], weights[2]});
                    }
                    const auto start = std::chrono::steady_clock::now();
                    (void)canonical_experts_prefetch(list, workers, nullptr);
                    const auto end = std::chrono::steady_clock::now();
                    if (call >= 2) {
                        samples.push_back(std::chrono::duration<double, std::milli>(end - start).count() /
                                          double(experts));
                    }
                }
                const double mean =
                    std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
                std::printf("class=%s kernel=prefetch workers=%u mean_ms=%.4f GB/s=%.2f\n",
                            expert_class.name, workers, mean, pool.expert_bytes / (mean * 1e6));
            }
        }
        for (const auto kernel : {CanonicalCpuKernel::fused, CanonicalCpuKernel::ggml}) {
            const char* kernel_name = kernel == CanonicalCpuKernel::fused ? "fused" : "ggml";
            if (kernels_arg.find(kernel_name) == std::string::npos) { continue; }
            for (const auto workers : worker_counts) {
                const auto calls = iterations ? iterations : std::max<std::size_t>(2 * count, 16);
                std::vector<double> samples;
                std::size_t cursor = 0;
                for (std::size_t call = 0; call < calls + 2; ++call) {
                    std::vector<CanonicalExpertJob> jobs;
                    for (std::size_t e = 0; e < experts; ++e) {
                        const auto& weights = pool.experts[cursor++ % count];
                        jobs.push_back({weights[0], weights[1], weights[2], input,
                                        std::span(output).subspan(e * 5120 * tokens, 5120 * tokens)});
                    }
                    if (gap_us) {
                        const auto until = std::chrono::steady_clock::now() +
                                           std::chrono::microseconds(gap_us);
                        while (std::chrono::steady_clock::now() < until) {}
                    }
                    const auto start = std::chrono::steady_clock::now();
                    if (batched) {
                        canonical_experts_avx2(jobs, tokens, 10.0F, {workers, false, kernel});
                    } else {
                        for (const auto& job : jobs) {
                            canonical_experts_avx2({&job, 1}, tokens, 10.0F, {workers, false, kernel});
                        }
                    }
                    const auto end = std::chrono::steady_clock::now();
                    if (call >= 2) {
                        samples.push_back(std::chrono::duration<double, std::milli>(end - start).count() /
                                          double(experts));
                    }
                }
                std::sort(samples.begin(), samples.end());
                const double mean =
                    std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
                std::printf("class=%s kernel=%s workers=%u calls=%zu mean_ms=%.4f median_ms=%.4f "
                            "min_ms=%.4f GB/s=%.2f expert_MB=%.2f pool_experts=%zu\n",
                            expert_class.name, kernel_name, workers, samples.size(), mean,
                            samples[samples.size() / 2], samples.front(),
                            pool.expert_bytes / (mean * 1e6), pool.expert_bytes / 1e6, count);
                std::fflush(stdout);
            }
        }
    }
}

} // namespace

// L3-domain claiming (set_canonical_team_affinity) changes only which worker runs an item, and
// the lane prefetch reads every row once and writes nothing; a set stop flag reads nothing.
void affinity_and_prefetch_cases() {
    const auto gate  = realistic_matrix(QType::GGUF_IQ2_XXS, 2304, 5120, 21);
    const auto up    = realistic_matrix(QType::GGUF_IQ2_XXS, 2304, 5120, 22);
    const auto down  = realistic_matrix(QType::GGUF_IQ2_XS, 5120, 2304, 23);
    const auto input = realistic_input(5120, 1, 0xAFF1);
    const bool saved = canonical_team_affinity();
    std::printf("affinity: %u L3 domain(s), caller domain %u\n", detail::l3_domain_count(),
                detail::current_l3_domain());
    for (const auto kernel : {CanonicalCpuKernel::ggml, CanonicalCpuKernel::fused}) {
        set_canonical_team_affinity(false);
        const auto plain = run_expert(gate, up, down, input, 1, kernel, 11);
        set_canonical_team_affinity(true);
        for (const unsigned workers : {1U, 3U, 11U}) {
            exact(run_expert(gate, up, down, input, 1, kernel, workers), plain);
        }
        const auto saved_kernel = canonical_cpu_default_kernel();
        set_canonical_cpu_default_kernel(kernel);
        const std::array experts{CanonicalExpertWeights{gate.view(), up.view(), down.view()},
                                 CanonicalExpertWeights{up.view(), gate.view(), down.view()}};
        const std::uint64_t expected =
            2 * (gate.bytes().size() + up.bytes().size() + down.bytes().size());
        std::atomic<bool> stop{false};
        const auto bytes = canonical_experts_prefetch(experts, 11, &stop);
        require(bytes == expected, "lane prefetch must read every row of every expert once");
        stop.store(true);
        require(canonical_experts_prefetch(experts, 11, &stop) == 0,
                "a stopped lane prefetch reads nothing");
        exact(run_expert(gate, up, down, input, 1, kernel, 11), plain);
        set_canonical_cpu_default_kernel(saved_kernel);
    }
    set_canonical_team_affinity(saved);
}

// INFERNIX_DEEPSEEK_CPU_GGML_FAST_DOT: every expert class, 1 and 3 tokens, several workers, the
// fast row dots give bitwise the outputs of the llama.cpp row dots.
void fast_dot_cases() {
    std::size_t compared = 0;
    for (const auto& expert_class : expert_classes()) {
        for (unsigned seed = 0; seed < 3; ++seed) {
            const auto gate = realistic_matrix(expert_class.formats[0], 2304, 5120, 31 + 7 * seed);
            const auto up   = realistic_matrix(expert_class.formats[1], 2304, 5120, 32 + 7 * seed);
            const auto down = realistic_matrix(expert_class.formats[2], 5120, 2304, 33 + 7 * seed);
            for (const std::size_t tokens : {1, 3}) {
                const auto input = realistic_input(5120, tokens, 0xFA57 + seed * 16 + tokens);
                detail::set_ggml_cpu_fast_dot(false);
                const auto reference =
                    run_expert(gate, up, down, input, tokens, CanonicalCpuKernel::ggml, 11);
                detail::set_ggml_cpu_fast_dot(true);
                for (const unsigned workers : {1U, 11U}) {
                    exact(run_expert(gate, up, down, input, tokens, CanonicalCpuKernel::ggml, workers),
                          reference);
                    compared += reference.size();
                }
                detail::set_ggml_cpu_fast_dot(false);
            }
        }
    }
    std::printf("fast dot: %zu outputs bitwise equal to the llama.cpp row dots\n", compared);
}

int main(int argc, char** argv) {
    if (!canonical_fused_avx2_available() || !ggml_cpu_available()) {
        std::cout << "SKIP: ggml CPU expert path requires AVX2, FMA, F16C, BMI2 and OS YMM state\n";
        return 77;
    }
    try {
        const SavedEnvironment saved;
        require(std::fesetround(FE_TONEAREST) == 0, "cannot establish test RN");
        _mm_setcsr((_mm_getcsr() & ~0xE040U) | 0x1F80U);
        if (argc > 1 && std::string_view(argv[1]) == "--bench") {
            benchmark(argc, argv);
            return 0;
        }
        if (argc > 1 && std::string_view(argv[1]) == "--real") {
            require(argc > 2, "usage: --real <shard.gguf>...");
            real_cases(std::span(argv + 2, static_cast<std::size_t>(argc - 2)));
            return 0;
        }
        require(argc == 1 || (argc == 3 && std::string_view(argv[1]) == "--section"),
                "usage: test_cpu_ggml_expert [--section <name> | --real <gguf>... | --bench ...]");
        const std::string_view section = argc == 3 ? argv[2] : "all";
        const auto selected = [&](std::string_view name) { return section == "all" || section == name; };
        const auto started  = std::chrono::steady_clock::now();
        if (selected("quantizer")) { quantizer_cases(); }
        if (selected("projection")) { projection_cases(); }
        if (selected("expert")) { expert_cases(); }
        if (selected("batch")) { batch_and_default_cases(); }
        if (selected("affinity")) { affinity_and_prefetch_cases(); }
        if (selected("fastdot")) { fast_dot_cases(); }
        std::cout << "ggml CPU expert path agrees with the canonical path ("
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
                  << " s)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
