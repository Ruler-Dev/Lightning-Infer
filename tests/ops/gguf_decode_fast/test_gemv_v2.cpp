// GEMV v2 (WP4) qualification: bitwise equality with the canonical GGUF projection
// (ops::projection_fp32 -> gguf::linear_dispatch) and with the gguf_decode_fast projection
// kernel, for every served format and every DeepSeek V4.1 T=1 shape, single and grouped,
// both decode variants (Fused, Plain), synthetic, edge, raw-random and original GGUF bytes.
// Optional DRAM-bandwidth microbenchmark (--benchmark).
#include "infernix/ops/projection_fp32.h"
#include "ops/gguf_decode_fast/gemv_v2.h"
#include "ops/gguf_decode_fast/projection.h"
#include "ops/op_tester.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <vector>

using namespace infernix;
using namespace infernix::test;
namespace detail = infernix::ops::detail;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

std::string_view name(QType format) {
    switch (format) {
    case QType::GGUF_IQ1_M: return "IQ1_M";
    case QType::GGUF_IQ2_XXS: return "IQ2_XXS";
    case QType::GGUF_IQ2_XS: return "IQ2_XS";
    case QType::GGUF_Q5_K: return "Q5_K";
    case QType::GGUF_Q8_0: return "Q8_0";
    case QType::GGUF_IQ2_S: return "IQ2_S";
    default: return "?";
    }
}

QType parse_format(std::string_view text) {
    for (QType format : {QType::GGUF_IQ1_M, QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XS,
                         QType::GGUF_Q5_K, QType::GGUF_Q8_0}) {
        if (text == name(format)) { return format; }
    }
    throw std::invalid_argument("unknown format " + std::string(text));
}

std::uint64_t number(std::string_view text) {
    std::uint64_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    require(result.ec == std::errc{} && result.ptr == text.data() + text.size(),
            "invalid number " + std::string(text));
    return value;
}

// ---- host-side preconditions of the kernel's re-encoded tables ----------------------
void check_codebooks() {
    std::set<unsigned> iq2;
    for (int index = 0; index < 256; ++index) {
        for (int i = 0; i < 8; ++i) { iq2.insert(unsigned(iq2xxs_grid[index] >> (8 * i)) & 255U); }
    }
    for (int index = 0; index < 512; ++index) {
        for (int i = 0; i < 8; ++i) { iq2.insert(unsigned(iq2xs_grid[index] >> (8 * i)) & 255U); }
    }
    require(iq2 == std::set<unsigned>{8, 25, 43}, "IQ2 codebooks hold magnitudes other than 8/25/43");
    std::set<int> iq1;
    for (int index = 0; index < 2048; ++index) {
        for (int i = 0; i < 8; ++i) { iq1.insert(int(static_cast<std::int8_t>(iq1s_grid[index] >> (8 * i)))); }
    }
    require(iq1 == std::set<int>{-1, 0, 1}, "IQ1 codebook holds values other than -1/0/1");
    std::cout << "{\"kind\":\"codebooks\",\"iq2_magnitudes\":\"8,25,43\",\"iq1_values\":\"-1,0,1\"}\n";
}

// ---- device helpers -----------------------------------------------------------------
struct Buffer {
    void* p = nullptr;
    std::size_t bytes = 0;
    explicit Buffer(std::size_t size) : bytes(size) { cuda_check(cudaMalloc(&p, size), "cudaMalloc"); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

std::size_t matrix_bytes(QType format, int rows, int k) {
    const auto block = gguf_block_shape(format);
    return std::size_t(rows) * (k / block.elements) * block.bytes;
}

Weight view(const Buffer& buffer, std::size_t offset, QType format, int rows, int k) {
    Weight weight;
    weight.payload       = buffer.p;
    weight.payload_bytes = buffer.bytes;
    weight.qdata         = static_cast<const std::byte*>(buffer.p) + offset;
    weight.qtype         = format;
    weight.layout        = QuantLayout::GgufBlocks;
    weight.n             = rows;
    weight.k             = k;
    weight.ndim          = 2;
    weight.shape[0] = weight.padded_shape[0] = rows;
    weight.shape[1] = weight.padded_shape[1] = k;
    return weight;
}

// ---- synthetic data ------------------------------------------------------------------
enum class Blocks { Finite, Raw, Edge };
enum class Inputs { Random, Raw, SignedZero, Cancellation };

std::vector<std::uint8_t> make_blocks(QType format, int rows, int k, unsigned seed, Blocks mode) {
    const auto block = gguf_block_shape(format);
    const std::size_t count = std::size_t(rows) * (k / block.elements);
    std::vector<std::uint8_t> bytes(count * block.bytes);
    std::mt19937 random(seed);
    for (auto& value : bytes) { value = static_cast<std::uint8_t>(random() & 255U); }
    if (mode == Blocks::Raw) { return bytes; } // includes Inf/NaN/-0/subnormal FP16 scales
    static constexpr unsigned edges[16] = {0,      0x8000, 1,      0x8001, 0x3FF,  0x83FF, 0x400,  0x8400,
                                           0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0xFE01};
    for (std::size_t index = 0; index < count; ++index) {
        auto* data = bytes.data() + index * block.bytes;
        const unsigned scale = mode == Blocks::Edge ? edges[index % 16] : (0x2000U | (random() & 0x83FFU));
        if (format == QType::GGUF_IQ1_M) {
            for (int part = 0; part < 4; ++part) {
                unsigned word = data[48 + 2 * part] | (unsigned(data[49 + 2 * part]) << 8);
                word = (word & 4095U) | (((scale >> (4 * part)) & 15U) << 12);
                data[48 + 2 * part] = std::uint8_t(word & 255U);
                data[49 + 2 * part] = std::uint8_t(word >> 8);
            }
            continue;
        }
        data[0] = std::uint8_t(scale & 255U);
        data[1] = std::uint8_t(scale >> 8);
        if (format == QType::GGUF_Q5_K) {
            const unsigned minimum = mode == Blocks::Edge ? edges[(index + 5) % 16] : (0x2000U | (random() & 0x83FFU));
            data[2] = std::uint8_t(minimum & 255U);
            data[3] = std::uint8_t(minimum >> 8);
        }
    }
    return bytes;
}

std::vector<std::uint16_t> make_inputs(int k, unsigned seed, Inputs mode) {
    std::vector<std::uint16_t> values(k);
    std::mt19937 random(seed);
    for (int index = 0; index < k; ++index) {
        switch (mode) {
        case Inputs::Raw: values[index] = std::uint16_t(random() & 0xFFFFU); break;
        case Inputs::SignedZero: values[index] = index % 2 ? 0x8000 : 0; break;
        case Inputs::Cancellation: values[index] = index % 2 ? 0xBF81 : 0x3F80; break;
        default: values[index] = std::uint16_t((random() & 0x807FU) | ((119 + random() % 12) << 7)); break;
        }
    }
    return values;
}

// ---- one bitwise case: several problems (grouped) of one format and K -----------------
struct Problem {
    int rows;
    int input; // index of the input vector used (problems may share inputs)
};

constexpr std::uint32_t kGuard = 0x7FC0FFEEU;

struct Case {
    std::string id;
    QType format;
    int k;
    std::vector<Problem> problems;
    Blocks blocks = Blocks::Finite;
    Inputs inputs = Inputs::Random;
};

std::size_t round16(std::size_t value) { return (value + 255) / 256 * 256; }

// Runs the case with original bytes `encoded[p]` (if provided) or synthetic blocks.
long long run_case(const Case& c, const std::vector<std::vector<std::uint8_t>>* encoded,
                   unsigned seed, bool verbose) {
    const int count = int(c.problems.size());
    int input_count = 0;
    for (const auto& problem : c.problems) { input_count = std::max(input_count, problem.input + 1); }
    std::vector<std::vector<std::uint8_t>> weights(count);
    std::vector<std::size_t> offsets(count);
    std::size_t weight_bytes = 0;
    for (int index = 0; index < count; ++index) {
        weights[index] = encoded ? (*encoded)[index]
                                 : make_blocks(c.format, c.problems[index].rows, c.k, seed + 977 * index, c.blocks);
        require(weights[index].size() == matrix_bytes(c.format, c.problems[index].rows, c.k), "weight size");
        offsets[index] = weight_bytes;
        weight_bytes += round16(weights[index].size());
    }
    Buffer weight_buffer(weight_bytes), input_buffer(std::size_t(input_count) * round16(std::size_t(c.k) * 2));
    for (int index = 0; index < count; ++index) {
        cuda_check(cudaMemcpy(static_cast<char*>(weight_buffer.p) + offsets[index], weights[index].data(),
                              weights[index].size(), cudaMemcpyHostToDevice), "upload weights");
    }
    const std::size_t input_stride = round16(std::size_t(c.k) * 2);
    for (int index = 0; index < input_count; ++index) {
        const auto values = make_inputs(c.k, seed * 31 + index, c.inputs);
        cuda_check(cudaMemcpy(static_cast<char*>(input_buffer.p) + index * input_stride, values.data(),
                              values.size() * 2, cudaMemcpyHostToDevice), "upload inputs");
    }
    // Output layout per problem: [guard x 64][rows][guard x 64]
    std::vector<std::size_t> output_offsets(count);
    std::size_t output_floats = 0;
    for (int index = 0; index < count; ++index) {
        output_offsets[index] = output_floats + 64;
        output_floats += 128 + (c.problems[index].rows + 63) / 64 * 64;
    }
    std::vector<std::uint32_t> guard(output_floats, kGuard);
    const auto results = [&](auto&& compute) {
        Buffer output(output_floats * 4);
        cuda_check(cudaMemcpy(output.p, guard.data(), output_floats * 4, cudaMemcpyHostToDevice), "guard");
        compute(static_cast<float*>(output.p));
        cuda_check(cudaDeviceSynchronize(), "synchronize");
        std::vector<std::uint32_t> host(output_floats);
        cuda_check(cudaMemcpy(host.data(), output.p, output_floats * 4, cudaMemcpyDeviceToHost), "download");
        return host;
    };
    std::vector<Weight> views(count);
    std::vector<Tensor> inputs(count), outputs(count);
    const auto bind = [&](float* output) {
        for (int index = 0; index < count; ++index) {
            views[index]  = view(weight_buffer, offsets[index], c.format, c.problems[index].rows, c.k);
            inputs[index] = Tensor(static_cast<char*>(input_buffer.p) + c.problems[index].input * input_stride,
                                   DType::BF16, {c.k, 1});
            outputs[index] = Tensor(output + output_offsets[index], DType::FP32, {c.problems[index].rows, 1});
        }
    };
    // Canonical: public projection_fp32 (GGUF linear_dispatch), one problem at a time.
    const auto canonical = results([&](float* output) {
        bind(output);
        for (int index = 0; index < count; ++index) {
            ops::projection_fp32(inputs[index], views[index], outputs[index], nullptr);
        }
    });
    // Previous fast kernel (v2 off), one problem at a time.
    detail::set_gguf_gemv_v2_mode(detail::GemvV2Mode::Off);
    const auto previous = results([&](float* output) {
        bind(output);
        for (int index = 0; index < count; ++index) {
            require(detail::try_gguf_projection_fp32(inputs[index], views[index], outputs[index], nullptr),
                    "previous fast kernel declined");
        }
    });
    long long mismatches = 0;
    const auto compare = [&](const std::vector<std::uint32_t>& actual, std::string_view label) {
        long long bad = 0;
        for (std::size_t index = 0; index < output_floats; ++index) {
            if (actual[index] != canonical[index]) {
                if (verbose && bad < 4) {
                    std::cout << "  mismatch " << label << " at " << index << " canonical 0x" << std::hex
                              << canonical[index] << " got 0x" << actual[index] << std::dec << '\n';
                }
                ++bad;
            }
        }
        return bad;
    };
    mismatches += compare(previous, "previous");
    for (auto mode : {detail::GemvV2Mode::Fused, detail::GemvV2Mode::Plain}) {
        const std::string label = mode == detail::GemvV2Mode::Fused ? "fused" : "plain";
        // Grouped launch of all problems.
        const auto grouped = results([&](float* output) {
            bind(output);
            std::vector<detail::GgufGemvProblem> problems(count);
            for (int index = 0; index < count; ++index) { problems[index] = {&views[index], &inputs[index], &outputs[index]}; }
            require(detail::try_gguf_gemv_v2_grouped(problems, nullptr, mode), "v2 grouped declined " + c.id);
        });
        mismatches += compare(grouped, label + "-grouped");
        // One launch per problem.
        const auto single = results([&](float* output) {
            bind(output);
            for (int index = 0; index < count; ++index) {
                require(detail::try_gguf_gemv_v2(inputs[index], views[index], outputs[index], nullptr, mode),
                        "v2 single declined " + c.id);
            }
        });
        mismatches += compare(single, label + "-single");
        // Through the projection dispatch with the process-wide toggle.
        detail::set_gguf_gemv_v2_mode(mode);
        const auto dispatched = results([&](float* output) {
            bind(output);
            for (int index = 0; index < count; ++index) {
                require(detail::try_gguf_projection_fp32(inputs[index], views[index], outputs[index], nullptr),
                        "dispatch declined");
            }
        });
        detail::set_gguf_gemv_v2_mode(detail::GemvV2Mode::Off);
        mismatches += compare(dispatched, label + "-dispatch");
    }
    // Weights must be untouched.
    for (int index = 0; index < count; ++index) {
        std::vector<std::uint8_t> back(weights[index].size());
        cuda_check(cudaMemcpy(back.data(), static_cast<char*>(weight_buffer.p) + offsets[index], back.size(),
                              cudaMemcpyDeviceToHost), "download weights");
        require(back == weights[index], "weights modified");
    }
    std::cout << "{\"kind\":\"bitwise\",\"case\":\"" << c.id << "\",\"format\":\"" << name(c.format)
              << "\",\"K\":" << c.k << ",\"problems\":" << count << ",\"rows0\":" << c.problems[0].rows
              << ",\"source\":\"" << (encoded ? "gguf" : "synthetic") << "\",\"mismatches\":" << mismatches
              << "}" << std::endl;
    return mismatches;
}

std::vector<Case> synthetic_cases(QType format) {
    const int e = gguf_block_shape(format).elements;
    // Row counts are multiples of 8 so every matrix is a whole number of 16-byte chunks (the
    // v2 contract; all DeepSeek matrices satisfy it). declines() covers the other extents.
    std::vector<Case> cases = {
        {"tiny", format, e, {{8, 0}}},
        {"small", format, 2 * e, {{8, 0}}},
        {"cancel", format, 5 * e, {{32, 0}}, Blocks::Finite, Inputs::Cancellation},
        {"edge-scales", format, 5120, {{1024, 0}}, Blocks::Edge},
        {"raw-bytes", format, 5120, {{704, 0}}, Blocks::Raw},
        {"raw-inputs", format, 2304, {{296, 0}}, Blocks::Raw, Inputs::Raw},
        {"signed-zero", format, 2304, {{512, 0}}, Blocks::Finite, Inputs::SignedZero},
        {"ragged-grouped", format, 2304, {{1000, 0}, {8, 1}, {72, 2}}},
        {"many-small-grouped", format, 2 * e, {{8, 0}, {16, 1}, {8, 2}, {24, 3}, {8, 4}, {40, 5}}},
    };
    if (format == QType::GGUF_Q8_0) {
        cases.push_back({"attention-query-a", format, 5120, {{1280, 0}}});
        cases.push_back({"attention-kv", format, 5120, {{512, 0}}});
        cases.push_back({"query-a-kv-grouped", format, 5120, {{1280, 0}, {512, 0}}});
        return cases;
    }
    cases.push_back({"expert-gate", format, 5120, {{2304, 0}}});
    cases.push_back({"expert-down", format, 2304, {{5120, 0}}});
    cases.push_back({"expert-gate-up", format, 5120, {{2304, 0}, {2304, 0}}});
    cases.push_back({"experts-down-4", format, 2304, {{5120, 0}, {5120, 1}, {5120, 2}, {5120, 3}}});
    cases.push_back({"experts-gate-up-7", format, 5120,
                     {{2304, 0}, {2304, 0}, {2304, 0}, {2304, 0}, {2304, 0}, {2304, 0}, {2304, 0},
                      {2304, 0}, {2304, 0}, {2304, 0}, {2304, 0}, {2304, 0}, {2304, 0}, {2304, 0}}});
    if (format == QType::GGUF_Q5_K) {
        cases.push_back({"attention-query-b", format, 1280, {{32768, 0}}});
        cases.push_back({"attention-output-b", format, 8192, {{5120, 0}}});
        cases.push_back({"attention-output-a-8", format, 4096,
                         {{1024, 0}, {1024, 1}, {1024, 2}, {1024, 3}, {1024, 4}, {1024, 5}, {1024, 6}, {1024, 7}}});
        cases.push_back({"head-slice", format, 5120, {{20000, 0}}});
    }
    return cases;
}

// Negative cases: the v2 path must decline (return false, no launch) when it cannot serve.
void declines() {
    Buffer weights(1 << 20), inputs(1 << 16), outputs(1 << 16);
    const auto input  = Tensor(inputs.p, DType::BF16, {256, 1});
    auto output       = Tensor(outputs.p, DType::FP32, {16, 1});
    const auto mode   = detail::GemvV2Mode::Fused;
    auto weight       = view(weights, 0, QType::GGUF_IQ2_S, 16, 256);
    require(!detail::try_gguf_gemv_v2(input, weight, output, nullptr, mode), "IQ2_S must decline");
    for (const QType unserved : {QType::GGUF_IQ3_XXS, QType::GGUF_IQ3_S, QType::GGUF_Q6_K,
                                 QType::GGUF_MXFP4}) {
        weight = view(weights, 0, unserved, 16, 256);
        require(!detail::try_gguf_gemv_v2(input, weight, output, nullptr, mode) &&
                    !detail::gguf_gemv_v2_supports(unserved),
                "formats without a GEMV v2 decoder must decline");
    }
    weight = view(weights, 2, QType::GGUF_IQ2_XXS, 16, 256);
    require(!detail::try_gguf_gemv_v2(input, weight, output, nullptr, mode), "misaligned qdata must decline");
    weight = view(weights, 0, QType::GGUF_IQ2_XXS, 15, 256); // 15 * 66 bytes, not a multiple of 16
    auto short_output = Tensor(outputs.p, DType::FP32, {15, 1});
    require(!detail::try_gguf_gemv_v2(input, weight, short_output, nullptr, mode), "ragged extent must decline");
    weight = view(weights, 0, QType::GGUF_IQ2_XXS, 16, 256);
    require(!detail::try_gguf_gemv_v2(input, weight, output, nullptr, detail::GemvV2Mode::Off), "off must decline");
    const auto two_columns = Tensor(inputs.p, DType::BF16, {256, 2});
    auto two_outputs       = Tensor(outputs.p, DType::FP32, {16, 2});
    require(!detail::try_gguf_gemv_v2(two_columns, weight, two_outputs, nullptr, mode), "T=2 must decline");
    Buffer large(std::size_t(16) * (32768 / 256) * 66 + 256), large_input(32768 * 2);
    const auto wide_input = Tensor(large_input.p, DType::BF16, {32768, 1});
    weight                = view(large, 0, QType::GGUF_IQ2_XXS, 16, 32768);
    require(!detail::try_gguf_gemv_v2(wide_input, weight, output, nullptr, mode), "K=32768 must decline");
    std::cout << "{\"kind\":\"declines\",\"pass\":true}\n";
}

// ---- original GGUF bytes --------------------------------------------------------------
struct Original {
    std::string id;
    QType format;
    std::string file; // shard file name inside the model directory
    std::uint64_t offset;
    int rows;
    int k;
};

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path, std::uint64_t offset, std::size_t size) {
    require(size <= (std::size_t(64) << 20), "original read larger than 64 MiB");
    std::ifstream source(path, std::ios::binary);
    require(bool(source), "cannot open " + path.string());
    source.seekg(static_cast<std::streamoff>(offset));
    std::vector<std::uint8_t> bytes(size);
    require(bool(source.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(size))),
            "short read " + path.string());
    return bytes;
}

// DeepSeek-V4.1-Flash 2.00 bpw shards (header offsets of the tensor data, read-only).
std::vector<Original> default_originals() {
    const std::string s1 = "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf";
    const std::string s2 = "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00002-of-00004.gguf";
    const std::string s4 = "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00004-of-00004.gguf";
    const auto expert = [](QType format, std::uint64_t bank, int expert_id, int rows, int k) {
        return bank + std::uint64_t(expert_id) * matrix_bytes(format, rows, k);
    };
    return {
        {"L0-e7-gate-IQ1_M", QType::GGUF_IQ1_M, s1, expert(QType::GGUF_IQ1_M, 5772864, 7, 2304, 5120), 2304, 5120},
        {"L0-e7-up-IQ1_M", QType::GGUF_IQ1_M, s1, expert(QType::GGUF_IQ1_M, 1987581504, 7, 2304, 5120), 2304, 5120},
        {"L0-e7-down-IQ1_M", QType::GGUF_IQ1_M, s1, expert(QType::GGUF_IQ1_M, 996677184, 7, 5120, 2304), 5120, 2304},
        {"L10-e3-gate-IQ2_XXS", QType::GGUF_IQ2_XXS, s1, expert(QType::GGUF_IQ2_XXS, 30086796864ULL, 3, 2304, 5120), 2304, 5120},
        {"L10-e3-up-IQ2_XXS", QType::GGUF_IQ2_XXS, s1, expert(QType::GGUF_IQ2_XXS, 32422499904ULL, 3, 2304, 5120), 2304, 5120},
        {"L10-e3-down-IQ2_XXS", QType::GGUF_IQ2_XXS, s1, expert(QType::GGUF_IQ2_XXS, 31254648384ULL, 3, 5120, 2304), 5120, 2304},
        {"L17-e5-gate-IQ2_XS", QType::GGUF_IQ2_XS, s2, expert(QType::GGUF_IQ2_XS, 13412600544ULL, 5, 2304, 5120), 2304, 5120},
        {"L17-e5-up-IQ2_XS", QType::GGUF_IQ2_XS, s2, expert(QType::GGUF_IQ2_XS, 15712914144ULL, 5, 2304, 5120), 2304, 5120},
        {"L23-e5-down-IQ2_XS", QType::GGUF_IQ2_XS, s2, expert(QType::GGUF_IQ2_XS, 34752432864ULL, 5, 5120, 2304), 5120, 2304},
        {"L0-shared-gate-Q5_K", QType::GGUF_Q5_K, s4, 14917684096ULL, 2304, 5120},
        {"L0-shared-down-Q5_K", QType::GGUF_Q5_K, s4, 14925794176ULL, 5120, 2304},
        {"L0-query-b-rows4096-Q5_K", QType::GGUF_Q5_K, s4, 14884894080ULL, 4096, 1280},
        {"L0-output-b-rows512-Q5_K", QType::GGUF_Q5_K, s4, 14849095040ULL, 512, 8192},
        {"L0-output-a-group0-Q5_K", QType::GGUF_Q5_K, s4, 14826026368ULL, 1024, 4096},
        {"L0-query-a-Q8_0", QType::GGUF_Q8_0, s4, 14877930880ULL, 1280, 5120},
        {"L0-kv-Q8_0", QType::GGUF_Q8_0, s4, 14823241088ULL, 512, 5120},
    };
}

// ---- benchmark -----------------------------------------------------------------------
struct Event {
    cudaEvent_t value = nullptr;
    Event() { cuda_check(cudaEventCreate(&value), "event"); }
    ~Event() { cudaEventDestroy(value); }
};

void benchmark(QType format, int k, const std::vector<int>& rows, std::size_t pool_bytes, int iterations,
               const std::string& label) {
    std::size_t per = 0;
    std::vector<std::size_t> offsets;
    for (int r : rows) {
        offsets.push_back(per);
        per += round16(matrix_bytes(format, r, k));
    }
    const int copies = int(std::max<std::size_t>(1, pool_bytes / per));
    Buffer pool(per * copies), input(round16(std::size_t(k) * 2)), output(sizeof(float) * 160000);
    {
        std::vector<std::uint8_t> host(per);
        for (std::size_t index = 0; index < rows.size(); ++index) {
            const auto blocks = make_blocks(format, rows[index], k, 99 + unsigned(index), Blocks::Finite);
            std::memcpy(host.data() + offsets[index], blocks.data(), blocks.size());
        }
        for (int copy = 0; copy < copies; ++copy) {
            cuda_check(cudaMemcpy(static_cast<char*>(pool.p) + copy * per, host.data(), per, cudaMemcpyHostToDevice), "pool");
        }
        const auto x = make_inputs(k, 5, Inputs::Random);
        cuda_check(cudaMemcpy(input.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "input");
    }
    std::size_t bytes = 0;
    for (int r : rows) { bytes += matrix_bytes(format, r, k); }
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    std::vector<Weight> views(rows.size());
    std::vector<Tensor> inputs(rows.size()), outputs(rows.size());
    std::vector<detail::GgufGemvProblem> problems(rows.size());
    const auto bind = [&](int iteration) {
        const std::size_t base = std::size_t(iteration % copies) * per;
        std::size_t out = 0;
        for (std::size_t index = 0; index < rows.size(); ++index) {
            views[index]    = view(pool, base + offsets[index], format, rows[index], k);
            inputs[index]   = Tensor(input.p, DType::BF16, {k, 1});
            outputs[index]  = Tensor(static_cast<float*>(output.p) + out, DType::FP32, {rows[index], 1});
            problems[index] = {&views[index], &inputs[index], &outputs[index]};
            out += (rows[index] + 63) / 64 * 64;
        }
    };
    const auto time = [&](auto&& run) {
        for (int iteration = 0; iteration < 10; ++iteration) { run(iteration); }
        cuda_check(cudaStreamSynchronize(stream), "warmup");
        float best = 1e30F;
        for (int sample = 0; sample < 3; ++sample) {
            Event begin, end;
            cuda_check(cudaEventRecord(begin.value, stream), "record");
            for (int iteration = 0; iteration < iterations; ++iteration) { run(iteration + 17 * sample); }
            cuda_check(cudaEventRecord(end.value, stream), "record");
            cuda_check(cudaEventSynchronize(end.value), "sync");
            float ms = 0;
            cuda_check(cudaEventElapsedTime(&ms, begin.value, end.value), "elapsed");
            best = std::min(best, ms * 1000.0F / float(iterations));
        }
        return best;
    };
    const auto v2 = [&](detail::GemvV2Mode mode) {
        return time([&](int iteration) {
            bind(iteration);
            require(detail::try_gguf_gemv_v2_grouped(problems, stream, mode), "v2 declined in benchmark");
        });
    };
    const float fused = v2(detail::GemvV2Mode::Fused);
    const float plain = v2(detail::GemvV2Mode::Plain);
    const float canonical = time([&](int iteration) {
        bind(iteration);
        for (std::size_t index = 0; index < rows.size(); ++index) {
            ops::projection_fp32(inputs[index], views[index], outputs[index], stream);
        }
    });
    detail::set_gguf_gemv_v2_mode(detail::GemvV2Mode::Off);
    const float previous = time([&](int iteration) {
        bind(iteration);
        for (std::size_t index = 0; index < rows.size(); ++index) {
            require(detail::try_gguf_projection_fp32(inputs[index], views[index], outputs[index], stream), "previous");
        }
    });
    cudaStreamDestroy(stream);
    const auto rate = [&](float us) { return double(bytes) / (double(us) * 1e3); };
    std::cout << "{\"kind\":\"benchmark\",\"case\":\"" << label << "\",\"format\":\"" << name(format) << "\",\"K\":" << k
              << ",\"problems\":" << rows.size() << ",\"rows0\":" << rows[0] << ",\"bytes\":" << bytes
              << ",\"pool_copies\":" << copies << ",\"v2_fused_us\":" << fused << ",\"v2_fused_GBps\":" << rate(fused)
              << ",\"v2_plain_us\":" << plain << ",\"v2_plain_GBps\":" << rate(plain)
              << ",\"canonical_us\":" << canonical << ",\"canonical_GBps\":" << rate(canonical)
              << ",\"previous_fast_us\":" << previous << ",\"previous_fast_GBps\":" << rate(previous)
              << ",\"speedup_vs_canonical\":" << canonical / fused << "}" << std::endl;
}

void benchmarks(const std::vector<QType>& formats, std::size_t pool_bytes) {
    for (QType format : formats) {
        if (format == QType::GGUF_Q8_0) {
            benchmark(format, 5120, {1280}, pool_bytes, 200, "query-a");
            benchmark(format, 5120, {512}, pool_bytes, 200, "kv");
            continue;
        }
        if (format == QType::GGUF_Q5_K) {
            benchmark(format, 5120, {2304, 2304}, pool_bytes, 200, "shared-gate-up");
            benchmark(format, 2304, {5120}, pool_bytes, 200, "shared-down");
            benchmark(format, 1280, {32768}, pool_bytes, 100, "query-b");
            benchmark(format, 8192, {5120}, pool_bytes, 100, "output-b");
            benchmark(format, 4096, {1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024}, pool_bytes, 100, "output-a-8");
            benchmark(format, 5120, {129280}, std::size_t(1400) << 20, 10, "head");
            continue;
        }
        benchmark(format, 5120, {2304}, pool_bytes, 200, "expert-gate");
        benchmark(format, 5120, {2304, 2304}, pool_bytes, 200, "expert-gate-up");
        benchmark(format, 2304, {5120}, pool_bytes, 200, "expert-down");
        benchmark(format, 5120, {2304, 2304, 2304, 2304, 2304, 2304, 2304, 2304}, pool_bytes, 100, "4-experts-gate-up");
        benchmark(format, 2304, {5120, 5120, 5120, 5120}, pool_bytes, 100, "4-experts-down");
        benchmark(format, 5120, std::vector<int>(16, 2304), pool_bytes, 50, "8-experts-gate-up");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool host_only = false, measure = false, originals = false;
        int device = -1;
        std::size_t pool_mb = 512;
        std::vector<QType> formats;
        std::filesystem::path model_dir = "C:/AI/models/deepseek-v4.1/deepseek-v4.1-flash-IST-DAS-2.00bpw";
        for (int argument = 1; argument < argc; ++argument) {
            const std::string_view option = argv[argument];
            if (option == "--host-only") {
                host_only = true;
            } else if (option == "--benchmark") {
                measure = true;
            } else if (option == "--originals") {
                originals = true;
            } else if (option == "--model-dir" && argument + 1 < argc) {
                model_dir = argv[++argument];
            } else if (option == "--device" && argument + 1 < argc) {
                device = int(number(argv[++argument]));
            } else if (option == "--format" && argument + 1 < argc) {
                formats.push_back(parse_format(argv[++argument]));
            } else if (option == "--pool-mb" && argument + 1 < argc) {
                pool_mb = number(argv[++argument]);
            } else {
                throw std::invalid_argument("usage: [--host-only] [--device N] [--format F]... "
                                            "[--originals [--model-dir D]] [--benchmark [--pool-mb M]]");
            }
        }
        check_codebooks();
        if (host_only) { return 0; }
        if (cuda_unavailable()) {
            std::cout << "SKIP: no CUDA device\n";
            return 77;
        }
        if (device >= 0) { cuda_check(cudaSetDevice(device), "cudaSetDevice"); }
        int current = 0;
        cuda_check(cudaGetDevice(&current), "cudaGetDevice");
        cudaDeviceProp properties{};
        cuda_check(cudaGetDeviceProperties(&properties, current), "properties");
        std::cout << "{\"kind\":\"device\",\"ordinal\":" << current << ",\"name\":\"" << properties.name
                  << "\",\"sms\":" << properties.multiProcessorCount << "}\n";
        if (formats.empty()) {
            formats = {QType::GGUF_IQ1_M, QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XS, QType::GGUF_Q5_K, QType::GGUF_Q8_0};
        }
        long long mismatches = 0;
        if (measure) {
            benchmarks(formats, pool_mb << 20);
        } else {
            declines();
            unsigned seed = 1234;
            for (QType format : formats) {
                for (const auto& c : synthetic_cases(format)) { mismatches += run_case(c, nullptr, seed++, true); }
            }
            if (originals) {
                for (const auto& original : default_originals()) {
                    if (std::find(formats.begin(), formats.end(), original.format) == formats.end()) { continue; }
                    const auto path = model_dir / original.file;
                    std::vector<std::vector<std::uint8_t>> encoded = {
                        read_bytes(path, original.offset, matrix_bytes(original.format, original.rows, original.k))};
                    const Case c{original.id, original.format, original.k, {{original.rows, 0}}};
                    mismatches += run_case(c, &encoded, seed++, true);
                    const Case real_inputs{original.id + "-raw-inputs", original.format, original.k,
                                           {{original.rows, 0}}, Blocks::Finite, Inputs::Raw};
                    mismatches += run_case(real_inputs, &encoded, seed++, true);
                }
            }
        }
        std::cout << "{\"kind\":\"summary\",\"mismatches\":" << mismatches << "}\n";
        if (mismatches) {
            std::cerr << "FAIL: GEMV v2 is not bitwise equal to the canonical projection\n";
            return 1;
        }
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
