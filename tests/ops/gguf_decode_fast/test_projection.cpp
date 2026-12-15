#include "ops/gguf_decode_fast/oracle.h"
#include "ops/gguf_decode_fast/projection.h"
#include "infernix/ops/projection_fp32.h"
#include "ops/linear/gguf/gguf_dispatch.h"
#include "ops/linear/gguf/blocks_cpu.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::test;
namespace oracle = infernix::test::gguf_fast;

namespace {

enum class Pattern { Random, Sweep, Basis, Cancellation, Zero, Underflow };

struct Shape {
    int rows;
    int columns;
    int tokens;
    Pattern pattern = Pattern::Random;
    bool graph = false;
};

constexpr std::size_t kInputGuard = 8;
constexpr std::size_t kOutputGuard = 4;
constexpr std::uint32_t kSentinel = 0x7FC12345;

struct Case {
    std::string id;
    Shape shape;
};

std::vector<Case> cases(QType format) {
    std::vector<Case> result = {{"smoke-t1", {1, 256, 1}},
                                {"smoke-t2", {3, 512, 2, Pattern::Random, true}},
                                {"smoke-t3", {4, 768, 3}},
                                {"smoke-t4", {5, 768, 4, Pattern::Random, true}},
                                {"smoke-t5", {7, 512, 5, Pattern::Cancellation, true}},
                                {"smoke-t6", {3, 256, 6, Pattern::Random, true}},
                                {"seams-t17", {5, 768, 17, Pattern::Random, true}},
                                {"seams-ragged", {31, 1280, 3}},
                                {"seams-down", {17, 2304, 2, Pattern::Cancellation}},
                                {"seams-up", {7, 5120, 1}},
                                {"seams-long", {3, 16384, 1}},
                                {"sweep-scales", {512, 256, 1, Pattern::Sweep}},
                                {"seams-t256", {2, 256, 256, Pattern::Basis}},
                                {"seams-zero", {5, 512, 2, Pattern::Zero}},
                                {"seams-underflow", {5, 768, 2, Pattern::Underflow, true}},
                                {"grid-stride", {262145, 256, 1}}};
    for (int tokens = 1; tokens <= 6; ++tokens) {
        result.push_back(
            {"real-up-t" + std::to_string(tokens), {2304, 5120, tokens, Pattern::Random, true}});
        result.push_back(
            {"real-down-t" + std::to_string(tokens), {5120, 2304, tokens, Pattern::Random, true}});
    }
    if (format == QType::GGUF_IQ1_M || format == QType::GGUF_IQ2_S ||
        format == QType::GGUF_Q6_K) {
        result.push_back({"sweep-codebook",
                          {format == QType::GGUF_IQ1_M ? 2048 : 1024, 256, 1, Pattern::Sweep}});
    }
    if (format == QType::GGUF_MXFP4) {
        for (int tokens = 1; tokens <= 6; ++tokens) {
            for (int columns : {32, 96, 288}) {
                result.push_back(
                    {"narrow-k" + std::to_string(columns) + "-t" + std::to_string(tokens),
                     {5, columns, tokens, Pattern::Random, true}});
            }
        }
    }
    return result;
}

std::string_view name(QType format) {
    switch (format) {
    case QType::GGUF_IQ1_M: return "IQ1_M";
    case QType::GGUF_IQ2_XXS: return "IQ2_XXS";
    case QType::GGUF_IQ2_XS: return "IQ2_XS";
    case QType::GGUF_IQ2_S: return "IQ2_S";
    case QType::GGUF_IQ3_XXS: return "IQ3_XXS";
    case QType::GGUF_MXFP4: return "MXFP4";
    case QType::GGUF_Q5_K: return "Q5_K";
    case QType::GGUF_Q8_0: return "Q8_0";
    case QType::GGUF_Q6_K: return "Q6_K";
    case QType::GGUF_IQ3_S: return "IQ3_S";
    default: throw std::invalid_argument("unsupported test format");
    }
}

struct Event {
    cudaEvent_t value = nullptr;
    Event() { cuda_check(cudaEventCreate(&value), "create timing event"); }
    ~Event() { cudaEventDestroy(value); }
};

template <class Callback>
float timed(Callback callback, cudaStream_t stream) {
    Event begin;
    Event end;
    cuda_check(cudaEventRecord(begin.value, stream), "record start");
    for (int iteration = 0; iteration < 64; ++iteration) { callback(); }
    cuda_check(cudaEventRecord(end.value, stream), "record end");
    cuda_check(cudaEventSynchronize(end.value), "wait timing event");
    float elapsed = 0;
    cuda_check(cudaEventElapsedTime(&elapsed, begin.value, end.value), "elapsed time");
    return elapsed * 1000.0F / 64;
}

template <class Baseline, class Candidate>
void benchmark(QType format, Shape shape, Baseline baseline, Candidate candidate, cudaStream_t stream,
               int groups = 1) {
    for (int iteration = 0; iteration < 8; ++iteration) {
        baseline();
        candidate();
    }
    cuda_synchronize(stream);
    std::array<float, 7> old_times;
    std::array<float, 7> new_times;
    for (int sample = 0; sample < 7; ++sample) {
        if (sample % 2) {
            new_times[sample] = timed(candidate, stream);
            old_times[sample] = timed(baseline, stream);
        } else {
            old_times[sample] = timed(baseline, stream);
            new_times[sample] = timed(candidate, stream);
        }
    }
    std::sort(old_times.begin(), old_times.end());
    std::sort(new_times.begin(), new_times.end());
    const auto block = gguf_block_shape(format);
    const auto packed_bytes =
        std::uint64_t(shape.rows) * groups * (shape.columns / block.elements) * block.bytes;
    std::cout << "{\"kind\":\"benchmark\",\"format\":\"" << name(format)
              << "\",\"N\":" << shape.rows << ",\"K\":" << shape.columns
              << ",\"T\":" << (groups == 1 ? shape.tokens : 1);
    if (groups != 1) {
        std::cout << ",\"grouped\":true,\"groups\":" << groups
                  << ",\"baseline\":\"public_projection_fp32\""
                  << ",\"baseline_launches_per_iteration\":" << groups
                  << ",\"candidate_launches_per_iteration\":1";
    }
    std::cout << ",\"baseline_median_us\":" << old_times[3]
              << ",\"packed_weight_bytes\":" << packed_bytes
              << ",\"warm_reused_weights\":true,\"samples\":7,\"launches_per_sample\":64"
              << ",\"columns_share_decode\":"
              << (shape.tokens >= 2 && shape.tokens <= 6 ? "true" : "false")
              << ",\"candidate_median_us\":" << new_times[3]
              << ",\"baseline_min_us\":" << old_times.front()
              << ",\"baseline_max_us\":" << old_times.back()
              << ",\"candidate_min_us\":" << new_times.front()
              << ",\"candidate_max_us\":" << new_times.back()
              << ",\"candidate_over_baseline\":" << new_times[3] / old_times[3] << "}";
    std::cout << '\n';
}

std::vector<std::byte> blocks(QType format, Shape shape) {
    const auto layout = gguf_block_shape(format);
    const auto size = layout.bytes;
    std::vector<std::byte> result(std::size_t(shape.rows) * (shape.columns / layout.elements) * size);
    std::minstd_rand random(0xD541U + unsigned(format));
    for (auto& value : result) { value = std::byte(random() & 255); }
    constexpr std::array<unsigned, 16> edge_scales = {
        0, 0x8000, 1, 0x8001, 0x3FF, 0x83FF, 0x400, 0x8400,
        0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x3555, 0xB555, 0x2001, 0xA001};
    for (std::size_t index = 0; index < result.size() / size; ++index) {
        auto block = std::span(result).subspan(index * size, size);
        const unsigned delta = shape.pattern == Pattern::Sweep ? edge_scales[index % 16]
                                                               : 0x2000U | (random() & 0x83FFU);
        if (format == QType::GGUF_MXFP4) {
            constexpr std::array<unsigned, 12> exponents = {0, 1, 2, 3, 100, 126, 127, 128, 129, 160, 200, 220};
            block[0] = std::byte(shape.pattern == Pattern::Sweep ? exponents[index % exponents.size()]
                                                               : 110 + random() % 22);
            if (shape.pattern == Pattern::Sweep) {
                for (int pair = 0; pair < 16; ++pair) {
                    block[1 + pair] = std::byte(((index + pair) & 15) |
                                               (((index / 16 + pair) & 15) << 4));
                }
            }
            continue;
        }
        if (format == QType::GGUF_IQ1_M) {
            if (shape.pattern == Pattern::Sweep) {
                for (int part = 0; part < 4; ++part) {
                    unsigned local = 0;
                    for (int subblock = 0; subblock < 4; ++subblock) {
                        local |= unsigned((index + 4 * part + subblock) & 7) << (3 * subblock);
                    }
                    oracle::store_word(block, 48 + 2 * part, local);
                }
                for (int octet = 0; octet < 32; ++octet) {
                    const unsigned grid = unsigned((index + 31 * octet) & 2047);
                    block[octet] = std::byte(grid & 255);
                    const unsigned shift = 4 * (octet % 2);
                    const unsigned previous = oracle::byte(block, 32 + octet / 2);
                    const unsigned high = (grid >> 8) | (unsigned((index / 8 + octet) & 1) << 3);
                    block[32 + octet / 2] = std::byte((previous & ~(15U << shift)) | (high << shift));
                }
            }
            for (int part = 0; part < 4; ++part) {
                const unsigned previous = oracle::word(block, 48 + 2 * part);
                oracle::store_word(block, 48 + 2 * part,
                                   (previous & 4095) | (((delta >> (4 * part)) & 15) << 12));
            }
            continue;
        }
        if (format == QType::GGUF_Q6_K) {
            oracle::store_word(block, 208, delta);
            if (shape.pattern == Pattern::Sweep) {
                for (int field = 0; field < 192; ++field) {
                    block[field] = std::byte((index + 37 * field) & 255);
                }
                for (int group = 0; group < 16; ++group) {
                    block[192 + group] = std::byte((16 * index + group) & 255);
                }
            }
            continue;
        }
        oracle::store_word(block, 0, delta);
        if (format == QType::GGUF_IQ3_S) {
            if (shape.pattern == Pattern::Sweep) {
                for (int group = 0; group < 8; ++group) {
                    unsigned high = 0;
                    for (int octet = 0; octet < 4; ++octet) {
                        for (int second = 0; second < 2; ++second) {
                            const unsigned grid =
                                unsigned((index + 17 * octet + 31 * group + 257 * second) & 511);
                            block[2 + 8 * group + 2 * octet + second] = std::byte(grid & 255);
                            high |= (grid >> 8) << (2 * octet + second);
                        }
                        block[74 + 4 * group + octet] = std::byte((index + 37 * octet + group) & 255);
                    }
                    block[66 + group] = std::byte(high);
                }
                for (int pair = 0; pair < 4; ++pair) {
                    block[106 + pair] = std::byte(((index + 2 * pair) & 15) |
                                                  (((index / 16 + 2 * pair + 1) & 15) << 4));
                }
            }
            continue;
        }
        if (format == QType::GGUF_Q8_0) {
            if (shape.pattern == Pattern::Sweep) {
                for (int column = 0; column < 32; ++column) {
                    block[2 + column] = std::byte((index + 37 * column) & 255);
                }
            }
            continue;
        }
        if (format == QType::GGUF_Q5_K) {
            oracle::store_word(block, 2, shape.pattern == Pattern::Sweep
                ? edge_scales[(index + 5) % 16] : 0x2000U | (random() & 0x83FFU));
            if (shape.pattern == Pattern::Sweep) {
                for (int field = 4; field < 176; ++field) {
                    block[field] = std::byte((index + 37 * field) & 255);
                }
            }
            continue;
        }
        if (shape.pattern != Pattern::Sweep) { continue; }
        for (int group = 0; group < 8; ++group) {
            unsigned metadata = unsigned((index + group) & 15) << 28;
            for (int octet = 0; octet < 4; ++octet) {
                const unsigned signs = unsigned((index / 4 + 7 * octet + group) & 127);
                if (format == QType::GGUF_IQ2_XS) {
                    const unsigned grid = unsigned((index + 17 * octet + 31 * group) & 511);
                    oracle::store_word(block, 2 + 8 * group + 2 * octet, grid | (signs << 9));
                } else if (format == QType::GGUF_IQ2_S) {
                    const unsigned grid = unsigned((index + 17 * octet + 31 * group) & 1023);
                    block[2 + 4 * group + octet] = std::byte(grid & 255);
                    block[34 + 4 * group + octet] = std::byte((index + 37 * octet + group) & 255);
                    const unsigned previous = oracle::byte(block, 66 + group);
                    block[66 + group] = std::byte((previous & ~(3U << (2 * octet))) |
                                                  ((grid >> 8) << (2 * octet)));
                } else if (format == QType::GGUF_IQ2_XXS) {
                    block[2 + 8 * group + octet] = std::byte((index + 17 * octet + group) & 255);
                    metadata |= signs << (7 * octet);
                } else {
                    block[2 + 8 * group + 2 * octet] = std::byte((index + 17 * octet + group) & 255);
                    block[3 + 8 * group + 2 * octet] = std::byte((index + 31 * octet + group) & 255);
                    metadata |= signs << (7 * octet);
                }
            }
            if (format == QType::GGUF_IQ2_XS || format == QType::GGUF_IQ2_S) {
                block[(format == QType::GGUF_IQ2_XS ? 66 : 74) + group] = std::byte(((index + group) & 15) |
                                               (((index / 16 + group) & 15) << 4));
            } else {
                const auto offset = format == QType::GGUF_IQ2_XXS ? 6 + 8 * group : 66 + 4 * group;
                oracle::store_word(block, offset, metadata);
                oracle::store_word(block, offset + 2, metadata >> 16);
            }
        }
    }
    return result;
}

std::vector<std::uint16_t> activations(Shape shape) {
    std::vector<std::uint16_t> result(std::size_t(shape.columns) * shape.tokens);
    std::minstd_rand random(0x314159U);
    for (std::size_t index = 0; index < result.size(); ++index) {
        switch (shape.pattern) {
        case Pattern::Basis:
            result[index] = index % shape.columns == (index / shape.columns) % shape.columns
                                ? 0x3F80 : 0;
            break;
        case Pattern::Cancellation: result[index] = index % 2 ? 0xBF81 : 0x3F80; break;
        case Pattern::Zero: result[index] = index % 2 ? 0x8000 : 0; break;
        case Pattern::Underflow:
            result[index] = std::uint16_t((random() & 0x807F) | ((index % 3) ? 0x80 : 0));
            break;
        default:
            result[index] = std::uint16_t((random() & 0x807F) | ((119 + random() % 12) << 7));
            break;
        }
    }
    return result;
}

Weight view(const DeviceBuffer& packed, std::size_t prefix, QType format, Shape shape) {
    Weight weight;
    weight.payload = packed.p;
    weight.payload_bytes = packed.bytes;
    weight.qdata = static_cast<const std::byte*>(packed.p) + prefix;
    weight.qtype = format;
    weight.layout = QuantLayout::GgufBlocks;
    weight.n = shape.rows;
    weight.k = shape.columns;
    weight.ndim = 2;
    weight.shape[0] = weight.padded_shape[0] = shape.rows;
    weight.shape[1] = weight.padded_shape[1] = shape.columns;
    return weight;
}

std::vector<float> read_output(const DeviceBuffer& device, std::size_t count) {
    const auto storage = from_device<float>(device, count + 2 * kOutputGuard);
    for (std::size_t index = 0; index < kOutputGuard; ++index) {
        oracle::require(std::bit_cast<std::uint32_t>(storage[index]) == kSentinel &&
                            std::bit_cast<std::uint32_t>(storage[kOutputGuard + count + index]) ==
                                kSentinel, "output guard was overwritten");
    }
    return {storage.begin() + kOutputGuard, storage.begin() + kOutputGuard + count};
}

struct Stream {
    cudaStream_t value = nullptr;
    Stream() { cuda_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create stream"); }
    ~Stream() { cudaStreamDestroy(value); }
};

struct Graph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    ~Graph() {
        if (executable) { cudaGraphExecDestroy(executable); }
        if (graph) { cudaGraphDestroy(graph); }
    }
};

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid view was accepted by the candidate");
}

void invalid_views(Tensor input, Weight weight, Tensor output, cudaStream_t stream, int groups = 1) {
    const auto invoke = [&](const Tensor& source, const Weight& packed, Tensor target) {
        oracle::require(groups == 1
                            ? ops::detail::try_gguf_projection_fp32(source, packed, target, stream)
                            : ops::detail::try_gguf_grouped_projection_fp32(source, packed, target,
                                                                           groups, stream),
                        "supported format was declined");
    };
    auto bad_weight = weight;
    bad_weight.payload_bytes = std::size_t(weight.n) * (weight.k / gguf_block_shape(weight.qtype).elements) *
                               gguf_block_shape(weight.qtype).bytes - 1;
    rejects([&] { invoke(input, bad_weight, output); });
    bad_weight = weight;
    bad_weight.qdata = static_cast<const std::byte*>(weight.payload) + weight.payload_bytes;
    rejects([&] { invoke(input, bad_weight, output); });
    bad_weight = weight;
    bad_weight.qdata = static_cast<const std::byte*>(weight.qdata) + 1;
    rejects([&] { invoke(input, bad_weight, output); });
    if (weight.qtype == QType::GGUF_Q5_K) {
        bad_weight = weight;
        bad_weight.qdata = static_cast<const std::byte*>(weight.qdata) + 2;
        rejects([&] { invoke(input, bad_weight, output); });
    }
    bad_weight = weight;
    bad_weight.k -= 1;
    rejects([&] { invoke(input, bad_weight, output); });
    bad_weight = weight;
    bad_weight.n = 0;
    rejects([&] { invoke(input, bad_weight, output); });
    bad_weight = weight;
    bad_weight.scales = weight.qdata;
    rejects([&] { invoke(input, bad_weight, output); });
    bad_weight = weight;
    bad_weight.qhigh = weight.qdata;
    rejects([&] { invoke(input, bad_weight, output); });
    bad_weight = weight;
    bad_weight.layout = QuantLayout::RowSplit;
    rejects([&] { invoke(input, bad_weight, output); });
    bad_weight = weight;
    bad_weight.payload = nullptr;
    rejects([&] { invoke(input, bad_weight, output); });
    auto bad_input = input;
    bad_input.dtype = DType::FP32;
    rejects([&] { invoke(bad_input, weight, output); });
    bad_input = input;
    bad_input.ne[1] = 0;
    rejects([&] { invoke(bad_input, weight, output); });
    bad_input = input;
    bad_input.ne[2] = 2;
    rejects([&] { invoke(bad_input, weight, output); });
    bad_input = input;
    bad_input.nb[0] = 4;
    rejects([&] { invoke(bad_input, weight, output); });
    bad_input = input;
    bad_input.data = static_cast<std::byte*>(input.data) + 2;
    rejects([&] { invoke(bad_input, weight, output); });
    auto bad_output = output;
    bad_output.dtype = DType::BF16;
    rejects([&] { invoke(input, weight, bad_output); });
    bad_output = output;
    bad_output.data = input.data;
    rejects([&] { invoke(input, weight, bad_output); });
    bad_output = output;
    bad_output.ne[0] += 1;
    rejects([&] { invoke(input, weight, bad_output); });
    bad_output = output;
    bad_output.data = nullptr;
    rejects([&] { invoke(input, weight, bad_output); });
    if (groups != 1) {
        rejects([&] {
            (void)ops::detail::try_gguf_grouped_projection_fp32(input, weight, output, 7, stream);
        });
        bad_weight = weight;
        bad_weight.n /= groups;
        rejects([&] { invoke(input, bad_weight, output); });
        bad_weight = weight;
        bad_weight.payload_bytes = std::numeric_limits<std::uint64_t>::max();
        rejects([&] { invoke(input, bad_weight, output); });
        bad_input = input;
        bad_input.data = const_cast<std::byte*>(static_cast<const std::byte*>(weight.qdata)) +
                         (weight.payload_bytes / 2 / 16) * 16;
        rejects([&] { invoke(bad_input, weight, output); });
        bad_output = output;
        bad_output.data = bad_input.data;
        rejects([&] { invoke(input, weight, bad_output); });
        bad_output = output;
        bad_output.nb[1] += 16;
        rejects([&] { invoke(input, weight, bad_output); });
        bad_input = input;
        bad_input.ne[1] -= 1;
        rejects([&] { invoke(bad_input, weight, output); });
    }
}

std::vector<float> run_case(QType format, Shape shape, const std::vector<std::byte>& encoded,
                             bool original, bool measure, int groups = 1) {
    const auto original_copy = encoded;
    const auto prefix = shape.pattern == Pattern::Sweep ? (format == QType::GGUF_Q5_K ? 20U : 18U) : 16U;
    std::vector<std::byte> packed(prefix + encoded.size() + 16, std::byte{0xA5});
    std::copy(encoded.begin(), encoded.end(), packed.begin() + prefix);
    auto represented = activations(shape);
    std::vector<std::uint16_t> guarded_input(represented.size() + 2 * kInputGuard, 0x1234);
    std::copy(represented.begin(), represented.end(), guarded_input.begin() + kInputGuard);
    const auto count = std::size_t(shape.rows) * shape.tokens;
    const std::vector<float> initial_output(count + 2 * kOutputGuard, std::bit_cast<float>(kSentinel));
    auto device_packed = to_device(packed);
    auto device_input = to_device(guarded_input);
    auto device_fast = to_device(initial_output);
    auto device_baseline = to_device(initial_output);
    auto device_public = to_device(initial_output);
    auto weight = view(device_packed, prefix, format, shape);
    weight.n *= groups;
    Tensor input(static_cast<std::uint16_t*>(device_input.p) + kInputGuard,
                 DType::BF16, {shape.columns, shape.tokens});
    Tensor fast(static_cast<float*>(device_fast.p) + kOutputGuard,
                DType::FP32, {shape.rows, shape.tokens});
    Tensor baseline(static_cast<float*>(device_baseline.p) + kOutputGuard,
                    DType::FP32, {shape.rows, shape.tokens});
    Tensor public_out(static_cast<float*>(device_public.p) + kOutputGuard,
                      DType::FP32, {shape.rows, shape.tokens});
    Stream stream;
    const auto candidate = [&] {
        oracle::require(groups == 1
                            ? ops::detail::try_gguf_projection_fp32(input, weight, fast, stream.value)
                            : ops::detail::try_gguf_grouped_projection_fp32(input, weight, fast,
                                                                           groups, stream.value),
                        "supported format was declined");
    };
    const auto group_bytes = encoded.size() / groups;
    const auto independent_route = [&](bool public_api) {
        for (int group = 0; group < groups; ++group) {
            auto selected_weight = weight;
            selected_weight.n = shape.rows;
            selected_weight.qdata = static_cast<const std::byte*>(weight.qdata) + group * group_bytes;
            Tensor column(static_cast<std::uint16_t*>(input.data) + std::size_t(group) * shape.columns,
                          DType::BF16, {shape.columns, 1});
            Tensor target(static_cast<float*>(public_api ? public_out.data : baseline.data) +
                              std::size_t(group) * shape.rows,
                          DType::FP32, {shape.rows, 1});
            if (public_api) { ops::projection_fp32(column, selected_weight, target, stream.value); }
            else { ops::gguf::linear_dispatch(column, selected_weight, target, stream.value); }
        }
    };
    const auto old_route = [&] {
        if (groups != 1) { independent_route(false); }
        else { ops::gguf::linear_dispatch(input, weight, baseline, stream.value); }
    };
    const auto public_route = [&] {
        if (groups != 1) { independent_route(true); }
        else { ops::projection_fp32(input, weight, public_out, stream.value); }
    };
    const auto reference = [&] {
        if (groups == 1) {
            return oracle::projection_oracle(format, encoded, shape.rows, shape.columns,
                                               represented, shape.tokens);
        }
        std::vector<oracle::Dot> result;
        for (int group = 0; group < groups; ++group) {
            const auto dots = oracle::projection_oracle(
                format, std::span(encoded).subspan(group * group_bytes, group_bytes),
                shape.rows, shape.columns,
                std::span(represented).subspan(std::size_t(group) * shape.columns, shape.columns), 1);
            result.insert(result.end(), dots.begin(), dots.end());
        }
        return result;
    };
    candidate();
    old_route();
    public_route();
    cuda_synchronize(stream.value);
    const bool underflow = shape.pattern == Pattern::Underflow || format == QType::GGUF_MXFP4;
    auto expected = reference();
    const auto actual = read_output(device_fast, count);
    double worst = oracle::verify_fp64(actual, expected, shape.columns, underflow);
    const auto old_actual = read_output(device_baseline, count);
    const auto public_actual = read_output(device_public, count);
    worst = std::max(worst, oracle::verify_fp64(old_actual, expected, shape.columns, underflow));
    worst = std::max(worst, oracle::verify_fp64(public_actual, expected, shape.columns, underflow));
    oracle::verify_bits(actual, old_actual);
    oracle::verify_bits(actual, public_actual);
    if (groups == 1) {
        // FP32-input entry: the exactly widened activations reproduce the BF16 results bitwise,
        // and equal linear_dispatch's FP32-input path (the DSpark drafter's projections).
        std::vector<float> widened(represented.size());
        for (std::size_t index = 0; index < widened.size(); ++index) {
            widened[index] = std::bit_cast<float>(std::uint32_t(represented[index]) << 16);
        }
        auto device_widened = to_device(widened);
        auto device_float = to_device(initial_output);
        auto device_float_baseline = to_device(initial_output);
        Tensor float_input(static_cast<float*>(device_widened.p), DType::FP32,
                           {shape.columns, shape.tokens});
        Tensor float_fast(static_cast<float*>(device_float.p) + kOutputGuard, DType::FP32,
                          {shape.rows, shape.tokens});
        Tensor float_baseline(static_cast<float*>(device_float_baseline.p) + kOutputGuard,
                              DType::FP32, {shape.rows, shape.tokens});
        oracle::require(ops::detail::try_gguf_projection_fp32_float_input(
                            float_input, weight, float_fast, stream.value),
                        "FP32-input projection was declined");
        ops::gguf::linear_dispatch(float_input, weight, float_baseline, stream.value);
        cuda_synchronize(stream.value);
        oracle::verify_bits(read_output(device_float, count), actual);
        oracle::verify_bits(read_output(device_float_baseline, count), actual);
    }
    if (shape.tokens > 1 && groups == 1) {
        const std::vector<float> single_initial(shape.rows + 2 * kOutputGuard,
                                                std::bit_cast<float>(kSentinel));
        auto device_single = to_device(single_initial);
        Tensor single_out(static_cast<float*>(device_single.p) + kOutputGuard,
                          DType::FP32, {shape.rows, 1});
        for (int token = 0; token < shape.tokens; ++token) {
            Tensor column(static_cast<std::uint16_t*>(input.data) + std::size_t(token) * shape.columns,
                          DType::BF16, {shape.columns, 1});
            oracle::require(ops::detail::try_gguf_projection_fp32(column, weight, single_out, stream.value),
                            "single column was declined");
            cuda_synchronize(stream.value);
            oracle::verify_bits(read_output(device_single, shape.rows),
                                std::span(actual).subspan(std::size_t(token) * shape.rows, shape.rows));
            ops::projection_fp32(column, weight, single_out, stream.value);
            cuda_synchronize(stream.value);
            oracle::verify_bits(read_output(device_single, shape.rows),
                                std::span(actual).subspan(std::size_t(token) * shape.rows, shape.rows));
        }
    }
    if (shape.graph) {
        Graph capture;
        cuda_check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal), "begin capture");
        candidate();
        if (groups == 1) { public_route(); }
        cuda_check(cudaStreamEndCapture(stream.value, &capture.graph), "end capture");
        if (groups != 1) {
            std::size_t nodes = 0;
            cuda_check(cudaGraphGetNodes(capture.graph, nullptr, &nodes), "count grouped graph nodes");
            oracle::require(nodes == 1, "grouped candidate must capture exactly one kernel");
            cudaGraphNode_t node = nullptr;
            cuda_check(cudaGraphGetNodes(capture.graph, &node, &nodes), "get grouped graph node");
            cudaGraphNodeType type;
            cuda_check(cudaGraphNodeGetType(node, &type), "get grouped graph node type");
            oracle::require(type == cudaGraphNodeTypeKernel, "grouped graph node must be a kernel");
        }
        cuda_check(cudaGraphInstantiate(&capture.executable, capture.graph, nullptr, nullptr, 0),
                   "instantiate graph");
        for (int replay = 0; replay < 3; ++replay) {
            if (replay == 1) {
                for (auto& value : represented) { value ^= 0x8000; }
                std::copy(represented.begin(), represented.end(), guarded_input.begin() + kInputGuard);
                cuda_check(cudaMemcpyAsync(device_input.p, guarded_input.data(),
                                           guarded_input.size() * sizeof(std::uint16_t),
                                           cudaMemcpyHostToDevice, stream.value), "update graph input");
                expected = reference();
            }
            cuda_check(cudaGraphLaunch(capture.executable, stream.value), "replay graph");
            if (groups != 1) { public_route(); }
            old_route();
            cuda_synchronize(stream.value);
            const auto replayed = read_output(device_fast, count);
            const auto replay_baseline = read_output(device_baseline, count);
            const auto replay_public = read_output(device_public, count);
            worst = std::max(worst, oracle::verify_fp64(replayed, expected, shape.columns, underflow));
            worst = std::max(worst, oracle::verify_fp64(replay_baseline, expected, shape.columns, underflow));
            worst = std::max(worst, oracle::verify_fp64(replay_public, expected, shape.columns, underflow));
            oracle::verify_bits(replayed, replay_baseline);
            oracle::verify_bits(replayed, replay_public);
        }
    }
    if ((shape.rows == 5 && shape.columns == 768) || groups != 1) {
        invalid_views(input, weight, fast, stream.value, groups);
    }
    if (measure) {
        if (groups != 1) { benchmark(format, shape, public_route, candidate, stream.value, groups); }
        else { benchmark(format, shape, old_route, candidate, stream.value); }
    }
    cuda_synchronize(stream.value);
    if (groups != 1) {
        oracle::verify_bits(read_output(device_fast, count), read_output(device_baseline, count));
        oracle::verify_bits(read_output(device_fast, count), read_output(device_public, count));
    }
    oracle::require(from_device<std::byte>(device_packed, packed.size()) == packed,
                    "original bytes or weight guards changed");
    oracle::require(from_device<std::uint16_t>(device_input, guarded_input.size()) == guarded_input,
                    "input or input guards changed");
    oracle::require(encoded == original_copy, "host original bytes changed");
    std::cout << "{\"kind\":\"conformance\",\"source\":\"" << (original ? "originalbytes" : "synthetic")
              << "\",\"format\":\"" << name(format) << "\",\"N\":" << shape.rows
              << ",\"K\":" << shape.columns << ",\"T\":" << (groups == 1 ? shape.tokens : 1);
    if (groups != 1) { std::cout << ",\"grouped\":true,\"groups\":" << groups; }
    std::cout
              << ",\"pattern\":" << int(shape.pattern) << ",\"graph\":" << shape.graph
              << ",\"worst_fp64_bound_ratio\":" << worst << ",\"bitwise_baseline\":true}";
    std::cout << '\n';
    return actual;
}

std::uint64_t number(std::string_view text) {
    std::uint64_t result = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result);
    oracle::require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size(),
                    "expected an unsigned decimal integer");
    return result;
}

void host_checks(std::span<const QType> formats) {
    Weight grouped_weight;
    grouped_weight.qtype = QType::GGUF_Q5_K;
    grouped_weight.layout = QuantLayout::GgufBlocks;
    grouped_weight.n = 8192;
    grouped_weight.k = 4096;
    grouped_weight.payload = reinterpret_cast<void*>(std::uintptr_t(0x100000));
    grouped_weight.qdata = grouped_weight.payload;
    grouped_weight.payload_bytes = std::uint64_t(8192) * 16 * gguf_block_shape(QType::GGUF_Q5_K).bytes;
    Tensor grouped_input(reinterpret_cast<void*>(std::uintptr_t(0x10000000)), DType::BF16, {4096, 8});
    Tensor grouped_output(reinterpret_cast<void*>(std::uintptr_t(0x20000000)), DType::FP32, {1024, 8});
    invalid_views(grouped_input, grouped_weight, grouped_output, nullptr, 8);
    for (unsigned sign_index = 0; sign_index < 128; ++sign_index) {
        const unsigned signs = sign_index | ((std::popcount(sign_index) & 1U) << 7);
        oracle::require(signs == ksigns_iq2xs[sign_index], "IQ sign parity table mismatch");
    }
    for (const auto format : formats) {
        const auto layout = gguf_block_shape(format);
        const Shape sweep{format == QType::GGUF_IQ1_M ? 2048 : 1024, 256, 1, Pattern::Sweep};
        const auto encoded = blocks(format, sweep);
        std::vector<float> baseline(std::size_t(sweep.rows) * sweep.columns);
        ops::gguf::decode_blocks(format, encoded, baseline);
        for (std::size_t offset = 0; offset < encoded.size(); offset += layout.bytes) {
            const auto block = std::span(encoded).subspan(offset, layout.bytes);
            for (unsigned column = 0; column < layout.elements; ++column) {
                const float decoded = oracle::represented_weight(format, block, column);
                oracle::require(std::isfinite(decoded),
                                "synthetic sweep generated a nonfinite weight");
                const auto index = (offset / layout.bytes) * layout.elements + column;
                oracle::require(std::bit_cast<std::uint32_t>(decoded) ==
                                    std::bit_cast<std::uint32_t>(baseline[index]),
                                "independent wire oracle/CPU scalar decode mismatch");
            }
        }
        for (int tokens = 1; tokens <= 6; ++tokens) {
            const Shape shape{3, int(2 * layout.elements), tokens, Pattern::Basis};
            const auto weights = blocks(format, shape);
            std::vector<std::uint16_t> input(std::size_t(shape.columns) * tokens, 0);
            const std::array<int, 6> positions = {
                0, int(layout.elements - 1), int(layout.elements),
                int(2 * layout.elements - 1), int(layout.elements + 1), 15};
            for (int token = 0; token < tokens; ++token) {
                input[std::size_t(token) * shape.columns + positions[token]] = 0x3F80;
            }
            const auto dots = oracle::projection_oracle(format, weights, shape.rows, shape.columns,
                                                         input, tokens);
            for (int row = 0; row < shape.rows; ++row) {
                for (int token = 0; token < tokens; ++token) {
                    const auto block_index = row * 2 + positions[token] / layout.elements;
                    const auto block = std::span(weights).subspan(block_index * layout.bytes, layout.bytes);
                    const double expected = oracle::represented_weight(format, block,
                                                                         positions[token] % layout.elements);
                    const auto& dot = dots[std::size_t(token) * shape.rows + row];
                    oracle::require(dot.value == expected && dot.magnitude == std::abs(expected),
                                    "FP64 basis/token indexing mismatch");
                }
            }
        }
    }
    std::array<std::byte, 56> iq1{};
    constexpr std::array<unsigned, 8> half_edges = {0, 0x8000, 1, 0x8001, 0x3FF, 0x400, 0x3C00, 0xFBFF};
    for (unsigned bits : half_edges) {
        for (unsigned local = 0; local < 8; ++local) {
            for (int part = 0; part < 4; ++part) {
                oracle::store_word(iq1, 48 + 2 * part,
                    local * 585U | (((bits >> (4 * part)) & 15) << 12));
            }
            for (unsigned shift : {0U, 8U}) {
                std::fill(iq1.begin() + 32, iq1.begin() + 48, std::byte(shift * 17));
                const float expected = float(oracle::half_value(bits) * (2 * local + 1) *
                                              (shift ? -1.125 : -0.875));
                for (int column = 0; column < 256; ++column) {
                    oracle::require(oracle::represented_weight(QType::GGUF_IQ1_M, iq1, column) == expected,
                                    "IQ1_M split scale/local scale/shift mismatch");
                }
            }
        }
    }
    std::array<std::byte, 34> q8{};
    for (const unsigned bits : half_edges) {
        oracle::store_word(q8, 0, bits);
        for (unsigned packed = 0; packed < 256; ++packed) {
            std::fill(q8.begin() + 2, q8.end(), std::byte(packed));
            const int code = packed < 128 ? static_cast<int>(packed) : static_cast<int>(packed) - 256;
            const auto expected = static_cast<float>(oracle::half_value(bits) * code);
            for (int column = 0; column < 32; ++column) {
                const auto actual = oracle::represented_weight(QType::GGUF_Q8_0, q8, column);
                oracle::require(std::bit_cast<std::uint32_t>(actual) ==
                                    std::bit_cast<std::uint32_t>(expected),
                                "Q8_0 signed code and half-scale edge mismatch");
            }
        }
    }
    std::array<std::byte, 176> q5{};
    oracle::store_word(q5, 0, 0x3C00);
    oracle::store_word(q5, 2, 0x4000);
    std::fill(q5.begin() + 16, q5.begin() + 48, std::byte{0x55});
    std::fill(q5.begin() + 48, q5.end(), std::byte{0x1F});
    for (unsigned pattern = 0; pattern < 64; ++pattern) {
        std::array<unsigned, 8> scales;
        std::array<unsigned, 8> minima;
        for (int group = 0; group < 8; ++group) {
            scales[group] = (pattern + 7 * group) & 63;
            minima[group] = (63 - pattern + 11 * group) & 63;
        }
        for (int group = 0; group < 4; ++group) {
            q5[4 + group] = std::byte(scales[group] | ((scales[group + 4] >> 4) << 6));
            q5[8 + group] = std::byte(minima[group] | ((minima[group + 4] >> 4) << 6));
            q5[12 + group] = std::byte((scales[group + 4] & 15) | ((minima[group + 4] & 15) << 4));
        }
        for (int column = 0; column < 256; ++column) {
            const int group = column / 32;
            const int code = group % 2 ? 1 : 31;
            const float expected = float(int(scales[group]) * code - 2 * int(minima[group]));
            oracle::require(oracle::represented_weight(QType::GGUF_Q5_K, q5, column) == expected,
                            "Q5_K six-bit scale/minimum/high-plane mismatch");
        }
    }
    // Q6_K: every int8 scale with every 6-bit code (FP16 d = 1), placed in each quarter.
    std::array<std::byte, 210> q6{};
    oracle::store_word(q6, 208, 0x3C00);
    for (unsigned packed_scale = 0; packed_scale < 256; ++packed_scale) {
        std::fill(q6.begin() + 192, q6.begin() + 208, std::byte(packed_scale));
        const int scale = packed_scale < 128 ? int(packed_scale) : int(packed_scale) - 256;
        for (unsigned code = 0; code < 64; ++code) {
            std::fill(q6.begin(), q6.begin() + 128, std::byte((code & 15) * 17));
            std::fill(q6.begin() + 128, q6.begin() + 192, std::byte((code >> 4) * 0x55));
            const float expected = float(scale * (int(code) - 32));
            std::array<float, 256> decoded;
            ops::gguf::decode_blocks(QType::GGUF_Q6_K, q6, decoded);
            for (int column = 0; column < 256; ++column) {
                oracle::require(oracle::represented_weight(QType::GGUF_Q6_K, q6, column) == expected &&
                                    std::bit_cast<std::uint32_t>(decoded[column]) ==
                                        std::bit_cast<std::uint32_t>(
                                            oracle::represented_weight(QType::GGUF_Q6_K, q6, column)),
                                "Q6_K int8 scale/6-bit code mismatch");
            }
        }
    }
    // Q6_K: every FP16 d (finite) with extreme scales/codes, and the scale/code placement.
    for (unsigned bits = 0; bits < 65536; ++bits) {
        if (((bits >> 10) & 31) == 31) { continue; }
        oracle::store_word(q6, 208, bits);
        for (int field = 0; field < 192; ++field) { q6[field] = std::byte((bits + 37 * field) & 255); }
        for (int group = 0; group < 16; ++group) {
            q6[192 + group] = std::byte(group % 2 ? 0x80 : (bits + 11 * group) & 255);
        }
        std::array<float, 256> decoded;
        ops::gguf::decode_blocks(QType::GGUF_Q6_K, q6, decoded);
        for (int column = 0; column < 256; ++column) {
            oracle::require(std::bit_cast<std::uint32_t>(decoded[column]) ==
                                std::bit_cast<std::uint32_t>(
                                    oracle::represented_weight(QType::GGUF_Q6_K, q6, column)),
                            "Q6_K FP16 d sweep mismatch");
        }
    }
    // IQ3_S: every grid index, scale nibble and sign bit with FP16 d = +-1.
    std::array<std::byte, 110> iq3{};
    for (unsigned bits : {0x3C00U, 0xBC00U}) {
        oracle::store_word(iq3, 0, bits);
        for (unsigned grid = 0; grid < 512; ++grid) {
            for (unsigned local = 0; local < 16; ++local) {
                std::fill(iq3.begin() + 2, iq3.begin() + 66, std::byte(grid & 255));
                std::fill(iq3.begin() + 66, iq3.begin() + 74, std::byte(grid >> 8 ? 0xFF : 0));
                std::fill(iq3.begin() + 74, iq3.begin() + 106, std::byte((grid + local) & 255));
                std::fill(iq3.begin() + 106, iq3.end(), std::byte(local * 17));
                std::array<float, 256> decoded;
                ops::gguf::decode_blocks(QType::GGUF_IQ3_S, iq3, decoded);
                for (int column = 0; column < 256; ++column) {
                    const unsigned magnitude = (iq3s_grid[grid] >> (8 * (column % 4))) & 255;
                    const bool negative = (((grid + local) & 255) >> (column % 8)) & 1;
                    const double value = oracle::half_value(bits) * (2 * local + 1) * magnitude;
                    const float expected = float(negative ? -value : value);
                    oracle::require(
                        oracle::represented_weight(QType::GGUF_IQ3_S, iq3, column) == expected &&
                            std::bit_cast<std::uint32_t>(decoded[column]) ==
                                std::bit_cast<std::uint32_t>(expected),
                        "IQ3_S grid/high-bit/sign/scale mismatch");
                }
            }
        }
    }
    constexpr std::array<int, 16> fp4 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    std::array<std::byte, 17> mx{};
    for (unsigned exponent = 0; exponent < 256; ++exponent) {
        mx[0] = std::byte(exponent);
        for (int code = 0; code < 16; ++code) {
            std::fill(mx.begin() + 1, mx.end(), std::byte(code * 17));
            const double expected = std::ldexp(double(fp4[code]), int(exponent) - 128);
            if (std::abs(expected) > double(std::numeric_limits<float>::max())) {
                bool rejected = false;
                try {
                    (void)oracle::represented_weight(QType::GGUF_MXFP4, mx, 0);
                } catch (const std::runtime_error&) { rejected = true; }
                oracle::require(rejected, "MXFP4 overflow was not rejected by the finite-domain oracle");
                continue;
            }
            for (int column = 0; column < 32; ++column) {
                const float actual = oracle::represented_weight(QType::GGUF_MXFP4, mx, column);
                oracle::require(double(actual) == expected, "MXFP4 exponent/nibble mismatch");
            }
        }
    }
    std::cout << "PASS: host-only selected wire/oracle checks, basis T=1..6; formats="
              << formats.size() << "; no CUDA calls\n";
}

int extent(std::string_view text) {
    const auto result = number(text);
    oracle::require(result > 0 && result <= std::numeric_limits<int>::max(), "invalid matrix extent");
    return static_cast<int>(result);
}

std::vector<std::byte> read_original(const std::filesystem::path& path, std::uint64_t offset,
                                     QType format, Shape shape) {
    const auto layout = gguf_block_shape(format);
    oracle::require(shape.columns % layout.elements == 0, "original K must contain whole format blocks");
    const auto bytes = std::uint64_t(shape.rows) * (shape.columns / layout.elements) *
                       gguf_block_shape(format).bytes;
    const auto size = std::filesystem::file_size(path);
    oracle::require(bytes > 0 && bytes <= 64 * 1024 * 1024 && offset <= size && bytes <= size - offset &&
                        offset <= std::uint64_t(std::numeric_limits<std::streamoff>::max()),
                    "original source extent is outside the file or exceeds 64 MiB");
    oracle::require(std::uint64_t(shape.columns) * shape.tokens * 2 <= 64 * 1024 * 1024 &&
                        std::uint64_t(shape.rows) * shape.tokens * 4 <= 64 * 1024 * 1024,
                    "test activation/output extent exceeds 64 MiB");
    std::ifstream source(path, std::ios::binary);
    oracle::require(bool(source), "cannot open explicit original source read-only");
    source.seekg(static_cast<std::streamoff>(offset));
    std::vector<std::byte> encoded(static_cast<std::size_t>(bytes));
    oracle::require(bool(source.read(reinterpret_cast<char*>(encoded.data()), std::streamsize(bytes))),
                    "cannot read exact original source extent");
    return encoded;
}

}

int main(int argc, char** argv) {
    try {
        bool measure = false;
        bool original = false;
        int original_groups = 1;
        bool host_only = false;
        bool list_only = false;
        bool help      = false;
        std::vector<QType> formats;
        std::string selected_case = "all";
        int selected_tokens       = 0;
        int device = 0;
        QType original_format = QType::GGUF_IQ2_XS;
        Shape original_shape{1, 256, 1, Pattern::Random, true};
        std::filesystem::path original_path;
        std::filesystem::path dump_path;
        std::uint64_t original_offset = 0;
        for (int argument = 1; argument < argc; ++argument) {
            const std::string_view option(argv[argument]);
            if (option == "--benchmark") { measure = true; }
            else if (option == "--host-only") { host_only = true;
            } else if (option == "--list") {
                list_only = true;
            } else if (option == "--help") {
                help = true;
            } else if (option == "--format") {
                oracle::require(argument + 1 < argc, "--format requires a format name");
                const std::string_view selected(argv[++argument]);
                const auto found =
                    std::find_if(oracle::formats.begin(), oracle::formats.end(),
                                 [&](QType candidate) { return name(candidate) == selected; });
                oracle::require(found != oracle::formats.end(), "unsupported --format");
                oracle::require(std::find(formats.begin(), formats.end(), *found) == formats.end(),
                                "duplicate --format");
                formats.push_back(*found);
            } else if (option == "--case") {
                oracle::require(argument + 1 < argc && selected_case == "all",
                                "--case requires one case/group");
                selected_case = argv[++argument];
                oracle::require(!selected_case.empty(), "empty --case");
            } else if (option == "--tokens") {
                oracle::require(argument + 1 < argc && selected_tokens == 0,
                                "--tokens requires one column count");
                selected_tokens = extent(argv[++argument]);
            } else if (option == "--device") {
                oracle::require(argument + 1 < argc, "--device requires an ordinal");
                const auto ordinal = number(argv[++argument]);
                oracle::require(ordinal <= std::numeric_limits<int>::max(), "invalid device ordinal");
                device = static_cast<int>(ordinal);
            } else if (option == "--dump") {
                oracle::require(argument + 1 < argc, "--dump requires a path");
                dump_path = argv[++argument];
            } else if (option == "--original" || option == "--original-grouped") {
                oracle::require(!original && argument + 6 < argc,
                                "--original FORMAT FILE BYTE_OFFSET N K T");
                original = true;
                const std::string_view format(argv[++argument]);
                const auto found = std::find_if(oracle::formats.begin(), oracle::formats.end(),
                    [&](QType candidate) { return name(candidate) == format; });
                oracle::require(found != oracle::formats.end(), "unsupported original format");
                original_format = *found;
                original_path = argv[++argument];
                original_offset = number(argv[++argument]);
                original_shape.rows = extent(argv[++argument]);
                original_shape.columns = extent(argv[++argument]);
                original_shape.tokens = extent(argv[++argument]);
                if (option == "--original-grouped") {
                    original_groups = original_shape.tokens;
                    oracle::require(original_format == QType::GGUF_Q5_K &&
                                        original_shape.rows == 1024 && original_shape.columns == 4096 &&
                                        original_groups == 8,
                                    "--original-grouped Q5_K FILE BYTE_OFFSET 1024 4096 8 required");
                }
            } else {
                throw std::invalid_argument("unknown option");
            }
        }
        if (help) {
            std::cout
                << "--device N --format FORMAT (repeatable) --case ID_OR_GROUP --tokens T\n"
                   "Groups: all smoke seams sweep grid real-up real-down narrow(MXFP4)\n"
                   "--list lists selected cases without CUDA or reading weights\n"
                   "--host-only [--format FORMAT] checks independent wire/FP64 CPU oracles\n"
                   "--benchmark measures paired warm GPU launches after conformance\n"
                   "--original FORMAT FILE BYTE_OFFSET N K T checks bounded original bytes\n"
                   "--original-grouped Q5_K FILE BYTE_OFFSET 1024 4096 8 checks entire output_a\n"
                   "--dump NEW_FILE writes selected FP32 results for cross-device comparison\n";
            return 0;
        }
        oracle::require(!original || formats.empty() ||
                            (formats.size() == 1 && formats.front() == original_format),
                        "--format conflicts with --original FORMAT");
        oracle::require(dump_path.empty() || !std::filesystem::exists(dump_path),
                        "dump destination must be a new file");
        if (formats.empty()) { formats.assign(oracle::formats.begin(), oracle::formats.end()); }
        if (host_only) {
            oracle::require(!original && !measure && !list_only && dump_path.empty() &&
                                selected_case == "all" && selected_tokens == 0,
                            "--host-only accepts only --format filters");
            host_checks(formats);
            return 0;
        }
        std::vector<std::pair<QType, Case>> selected;
        oracle::require(!original || (!list_only && selected_case == "all" && selected_tokens == 0),
                        "--original does not accept --list/--case/--tokens");
        if (!original) {
            for (const auto format : formats) {
                for (const auto& entry : cases(format)) {
                    if (selected_case != "all" && entry.id != selected_case &&
                        !entry.id.starts_with(selected_case + "-")) {
                        continue;
                    }
                    if (selected_tokens && entry.shape.tokens != selected_tokens) { continue; }
                    selected.emplace_back(format, entry);
                }
            }
            oracle::require(!selected.empty(), "no cases match --format/--case/--tokens");
        }
        if (list_only) {
            oracle::require(!measure && dump_path.empty(), "--list cannot benchmark or dump");
            for (const auto& [format, entry] : selected) {
                std::cout << name(format) << " " << entry.id << " N=" << entry.shape.rows
                          << " K=" << entry.shape.columns << " T=" << entry.shape.tokens << '\n';
            }
            std::cout << "selected_cases=" << selected.size() << "; no CUDA calls\n";
            return 0;
        }
        for (const auto format : {QType::BF16, QType::GGUF_IQ1_S, QType::GGUF_IQ4_NL}) {
            Weight unsupported;
            unsupported.qtype = format;
            Tensor absent;
            oracle::require(!ops::detail::try_gguf_projection_fp32(absent, unsupported, absent, nullptr),
                            "unsupported format was not declined without tensor inspection");
            oracle::require(!ops::detail::try_gguf_grouped_projection_fp32(
                                absent, unsupported, absent, 8, nullptr),
                            "unsupported grouped format inspected tensors");
        }
        if (cuda_unavailable()) {
            std::cout << "SKIP: CUDA device unavailable; candidate NOT qualified\n";
            return 77;
        }
        cuda_check(cudaSetDevice(device), "select explicit device");
        cudaDeviceProp properties{};
        cuda_check(cudaGetDeviceProperties(&properties, device), "query test hardware");
        int runtime = 0;
        cuda_check(cudaRuntimeGetVersion(&runtime), "query CUDA runtime");
        std::cout << std::setprecision(10) << "device=" << device << " name=" << properties.name
                  << " sm=" << properties.major << properties.minor << " runtime=" << runtime << '\n';
        std::vector<float> dump;
        const auto retain = [&](const std::vector<float>& result) {
            if (!dump_path.empty()) { dump.insert(dump.end(), result.begin(), result.end()); }
        };
        if (original) {
            oracle::require(dump_path.empty() ||
                                std::filesystem::weakly_canonical(dump_path) !=
                                    std::filesystem::weakly_canonical(original_path),
                            "dump must not overwrite the original source");
            auto stored_shape = original_shape;
            stored_shape.rows *= original_groups;
            if (original_groups != 1) { stored_shape.tokens = 1; }
            const auto encoded = read_original(original_path, original_offset, original_format,
                                               stored_shape);
            retain(run_case(original_format, original_shape, encoded, true, measure, original_groups));
        } else {
            for (const auto& [format, entry] : selected) {
                const auto shape = entry.shape;
                std::cout << "case_begin format=" << name(format) << " case=" << entry.id
                          << " N=" << shape.rows << " K=" << shape.columns << " T=" << shape.tokens
                          << std::endl;
                retain(
                    run_case(format, shape, blocks(format, shape), false,
                             measure && shape.pattern == Pattern::Random && shape.rows < 262145));
            }
        }
        if (!dump_path.empty()) {
            oracle::require(!std::filesystem::exists(dump_path), "dump destination must be a new file");
            std::ofstream destination(dump_path, std::ios::binary);
            oracle::require(bool(destination.write(reinterpret_cast<const char*>(dump.data()),
                                                    std::streamsize(dump.size() * sizeof(float)))),
                            "cannot write explicit output dump");
        }
        std::cout << "PASS: FP64, original-byte preservation, baseline/public bits, column seams, guards\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
