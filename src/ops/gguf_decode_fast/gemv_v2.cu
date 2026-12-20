#include "ops/gguf_decode_fast/gemv_v2.h"

#include "ops/gguf_decode_fast/gemv_v2_kernel.cuh"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::ops::detail {
namespace {

std::atomic<int> mode_override{-1};

GemvV2Mode environment_mode() {
    const char* text = std::getenv("INFERNIX_DEEPSEEK_GEMV_V2");
    if (text == nullptr || *text == '\0') { return GemvV2Mode::Off; }
    const std::string_view value(text);
    if (value == "0") { return GemvV2Mode::Off; }
    if (value == "1") { return GemvV2Mode::Fused; }
    if (value == "2") { return GemvV2Mode::Plain; }
    throw std::invalid_argument("INFERNIX_DEEPSEEK_GEMV_V2 must be 0 (off), 1 (fused) or 2 (plain)");
}

struct Range {
    std::uintptr_t begin = 0;
    std::uintptr_t end   = 0;
};

bool make_range(const void* pointer, std::uint64_t bytes, Range& range) {
    const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (pointer == nullptr || bytes == 0 ||
        bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        return false;
    }
    range = {begin, begin + static_cast<std::uintptr_t>(bytes)};
    return true;
}

bool disjoint(Range first, Range second) {
    return first.end <= second.begin || second.end <= first.begin;
}

struct Checked {
    Range weight, input, output;
};

// Everything the v2 kernel needs; false means "not served here", never an error.
bool servable(const Tensor& input, const Weight& weight, const Tensor& output, Checked& ranges) {
    if (!gemv_v2::supported(weight.qtype)) { return false; }
    const auto block = gguf_block_shape(weight.qtype);
    if (weight.layout != QuantLayout::GgufBlocks || weight.scales != nullptr ||
        weight.qhigh != nullptr || weight.n <= 0 || weight.k <= 0 || weight.k % block.elements) {
        return false;
    }
    if (input.dtype != DType::BF16 || output.dtype != DType::FP32 || input.data == nullptr ||
        output.data == nullptr || input.ne[0] != weight.k || input.ne[1] != 1 || input.ne[2] != 1 ||
        input.ne[3] != 1 || output.ne[0] != weight.n || output.ne[1] != 1 || output.ne[2] != 1 ||
        output.ne[3] != 1 || !input.is_contiguous() || !output.is_contiguous()) {
        return false;
    }
    const auto bytes = std::uint64_t(weight.n) * (weight.k / block.elements) * block.bytes;
    if (reinterpret_cast<std::uintptr_t>(weight.qdata) % 16 != 0 || bytes % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(input.data) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(output.data) % 4 != 0) {
        return false;
    }
    Range parent;
    if (!make_range(weight.payload, weight.payload_bytes, parent) ||
        !make_range(weight.qdata, bytes, ranges.weight) ||
        !make_range(input.data, std::uint64_t(weight.k) * 2, ranges.input) ||
        !make_range(output.data, std::uint64_t(weight.n) * 4, ranges.output)) {
        return false;
    }
    return ranges.weight.begin >= parent.begin && ranges.weight.end <= parent.end &&
           disjoint(ranges.weight, ranges.output) && disjoint(ranges.input, ranges.output);
}

void check_launch(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("GGUF GEMV v2 launch: ") + cudaGetErrorString(error));
    }
}

} // namespace

GemvV2Mode gguf_gemv_v2_mode() {
    int value = mode_override.load(std::memory_order_acquire);
    if (value < 0) {
        value = static_cast<int>(environment_mode());
        int expected = -1;
        if (!mode_override.compare_exchange_strong(expected, value, std::memory_order_acq_rel)) {
            value = expected;
        }
    }
    return static_cast<GemvV2Mode>(value);
}

void set_gguf_gemv_v2_mode(GemvV2Mode mode) {
    mode_override.store(static_cast<int>(mode), std::memory_order_release);
}

bool gguf_gemv_v2_supports(QType format) { return gemv_v2::supported(format); }

bool try_gguf_gemv_v2(const Tensor& input, const Weight& weight, Tensor& output,
                      cudaStream_t stream, GemvV2Mode mode) {
    const GgufGemvProblem problem{&weight, &input, &output};
    return try_gguf_gemv_v2_grouped(std::span<const GgufGemvProblem>(&problem, 1), stream, mode);
}

bool try_gguf_gemv_v2(const Tensor& input, const Weight& weight, Tensor& output,
                      cudaStream_t stream) {
    return try_gguf_gemv_v2(input, weight, output, stream, gguf_gemv_v2_mode());
}

bool try_gguf_gemv_v2_grouped(std::span<const GgufGemvProblem> problems, cudaStream_t stream,
                              GemvV2Mode mode) {
    if (mode == GemvV2Mode::Off || problems.empty() ||
        problems.size() > std::size_t(gemv_v2::kMaxSegments)) {
        return false;
    }
    Checked ranges[gemv_v2::kMaxSegments];
    gemv_v2::HostSegment segments[gemv_v2::kMaxSegments];
    const QType format = problems[0].weight ? problems[0].weight->qtype : QType::FP32;
    const int k        = problems[0].weight ? problems[0].weight->k : 0;
    for (std::size_t index = 0; index < problems.size(); ++index) {
        const auto& problem = problems[index];
        if (problem.weight == nullptr || problem.input == nullptr || problem.output == nullptr ||
            problem.weight->qtype != format || problem.weight->k != k ||
            !servable(*problem.input, *problem.weight, *problem.output, ranges[index])) {
            return false;
        }
        segments[index] = {problem.weight->qdata, problem.input->data,
                           static_cast<float*>(problem.output->data), problem.weight->n};
    }
    // Outputs are written while other CTAs still read weights/inputs: no output may overlap
    // any weight, input or other output of the launch.
    for (std::size_t first = 0; first < problems.size(); ++first) {
        for (std::size_t second = 0; second < problems.size(); ++second) {
            if (!disjoint(ranges[first].output, ranges[second].weight) ||
                !disjoint(ranges[first].output, ranges[second].input) ||
                (first != second && !disjoint(ranges[first].output, ranges[second].output))) {
                return false;
            }
        }
    }
    const int sms = gemv_v2::device_sm_count();
    if (sms <= 0 || !gemv_v2::can_plan(format, segments, int(problems.size()), k, sms)) {
        return false; // e.g. K too large for the shared-memory activation copy
    }
    check_launch(gemv_v2::launch(format, segments, int(problems.size()), k, stream,
                                 mode == GemvV2Mode::Fused, sms));
    return true;
}

bool try_gguf_gemv_v2_grouped(std::span<const GgufGemvProblem> problems, cudaStream_t stream) {
    return try_gguf_gemv_v2_grouped(problems, stream, gguf_gemv_v2_mode());
}

} // namespace infernix::ops::detail
