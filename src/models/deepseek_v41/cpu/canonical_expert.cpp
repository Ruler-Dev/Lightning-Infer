#if defined(__FAST_MATH__)
#    error Canonical expert requires strict floating-point compilation.
#endif

#if defined(_MSC_VER)
#    pragma float_control(precise, on, push)
#    pragma fp_contract(off)
#elif defined(__clang__)
#    pragma STDC FENV_ACCESS ON
#    pragma clang fp contract(off)
#    pragma clang fp reassociate(off)
#elif defined(__GNUC__)
#    pragma GCC push_options
#    pragma GCC optimize("no-fast-math", "fp-contract=off", "rounding-math")
#endif

#include "models/deepseek_v41/cpu/canonical_expert.h"
#include "models/deepseek_v41/cpu/canonical_fused.h"
#include "models/deepseek_v41/cpu/canonical_team.h"
#include "models/deepseek_v41/cpu/ggml_expert.h"
#include "ops/moe_gates/portable_silu.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#    include <intrin.h>
#endif

namespace infernix::models::deepseek_v41::cpu {
namespace {

std::size_t checked_product(std::size_t first, std::size_t second) {
    constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (second && first > maximum / second) {
        throw std::invalid_argument("canonical expert extent exceeds addressable storage");
    }
    return first * second;
}

std::span<const std::byte> packed_view(const Weight& weight) {
    if (!canonical_cpu_format(weight.qtype) || weight.layout != QuantLayout::GgufBlocks || weight.n <= 0 || weight.k <= 0 ||
        weight.k % 256 || !weight.payload || !weight.qdata || weight.scales || weight.qhigh ||
        weight.high_plane_bytes) {
        throw std::invalid_argument(
            "canonical expert requires original packed IQ1_M/IQ2/IQ3/MXFP4 weight views");
    }
    const auto row_bytes = checked_product(static_cast<std::size_t>(weight.k) / 256,
                                           canonical_superblock_bytes(weight.qtype));
    const auto bytes     = checked_product(static_cast<std::size_t>(weight.n), row_bytes);
    const auto parent    = reinterpret_cast<std::uintptr_t>(weight.payload);
    const auto begin     = reinterpret_cast<std::uintptr_t>(weight.qdata);
    if (weight.payload_bytes > std::numeric_limits<std::uintptr_t>::max() - parent ||
        begin < parent || begin - parent > weight.payload_bytes ||
        bytes > weight.payload_bytes - (begin - parent)) {
        throw std::invalid_argument("canonical expert packed view exceeds its host payload");
    }
    return {static_cast<const std::byte*>(weight.qdata), bytes};
}

bool overlaps(const void* first, std::size_t first_bytes, const void* second,
              std::size_t second_bytes) noexcept {
    const auto first_address  = reinterpret_cast<std::uintptr_t>(first);
    const auto second_address = reinterpret_cast<std::uintptr_t>(second);
    return first_address <= second_address ? second_address - first_address < first_bytes
                                           : first_address - second_address < second_bytes;
}

std::uint16_t round_bf16(float value) noexcept {
    auto bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) { return 0x7FFFU; }
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

float widen_bf16(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

struct ExpertShape {
    std::size_t columns; // K (hidden)
    std::size_t width;   // M (intermediate)
};

// Validates one expert's weights, spans and limit; returns its shape.
ExpertShape validate_expert(const Weight& gate, const Weight& up, const Weight& down,
                            std::span<const std::uint16_t> input_tk, std::span<float> output_tn,
                            std::size_t tokens_t, float swiglu_limit, unsigned workers) {
    const auto gate_bytes = packed_view(gate);
    const auto up_bytes   = packed_view(up);
    const auto down_bytes = packed_view(down);
    if (gate.n != up.n || gate.k != up.k || down.k != gate.n || down.n != gate.k || !tokens_t ||
        !workers || workers > canonical_projection_max_workers || !std::isfinite(swiglu_limit) ||
        swiglu_limit <= 0) {
        throw std::invalid_argument("canonical expert requires gate/up [M,K], down [K,M], T>0, "
                                    "positive finite limit, workers 1..11");
    }
    const auto columns        = static_cast<std::size_t>(gate.k);
    const auto count          = checked_product(columns, tokens_t);
    const auto input_bytes    = checked_product(count, sizeof(std::uint16_t));
    const auto output_bytes   = checked_product(count, sizeof(float));
    const auto input_address  = reinterpret_cast<std::uintptr_t>(input_tk.data());
    const auto output_address = reinterpret_cast<std::uintptr_t>(output_tn.data());
    if (input_tk.size() != count || output_tn.size() != count || !input_tk.data() ||
        !output_tn.data() || input_address % alignof(std::uint16_t) ||
        output_address % alignof(float) ||
        input_address > std::numeric_limits<std::uintptr_t>::max() - input_bytes ||
        output_address > std::numeric_limits<std::uintptr_t>::max() - output_bytes ||
        overlaps(input_tk.data(), input_bytes, output_tn.data(), output_bytes)) {
        throw std::invalid_argument(
            "canonical expert requires exact disjoint BF16/FP32 [K,T] spans");
    }
    for (const auto packed : {gate_bytes, up_bytes, down_bytes}) {
        if (overlaps(packed.data(), packed.size(), input_tk.data(), input_bytes) ||
            overlaps(packed.data(), packed.size(), output_tn.data(), output_bytes)) {
            throw std::invalid_argument("canonical expert weights must not alias activations");
        }
    }
    return {columns, static_cast<std::size_t>(gate.n)};
}

// The original tile path: three fork-join projections and a serial scalar SwiGLU.
void tile_expert(const Weight& gate, const Weight& up, const Weight& down,
                 std::span<const std::uint16_t> input_tk, std::span<float> output_tn,
                 std::size_t tokens_t, float swiglu_limit, unsigned workers, bool fast_blocks) {
    const auto gate_bytes = packed_view(gate);
    const auto up_bytes   = packed_view(up);
    const auto down_bytes = packed_view(down);
    const auto columns    = static_cast<std::size_t>(gate.k);
    const auto width      = static_cast<std::size_t>(gate.n);

    constexpr std::size_t tile_tokens = 6;
    const auto scratch_count          = checked_product(width, std::min(tile_tokens, tokens_t));
    std::vector<float> gate_scratch(scratch_count);
    std::vector<float> up_scratch(scratch_count);
    std::vector<std::uint16_t> activation_scratch(scratch_count);
    const detail::CanonicalFloatEnvironment environment;
    for (std::size_t first_token = 0; first_token < tokens_t;) {
        const auto token_count = std::min(tile_tokens, tokens_t - first_token);
        const auto elements    = width * token_count;
        const auto input       = input_tk.subspan(first_token * columns, token_count * columns);
        const auto gates       = std::span(gate_scratch).first(elements);
        const auto ups         = std::span(up_scratch).first(elements);
        const auto activation  = std::span(activation_scratch).first(elements);
        canonical_projection_avx2(gate.qtype, gate_bytes, input, gates, width, columns, token_count,
                                  workers, fast_blocks);
        canonical_projection_avx2(up.qtype, up_bytes, input, ups, width, columns, token_count,
                                  workers, fast_blocks);
        for (std::size_t index = 0; index < elements; ++index) {
            const float gate_value = widen_bf16(round_bf16(gates[index]));
            const float up_value   = widen_bf16(round_bf16(ups[index]));
            const float product    = ops::portable_silu(std::fmin(gate_value, swiglu_limit)) *
                                     std::fmin(std::fmax(up_value, -swiglu_limit), swiglu_limit);
            activation[index]      = round_bf16(product);
        }
        canonical_projection_avx2(down.qtype, down_bytes, activation,
                                  output_tn.subspan(first_token * columns, token_count * columns),
                                  columns, width, token_count, workers, fast_blocks);
        first_token += token_count;
    }
}

struct FusedJob {
    detail::FusedMatrixView gate, up, down;
    const float* input; // widened BF16 input [T,K]
    float* activation;  // widened BF16 activation [T,M]
    float* output;      // FP32 [T,K]
};

struct FusedExpertRound {
    const FusedJob* jobs;
    std::size_t columns, width, tokens;
    std::size_t gate_up_rows, down_rows, gate_up_items, down_items;
    std::size_t prefetch_rows;
    float limit;
    bool batch_reuse;
};

void fused_gate_up_item(const void* context, std::size_t item) noexcept {
    const auto& round = *static_cast<const FusedExpertRound*>(context);
    const auto& job   = round.jobs[item / round.gate_up_items];
    const auto first  = item % round.gate_up_items * round.gate_up_rows;
    const auto last   = std::min(round.width, first + round.gate_up_rows);
    detail::fused_gate_up_rows_avx2(job.gate, job.up, job.input, round.tokens, first, last,
                                    round.limit, job.activation, round.width, round.prefetch_rows,
                                    round.batch_reuse);
}

void fused_down_item(const void* context, std::size_t item) noexcept {
    const auto& round = *static_cast<const FusedExpertRound*>(context);
    const auto& job   = round.jobs[item / round.down_items];
    const auto first  = item % round.down_items * round.down_rows;
    const auto last   = std::min(round.columns, first + round.down_rows);
    detail::fused_projection_rows_avx2(job.down, job.activation, round.tokens, first, last,
                                       job.output, round.columns, 0, round.prefetch_rows,
                                       round.batch_reuse);
}

detail::FusedMatrixView fused_view(const Weight& weight) {
    const auto bytes = packed_view(weight);
    return {weight.qtype, bytes.data(), static_cast<std::size_t>(weight.k),
            bytes.size() / static_cast<std::size_t>(weight.n)};
}

void fused_experts(std::span<const CanonicalExpertJob> jobs, ExpertShape shape,
                   std::size_t tokens_t, float swiglu_limit, unsigned workers, bool batch_reuse) {
    if (!canonical_fused_avx2_available()) {
        throw std::runtime_error(
            "fused canonical expert requires AVX2, FMA, BMI2 and OS YMM state");
    }
    const auto options     = canonical_team_options();
    const auto input_count = checked_product(shape.columns, tokens_t);
    const auto width_count = checked_product(shape.width, tokens_t);
    thread_local std::vector<float> inputs;
    thread_local std::vector<float> activations;
    thread_local std::vector<FusedJob> fused;
    inputs.resize(checked_product(input_count, jobs.size()));
    activations.resize(checked_product(width_count, jobs.size()));
    fused.resize(jobs.size());
    for (std::size_t index = 0; index < jobs.size(); ++index) {
        const auto& job      = jobs[index];
        const float* widened = inputs.data() + index * input_count;
        if (index && job.input_tk.data() == jobs[index - 1].input_tk.data()) {
            widened = fused[index - 1].input; // same layer input: widen once
        } else {
            detail::widen_bf16_avx2(job.input_tk.data(), input_count,
                                    inputs.data() + index * input_count);
        }
        fused[index] = {fused_view(job.gate), fused_view(job.up), fused_view(job.down), widened,
                        activations.data() + index * width_count, job.output_tn.data()};
    }
    const auto gate_up_rows =
        std::min<std::size_t>(options.gate_up_rows, detail::fused_gate_up_max_rows);
    const auto down_rows = static_cast<std::size_t>(options.down_rows);
    const FusedExpertRound round{fused.data(),
                                 shape.columns,
                                 shape.width,
                                 tokens_t,
                                 gate_up_rows,
                                 down_rows,
                                 shape.width / gate_up_rows + (shape.width % gate_up_rows != 0),
                                 shape.columns / down_rows + (shape.columns % down_rows != 0),
                                 options.prefetch_rows,
                                 swiglu_limit,
                                 batch_reuse};
    const std::array phases{
        detail::TeamPhase{round.gate_up_items * jobs.size(), fused_gate_up_item, &round,
                          round.gate_up_items},
        detail::TeamPhase{round.down_items * jobs.size(), fused_down_item, &round,
                          round.down_items}};
    const auto most_items = std::max(phases[0].items, phases[1].items);
    const detail::CanonicalFloatEnvironment environment;
    detail::team_run(static_cast<unsigned>(std::min<std::size_t>(workers, most_items)), phases);
}

// ---- ggml kernel (ggml_expert.h): Q8 activations, llama.cpp integer dot products. ----

struct GgmlJob {
    detail::FusedMatrixView gate, up, down;
    const std::uint16_t* input; // BF16 [T,K]
    std::byte* q_input;         // [T][q_input_stride], shared by consecutive jobs with one input
    bool owns_input;            // this job quantizes q_input (first of its run)
    float* activation;          // widened BF16 activation [T,M]
    std::byte* q_activation;    // [T][q_activation_stride]
    bool activation_q80;        // down is MXFP4
    float* output;              // FP32 [T,K]
    std::uint32_t* finished;    // per 256-row activation block: gate/up items completed
};

struct GgmlExpertRound {
    const GgmlJob* jobs;
    std::size_t columns, width, tokens;
    std::size_t q_input_stride, q_activation_stride;
    std::size_t input_blocks, activation_blocks;
    std::size_t gate_up_rows, down_rows, gate_up_items, down_items;
    bool input_q80;
    float limit;
};

void ggml_input_item(const void* context, std::size_t item) noexcept {
    const auto& round = *static_cast<const GgmlExpertRound*>(context);
    const auto per_job = round.tokens * round.input_blocks;
    const auto& job    = round.jobs[item / per_job];
    if (!job.owns_input) { return; }
    const auto token = item % per_job / round.input_blocks;
    const auto block = item % round.input_blocks;
    auto* q          = job.q_input + token * round.q_input_stride;
    detail::ggml_quantize_block_bf16_avx2(
        job.input + token * round.columns + block * 256, q + block * detail::ggml_q8_k_block_bytes,
        round.input_q80 ? q + round.input_blocks * detail::ggml_q8_k_block_bytes +
                              block * 8 * detail::ggml_q8_0_block_bytes
                        : nullptr);
}

// Quantizes activation block `block` (rows 256 b .. 256 b + 255) of every token.
void ggml_quantize_activation(const GgmlExpertRound& round, const GgmlJob& job,
                              std::size_t block) noexcept {
    for (std::size_t token = 0; token < round.tokens; ++token) {
        auto* q = job.q_activation + token * round.q_activation_stride;
        detail::ggml_quantize_block_avx2(
            job.activation + token * round.width + block * 256,
            q + block * detail::ggml_q8_k_block_bytes,
            job.activation_q80 ? q + round.activation_blocks * detail::ggml_q8_k_block_bytes +
                                     block * 8 * detail::ggml_q8_0_block_bytes
                               : nullptr);
    }
}

// Gate/up items that write rows of activation block `block`.
std::uint32_t ggml_block_items(const GgmlExpertRound& round, std::size_t block) noexcept {
    const auto first = block * 256 / round.gate_up_rows;
    const auto last  = (std::min(round.width, block * 256 + 256) - 1) / round.gate_up_rows;
    return static_cast<std::uint32_t>(last - first + 1);
}

void ggml_gate_up_item(const void* context, std::size_t item) noexcept {
    const auto& round = *static_cast<const GgmlExpertRound*>(context);
    const auto& job   = round.jobs[item / round.gate_up_items];
    const auto first  = item % round.gate_up_items * round.gate_up_rows;
    const auto last   = std::min(round.width, first + round.gate_up_rows);
    detail::ggml_gate_up_rows_avx2(job.gate, job.up, job.q_input, round.q_input_stride,
                                   round.tokens, first, last, round.limit, job.activation,
                                   round.width);
    // The last item to finish a 256-row block quantizes it for the down projection (acq_rel:
    // every other item's activation stores happen before it), so no extra team phase is needed.
    for (auto block = first / 256; block * 256 < last; ++block) {
        const auto done =
            std::atomic_ref(job.finished[block]).fetch_add(1, std::memory_order_acq_rel) + 1;
        if (done == ggml_block_items(round, block)) { ggml_quantize_activation(round, job, block); }
    }
}

void ggml_down_item(const void* context, std::size_t item) noexcept {
    const auto& round = *static_cast<const GgmlExpertRound*>(context);
    const auto& job   = round.jobs[item / round.down_items];
    const auto first  = item % round.down_items * round.down_rows;
    const auto last   = std::min(round.columns, first + round.down_rows);
    detail::ggml_projection_rows_avx2(job.down, job.q_activation, round.q_activation_stride,
                                      round.tokens, first, last, job.output, round.columns);
}

// INFERNIX_DEEPSEEK_CPU_GGML_GATE_UP_ROWS / _DOWN_ROWS (rows per team item), read once;
// set_ggml_cpu_rows overrides them (tests, benchmarks).
std::atomic<std::uint64_t>& ggml_rows_state() {
    static std::atomic<std::uint64_t> state{0};
    return state;
}

GgmlCpuRows ggml_rows_from_environment() {
    GgmlCpuRows result;
    const auto read = [](const char* name, std::size_t fallback) {
        const char* text = std::getenv(name);
        if (!text || !*text) { return fallback; }
        char* end        = nullptr;
        const auto value = std::strtoull(text, &end, 10);
        if (*end || value < 1 || value > 4096) {
            throw std::invalid_argument(std::string(name) + " must be 1..4096");
        }
        return static_cast<std::size_t>(value);
    };
    result.gate_up = read("INFERNIX_DEEPSEEK_CPU_GGML_GATE_UP_ROWS", result.gate_up);
    result.down    = read("INFERNIX_DEEPSEEK_CPU_GGML_DOWN_ROWS", result.down);
    return result;
}

void ggml_experts(std::span<const CanonicalExpertJob> jobs, ExpertShape shape,
                  std::size_t tokens_t, float swiglu_limit, unsigned workers) {
    const auto rows                = ggml_cpu_rows();
    const auto q_input_stride      = detail::ggml_quantized_row_bytes(shape.columns);
    const auto q_activation_stride = detail::ggml_quantized_row_bytes(shape.width);
    const auto input_bytes         = checked_product(q_input_stride, tokens_t);
    const auto activation_count    = checked_product(shape.width, tokens_t);
    const auto activation_bytes    = checked_product(q_activation_stride, tokens_t);
    thread_local std::vector<std::byte> q_inputs;
    thread_local std::vector<std::byte> q_activations;
    thread_local std::vector<float> activations;
    thread_local std::vector<GgmlJob> ggml;
    thread_local std::vector<std::uint32_t> finished;
    const auto activation_blocks = shape.width / 256;
    finished.assign(checked_product(activation_blocks, jobs.size()), 0);
    q_inputs.resize(checked_product(input_bytes, jobs.size()));
    q_activations.resize(checked_product(activation_bytes, jobs.size()));
    activations.resize(checked_product(activation_count, jobs.size()));
    ggml.resize(jobs.size());
    bool input_q80 = false;
    for (std::size_t index = 0; index < jobs.size(); ++index) {
        const auto& job    = jobs[index];
        const bool shared  = index && job.input_tk.data() == jobs[index - 1].input_tk.data();
        auto* q_input      = shared ? ggml[index - 1].q_input : q_inputs.data() + index * input_bytes;
        input_q80         |= job.gate.qtype == QType::GGUF_MXFP4 || job.up.qtype == QType::GGUF_MXFP4;
        ggml[index] = {fused_view(job.gate),
                       fused_view(job.up),
                       fused_view(job.down),
                       job.input_tk.data(),
                       q_input,
                       !shared,
                       activations.data() + index * activation_count,
                       q_activations.data() + index * activation_bytes,
                       job.down.qtype == QType::GGUF_MXFP4,
                       job.output_tn.data(),
                       finished.data() + index * activation_blocks};
    }
    const GgmlExpertRound round{ggml.data(),
                                shape.columns,
                                shape.width,
                                tokens_t,
                                q_input_stride,
                                q_activation_stride,
                                shape.columns / 256,
                                shape.width / 256,
                                rows.gate_up,
                                rows.down,
                                shape.width / rows.gate_up + (shape.width % rows.gate_up != 0),
                                shape.columns / rows.down + (shape.columns % rows.down != 0),
                                input_q80,
                                swiglu_limit};
    // Input quantization, gate/up + SwiGLU (+ activation quantization by the last item of each
    // 256-row block), down.
    const std::array phases{
        detail::TeamPhase{jobs.size() * tokens_t * round.input_blocks, ggml_input_item, &round},
        detail::TeamPhase{round.gate_up_items * jobs.size(), ggml_gate_up_item, &round,
                          round.gate_up_items},
        detail::TeamPhase{round.down_items * jobs.size(), ggml_down_item, &round,
                          round.down_items}};
    const auto most_items = std::max(phases[1].items, phases[2].items);
    const detail::CanonicalFloatEnvironment environment;
    detail::team_run(static_cast<unsigned>(std::min<std::size_t>(workers, most_items)), phases);
}

bool ggml_jobs_supported(std::span<const CanonicalExpertJob> jobs) noexcept {
    if (!ggml_cpu_available()) { return false; }
    return std::all_of(jobs.begin(), jobs.end(), [](const CanonicalExpertJob& job) {
        return ggml_cpu_format(job.gate.qtype) && ggml_cpu_format(job.up.qtype) &&
               ggml_cpu_format(job.down.qtype);
    });
}

bool detect_ggml_cpu() noexcept {
#if defined(_MSC_VER)
    int registers[4];
    __cpuid(registers, 0);
    if (registers[0] < 7) { return false; }
    __cpuidex(registers, 1, 0);
    // FMA (12), OSXSAVE (27), AVX (28), F16C (29); OS saves XMM and YMM state.
    const int required = (1 << 12) | (1 << 27) | (1 << 28) | (1 << 29);
    if ((registers[2] & required) != required || (_xgetbv(0) & 6) != 6) { return false; }
    __cpuidex(registers, 7, 0);
    const int extended = (1 << 5) | (1 << 8); // AVX2, BMI2 (pdep in the IQ1_M kernel)
    return (registers[1] & extended) == extended;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c") && __builtin_cpu_supports("bmi2");
#endif
}

std::atomic<int>& default_kernel_state() {
    static std::atomic<int> state{-1};
    return state;
}

std::atomic<int>& default_batch_reuse_state() {
    static std::atomic<int> state{-1};
    return state;
}

// ---- lane prefetch (canonical_experts_prefetch): the ggml rounds' item split, reads only ----

struct PrefetchJob {
    detail::FusedMatrixView gate, up, down;
};

struct PrefetchRound {
    const PrefetchJob* jobs;
    std::size_t width, columns, gate_up_rows, down_rows, gate_up_items, down_items;
    const std::atomic<bool>* stop;
    std::atomic<std::uint64_t>* bytes;
};

std::atomic<std::uint32_t> prefetch_sink{0};

// One load per cache line of [begin, end): the lines stay in this core's caches (then its L3).
std::uint32_t touch_lines(const std::byte* begin, const std::byte* end) noexcept {
    std::uint32_t sum = 0;
    for (auto* line = begin; line < end; line += 64) {
        sum += *reinterpret_cast<const volatile std::uint8_t*>(line);
    }
    if (end > begin) { sum += *reinterpret_cast<const volatile std::uint8_t*>(end - 1); }
    return sum;
}

void prefetch_gate_up_item(const void* context, std::size_t item) noexcept {
    const auto& round = *static_cast<const PrefetchRound*>(context);
    if (round.stop && round.stop->load(std::memory_order_relaxed)) { return; }
    const auto& job  = round.jobs[item / round.gate_up_items];
    const auto first = item % round.gate_up_items * round.gate_up_rows;
    const auto last  = std::min(round.width, first + round.gate_up_rows);
    std::uint32_t sum = 0;
    for (const auto* matrix : {&job.gate, &job.up}) {
        sum += touch_lines(matrix->rows + first * matrix->row_bytes,
                           matrix->rows + last * matrix->row_bytes);
    }
    prefetch_sink.fetch_add(sum, std::memory_order_relaxed);
    round.bytes->fetch_add((last - first) * (job.gate.row_bytes + job.up.row_bytes),
                           std::memory_order_relaxed);
}

void prefetch_down_item(const void* context, std::size_t item) noexcept {
    const auto& round = *static_cast<const PrefetchRound*>(context);
    if (round.stop && round.stop->load(std::memory_order_relaxed)) { return; }
    const auto& job  = round.jobs[item / round.down_items];
    const auto first = item % round.down_items * round.down_rows;
    const auto last  = std::min(round.columns, first + round.down_rows);
    prefetch_sink.fetch_add(touch_lines(job.down.rows + first * job.down.row_bytes,
                                        job.down.rows + last * job.down.row_bytes),
                            std::memory_order_relaxed);
    round.bytes->fetch_add((last - first) * job.down.row_bytes, std::memory_order_relaxed);
}

} // namespace

std::uint64_t canonical_experts_prefetch(std::span<const CanonicalExpertWeights> experts,
                                         unsigned workers, const std::atomic<bool>* stop) {
    if (experts.empty() || !workers) { return 0; }
    // The item split of the kernel that will compute these experts.
    std::size_t gate_up_rows = 0, down_rows = 0;
    if (canonical_cpu_default_kernel() == CanonicalCpuKernel::ggml && ggml_cpu_available()) {
        const auto rows = ggml_cpu_rows();
        gate_up_rows    = rows.gate_up;
        down_rows       = rows.down;
    } else {
        const auto options = canonical_team_options();
        gate_up_rows = std::min<std::size_t>(options.gate_up_rows, detail::fused_gate_up_max_rows);
        down_rows    = options.down_rows;
    }
    if (!gate_up_rows || !down_rows) { return 0; }
    std::vector<PrefetchJob> jobs;
    jobs.reserve(experts.size());
    std::size_t width = 0, columns = 0;
    for (const auto& expert : experts) {
        if (!expert.gate.payload || !expert.up.payload || !expert.down.payload) { return 0; }
        const auto job_width   = static_cast<std::size_t>(expert.gate.n);
        const auto job_columns = static_cast<std::size_t>(expert.down.n);
        if (!jobs.empty() && (job_width != width || job_columns != columns)) { return 0; }
        jobs.push_back({fused_view(expert.gate), fused_view(expert.up), fused_view(expert.down)});
        width   = job_width;
        columns = job_columns;
    }
    if (!width || !columns) { return 0; }
    std::atomic<std::uint64_t> bytes{0};
    const PrefetchRound round{jobs.data(),
                              width,
                              columns,
                              gate_up_rows,
                              down_rows,
                              width / gate_up_rows + (width % gate_up_rows != 0),
                              columns / down_rows + (columns % down_rows != 0),
                              stop,
                              &bytes};
    const std::array phases{
        detail::TeamPhase{round.gate_up_items * jobs.size(), prefetch_gate_up_item, &round,
                          round.gate_up_items},
        detail::TeamPhase{round.down_items * jobs.size(), prefetch_down_item, &round,
                          round.down_items}};
    const detail::CanonicalFloatEnvironment environment;
    detail::team_run(static_cast<unsigned>(std::min<std::size_t>(
                         workers, std::max(phases[0].items, phases[1].items))),
                     phases);
    return bytes.load(std::memory_order_relaxed);
}

CanonicalCpuKernel canonical_cpu_default_kernel() {
    auto& state = default_kernel_state();
    auto value  = state.load(std::memory_order_acquire);
    if (value < 0) {
        value = detail::environment_flag("INFERNIX_DEEPSEEK_CPU_GGML", false)    ? 2
                : detail::environment_flag("INFERNIX_DEEPSEEK_CPU_FUSED", false) ? 1
                                                                                 : 0;
        int expected = -1;
        if (!state.compare_exchange_strong(expected, value, std::memory_order_acq_rel)) {
            value = expected;
        }
    }
    return value == 2 ? CanonicalCpuKernel::ggml
           : value    ? CanonicalCpuKernel::fused
                      : CanonicalCpuKernel::tile;
}

void set_canonical_cpu_default_kernel(CanonicalCpuKernel kernel) {
    default_kernel_state().store(kernel == CanonicalCpuKernel::ggml    ? 2
                                 : kernel == CanonicalCpuKernel::fused ? 1
                                                                       : 0,
                                 std::memory_order_release);
}

bool ggml_cpu_available() noexcept {
    static const bool available = detect_ggml_cpu();
    return available;
}

GgmlCpuRows ggml_cpu_rows() {
    auto packed = ggml_rows_state().load(std::memory_order_acquire);
    if (!packed) {
        const auto rows = ggml_rows_from_environment();
        auto expected   = std::uint64_t{0};
        packed          = (std::uint64_t{rows.gate_up} << 32) | rows.down;
        if (!ggml_rows_state().compare_exchange_strong(expected, packed,
                                                       std::memory_order_acq_rel)) {
            packed = expected;
        }
    }
    return {static_cast<std::size_t>(packed >> 32), static_cast<std::size_t>(packed & 0xFFFFFFFFU)};
}

void set_ggml_cpu_rows(GgmlCpuRows rows) {
    if (rows.gate_up < 1 || rows.gate_up > 4096 || rows.down < 1 || rows.down > 4096) {
        throw std::invalid_argument("ggml CPU rows per item must be 1..4096");
    }
    ggml_rows_state().store((std::uint64_t{rows.gate_up} << 32) | rows.down,
                            std::memory_order_release);
}

bool canonical_cpu_default_batch_reuse() {
    auto& state = default_batch_reuse_state();
    auto value  = state.load(std::memory_order_acquire);
    if (value < 0) {
        value = detail::environment_flag("INFERNIX_DEEPSEEK_CPU_BATCH_REUSE", false) ? 1 : 0;
        int expected = -1;
        if (!state.compare_exchange_strong(expected, value, std::memory_order_acq_rel)) {
            value = expected;
        }
    }
    return value != 0;
}

void set_canonical_cpu_default_batch_reuse(bool enabled) {
    default_batch_reuse_state().store(enabled ? 1 : 0, std::memory_order_release);
}

void canonical_experts_avx2(std::span<const CanonicalExpertJob> jobs, std::size_t tokens_t,
                            float swiglu_limit, const CanonicalExpertOptions& options) {
    if (jobs.empty()) { return; }
    if (options.kernel != CanonicalCpuKernel::tile && options.kernel != CanonicalCpuKernel::fused &&
        options.kernel != CanonicalCpuKernel::ggml) {
        throw std::invalid_argument("canonical expert: unknown CPU kernel");
    }
    ExpertShape shape{};
    for (std::size_t index = 0; index < jobs.size(); ++index) {
        const auto& job     = jobs[index];
        const auto current  = validate_expert(job.gate, job.up, job.down, job.input_tk,
                                              job.output_tn, tokens_t, swiglu_limit,
                                              options.workers);
        if (index && (current.columns != shape.columns || current.width != shape.width)) {
            throw std::invalid_argument("canonical experts of one call must share K and M");
        }
        shape                   = current;
        const auto output_bytes = job.output_tn.size() * sizeof(float);
        for (std::size_t other = 0; other < jobs.size(); ++other) {
            if (other == index) { continue; }
            const auto& peer = jobs[other];
            if (overlaps(job.output_tn.data(), output_bytes, peer.output_tn.data(),
                         peer.output_tn.size() * sizeof(float)) ||
                overlaps(job.output_tn.data(), output_bytes, peer.input_tk.data(),
                         peer.input_tk.size() * sizeof(std::uint16_t))) {
                throw std::invalid_argument("canonical expert outputs must not alias other jobs");
            }
            for (const auto* weight : {&peer.gate, &peer.up, &peer.down}) {
                const auto packed = packed_view(*weight);
                if (overlaps(job.output_tn.data(), output_bytes, packed.data(), packed.size())) {
                    throw std::invalid_argument("canonical expert outputs must not alias weights");
                }
            }
        }
    }
    if (!canonical_projection_avx2_available()) {
        throw std::runtime_error("canonical expert requires AVX2 and OS YMM state support");
    }
    if (options.kernel == CanonicalCpuKernel::ggml) {
        if (ggml_jobs_supported(jobs)) {
            ggml_experts(jobs, shape, tokens_t, swiglu_limit, options.workers);
            return;
        }
        // Unavailable ISA or a format without a ggml kernel: the canonical fused kernel.
        fused_experts(jobs, shape, tokens_t, swiglu_limit, options.workers, options.batch_reuse);
        return;
    }
    if (options.kernel == CanonicalCpuKernel::fused) {
        fused_experts(jobs, shape, tokens_t, swiglu_limit, options.workers, options.batch_reuse);
        return;
    }
    for (const auto& job : jobs) {
        tile_expert(job.gate, job.up, job.down, job.input_tk, job.output_tn, tokens_t,
                    swiglu_limit, options.workers, options.fast_blocks);
    }
}

void canonical_expert_avx2(const Weight& gate, const Weight& up, const Weight& down,
                           std::span<const std::uint16_t> input_tk, std::span<float> output_tn,
                           std::size_t tokens_t, float swiglu_limit, unsigned workers,
                           bool fast_blocks) {
    const CanonicalExpertJob job{gate, up, down, input_tk, output_tn};
    canonical_experts_avx2({&job, 1}, tokens_t, swiglu_limit,
                           {workers, fast_blocks, canonical_cpu_default_kernel(),
                            canonical_cpu_default_batch_reuse()});
}

} // namespace infernix::models::deepseek_v41::cpu

#if defined(_MSC_VER)
#    pragma float_control(pop)
#elif defined(__GNUC__) && !defined(__clang__)
#    pragma GCC pop_options
#endif
