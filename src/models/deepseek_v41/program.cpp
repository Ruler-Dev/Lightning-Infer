#include "models/deepseek_v41/program.h"

#include "core/read_only_file.h"
#include "core/handoff.h"
#include "core/device_guard.h"
#include "core/host_memory.h"
#include "models/deepseek_v41/compressor.h"
#include "models/deepseek_v41/engram.h"
#include "models/deepseek_v41/engram_rows.h"
#include "models/deepseek_v41/expert.h"
#include "models/deepseek_v41/prefill_plan.h"
#include "infernix/ops/block_float_round.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/latent_compress.h"
#include "infernix/ops/manifold_hyper_connection.h"
#include "infernix/ops/moe_gates.h"
#include "infernix/ops/prefix_topk.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/rotary_tail.h"
#include "infernix/ops/sparse_mqa.h"
#include "infernix/ops/scalar.h"
#include "infernix/ops/weighted_relu_scores.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {
namespace {

void add_expert_stats(ExpertCacheStats& target, const ExpertCacheStats& source) {
    target.requests += source.requests;
    target.device_hits += source.device_hits;
    target.host_hits += source.host_hits;
    target.source_loads += source.source_loads;
    target.read_bytes += source.read_bytes;
    target.upload_bytes += source.upload_bytes;
    target.device_capacity += source.device_capacity;
    target.host_capacity += source.host_capacity;
    target.landing_bytes += source.landing_bytes;
    target.source_seconds += source.source_seconds;
    target.upload_seconds += source.upload_seconds;
    target.wait_seconds += source.wait_seconds;
    target.prefetch_submitted += source.prefetch_submitted;
    target.prefetch_deduplicated += source.prefetch_deduplicated;
    target.prefetch_dropped += source.prefetch_dropped;
    target.prefetch_cancelled += source.prefetch_cancelled;
    target.prefetch_hits += source.prefetch_hits;
    target.prefetch_misses += source.prefetch_misses;
    target.prefetch_reads += source.prefetch_reads;
    target.prefetch_waits += source.prefetch_waits;
    target.prefetch_errors += source.prefetch_errors;
    target.prefetch_queued += source.prefetch_queued;
    target.prefetch_loading += source.prefetch_loading;
    target.prefetch_wait_seconds += source.prefetch_wait_seconds;
    target.promotion_bytes += source.promotion_bytes;
    target.promotion_skipped += source.promotion_skipped;
    target.promotion_seconds += source.promotion_seconds;
}

Tensor matrix(void* pointer, DType dtype, int width) { return Tensor(pointer, dtype, {width, 1}); }

std::vector<float> frequencies(const TextConfig& config, bool compressed) {
    const double base = compressed ? config.compress_rope_theta : config.rope_theta;
    std::vector<float> result(config.rope_dim / 2);
    const auto correction = [&](double rotations) {
        return config.rope_dim *
               std::log(config.yarn_original / (rotations * 2 * std::numbers::pi)) /
               (2 * std::log(base));
    };
    double low = 0, high = 0;
    if (compressed && config.yarn_original > 0) {
        low  = std::max(std::floor(correction(config.yarn_beta_fast)), 0.0);
        high = std::min(std::ceil(correction(config.yarn_beta_slow)), double(config.rope_dim - 1));
    }
    for (std::size_t index = 0; index < result.size(); ++index) {
        double value = 1 / std::pow(base, double(2 * index) / config.rope_dim);
        if (compressed && config.yarn_original > 0) {
            const double ramp =
                std::clamp((double(index) - low) / std::max(high - low, 1e-3), 0.0, 1.0);
            value = value / config.yarn_factor * ramp + value * (1 - ramp);
        }
        result[index] = static_cast<float>(value);
    }
    return result;
}

Weight record_weight(const StoredMatrix& stored, void* pointer) {
    const auto geometry = weight_geometry(stored.format, QuantLayout::GgufBlocks, stored.shape);
    if (geometry.bytes != stored.bytes) {
        throw std::runtime_error("DeepSeek: invalid expert byte extent");
    }
    const WeightParent parent{geometry, static_cast<const std::byte*>(pointer)};
    return native_weight({geometry.shape, {{&parent, 0, geometry.elements}}});
}

std::size_t workspace_capacity(const Model& model, DeviceContext& device, std::uint32_t context) {
    if (context == 0 || context > model.config().max_position_embeddings ||
        std::none_of(model.segments().begin(), model.segments().end(),
                     [&](const auto& segment) { return segment.device == device.device; })) {
        throw std::invalid_argument("DeepSeek Program: invalid execution device or context");
    }
    device.bind_to_current_thread();
    return 16 * 1024 * 1024;
}

} // namespace

struct SegmentExecution {
    using Trace = Program::Trace;
    using Audit = Program::Audit;

    struct LayerState {
        DeviceBuffer window, latents, keys, tail_values, tail_logits;
    };

    struct Coefficients {
        Tensor pre, post, comb;
    };

    const Model& model;
    DeviceContext& device;
    const TextConfig& c;
    DeviceSegment ownership;
    std::uint32_t ordinal;
    DeviceBuffer carry;
    Tensor residual, previous, topk, candidates;
    bool has_previous = false;
    std::vector<std::vector<std::int32_t>> route_prediction;
    SegmentExecution* following = nullptr;
    std::uint32_t capacity, next = 0;
    bool poisoned = false;
    Trace trace;
    Audit audit;
    ProgramOptions options;
    ProgramStats counters;
    std::unique_ptr<ExpertResidency> residency;
    std::vector<LayerState> layers;
    DeviceArena workspace;
    DeviceBuffer metadata{64}, frequency_window, frequency_compressed, expert_device, engram_device;
    EngramRows engram_rows;
    EngramRows::Workspace engram_workspace;
    EngramHasher::History history;
    std::vector<std::uint64_t> hashes;
    std::vector<std::byte> engram_host, expert_host, read_ring;
    std::map<std::size_t, ReadOnlyFile> files;
    std::uint64_t read_bytes = 0;
    Tensor token, position, sequence, count, group_position, compressed_position, source_row, one;
    Tensor row_ids;

    SegmentExecution(const Model& source, DeviceContext& execution_device, DeviceSegment range,
                     std::uint32_t segment, std::uint32_t context, Trace hook, Audit audit_hook,
                     ProgramOptions execution_options, bool source_service)
        : model(source), device(execution_device), c(source.config()), ownership(range),
          ordinal(segment), route_prediction(c.num_hidden_layers), capacity(context),
          trace(std::move(hook)), audit(std::move(audit_hook)), options(execution_options),
          workspace(workspace_capacity(source, execution_device, context)),
          engram_rows(source.storage(), c.engram), engram_workspace(c.engram.columns()),
          hashes(source.hasher().rows_per_token()),
          engram_host(c.engram.columns() * EngramRows::row_bytes), read_ring(65 * 4096) {
        device.bind_to_current_thread();
        auto* words         = static_cast<std::int32_t*>(metadata.p);
        token               = Tensor(words, DType::I32, {1});
        position            = Tensor(words + 1, DType::I32, {1});
        sequence            = Tensor(words + 2, DType::I32, {1});
        count               = Tensor(words + 3, DType::I32, {1});
        group_position      = Tensor(words + 4, DType::I32, {1});
        compressed_position = Tensor(words + 5, DType::I32, {1});
        source_row          = Tensor(words + 6, DType::I32, {1});
        one                 = Tensor(words + 7, DType::FP32, {1, 1});
        std::array<std::int32_t, 16> initial{};
        const float unit = 1;
        std::memcpy(&initial[7], &unit, 4);
        metadata.copy_from_host(initial.data(), sizeof(initial));
        std::vector<std::int32_t> ids(c.engram.columns());
        for (std::size_t index = 0; index < ids.size(); ++index) {
            ids[index] = static_cast<int>(index);
        }
        engram_device = DeviceBuffer(engram_host.size() + ids.size() * 4 + 256);
        auto* ids_pointer =
            static_cast<std::byte*>(engram_device.p) + ((engram_host.size() + 255) / 256) * 256;
        engram_device.copy_from_host(ids.data(), ids.size() * 4,
                                     ids_pointer - static_cast<std::byte*>(engram_device.p));
        row_ids             = Tensor(ids_pointer, DType::I32, {static_cast<int>(ids.size()), 1});
        const auto window_f = frequencies(c, false), compressed_f = frequencies(c, true);
        frequency_window     = DeviceBuffer(window_f.size() * 4);
        frequency_compressed = DeviceBuffer(compressed_f.size() * 4);
        frequency_window.copy_from_host(window_f.data(), window_f.size() * 4);
        frequency_compressed.copy_from_host(compressed_f.data(), compressed_f.size() * 4);
        const auto aligned        = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
        const auto residual_bytes = aligned(std::size_t(c.hc_mult) * c.hidden_size * 4);
        const auto previous_bytes = aligned(std::size_t(c.hc_mult) * 4);
        const auto topk_bytes     = aligned(std::size_t(c.index_topk) * 4);
        const auto blocks = (capacity + c.candidate_block_size - 1) / c.candidate_block_size;
        const auto candidate_bytes = aligned(std::size_t((blocks + 31) / 32) * 4);
        carry = DeviceBuffer(residual_bytes + previous_bytes + topk_bytes + candidate_bytes);
        auto* carry_bytes = static_cast<std::byte*>(carry.p);
        residual          = matrix(carry_bytes, DType::FP32, c.hc_mult * c.hidden_size);
        previous          = matrix(carry_bytes + residual_bytes, DType::FP32, c.hc_mult);
        topk = matrix(carry_bytes + residual_bytes + previous_bytes, DType::I32, c.index_topk);
        candidates = matrix(carry_bytes + residual_bytes + previous_bytes + topk_bytes, DType::I32,
                            (blocks + 31) / 32);
        std::vector<bool> needed(c.num_hidden_layers, false);
        for (auto layer = ownership.begin; layer < ownership.end; ++layer) {
            const auto source_layer = c.kv_source_of(layer);
            if (source_layer >= 0) { needed[source_layer] = true; }
        }
        std::size_t largest = 0;
        for (std::uint32_t layer = 0; layer < c.num_hidden_layers; ++layer) {
            LayerState state;
            const bool local = layer >= ownership.begin && layer < ownership.end;
            if (local) {
                state.window = DeviceBuffer(std::size_t(c.head_dim) * c.sliding_window * 2);
            }
            if (c.kv_source[layer] && needed[layer]) {
                state.latents = DeviceBuffer(std::size_t(c.head_dim) * capacity * 2);
                state.keys    = DeviceBuffer(std::size_t(c.index_head_dim) * capacity * 2);
                if (c.compress_ratios[layer] == 2) {
                    state.tail_values = DeviceBuffer(std::size_t(c.head_dim) * 2 * 4);
                    state.tail_logits = DeviceBuffer(state.tail_values.bytes);
                }
            }
            layers.push_back(std::move(state));
            if (local) {
                largest = std::max<std::size_t>(largest, model.storage().expert(layer, 0).bytes());
            }
        }
        if (source_service) {
            const auto& segment = ownership;
            residency =
                std::make_unique<ExpertResidency>(model.storage(), segment.begin, segment.end,
                                                  c.num_experts, device, options.experts);
        } else {
            expert_device = DeviceBuffer(largest + 512);
            expert_host.resize(largest);
        }
        reset();
    }

    ~SegmentExecution() {
        device.bind_to_current_thread_noexcept();
        cudaStreamSynchronize(device.stream);
    }

    cudaStream_t stream() const { return device.stream; }

    template <typename Function>
    void timed(double& seconds, Function&& function) {
        if (!options.profile) {
            function();
            return;
        }
        device.synchronize();
        const auto started = std::chrono::steady_clock::now();
        function();
        device.synchronize();
        seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }

    Tensor alloc(DType type, int width) { return workspace.alloc(type, {width, 1}); }

    Tensor vector(const std::string& name) const { return model.tensor(name); }

    Tensor frequencies_for(std::uint32_t layer) {
        return Tensor(c.compress_ratios[layer] ? frequency_compressed.p : frequency_window.p,
                      DType::FP32, {static_cast<int>(c.rope_dim / 2)});
    }

    Tensor bank(DeviceBuffer& buffer, int width, int rows, DType type = DType::BF16) {
        return Tensor(buffer.p, type, {width, rows, 1});
    }

    void scalar(Tensor target, std::int32_t value) { ops::set_i32_scalar(target, value, stream()); }

    void reset() {
        device.bind_to_current_thread();
        device.synchronize();
        if (residency) { residency->cancel_prefetch(); }
        for (auto& state : layers) {
            for (auto* buffer : {&state.window, &state.latents, &state.keys, &state.tail_values,
                                 &state.tail_logits}) {
                if (buffer->bytes) {
                    CUDA_CHECK(cudaMemsetAsync(buffer->p, 0, buffer->bytes, stream()));
                }
            }
        }
        device.synchronize();
        next     = 0;
        poisoned = false;
        history  = {};
        carry.fill();
        for (auto& prediction : route_prediction) { prediction.clear(); }
    }

    void project(const Tensor& input, const std::string& name, Tensor& out) {
        ops::projection_fp32(input, model.weight(name), out, stream());
    }

    std::vector<float> snapshot(const Tensor& value) {
        device.synchronize();
        std::vector<float> result(value.numel());
        if (value.dtype == DType::FP32) {
            CUDA_CHECK(
                cudaMemcpy(result.data(), value.data, value.bytes(), cudaMemcpyDeviceToHost));
        } else if (value.dtype == DType::BF16) {
            std::vector<std::uint16_t> bits(value.numel());
            CUDA_CHECK(cudaMemcpy(bits.data(), value.data, value.bytes(), cudaMemcpyDeviceToHost));
            for (std::size_t index = 0; index < bits.size(); ++index) {
                result[index] = std::bit_cast<float>(std::uint32_t(bits[index]) << 16);
            }
        } else {
            throw std::logic_error("DeepSeek audit: unsupported snapshot dtype");
        }
        return result;
    }

    void audit_sublayer(std::uint32_t layer, bool attention, std::span<const float> before,
                        const Tensor& input, const Tensor& output, const Coefficients& coefficients,
                        const Tensor& after, const Tensor* route_ids = nullptr,
                        const Tensor* route_weights = nullptr) {
        if (!audit) { return; }
        const auto x = snapshot(input), y = snapshot(output), pre = snapshot(coefficients.pre),
                   post = snapshot(coefficients.post), comb = snapshot(coefficients.comb),
                   residual = snapshot(after);
        std::vector<std::int32_t> ids;
        std::vector<float> weights;
        if (route_ids != nullptr && route_weights != nullptr) {
            ids.resize(route_ids->numel());
            CUDA_CHECK(cudaMemcpy(ids.data(), route_ids->data, route_ids->bytes(),
                                  cudaMemcpyDeviceToHost));
            weights = snapshot(*route_weights);
        }
        audit({next, layer, attention, before, x, y, pre, post, comb, residual, ids, weights});
    }

    Tensor normalize(const Tensor& input, const std::string& name, Tensor* wide = nullptr,
                     const Tensor* mix = nullptr, int streams = 1) {
        auto result = alloc(DType::BF16, static_cast<int>(model.tensor(name).numel()));
        ops::manifold_hc_pre_norm(input, mix, vector(name), streams, c.rms_norm_eps, result, wide,
                                  stream());
        return result;
    }

    Coefficients coefficients(const Tensor& residual, const std::string& prefix) {
        Coefficients result{alloc(DType::FP32, c.hc_mult), alloc(DType::FP32, c.hc_mult),
                            alloc(DType::FP32, c.hc_mult * c.hc_mult)};
        auto mixes = alloc(DType::FP32, c.hc_mixes());
        project(residual, prefix + "fn", mixes);
        ops::manifold_hc_coefficients(residual, mixes, vector(prefix + "scale"),
                                      vector(prefix + "base"), c.hc_mult, c.rms_norm_eps, c.hc_eps,
                                      c.hc_sinkhorn_iters, result.pre, result.post, result.comb,
                                      stream());
        return result;
    }

    void rotate(Tensor& values, const Tensor& positions, const Tensor& freq, int heads,
                bool inverse = false) {
        Tensor shaped(values.data, values.dtype, {values.ne[0] / heads, heads, 1});
        ops::rotary_tail(shaped, positions, freq, c.rope_dim, inverse, shaped, stream());
    }

    void round(Tensor& values, ops::BlockFloatRounding type) {
        ops::block_float_round(values, type, values, stream());
    }

    void engram(std::uint32_t layer, Tensor& residual, const std::string& prefix) {
        const auto index = c.engram.index(layer);
        if (index < 0) { return; }
        const auto rows = std::span<const std::uint64_t>(hashes).subspan(
            std::size_t(index) * c.engram.columns(), c.engram.columns());
        engram_rows.read(layer, rows, engram_host, engram_workspace);
        device.synchronize();
        engram_device.copy_from_host(engram_host.data(), engram_host.size());
        const StoredMatrix stored{
            0, 0, engram_host.size(), QType::GGUF_IQ4_NL, {c.engram.columns(), c.engram.head_dim}};
        const auto packed = record_weight(stored, engram_device.p);
        auto row_vectors  = alloc(DType::BF16, c.engram.columns() * c.engram.head_dim);
        auto keys_values  = alloc(DType::FP32, (c.hc_mult + 1) * c.hidden_size);
        const EngramBlock block(model.weight(prefix + "projection"), vector(prefix + "gate"),
                                c.hc_mult, c.rms_norm_eps);
        block.execute(packed, row_ids, residual, row_vectors, keys_values, stream());
    }

    void compress(std::uint32_t layer, const Tensor& input, const std::string& prefix,
                  const Tensor& freq) {
        const int ratio = c.compress_ratios[layer];
        auto& state     = layers[layer];
        auto values = alloc(DType::FP32, c.head_dim), logits = alloc(DType::FP32, c.head_dim),
             latent        = alloc(DType::BF16, c.head_dim);
        auto tail_values   = bank(state.tail_values, c.head_dim, 2, DType::FP32),
             tail_logits   = bank(state.tail_logits, c.head_dim, 2, DType::FP32);
        const Weight* gate = ratio == 2 ? &model.weight(prefix + "compressor/gate") : nullptr;
        const CompressorBlock compressor(model.weight(prefix + "compressor/kv"), gate,
                                         vector(prefix + "compressor/norm"), ratio, c.rms_norm_eps);
        compressor.execute(input, position, sequence, ratio == 2 ? &tail_values : nullptr,
                           ratio == 2 ? &tail_logits : nullptr, values,
                           ratio == 2 ? &logits : nullptr, latent, stream());
        if (ratio == 2) {
            ops::paired_ring_write(values, logits, position, sequence, source_row, tail_values,
                                   tail_logits, stream());
        }
        if ((next + 1) % ratio != 0) { return; }
        auto key_raw = alloc(DType::FP32, c.index_head_dim);
        project(latent, prefix + "indexer/key", key_raw);
        auto key      = normalize(key_raw, prefix + "indexer/key_norm");
        const int row = static_cast<int>((next + 1) / ratio - 1);
        scalar(group_position, row * ratio);
        scalar(compressed_position, row);
        rotate(key, group_position, freq, 1);
        round(key, ops::BlockFloatRounding::E2M1_E8M0);
        rotate(latent, group_position, freq, 1);
        round(latent, ops::BlockFloatRounding::E2M1_E4M3);
        auto keys    = bank(state.keys, c.index_head_dim, capacity),
             latents = bank(state.latents, c.head_dim, capacity);
        ops::mqa_ring_write(key, compressed_position, sequence, keys, stream());
        ops::mqa_ring_write(latent, compressed_position, sequence, latents, stream());
    }

    void index(std::uint32_t layer, const Tensor& qr, const Tensor& input,
               const std::string& prefix, const Tensor& freq, Tensor& topk, Tensor& candidates) {
        const auto source = c.kv_source_of(layer);
        if (source < 0) { throw std::runtime_error("DeepSeek: missing compressed cache owner"); }
        auto query_raw = alloc(DType::FP32, c.index_heads * c.index_head_dim),
             query     = alloc(DType::BF16, c.index_heads * c.index_head_dim),
             weights = alloc(DType::FP32, c.index_heads), scores = alloc(DType::FP32, capacity);
        project(qr, prefix + "indexer/query", query_raw);
        ops::cast_fp32_to_bf16(query_raw, query, stream());
        rotate(query, position, freq, c.index_heads);
        round(query, ops::BlockFloatRounding::E2M1_E8M0);
        project(input, prefix + "indexer/weights", weights);
        scalar(count, static_cast<int>((next + 1) / c.compress_ratios[layer]));
        const auto keys = bank(layers[source].keys, c.index_head_dim, capacity);
        const auto shaped =
            query.reshape({static_cast<int>(c.index_head_dim), static_cast<int>(c.index_heads), 1});
        const Tensor* mask = static_cast<int>(layer) > c.candidate_source && c.candidate_source >= 0
                                 ? &candidates
                                 : nullptr;
        ops::weighted_relu_scores(shaped, weights, keys, count, sequence,
                                  1 / std::sqrt(float(c.index_head_dim)) /
                                      std::sqrt(float(c.index_heads)),
                                  mask, c.candidate_block_size, scores, stream());
        if (static_cast<int>(layer) == c.candidate_source) {
            auto scratch = alloc(DType::FP32,
                                 (capacity + c.candidate_block_size - 1) / c.candidate_block_size);
            ops::prefix_block_candidates(scores, count, c.candidate_block_size, c.candidate_blocks,
                                         candidates, scratch, stream());
        }
        ops::prefix_topk(scores, count, topk, stream());
    }

    void attention(std::uint32_t layer, Tensor& residual, const Tensor* previous,
                   const Coefficients& coefficients, Tensor& topk, Tensor& candidates,
                   const std::string& prefix) {
        auto scope           = workspace.scope();
        const auto before    = audit ? snapshot(residual) : std::vector<float>{};
        const auto attention = prefix + "attention/";
        const auto freq      = frequencies_for(layer);
        auto input32         = alloc(DType::FP32, c.hidden_size);
        auto input = normalize(residual, prefix + "attention_norm", &input32, previous, c.hc_mult);
        auto query_a = alloc(DType::FP32, c.q_lora_rank), kv_raw = alloc(DType::FP32, c.head_dim);
        project(input, attention + "query_a", query_a);
        project(input, attention + "kv", kv_raw);
        auto qr32 = alloc(DType::FP32, c.q_lora_rank);
        auto qr   = normalize(query_a, attention + "query_a_norm", &qr32);
        auto kv   = normalize(kv_raw, attention + "kv_norm");
        rotate(kv, position, freq, 1);
        round(kv, ops::BlockFloatRounding::E4M3_E8M0);
        auto window = bank(layers[layer].window, c.head_dim, c.sliding_window);
        ops::mqa_ring_write(kv, position, sequence, window, stream());
        auto query_raw = alloc(DType::FP32, c.num_attention_heads * c.head_dim),
             query     = alloc(DType::BF16, c.num_attention_heads * c.head_dim);
        project(qr, attention + "query_b", query_raw);
        ops::cast_fp32_to_bf16(query_raw, query, stream());
        rotate(query, position, freq, c.num_attention_heads);
        if (c.kv_source[layer]) { compress(layer, input, attention, freq); }
        if (c.index_source[layer]) {
            index(layer, qr32, input32, attention, freq, topk, candidates);
        }
        const auto source = c.kv_source_of(layer);
        Tensor latents;
        if (c.compress_ratios[layer]) {
            latents = bank(layers[source].latents, c.head_dim, capacity);
        }
        auto output             = alloc(DType::BF16, c.num_attention_heads * c.head_dim);
        const auto shaped_query = query.reshape(
            {static_cast<int>(c.head_dim), static_cast<int>(c.num_attention_heads), 1});
        auto shaped_output = output.reshape(
            {static_cast<int>(c.head_dim), static_cast<int>(c.num_attention_heads), 1});
        ops::sparse_mqa(shaped_query, window, position, sequence, vector(attention + "sinks"),
                        c.sliding_window, c.compress_ratios[layer] ? &latents : nullptr,
                        c.compress_ratios[layer] ? &topk : nullptr,
                        1 / std::sqrt(float(c.head_dim)), shaped_output, stream());
        rotate(output, position, freq, c.num_attention_heads, true);
        round(output, ops::BlockFloatRounding::E4M3_E8M0);
        auto latent           = alloc(DType::FP32, c.o_groups * c.o_lora_rank);
        const auto& whole     = model.weight(attention + "output_a");
        const int group_width = c.num_attention_heads * c.head_dim / c.o_groups;
        for (std::uint32_t group = 0; group < c.o_groups; ++group) {
            auto part            = whole;
            const auto row_bytes = whole.payload_bytes / whole.n;
            part.qdata =
                static_cast<const std::byte*>(whole.qdata) + group * c.o_lora_rank * row_bytes;
            part.n = part.shape[0] = part.padded_shape[0] = c.o_lora_rank;
            Tensor grouped(static_cast<std::uint16_t*>(output.data) + group * group_width,
                           DType::BF16, {group_width, 1});
            auto result = matrix(static_cast<float*>(latent.data) + group * c.o_lora_rank,
                                 DType::FP32, c.o_lora_rank);
            ops::projection_fp32(grouped, part, result, stream());
        }
        auto latent16 = alloc(DType::BF16, c.o_groups * c.o_lora_rank),
             result   = alloc(DType::FP32, c.hidden_size);
        ops::cast_fp32_to_bf16(latent, latent16, stream());
        project(latent16, attention + "output_b", result);
        ops::manifold_hc_post(result, coefficients.post, coefficients.comb, c.hc_mult, residual,
                              stream());
        audit_sublayer(layer, true, before, input, result, coefficients, residual);
    }

    void read_matrix(const StoredMatrix& stored, std::span<std::byte> destination) {
        auto found = files.find(stored.file);
        if (found == files.end()) {
            found = files
                        .emplace(stored.file, ReadOnlyFile(model.storage().file_path(stored.file),
                                                           FileMapping::None))
                        .first;
        }
        auto& file = found->second;
        if (destination.size() != stored.bytes || stored.offset > file.current_bytes() ||
            stored.bytes > file.current_bytes() - stored.offset) {
            throw std::runtime_error("DeepSeek: original expert matrix outside GGUF source");
        }
        const auto address = reinterpret_cast<std::uintptr_t>(read_ring.data());
        auto* aligned      = read_ring.data() + ((4096 - address % 4096) % 4096);
        std::size_t copied = 0;
        while (copied < destination.size()) {
            const auto at    = stored.offset + copied;
            const auto block = at / 4096 * 4096;
            const auto skip  = static_cast<std::size_t>(at - block);
            const auto wanted =
                std::min<std::size_t>(destination.size() - copied, 64 * 4096 - skip);
            const auto requested = (skip + wanted + 4095) / 4096 * 4096;
            const auto received  = file.read_direct(block, {aligned, requested});
            if (received < skip + wanted) {
                throw std::runtime_error("DeepSeek: short original expert read");
            }
            std::memcpy(destination.data() + copied, aligned + skip, wanted);
            copied += wanted;
            read_bytes += received;
        }
    }

    ExpertBlock expert(std::uint32_t layer, std::uint32_t id) {
        if (residency) {
            const auto weights = residency->load(layer, id);
            return ExpertBlock(weights[0], weights[1], weights[2], c.swiglu_limit);
        }
        const auto stored = model.storage().expert(layer, id);
        std::array<Weight, 3> weights;
        std::size_t host_offset = 0, device_offset = 0, role = 0;
        ++counters.experts.requests;
        ++counters.experts.source_loads;
        const auto waited = std::chrono::steady_clock::now();
        device.synchronize();
        if (options.profile) {
            counters.experts.wait_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - waited).count();
        }
        for (const auto* part : {&stored.gate, &stored.up, &stored.down}) {
            auto destination = std::span<std::byte>(expert_host).subspan(host_offset, part->bytes);
            const auto reading = std::chrono::steady_clock::now();
            read_matrix(*part, destination);
            const auto uploading = std::chrono::steady_clock::now();
            expert_device.copy_from_host(destination.data(), destination.size(), device_offset);
            if (options.profile) {
                counters.experts.source_seconds +=
                    std::chrono::duration<double>(uploading - reading).count();
                counters.experts.upload_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - uploading)
                        .count();
            }
            counters.experts.upload_bytes += destination.size();
            weights[role++] =
                record_weight(*part, static_cast<std::byte*>(expert_device.p) + device_offset);
            host_offset += part->bytes;
            device_offset = (device_offset + part->bytes + 255) / 256 * 256;
        }
        return ExpertBlock(weights[0], weights[1], weights[2], c.swiglu_limit);
    }

    void ffn(std::uint32_t layer, Tensor& residual, const Tensor& previous,
             const Coefficients& coefficients, const std::string& prefix) {
        auto scope        = workspace.scope();
        const auto before = audit ? snapshot(residual) : std::vector<float>{};
        const auto moe    = prefix + "moe/";
        auto input32      = alloc(DType::FP32, c.hidden_size);
        auto input  = normalize(residual, prefix + "ffn_norm", &input32, &previous, c.hc_mult);
        auto logits = alloc(DType::FP32, c.num_experts), ids = alloc(DType::I32, c.top_k_experts),
             weights = alloc(DType::FP32, c.top_k_experts);
        project(input32, moe + "router", logits);
        ops::sqrt_softplus_topk(logits, vector(moe + "router_bias"), c.top_k_experts,
                                c.routed_scaling_factor, ids, weights, stream());
        auto gate_up    = alloc(DType::FP32, 2 * c.moe_intermediate_size),
             activation = alloc(DType::BF16, c.moe_intermediate_size),
             result = alloc(DType::FP32, c.hidden_size), routed = alloc(DType::FP32, c.hidden_size);
        const ExpertBlock shared(model.weight(moe + "shared_gate"), model.weight(moe + "shared_up"),
                                 model.weight(moe + "shared_down"), c.swiglu_limit);
        timed(counters.shared_expert_seconds,
              [&] { shared.execute(input, gate_up, activation, result, stream()); });
        device.synchronize();
        std::vector<std::int32_t> chosen(c.top_k_experts);
        CUDA_CHECK(cudaMemcpy(chosen.data(), ids.data, chosen.size() * 4, cudaMemcpyDeviceToHost));
        if (residency) { residency->touch(layer, chosen); }
        route_prediction[layer] = chosen;
        for (std::uint32_t route = 0; route < c.top_k_experts; ++route) {
            if (chosen[route] < 0 || chosen[route] >= static_cast<int>(c.num_experts)) {
                throw std::runtime_error("DeepSeek: routing selected invalid expert");
            }
            const auto block = expert(layer, chosen[route]);
            timed(counters.routed_compute_seconds,
                  [&] { block.execute(input, gate_up, activation, routed, stream()); });
            const auto scale = matrix(static_cast<float*>(weights.data) + route, DType::FP32, 1);
            ops::manifold_hc_post(routed, scale, one, 1, result, stream());
        }
        ops::manifold_hc_post(result, coefficients.post, coefficients.comb, c.hc_mult, residual,
                              stream());
        audit_sublayer(layer, false, before, input, result, coefficients, residual, &ids, &weights);
    }

    struct PromptFrame {
        DeviceBuffer columns;
        std::vector<std::vector<std::uint64_t>> hashes;
        std::uint32_t begin, count;
    };

    std::unique_ptr<PromptFrame> prepare_prompt(std::span<const std::int32_t> tokens) {
        device.bind_to_current_thread();
        auto frame = std::make_unique<PromptFrame>();
        if (residency) { residency->cancel_prefetch(); }
        frame->begin   = next;
        frame->count   = static_cast<std::uint32_t>(tokens.size());
        frame->columns = DeviceBuffer(carry.bytes * tokens.size());
        frame->hashes.reserve(tokens.size());
        for (std::size_t column = 0; column < tokens.size(); ++column) {
            next = frame->begin + static_cast<std::uint32_t>(column);
            begin_token(tokens[column]);
            frame->hashes.push_back(hashes);
            CUDA_CHECK(
                cudaMemcpyAsync(static_cast<std::byte*>(frame->columns.p) + column * carry.bytes,
                                carry.p, carry.bytes, cudaMemcpyDeviceToDevice, stream()));
        }
        next = frame->begin;
        return frame;
    }

    void prompt_column(PromptFrame& frame, std::uint32_t column, bool store) {
        auto* address =
            static_cast<std::byte*>(frame.columns.p) + std::size_t(column) * carry.bytes;
        CUDA_CHECK(cudaMemcpyAsync(store ? address : carry.p, store ? carry.p : address,
                                   carry.bytes, cudaMemcpyDeviceToDevice, stream()));
    }

    struct PromptMoe {
        DeviceBuffer input, ids, weights, result, routed, coefficients;
        std::vector<std::int32_t> chosen;
        std::uint32_t columns;

        PromptMoe(const TextConfig& config, std::uint32_t count, bool route_storage = true)
            : input(std::size_t(count) * config.hidden_size * 2),
              ids(std::size_t(count) * config.top_k_experts * 4), weights(ids.bytes),
              result(std::size_t(count) * config.hidden_size * 4),
              routed(route_storage ? result.bytes * config.top_k_experts : 0),
              coefficients(std::size_t(count) * (config.hc_mult + config.hc_mult * config.hc_mult) *
                           4),
              chosen(std::size_t(count) * config.top_k_experts), columns(count) {}
    };

    void execute_prompt_experts(std::uint32_t layer, PromptMoe& moe,
                                const std::array<Weight, 3>& shared_weights,
                                ExpertResidency* borrowed = nullptr) {
        device.bind_to_current_thread();
        workspace.reset();
        const auto groups =
            group_expert_routes(moe.chosen, moe.columns, c.top_k_experts, c.num_experts);
        constexpr std::uint32_t tile = 128;
        auto input   = workspace.alloc(DType::BF16, {static_cast<int>(c.hidden_size), int(tile)});
        auto gate_up = workspace.alloc(DType::FP32, {int(2 * c.moe_intermediate_size), int(tile)});
        auto activation = workspace.alloc(DType::BF16, {int(c.moe_intermediate_size), int(tile)});
        auto output     = workspace.alloc(DType::FP32, {int(c.hidden_size), int(tile)});
        const ExpertBlock shared(shared_weights[0], shared_weights[1], shared_weights[2],
                                 c.swiglu_limit);
        for (std::uint32_t begin = 0; begin < moe.columns; begin += tile) {
            const auto count = std::min(tile, moe.columns - begin);
            Tensor batch(static_cast<std::byte*>(moe.input.p) +
                             std::size_t(begin) * c.hidden_size * 2,
                         DType::BF16, {int(c.hidden_size), int(count)});
            Tensor result(static_cast<std::byte*>(moe.result.p) +
                              std::size_t(begin) * c.hidden_size * 4,
                          DType::FP32, {int(c.hidden_size), int(count)});
            auto gate_batch       = gate_up.slice(1, 0, count);
            auto activation_batch = activation.slice(1, 0, count);
            timed(counters.shared_expert_seconds,
                  [&] { shared.execute(batch, gate_batch, activation_batch, result, stream()); });
        }
        auto* cache = borrowed ? borrowed : residency.get();
        if (cache) {
            for (std::uint32_t column = 0; column < moe.columns; ++column) {
                cache->touch(layer,
                             std::span<const std::int32_t>(moe.chosen)
                                 .subspan(std::size_t(column) * c.top_k_experts, c.top_k_experts));
            }
        }
        for (std::uint32_t id = 0; id < c.num_experts; ++id) {
            const auto& jobs = groups[id];
            if (jobs.empty()) { continue; }
            const auto block = borrowed ? [&] {
                const auto weights = borrowed->load(layer, id);
                return ExpertBlock(weights[0], weights[1], weights[2], c.swiglu_limit);
            }()
                                        : expert(layer, id);
            for (std::size_t begin = 0; begin < jobs.size(); begin += tile) {
                const auto count = std::min<std::size_t>(tile, jobs.size() - begin);
                for (std::size_t row = 0; row < count; ++row) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::byte*>(input.data) + row * c.hidden_size * 2,
                        static_cast<std::byte*>(moe.input.p) +
                            std::size_t(jobs[begin + row].column) * c.hidden_size * 2,
                        std::size_t(c.hidden_size) * 2, cudaMemcpyDeviceToDevice, stream()));
                }
                auto batch       = input.slice(1, 0, static_cast<int>(count));
                auto gates       = gate_up.slice(1, 0, static_cast<int>(count));
                auto activations = activation.slice(1, 0, static_cast<int>(count));
                auto result      = output.slice(1, 0, static_cast<int>(count));
                timed(counters.routed_compute_seconds,
                      [&] { block.execute(batch, gates, activations, result, stream()); });
                for (std::size_t row = 0; row < count; ++row) {
                    const auto job = jobs[begin + row];
                    const auto target =
                        (std::size_t(job.column) * c.top_k_experts + job.rank) * c.hidden_size;
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<float*>(moe.routed.p) + target,
                        static_cast<float*>(output.data) + row * c.hidden_size,
                        std::size_t(c.hidden_size) * 4, cudaMemcpyDeviceToDevice, stream()));
                }
            }
        }
        for (std::uint32_t column = 0; column < moe.columns; ++column) {
            auto result =
                matrix(static_cast<float*>(moe.result.p) + std::size_t(column) * c.hidden_size,
                       DType::FP32, c.hidden_size);
            for (std::uint32_t rank = 0; rank < c.top_k_experts; ++rank) {
                auto routed =
                    matrix(static_cast<float*>(moe.routed.p) +
                               (std::size_t(column) * c.top_k_experts + rank) * c.hidden_size,
                           DType::FP32, c.hidden_size);
                const auto scale = matrix(static_cast<float*>(moe.weights.p) +
                                              std::size_t(column) * c.top_k_experts + rank,
                                          DType::FP32, 1);
                ops::manifold_hc_post(routed, scale, one, 1, result, stream());
            }
        }
    }

    template <typename Execute>
    void run_prompt(PromptFrame& frame, std::span<const std::int32_t> tokens, bool local_moe,
                    Execute&& execute) {
        device.bind_to_current_thread();
        PromptMoe moe(c, frame.count, local_moe);
        for (auto layer = ownership.begin; layer < ownership.end; ++layer) {
            const auto prefix = "text/layers/" + std::to_string(layer) + "/";
            for (std::uint32_t column = 0; column < frame.count; ++column) {
                workspace.reset();
                next = frame.begin + column;
                scalar(token, tokens[column]);
                scalar(position, next);
                hashes = frame.hashes[column];
                prompt_column(frame, column, false);
                engram(layer, residual, prefix + "engram/");
                const auto attention_coefficients =
                    coefficients(residual, prefix + "hc_attention/");
                timed(counters.attention_seconds, [&] {
                    attention(layer, residual, layer ? &previous : nullptr, attention_coefficients,
                              topk, candidates, prefix);
                });
                const auto ffn_coefficients = coefficients(residual, prefix + "hc_ffn/");
                auto input32                = alloc(DType::FP32, c.hidden_size);
                auto input                  = normalize(residual, prefix + "ffn_norm", &input32,
                                                        &attention_coefficients.pre, c.hc_mult);
                auto logits                 = alloc(DType::FP32, c.num_experts);
                auto ids                    = alloc(DType::I32, c.top_k_experts);
                auto weights                = alloc(DType::FP32, c.top_k_experts);
                project(input32, prefix + "moe/router", logits);
                ops::sqrt_softplus_topk(logits, vector(prefix + "moe/router_bias"), c.top_k_experts,
                                        c.routed_scaling_factor, ids, weights, stream());
                const auto copy = [&](void* target, const Tensor& source) {
                    CUDA_CHECK(cudaMemcpyAsync(target, source.data, source.bytes(),
                                               cudaMemcpyDeviceToDevice, stream()));
                };
                copy(static_cast<std::uint16_t*>(moe.input.p) + std::size_t(column) * c.hidden_size,
                     input);
                copy(static_cast<std::int32_t*>(moe.ids.p) + std::size_t(column) * c.top_k_experts,
                     ids);
                copy(static_cast<float*>(moe.weights.p) + std::size_t(column) * c.top_k_experts,
                     weights);
                auto* coefficients = static_cast<float*>(moe.coefficients.p) +
                                     std::size_t(column) * (c.hc_mult + c.hc_mult * c.hc_mult);
                copy(coefficients, ffn_coefficients.post);
                copy(coefficients + c.hc_mult, ffn_coefficients.comb);
                copy(previous.data, ffn_coefficients.pre);
                prompt_column(frame, column, true);
            }
            device.synchronize();
            CUDA_CHECK(
                cudaMemcpy(moe.chosen.data(), moe.ids.p, moe.ids.bytes, cudaMemcpyDeviceToHost));
            execute(layer, moe);
            device.bind_to_current_thread();
            for (std::uint32_t column = 0; column < frame.count; ++column) {
                workspace.reset();
                next = frame.begin + column;
                prompt_column(frame, column, false);
                const auto before = audit ? snapshot(residual) : std::vector<float>{};
                auto input        = matrix(static_cast<std::uint16_t*>(moe.input.p) +
                                               std::size_t(column) * c.hidden_size,
                                           DType::BF16, c.hidden_size);
                auto result =
                    matrix(static_cast<float*>(moe.result.p) + std::size_t(column) * c.hidden_size,
                           DType::FP32, c.hidden_size);

                auto* saved = static_cast<float*>(moe.coefficients.p) +
                              std::size_t(column) * (c.hc_mult + c.hc_mult * c.hc_mult);
                const Coefficients coefficients{
                    previous, matrix(saved, DType::FP32, c.hc_mult),
                    matrix(saved + c.hc_mult, DType::FP32, c.hc_mult * c.hc_mult)};
                ops::manifold_hc_post(result, coefficients.post, coefficients.comb, c.hc_mult,
                                      residual, stream());
                auto ids     = matrix(static_cast<std::int32_t*>(moe.ids.p) +
                                          std::size_t(column) * c.top_k_experts,
                                      DType::I32, c.top_k_experts);
                auto weights = matrix(static_cast<float*>(moe.weights.p) +
                                          std::size_t(column) * c.top_k_experts,
                                      DType::FP32, c.top_k_experts);
                audit_sublayer(layer, false, before, input, result, coefficients, residual, &ids,
                               &weights);
                record_layer(layer);
                prompt_column(frame, column, true);
            }
            route_prediction[layer].assign(moe.chosen.end() - c.top_k_experts, moe.chosen.end());
        }
        next = frame.begin + frame.count;
        workspace.reset();
    }

    void begin_token(std::int32_t id) {
        device.bind_to_current_thread();
        workspace.reset();
        scalar(token, id);
        scalar(position, static_cast<std::int32_t>(next));
        model.hasher().rows(history, {&id, 1}, hashes);
        has_previous = ownership.begin != 0;
        if (ownership.begin == 0) {
            auto embedding = alloc(DType::FP32, c.hidden_size);
            ops::embedding(token, model.weight("text/token_embedding"), embedding, stream());
            ops::manifold_hc_expand(embedding, c.hc_mult, residual, stream());
        }
    }

    void run_layers() {
        device.bind_to_current_thread();
        for (auto layer = ownership.begin; layer < ownership.end; ++layer) {
            auto* lookahead = layer + 1 < ownership.end ? this : following;
            if (lookahead && lookahead->residency) {
                lookahead->residency->prefetch(layer + 1, lookahead->route_prediction[layer + 1]);
            }
            auto scope        = workspace.scope();
            const auto prefix = "text/layers/" + std::to_string(layer) + "/";
            engram(layer, residual, prefix + "engram/");
            const auto attention_coefficients = coefficients(residual, prefix + "hc_attention/");
            timed(counters.attention_seconds, [&] {
                attention(layer, residual, has_previous ? &previous : nullptr,
                          attention_coefficients, topk, candidates, prefix);
            });
            const auto ffn_coefficients = coefficients(residual, prefix + "hc_ffn/");
            ffn(layer, residual, attention_coefficients.pre, ffn_coefficients, prefix);
            CUDA_CHECK(cudaMemcpyAsync(previous.data, ffn_coefficients.pre.data, previous.bytes(),
                                       cudaMemcpyDeviceToDevice, stream()));
            has_previous = true;
            record_layer(layer);
        }
    }

    void record_layer(std::uint32_t layer) {
        if (!trace && !options.check_layer_finite) { return; }
        const auto started = std::chrono::steady_clock::now();
        const auto values  = snapshot(residual);
        if (!std::all_of(values.begin(), values.end(),
                         [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("DeepSeek: nonfinite residual at layer " +
                                     std::to_string(layer));
        }
        if (trace) { trace({next, ordinal, layer, values}); }
        if (options.profile) {
            counters.trace_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        }
    }

    std::vector<float> logits() {
        device.bind_to_current_thread();
        auto final  = normalize(residual, "text/final_norm", nullptr, &previous, c.hc_mult);
        auto output = alloc(DType::FP32, c.vocab_size);
        project(final, "text/output_head", output);
        const auto result = snapshot(output);
        if (!std::all_of(result.begin(), result.end(),
                         [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("DeepSeek: nonfinite vocabulary logits");
        }
        return result;
    }
};

struct Program::Impl {
    const Model& model;
    const TextConfig& c;
    std::uint32_t capacity, next = 0;
    bool poisoned = false;
    ProgramOptions options;
    std::vector<std::unique_ptr<SegmentExecution>> segments;
    std::vector<std::unique_ptr<HandoffChannel>> handoffs;
    std::map<std::pair<std::size_t, std::size_t>, std::unique_ptr<BulkHandoff>> bulk_links;
    std::map<std::size_t, std::unique_ptr<ExpertResidency>> borrowed_experts;
    double handoff_seconds      = 0;
    std::uint64_t handoff_bytes = 0;

    Impl(const Model& source, std::span<DeviceContext* const> devices, std::uint32_t context,
         Trace trace, Audit audit, ProgramOptions execution_options)
        : model(source), c(source.config()), capacity(context), options(execution_options) {
        if (devices.size() != model.segments().size() || devices.empty() ||
            (!options.segment_experts.empty() &&
             options.segment_experts.size() != devices.size())) {
            throw std::invalid_argument(
                "DeepSeek Program: one context and cache budget per segment required");
        }
        std::vector<ExpertCacheOptions> budgets = options.segment_experts;
        if (budgets.empty()) {
            budgets.assign(devices.size(), options.experts);
            if (devices.size() > 1 && (options.experts.host_auto || options.experts.host_bytes)) {
                if (options.experts.host_auto && options.experts.host_bytes) {
                    throw std::invalid_argument(
                        "DeepSeek: automatic and explicit RAM budgets conflict");
                }
                std::uint64_t useful = 0;
                std::vector<std::uint64_t> sizes(devices.size());
                for (std::size_t segment = 0; segment < devices.size(); ++segment) {
                    const auto range = model.segments()[segment];
                    for (auto layer = range.begin; layer < range.end; ++layer) {
                        sizes[segment] += model.storage().expert(layer, 0).bytes() * c.num_experts;
                    }
                    useful += sizes[segment];
                }
                const auto available = available_host_memory_bytes();
                const auto reserve   = options.experts.host_reserve_bytes;
                if (reserve < (4ULL << 30) || reserve > (8ULL << 30) || available < reserve) {
                    throw std::invalid_argument("DeepSeek: unavailable host reserve");
                }
                const auto headroom =
                    std::min<std::uint64_t>(256ULL << 20, (available - reserve) / 16);
                auto remaining = options.experts.host_auto
                                     ? std::min(available - reserve - headroom, useful)
                                     : options.experts.host_bytes;
                for (std::size_t segment = 0; segment < devices.size(); ++segment) {
                    const auto share = segment + 1 == devices.size()
                                           ? remaining
                                           : std::uint64_t(static_cast<long double>(remaining) *
                                                           sizes[segment] / useful);
                    budgets[segment].host_auto  = false;
                    budgets[segment].host_bytes = share;
                    remaining -= share;
                    useful -= sizes[segment];
                }
            }
        }
        const bool source_service =
            std::any_of(budgets.begin(), budgets.end(), [](const ExpertCacheOptions& budget) {
                return budget.device_bytes || budget.host_bytes || budget.host_auto ||
                       budget.prefetch;
            });
        for (std::size_t index = 0; index < devices.size(); ++index) {
            if (!devices[index] || devices[index]->device != model.segments()[index].device) {
                throw std::invalid_argument(
                    "DeepSeek Program: contexts differ from Model segments");
            }
            auto per_segment    = options;
            per_segment.experts = budgets[index];
            segments.push_back(std::make_unique<SegmentExecution>(
                model, *devices[index], model.segments()[index], static_cast<std::uint32_t>(index),
                context, trace, audit, per_segment, source_service));
            if (index) {
                segments[index - 1]->following = segments[index].get();
                handoffs.push_back(std::make_unique<HandoffChannel>(devices[index - 1]->device,
                                                                    devices[index]->device,
                                                                    segments[index]->carry.bytes));
            }
        }
    }

    ~Impl() {
        for (auto& segment : segments) {
            segment->device.bind_to_current_thread_noexcept();
            cudaStreamSynchronize(segment->stream());
        }
    }

    BulkHandoff& bulk(std::size_t sender, std::size_t receiver) {
        const auto key = std::make_pair(sender, receiver);
        auto found     = bulk_links.find(key);
        if (found == bulk_links.end()) {
            found = bulk_links
                        .emplace(key, std::make_unique<BulkHandoff>(
                                          segments[sender]->device.device,
                                          segments[receiver]->device.device, 1ULL << 20, 2))
                        .first;
        }
        return *found->second;
    }

    void transfer(std::size_t sender, std::size_t receiver, const void* source, void* target,
                  std::size_t bytes) {
        if (options.profile) {
            const DeviceGuard guard(segments[sender]->device.device);
            segments[sender]->device.synchronize();
        }
        const auto started = std::chrono::steady_clock::now();
        bulk(sender, receiver)
            .transfer(source, target, bytes, segments[sender]->stream(),
                      segments[receiver]->stream());
        handoff_bytes += bytes;
        if (options.profile) {
            const DeviceGuard guard(segments[receiver]->device.device);
            segments[receiver]->device.synchronize();
            handoff_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        }
    }

    void import_sources(std::size_t receiver, std::uint32_t begin, std::uint32_t end) {
        auto& destination = *segments[receiver];
        for (std::uint32_t layer = 0; layer < destination.ownership.begin; ++layer) {
            auto& target = destination.layers[layer];
            if (!target.latents.bytes) { continue; }
            const auto ratio                = c.compress_ratios[layer];
            const auto [first_row, end_row] = compressed_rows(begin, end, ratio);
            if (first_row == end_row) { continue; }
            const auto owner =
                std::find_if(segments.begin(), segments.end(), [&](const auto& segment) {
                    return layer >= segment->ownership.begin && layer < segment->ownership.end;
                });
            if (owner == segments.end()) { throw std::logic_error("DeepSeek: missing KV owner"); }
            const auto sender = std::size_t(owner - segments.begin());
            auto& source      = (*owner)->layers[layer];
            for (auto item : {std::make_pair(&source.latents, &target.latents),
                              std::make_pair(&source.keys, &target.keys)}) {
                const auto row_bytes =
                    item.first == &source.latents ? c.head_dim * 2 : c.index_head_dim * 2;
                transfer(sender, receiver,
                         static_cast<const std::byte*>(item.first->p) + first_row * row_bytes,
                         static_cast<std::byte*>(item.second->p) + first_row * row_bytes,
                         std::size_t(end_row - first_row) * row_bytes);
            }
        }
    }

    void prompt_moe(std::size_t owner, std::size_t worker, std::uint32_t layer,
                    SegmentExecution::PromptMoe& work) {
        const auto prefix = "text/layers/" + std::to_string(layer) + "/moe/";
        std::array<Weight, 3> shared{model.weight(prefix + "shared_gate"),
                                     model.weight(prefix + "shared_up"),
                                     model.weight(prefix + "shared_down")};
        auto& executor = *segments[worker];
        if (owner == worker) {
            executor.execute_prompt_experts(layer, work, shared);
            return;
        }
        const DeviceGuard worker_guard(executor.device.device);
        executor.device.bind_to_current_thread();
        auto found = borrowed_experts.find(worker);
        if (found == borrowed_experts.end()) {
            found = borrowed_experts
                        .emplace(worker, std::make_unique<ExpertResidency>(
                                             model.storage(), 0, c.num_hidden_layers, c.num_experts,
                                             executor.device, ExpertCacheOptions{}))
                        .first;
        }
        SegmentExecution::PromptMoe borrowed(c, work.columns);
        borrowed.chosen = work.chosen;
        transfer(owner, worker, work.input.p, borrowed.input.p, work.input.bytes);
        transfer(owner, worker, work.weights.p, borrowed.weights.p, work.weights.bytes);
        std::size_t bytes = 0;
        for (const auto& weight : shared) { bytes += (weight.payload_bytes + 255) / 256 * 256; }
        DeviceBuffer shared_storage(bytes);
        std::size_t offset = 0;
        for (auto& weight : shared) {
            if (!is_gguf(weight.qtype) || weight.layout != QuantLayout::GgufBlocks) {
                throw std::logic_error(
                    "DeepSeek prefill: borrowed shared expert must retain GGUF bytes");
            }
            auto* destination = static_cast<std::byte*>(shared_storage.p) + offset;
            transfer(owner, worker, weight.qdata, destination, weight.payload_bytes);
            weight.qdata = destination;
            offset += (weight.payload_bytes + 255) / 256 * 256;
        }
        executor.execute_prompt_experts(layer, borrowed, shared, found->second.get());
        transfer(worker, owner, borrowed.result.p, work.result.p, work.result.bytes);
        executor.device.synchronize();
        {
            const DeviceGuard guard(segments[owner]->device.device);
            segments[owner]->device.synchronize();
        }
    }

    std::vector<float> prefill(std::span<const std::int32_t> tokens) {
        poisoned           = true;
        std::size_t worker = segments.size() - 1;
        if (options.prefill_moe_device >= 0) {
            const auto found =
                std::find_if(segments.begin(), segments.end(), [&](const auto& segment) {
                    return segment->device.device == options.prefill_moe_device;
                });
            if (found == segments.end()) {
                throw std::invalid_argument("DeepSeek prefill: MoE device must own a segment");
            }
            worker = std::size_t(found - segments.begin());
        }
        std::vector<std::unique_ptr<SegmentExecution::PromptFrame>> frames;
        for (std::size_t index = 0; index < segments.size(); ++index) {
            auto& segment = *segments[index];
            frames.push_back(segment.prepare_prompt(tokens));
            if (index) {
                transfer(index - 1, index, frames[index - 1]->columns.p, frames[index]->columns.p,
                         frames[index]->columns.bytes);
                import_sources(index, next, next + static_cast<std::uint32_t>(tokens.size()));
            }
            segment.run_prompt(*frames[index], tokens, index == worker,
                               [&](std::uint32_t layer, SegmentExecution::PromptMoe& moe) {
                                   prompt_moe(index, worker, layer, moe);
                               });
        }
        auto& last = *segments.back();
        last.device.bind_to_current_thread();
        last.prompt_column(*frames.back(), static_cast<std::uint32_t>(tokens.size() - 1), false);
        auto result = last.logits();
        next += static_cast<std::uint32_t>(tokens.size());
        poisoned = false;
        return result;
    }

    void reset() {
        for (auto& segment : segments) { segment->reset(); }
        next     = 0;
        poisoned = false;
    }

    std::vector<float> step(std::int32_t id) {
        if (poisoned || next >= capacity || id < 0 || id >= static_cast<int>(c.vocab_size)) {
            throw std::invalid_argument(
                "DeepSeek Program: reset required, context full or invalid token");
        }
        poisoned = true;
        for (std::size_t index = 0; index < segments.size(); ++index) {
            auto& segment = *segments[index];
            if (segment.residency) { segment.residency->begin_round(); }
            segment.begin_token(id);
            if (index) {
                auto& sender = *segments[index - 1];
                if (options.profile) {
                    const DeviceGuard guard(sender.device.device);
                    sender.device.synchronize();
                }
                const auto started = std::chrono::steady_clock::now();
                auto& channel      = *handoffs[index - 1];
                channel.send(sender.carry.p, sender.carry.bytes, HandoffMode::Event, nullptr,
                             sender.stream());
                channel.record_sent(sender.stream());
                channel.wait_sent(segment.stream());
                channel.receive(segment.carry.p, segment.carry.bytes, HandoffMode::Event, nullptr,
                                PinnedGateBound{}, nullptr, segment.stream());
                handoff_bytes += sender.carry.bytes;
                if (options.profile) {
                    segment.device.synchronize();
                    handoff_seconds +=
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                            .count();
                }
                import_sources(index, next, next + 1);
            }
            segment.run_layers();
        }
        auto result = segments.back()->logits();
        for (auto& segment : segments) { ++segment->next; }
        ++next;
        poisoned = false;
        return result;
    }
};

Program::Program(const Model& model, DeviceContext& device, std::uint32_t context, Trace trace,
                 Audit audit, ProgramOptions options)
    : impl_{} {
    DeviceContext* pointer = &device;
    impl_ = std::make_unique<Impl>(model, std::span<DeviceContext* const>(&pointer, 1), context,
                                   std::move(trace), std::move(audit), std::move(options));
}

Program::Program(const Model& model, std::span<DeviceContext* const> devices, std::uint32_t context,
                 Trace trace, Audit audit, ProgramOptions options)
    : impl_(std::make_unique<Impl>(model, devices, context, std::move(trace), std::move(audit),
                                   std::move(options))) {}

Program::~Program() = default;

void Program::reset() { impl_->reset(); }

std::vector<float> Program::step(std::int32_t token) { return impl_->step(token); }

std::vector<float> Program::prefill(std::span<const std::int32_t> tokens) {
    if (tokens.empty() || tokens.size() > impl_->capacity - impl_->next) {
        throw std::invalid_argument("DeepSeek Program: nonempty prompt must fit remaining context");
    }
    for (const auto token : tokens) {
        if (token < 0 || token >= static_cast<int>(impl_->c.vocab_size)) {
            throw std::invalid_argument("DeepSeek Program: invalid prompt token");
        }
    }
    if (impl_->poisoned) {
        throw std::logic_error("DeepSeek: reset required after failed execution");
    }
    if (impl_->options.layer_walk_prefill) { return impl_->prefill(tokens); }
    std::vector<float> result;
    for (const auto token : tokens) { result = step(token); }
    return result;
}

std::uint32_t Program::position() const noexcept { return impl_->next; }

std::uint64_t Program::expert_read_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& segment : impl_->segments) {
        bytes += segment->residency ? segment->residency->stats().read_bytes : segment->read_bytes;
    }
    for (const auto& [device, cache] : impl_->borrowed_experts) {
        bytes += cache->stats().read_bytes;
    }
    return bytes;
}

std::vector<ProgramStats> Program::segment_stats() const {
    std::vector<ProgramStats> result;
    for (const auto& segment : impl_->segments) {
        auto counters = segment->counters;
        if (segment->residency) {
            counters.experts = segment->residency->stats();
        } else {
            counters.experts.read_bytes = segment->read_bytes;
        }
        result.push_back(counters);
    }
    for (const auto& [segment, cache] : impl_->borrowed_experts) {
        add_expert_stats(result.at(segment).experts, cache->stats());
    }
    return result;
}

ProgramStats Program::stats() const {
    ProgramStats result;
    result.handoff_seconds = impl_->handoff_seconds;
    result.handoff_bytes   = impl_->handoff_bytes;
    for (const auto& counters : segment_stats()) {
        result.attention_seconds += counters.attention_seconds;
        result.shared_expert_seconds += counters.shared_expert_seconds;
        result.routed_compute_seconds += counters.routed_compute_seconds;
        result.trace_seconds += counters.trace_seconds;
        add_expert_stats(result.experts, counters.experts);
    }
    return result;
}

ExpertClassCache::SavedState Program::expert_state() const {
    std::vector<ExpertClassCache::SavedState> states;
    std::vector<qwen4_exp::LayerRange> ranges;
    for (const auto& segment : impl_->segments) {
        if (!segment->residency) { throw std::logic_error("DeepSeek: expert cache is disabled"); }
        states.push_back(segment->residency->saved_state());
        ranges.push_back({segment->ownership.begin, segment->ownership.end});
    }
    return qwen4_exp::expert_cache::merge_saved_states(states, ranges, impl_->c.num_hidden_layers,
                                                       impl_->c.num_experts);
}

std::uint32_t Program::warm_start_experts(const ExpertClassCache::SavedState& state,
                                          std::uint32_t count_cap, std::uint32_t max_keys) {
    if (impl_->next != 0 || impl_->poisoned) {
        throw std::logic_error("DeepSeek: warm start requires a cache before the first token");
    }
    for (const auto& segment : impl_->segments) {
        if (!segment->residency) { throw std::logic_error("DeepSeek: expert cache is disabled"); }
    }
    std::uint32_t loaded = 0;
    for (const auto& segment : impl_->segments) {
        const auto local = qwen4_exp::expert_cache::split_saved_state(
            state, segment->ownership.begin, segment->ownership.end, impl_->c.num_experts);
        loaded += segment->residency->warm_start(local, count_cap, max_keys - loaded);
    }
    return loaded;
}

} // namespace infernix::models::deepseek_v41
