#include "models/deepseek_v41/program.h"

#include "core/read_only_file.h"
#include "models/deepseek_v41/compressor.h"
#include "models/deepseek_v41/engram.h"
#include "models/deepseek_v41/engram_rows.h"
#include "models/deepseek_v41/expert.h"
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
    if (model.segments().size() != 1 || model.segments()[0].device != device.device ||
        context == 0 || context > model.config().max_position_embeddings) {
        throw std::invalid_argument("DeepSeek Program: bounded single-segment execution required; "
                                    "handoff is not implemented");
    }
    device.bind_to_current_thread();
    return 16 * 1024 * 1024;
}

} // namespace

struct Program::Impl {
    struct LayerState {
        DeviceBuffer window, latents, keys, tail_values, tail_logits;
    };

    struct Coefficients {
        Tensor pre, post, comb;
    };

    const Model& model;
    DeviceContext& device;
    const TextConfig& c;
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

    Impl(const Model& source, DeviceContext& execution_device, std::uint32_t context, Trace hook,
         Audit audit_hook, ProgramOptions execution_options)
        : model(source), device(execution_device), c(source.config()), capacity(context),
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
        std::size_t largest = 0;
        for (std::uint32_t layer = 0; layer < c.num_hidden_layers; ++layer) {
            LayerState state;
            state.window = DeviceBuffer(std::size_t(c.head_dim) * c.sliding_window * 2);
            if (c.kv_source[layer]) {
                state.latents = DeviceBuffer(std::size_t(c.head_dim) * capacity * 2);
                state.keys    = DeviceBuffer(std::size_t(c.index_head_dim) * capacity * 2);
                if (c.compress_ratios[layer] == 2) {
                    state.tail_values = DeviceBuffer(std::size_t(c.head_dim) * 2 * 4);
                    state.tail_logits = DeviceBuffer(state.tail_values.bytes);
                }
            }
            layers.push_back(std::move(state));
            largest = std::max<std::size_t>(largest, model.storage().expert(layer, 0).bytes());
        }
        if (options.experts.device_bytes || options.experts.host_bytes ||
            options.experts.host_auto) {
            const auto& segment = model.segments()[0];
            residency =
                std::make_unique<ExpertResidency>(model.storage(), segment.begin, segment.end,
                                                  c.num_experts, device, options.experts);
        } else {
            expert_device = DeviceBuffer(largest + 512);
            expert_host.resize(largest);
        }
        reset();
    }

    ~Impl() {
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

    void scalar(Tensor target, std::int32_t value) {
        CUDA_CHECK(cudaMemcpyAsync(target.data, &value, 4, cudaMemcpyHostToDevice, stream()));
        device.synchronize();
    }

    void reset() {
        device.bind_to_current_thread();
        device.synchronize();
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

    std::vector<float> step(std::int32_t id) {
        if (poisoned || next >= capacity || id < 0 || id >= static_cast<int>(c.vocab_size)) {
            throw std::invalid_argument(
                "DeepSeek Program: reset required, context full or token outside vocabulary");
        }
        device.bind_to_current_thread();
        poisoned = true;
        workspace.reset();
        scalar(token, id);
        scalar(position, static_cast<std::int32_t>(next));
        model.hasher().rows(history, {&id, 1}, hashes);
        auto residual  = alloc(DType::FP32, c.hc_mult * c.hidden_size),
             embedding = alloc(DType::FP32, c.hidden_size);
        ops::embedding(token, model.weight("text/token_embedding"), embedding, stream());
        ops::manifold_hc_expand(embedding, c.hc_mult, residual, stream());
        const int blocks  = (capacity + c.candidate_block_size - 1) / c.candidate_block_size;
        auto topk         = alloc(DType::I32, c.index_topk),
             candidates   = alloc(DType::I32, (blocks + 31) / 32);
        auto previous     = alloc(DType::FP32, c.hc_mult);
        bool has_previous = false;
        for (std::uint32_t segment = 0; segment < model.segments().size(); ++segment) {
            const auto& ownership = model.segments()[segment];
            for (auto layer = ownership.begin; layer < ownership.end; ++layer) {
                auto scope        = workspace.scope();
                const auto prefix = "text/layers/" + std::to_string(layer) + "/";
                engram(layer, residual, prefix + "engram/");
                const auto attention_coefficients =
                    coefficients(residual, prefix + "hc_attention/");
                timed(counters.attention_seconds, [&] {
                    attention(layer, residual, has_previous ? &previous : nullptr,
                              attention_coefficients, topk, candidates, prefix);
                });
                const auto ffn_coefficients = coefficients(residual, prefix + "hc_ffn/");
                ffn(layer, residual, attention_coefficients.pre, ffn_coefficients, prefix);
                CUDA_CHECK(cudaMemcpyAsync(previous.data, ffn_coefficients.pre.data,
                                           previous.bytes(), cudaMemcpyDeviceToDevice, stream()));
                has_previous             = true;
                const auto trace_started = std::chrono::steady_clock::now();
                device.synchronize();
                std::vector<float> values(residual.numel());
                CUDA_CHECK(cudaMemcpy(values.data(), residual.data, residual.bytes(),
                                      cudaMemcpyDeviceToHost));
                if (!std::all_of(values.begin(), values.end(),
                                 [](float value) { return std::isfinite(value); })) {
                    throw std::runtime_error("DeepSeek: nonfinite residual at layer " +
                                             std::to_string(layer));
                }
                if (trace) { trace({next, segment, layer, values}); }
                if (options.profile) {
                    counters.trace_seconds += std::chrono::duration<double>(
                                                  std::chrono::steady_clock::now() - trace_started)
                                                  .count();
                }
            }
        }
        auto final  = normalize(residual, "text/final_norm", nullptr, &previous, c.hc_mult);
        auto logits = alloc(DType::FP32, c.vocab_size);
        project(final, "text/output_head", logits);
        device.synchronize();
        std::vector<float> result(c.vocab_size);
        CUDA_CHECK(cudaMemcpy(result.data(), logits.data, logits.bytes(), cudaMemcpyDeviceToHost));
        if (!std::all_of(result.begin(), result.end(),
                         [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("DeepSeek: nonfinite vocabulary logits");
        }
        ++next;
        poisoned = false;
        return result;
    }
};

Program::Program(const Model& model, DeviceContext& device, std::uint32_t context, Trace trace,
                 Audit audit, ProgramOptions options)
    : impl_(std::make_unique<Impl>(model, device, context, std::move(trace), std::move(audit),
                                   options)) {}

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
    std::vector<float> result;
    for (const auto token : tokens) { result = step(token); }
    return result;
}

std::uint32_t Program::position() const noexcept { return impl_->next; }

std::uint64_t Program::expert_read_bytes() const noexcept {
    return impl_->residency ? impl_->residency->stats().read_bytes : impl_->read_bytes;
}

ProgramStats Program::stats() const {
    auto result = impl_->counters;
    if (impl_->residency) {
        result.experts = impl_->residency->stats();
    } else {
        result.experts.read_bytes = impl_->read_bytes;
    }
    return result;
}

ExpertClassCache::SavedState Program::expert_state() const {
    if (!impl_->residency) { throw std::logic_error("DeepSeek: expert cache is disabled"); }
    return impl_->residency->saved_state();
}

std::uint32_t Program::warm_start_experts(const ExpertClassCache::SavedState& state,
                                          std::uint32_t count_cap, std::uint32_t max_keys) {
    if (!impl_->residency || impl_->next != 0) {
        throw std::logic_error("DeepSeek: warm start requires a cache before the first token");
    }
    return impl_->residency->warm_start(state, count_cap, max_keys);
}

} // namespace infernix::models::deepseek_v41
