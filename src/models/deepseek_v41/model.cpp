#include "models/deepseek_v41/model.h"

#include "core/device_guard.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {

Model::Model(const std::filesystem::path& path, std::span<DeviceContext* const> devices,
             std::span<const std::uint32_t> segment_ends) {
    artifact::Reader reader(path);
    config_ = parse_text_config(reader.directory().component("text").config);
    if (devices.empty() || devices.size() != segment_ends.size() || devices.size() >= 255) {
        throw std::invalid_argument(
            "DeepSeek Model: one device per nonempty layer segment required");
    }
    std::uint32_t begin = 0;
    for (std::size_t index = 0; index < devices.size(); ++index) {
        const auto end = segment_ends[index];
        if (!devices[index] || end <= begin || end > config_.num_hidden_layers) {
            throw std::invalid_argument("DeepSeek Model: invalid layer segment");
        }
        if (std::any_of(segments_.begin(), segments_.end(), [&](const auto& segment) {
                return segment.device == devices[index]->device;
            })) {
            throw std::invalid_argument("DeepSeek Model: segment devices must be distinct");
        }
        segments_.push_back({begin, end, devices[index]->device});
        begin = end;
    }
    if (begin != config_.num_hidden_layers) {
        throw std::invalid_argument("DeepSeek Model: segments must cover every layer");
    }
    artifact::Binder binder(reader);
    binder.set_segment_count(static_cast<std::uint8_t>(devices.size()));
    std::vector<artifact::ParameterReference> parameters;
    struct Widened {
        std::string name;
        artifact::Shape shape;
        std::uint8_t segment;
    };
    std::vector<Widened> widened;
    auto bind = [&](const std::string& name, artifact::Shape shape, std::uint8_t segment,
                    bool floating = false, const std::string& input = "") {
        // A floating parameter stored as BF16 (llama.cpp GGUF keeps the compressor and indexer
        // in BF16) is widened exactly to FP32 below instead of being copied into the artifact.
        const auto found = reader.directory().bindings.find(name);
        if (floating && found != reader.directory().bindings.end() &&
            !found->second.parts.empty() &&
            reader.geometry(found->second.parts.front().object).format == QType::BF16) {
            widened.push_back({name, std::move(shape), segment});
            return;
        }
        // INFERNIX_DEEPSEEK_TOKEN_EMBEDDING_HOST=1 (default 0): the token embedding table
        // (434 MiB Q5_K) stays in pinned host memory that the device reads in place (the same
        // gather kernel over the same bytes: bitwise the same rows; one 3.5 KB row per decode
        // token crosses the link). Its VRAM goes to the expert pool.
        const bool host_table = name == "text/token_embedding" && [] {
            const char* text = std::getenv("INFERNIX_DEEPSEEK_TOKEN_EMBEDDING_HOST");
            return text && std::string_view(text) == "1";
        }();
        parameters.push_back(binder.parameter(
            name, std::move(shape),
            host_table ? artifact::Residency::HostPinned : artifact::Residency::Device,
            floating ? std::optional(QType::FP32) : std::nullopt, segment));
        if (!input.empty() &&
            binder.use(name, input).activation_policy != artifact::ActivationPolicy::A16Only) {
            throw artifact::ArtifactError(name + ": DeepSeek requires original A16 operands");
        }
    };
    const auto& c   = config_;
    const auto last = static_cast<std::uint8_t>(devices.size() - 1);
    bind("text/token_embedding", {c.vocab_size, c.hidden_size}, 0);
    bind("text/output_head", {c.vocab_size, c.hidden_size}, last, false, "text/final_hidden");
    bind("text/final_norm", {c.hidden_size}, last, true);
    for (std::uint8_t segment = 0; segment < devices.size(); ++segment) {
        for (auto layer = segments_[segment].begin; layer < segments_[segment].end; ++layer) {
            const auto prefix = "text/layers/" + std::to_string(layer) + "/";
            for (const auto* site : {"hc_attention/", "hc_ffn/"}) {
                bind(prefix + site + "fn", {c.hc_mixes(), c.hc_mult * c.hidden_size}, segment,
                     true);
                bind(prefix + site + "base", {c.hc_mixes()}, segment, true);
                bind(prefix + site + "scale", {3}, segment, true);
            }
            bind(prefix + "attention_norm", {c.hidden_size}, segment, true);
            bind(prefix + "ffn_norm", {c.hidden_size}, segment, true);
            const auto attention = prefix + "attention/";
            bind(attention + "query_a", {c.q_lora_rank, c.hidden_size}, segment, false,
                 prefix + "attention_input");
            bind(attention + "kv", {c.head_dim, c.hidden_size}, segment, false,
                 prefix + "attention_input");
            bind(attention + "query_a_norm", {c.q_lora_rank}, segment, true);
            bind(attention + "kv_norm", {c.head_dim}, segment, true);
            bind(attention + "query_b", {c.num_attention_heads * c.head_dim, c.q_lora_rank},
                 segment, false, attention + "query_latent");
            bind(attention + "output_a",
                 {c.o_groups * c.o_lora_rank, c.num_attention_heads * c.head_dim / c.o_groups},
                 segment, false, attention + "grouped_output");
            bind(attention + "output_b", {c.hidden_size, c.o_groups * c.o_lora_rank}, segment,
                 false, attention + "output_latent");
            bind(attention + "sinks", {c.num_attention_heads}, segment, true);
            if (c.kv_source[layer]) {
                bind(attention + "compressor/kv", {c.head_dim, c.hidden_size}, segment, true);
                if (c.compress_ratios[layer] == 2) {
                    bind(attention + "compressor/gate", {c.head_dim, c.hidden_size}, segment, true);
                }
                bind(attention + "compressor/norm", {c.head_dim}, segment, true);
                bind(attention + "indexer/key", {c.index_head_dim, c.head_dim}, segment, true);
                bind(attention + "indexer/key_norm", {c.index_head_dim}, segment, true);
            }
            if (c.index_source[layer]) {
                bind(attention + "indexer/query", {c.index_heads * c.index_head_dim, c.q_lora_rank},
                     segment, true);
                bind(attention + "indexer/weights", {c.index_heads, c.hidden_size}, segment, true);
            }
            const auto moe = prefix + "moe/";
            bind(moe + "router", {c.num_experts, c.hidden_size}, segment, true);
            bind(moe + "router_bias", {c.num_experts}, segment, true);
            bind(moe + "shared_gate", {c.moe_intermediate_size, c.hidden_size}, segment, false,
                 moe + "input");
            bind(moe + "shared_up", {c.moe_intermediate_size, c.hidden_size}, segment, false,
                 moe + "input");
            bind(moe + "shared_down", {c.hidden_size, c.moe_intermediate_size}, segment, false,
                 moe + "shared_product");
            if (c.engram.index(layer) >= 0) {
                bind(prefix + "engram/projection",
                     {(c.hc_mult + 1) * c.hidden_size, c.engram.columns() * c.engram.head_dim},
                     segment, false, prefix + "engram/rows");
                bind(prefix + "engram/gate", {c.hc_mult, c.hidden_size}, segment, true);
            }
        }
    }
    auto resource = [&](const char* name) {
        const auto bytes = binder.host_object(binder.resource("text", name));
        return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    storage_ =
        std::make_unique<GgufStorage>(artifact::Json::parse(resource("gguf_storage.json")), c);
    storage_->validate_files();
    const auto map_bytes = resource("engram_token_map");
    if (map_bytes.size() != std::size_t(c.vocab_size) * 4) {
        throw artifact::ArtifactError("DeepSeek Model: invalid Engram token map extent");
    }
    std::vector<std::int32_t> token_map(c.vocab_size);
    std::memcpy(token_map.data(), map_bytes.data(), map_bytes.size());
    hasher_    = std::make_unique<EngramHasher>(c.engram, std::move(token_map));
    tokenizer_ = resource("tokenizer.json");
    std::vector<artifact::HostValues> widened_values;
    for (const auto& item : widened) {
        auto values = binder.values(reader.directory().bindings.at(item.name), QType::BF16);
        if (values.elements != weight_element_count(item.shape)) {
            throw artifact::ArtifactError(item.name + ": BF16 element count differs");
        }
        widened_values.push_back(std::move(values));
    }
    const auto sample_free = [&](bool before) {
        vram_load_.resize(devices.size());
        for (std::size_t index = 0; index < devices.size(); ++index) {
            const DeviceGuard guard(devices[index]->device);
            std::size_t free = 0, total = 0;
            if (cudaMemGetInfo(&free, &total) != cudaSuccess) { continue; }
            vram_load_[index].total = total;
            (before ? vram_load_[index].free_before : vram_load_[index].free_after) = free;
        }
    };
    sample_free(true);
    backing_   = artifact::materialize(reader, std::move(binder).finish(), devices);
    for (const auto& parameter : parameters) {
        WeightView view{parameter.shape, {}};
        for (const auto& part : parameter.binding.parts) {
            const auto& parent = parameter.residency == artifact::Residency::HostPinned
                                     ? backing_.pinned_parent(part.object)
                                     : backing_.device_parent(part.object);
            view.parts.push_back({&parent, part.begin, part.end});
        }
        const auto region = contiguous_weight_region(view);
        if (region.parent->geometry.format == QType::FP32) {
            tensors_.emplace(
                parameter.name,
                weight_tensor(view, {static_cast<std::int32_t>(parameter.binding.elements)}));
        }
        if (parameter.shape.size() == 2) { weights_.emplace(parameter.name, native_weight(view)); }
    }
    for (std::size_t index = 0; index < widened.size(); ++index) {
        const auto& item  = widened[index];
        const auto& words = widened_values[index];
        std::vector<float> values(static_cast<std::size_t>(words.elements));
        for (std::size_t element = 0; element < values.size(); ++element) {
            std::uint16_t word;
            std::memcpy(&word, words.data.data() + element * 2, 2);
            const std::uint32_t bits = std::uint32_t(word) << 16; // exact BF16 -> FP32
            std::memcpy(&values[element], &bits, 4);
        }
        const DeviceGuard guard(devices[item.segment]->device);
        auto& buffer = widened_buffers_.emplace_back(values.size() * sizeof(float));
        buffer.copy_from_host(values.data(), values.size() * sizeof(float));
        auto& parent = widened_parents_.emplace_back();
        parent.geometry = weight_geometry(QType::FP32, QuantLayout::Contiguous, item.shape);
        parent.data     = static_cast<const std::byte*>(buffer.p);
        WeightView view{item.shape, {{&parent, 0, words.elements}}};
        tensors_.emplace(item.name,
                         weight_tensor(view, {static_cast<std::int32_t>(words.elements)}));
        if (item.shape.size() == 2) { weights_.emplace(item.name, native_weight(view)); }
    }
    sample_free(false);
}

} // namespace infernix::models::deepseek_v41
