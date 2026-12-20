#include "models/mistral5/model.h"

#include "core/device_guard.h"
#include "ops/linear/gguf/blocks_cpu.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace infernix::models::mistral5 {

Model::Model(const std::filesystem::path& path, std::span<DeviceContext* const> devices,
             std::span<const std::uint32_t> segment_ends, bool load_mtp)
    : reader_(std::make_unique<artifact::Reader>(path)) {
    const artifact::Reader& reader = *reader_;
    config_ = parse_text_config(reader.directory().component("text").config);
    const auto block_count = static_cast<std::uint32_t>(config_.blocks.size());
    if (devices.empty() || devices.size() != segment_ends.size() || devices.size() >= 255) {
        throw std::invalid_argument("Mistral 5 Model: one device per nonempty block segment required");
    }
    std::uint32_t begin = 0;
    for (std::size_t index = 0; index < devices.size(); ++index) {
        const auto end = segment_ends[index];
        if (!devices[index] || end <= begin || end > block_count) {
            throw std::invalid_argument("Mistral 5 Model: invalid block segment");
        }
        segments_.push_back({begin, end, devices[index]->device});
        begin = end;
    }
    if (begin != block_count) { throw std::invalid_argument("Mistral 5 Model: segments must cover every block"); }
    const auto last = static_cast<std::uint8_t>(devices.size() - 1);
    const auto segment_of = [&](std::string_view name) -> std::uint8_t {
        constexpr std::string_view prefix = "text/blocks/";
        if (!name.starts_with(prefix)) { return last; }
        const auto block = static_cast<std::uint32_t>(std::stoul(std::string(name.substr(prefix.size()))));
        for (std::size_t index = 0; index < segments_.size(); ++index) {
            if (block < segments_[index].end) { return static_cast<std::uint8_t>(index); }
        }
        throw artifact::ArtifactError("Mistral 5 Model: parameter of a block past the model");
    };

    artifact::Binder binder(reader);
    binder.set_segment_count(static_cast<std::uint8_t>(devices.size()));
    std::vector<artifact::ParameterReference> parameters;
    for (const auto& [name, binding] : reader.directory().bindings) {
        if (binding.parts.empty()) { throw artifact::ArtifactError(name + ": empty binding"); }
        const auto& geometry = reader.geometry(binding.parts.front().object);
        if (name == "text/token_embedding") {
            // Read from the file one row per token; it never occupies VRAM.
            const auto& object = reader.directory().tensor(binding.parts.front().object);
            const bool blocks  = geometry.layout == QuantLayout::GgufBlocks;
            if (geometry.shape.size() != 2 || geometry.shape[0] != config_.vocab_size ||
                geometry.shape[1] != config_.hidden_size || (!blocks && geometry.format != QType::FP32)) {
                throw artifact::ArtifactError("Mistral 5 Model: unexpected token embedding storage");
            }
            embedding_format_    = geometry.format;
            embedding_offset_    = object.offset;
            embedding_row_bytes_ = object.bytes / config_.vocab_size;
            const auto pieces    = reader.segments(object.offset, object.bytes);
            if (pieces.size() == 1) {
                embedding_map_         = std::make_unique<ReadOnlyFile>(reader.file_path(pieces.front().file_index));
                embedding_file_offset_ = pieces.front().file_offset;
            }
            continue;
        }
        if (!load_mtp && name.starts_with("text/mtp/")) { continue; }
        const bool floating = geometry.format == QType::FP32;
        if (!floating && geometry.layout != QuantLayout::GgufBlocks) {
            throw artifact::ArtifactError(name + ": unsupported Mistral 5 parameter storage");
        }
        parameters.push_back(binder.parameter(name, geometry.shape, artifact::Residency::Device,
                                              floating ? std::optional(QType::FP32) : std::nullopt,
                                              segment_of(name)));
    }
    const auto resource = [&](const char* name) {
        const auto bytes = binder.host_object(binder.resource("text", name));
        return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    storage_ = std::make_unique<GgufStorage>(artifact::Json::parse(resource("gguf_storage.json")), config_);
    storage_->validate_files();
    vocabulary_ = resource("tekken_vocabulary");

    backing_ = artifact::materialize(reader, std::move(binder).finish(), devices);
    for (const auto& parameter : parameters) {
        WeightView view{parameter.shape, {}};
        for (const auto& part : parameter.binding.parts) {
            view.parts.push_back({&backing_.device_parent(part.object), part.begin, part.end});
        }
        const auto region = contiguous_weight_region(view);
        if (region.parent->geometry.format == QType::FP32) {
            const Tensor tensor =
                weight_tensor(view, {static_cast<std::int32_t>(parameter.binding.elements)});
            tensors_.emplace(parameter.name, tensor);
            // Small vectors also live on the host: the residual scalars and the router bias.
            if (parameter.binding.elements <= 4096) {
                std::vector<float> values(parameter.binding.elements);
                const DeviceGuard guard(segments_[segment_of(parameter.name)].device);
                if (cudaMemcpy(values.data(), tensor.data, values.size() * 4, cudaMemcpyDeviceToHost) !=
                    cudaSuccess) {
                    throw std::runtime_error("Mistral 5 Model: cannot read back " + parameter.name);
                }
                host_.emplace(parameter.name, std::move(values));
            }
        }
        if (parameter.shape.size() == 2) { weights_.emplace(parameter.name, native_weight(view)); }
    }
}

void Model::embedding(std::int32_t token, std::span<float> out) const {
    if (token < 0 || static_cast<std::uint32_t>(token) >= config_.vocab_size ||
        out.size() != config_.hidden_size) {
        throw std::out_of_range("Mistral 5 Model: embedding row");
    }
    std::vector<std::byte> read;
    std::span<const std::byte> bytes;
    const std::uint64_t at = static_cast<std::uint64_t>(token) * embedding_row_bytes_;
    if (embedding_map_ && embedding_file_offset_ + at + embedding_row_bytes_ <= embedding_map_->mapped_bytes().size()) {
        bytes = embedding_map_->mapped_bytes().subspan(embedding_file_offset_ + at, embedding_row_bytes_);
    } else {
        read  = reader_->read_range(embedding_offset_ + at, embedding_row_bytes_);
        bytes = read;
    }
    if (embedding_format_ == QType::FP32) {
        std::memcpy(out.data(), bytes.data(), bytes.size());
    } else {
        ops::gguf::decode_blocks(embedding_format_, bytes, out);
    }
}

} // namespace infernix::models::mistral5
