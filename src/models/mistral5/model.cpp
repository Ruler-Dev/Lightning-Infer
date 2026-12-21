#include "models/mistral5/model.h"

#include "core/device_guard.h"
#include "core/device.h"
#include "models/mistral5/nano_dense.h"
#include "ops/linear/gguf/blocks_cpu.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace infernix::models::mistral5 {
namespace {

void expand_bf16(std::span<const std::byte> bytes, std::span<float> out) {
    if (bytes.size() != 2 * out.size()) { throw artifact::ArtifactError("invalid Nano BF16 length"); }
    for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, bytes.data() + 2 * i, sizeof(bits));
        out[i] = std::bit_cast<float>(std::uint32_t{bits} << 16);
    }
}

} // namespace

const GgufStorage& Model::storage() const {
    if (!storage_) { throw std::logic_error("Nano has no GGUF storage"); }
    return *storage_;
}

Model::Model(const std::filesystem::path& path, std::span<DeviceContext* const> devices,
             std::span<const std::uint32_t> segment_ends, bool load_mtp, bool mx8, bool compact_head, bool ram_embedding)
    : reader_(std::make_unique<artifact::Reader>(path)) {
    const artifact::Reader& reader = *reader_;
    const auto& text = reader.directory().component("text").config;
    config_ = parse_text_config(text);
    nano_ = text.value("expert_storage", "") == "nano_nvfp4_v1";
    if (nano_ && (config_.moe.experts != 512 || config_.moe.used != 10 ||
                  config_.moe.width != 4096 || config_.moe.latent != 768)) {
        throw artifact::ArtifactError("unexpected Nano NVFP4 expert dimensions");
    }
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

    if (mx8 && !nano_) throw std::invalid_argument("MXFP8 requires Nano");
    artifact::Binder binder(reader);
    binder.set_segment_count(static_cast<std::uint8_t>(devices.size()));
    std::vector<artifact::ParameterReference> parameters;
    std::vector<std::vector<artifact::ParameterReference>> vectors(devices.size());
    std::size_t qscales = 0;
    for (const auto& [name, binding] : reader.directory().bindings) {
        if (nano_ && !name.starts_with("text/")) { continue; }
        if (!load_mtp && name.starts_with("text/mtp/")) { continue; }
        if (nano_ && name.ends_with("/qscale")) {
            ++qscales;
            continue;
        }
        if (binding.parts.empty()) { throw artifact::ArtifactError(name + ": empty binding"); }
        const auto& geometry = reader.geometry(binding.parts.front().object);
        if (nano_ && (!binding.whole_object || geometry.layout != QuantLayout::Contiguous ||
                      geometry.format != (name.ends_with("/router_bias") ? QType::FP32 : QType::BF16))) {
            throw artifact::ArtifactError(name + ": unexpected Nano storage");
        }
        if (name == "text/token_embedding") {
            // Read from the file one row per token; it never occupies VRAM.
            const auto& object = reader.directory().tensor(binding.parts.front().object);
            const bool blocks  = geometry.layout == QuantLayout::GgufBlocks;
            if (geometry.shape.size() != 2 || geometry.shape[0] != config_.vocab_size ||
                geometry.shape[1] != config_.hidden_size || (!nano_ && !blocks && geometry.format != QType::FP32)) {
                throw artifact::ArtifactError("Mistral 5 Model: unexpected token embedding storage");
            }
            embedding_format_    = geometry.format;
            embedding_offset_    = object.offset;
            embedding_row_bytes_ = object.bytes / config_.vocab_size;
            if (ram_embedding) {
                embedding_ram_ = reader.read_range(object.offset, object.bytes);
                continue;
            }
            const auto pieces    = reader.segments(object.offset, object.bytes);
            if (pieces.size() == 1) {
                embedding_map_         = std::make_unique<ReadOnlyFile>(reader.file_path(pieces.front().file_index));
                embedding_file_offset_ = pieces.front().file_offset;
            }
            continue;
        }
        if (nano_) {
            const auto segment = segment_of(name);
            // Convolution taps and router gates also have two axes, but their consumers use FP32.
            if (geometry.shape.size() == 1 || name.ends_with("_conv") || name.ends_with("/moe/router")) {
                vectors[segment].push_back(binder.parameter(name, geometry.shape, artifact::Residency::Values));
            } else {
                if (geometry.shape.size() != 2) { throw artifact::ArtifactError(name + ": expected Nano matrix"); }
                // Optional host original for exact BF16 draft vocabulary gathering.
                const bool head = compact_head && name == "text/output_head";
                if (head && (geometry.shape[0] != config_.vocab_size || geometry.shape[1] != config_.hidden_size))
                    throw artifact::ArtifactError("unexpected Nano head dimensions");
                if (mx8 && (name.starts_with("text/blocks/") || head) && binding.elements >= 1024*1024 &&
                    geometry.shape[0] % 16 == 0 && geometry.shape[1] % 32 == 0) {
                    const int rows = static_cast<int>(geometry.shape[0]), cols = static_cast<int>(geometry.shape[1]);
                    const auto param = binder.parameter(name, geometry.shape, artifact::Residency::Values, QType::BF16);
                    auto source = binder.values(param.binding);
                    const int device = segments_[segment].device;
                    const DeviceGuard guard(device);
                    DeviceBuffer tmp(source.data.size()), packed(kernels::mx8_size(rows, cols));
                    const auto stream = devices[segment]->stream;
                    CUDA_CHECK(cudaMemcpyAsync(tmp.p, source.data.data(), tmp.bytes, cudaMemcpyHostToDevice, stream));
                    kernels::nano_mx8_pack(tmp.p, rows, cols, packed.p, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (head) host_head_ = std::move(source.data);
                    packed_.emplace(name, PackedMatrix{std::move(packed), rows, cols, device});
                    continue;
                }
                parameters.push_back(binder.parameter(name, geometry.shape, artifact::Residency::Device,
                                                      QType::BF16, segment));
            }
            continue;
        }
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
    if (nano_) {
        std::clog << "Mistral 5 Nano baseline uses stored BF16 directly, ignoring " << qscales
                  << " companion qscale tensors (assumed quantization metadata)\n";
        for (std::size_t i = 0; i < vectors.size(); ++i) {
            // Upload one aligned buffer per device. No second device copy of the source BF16.
            std::vector<float> staging;
            std::vector<std::size_t> offsets;
            for (const auto& p : vectors[i]) {
                const auto source = binder.values(p.binding);
                const auto offset = (staging.size() + 63) / 64 * 64;
                offsets.push_back(offset);
                staging.resize(offset + source.elements);
                auto values = std::span(staging).subspan(offset);
                if (source.format == QType::BF16) {
                    expand_bf16(source.data, values);
                } else {
                    std::memcpy(values.data(), source.data.data(), values.size_bytes());
                }
                if (values.size() <= 4096) {
                    host_.try_emplace(p.name, values.begin(), values.end());
                }
            }
            if (staging.empty()) { continue; }
            const DeviceGuard guard(segments_[i].device);
            auto& buffer = nano_vectors_.emplace_back(staging.size() * sizeof(float));
            buffer.copy_from_host(staging.data(), buffer.bytes);
            for (std::size_t j = 0; j < vectors[i].size(); ++j) {
                const auto& p = vectors[i][j];
                auto* data = static_cast<float*>(buffer.p) + offsets[j];
                tensors_.emplace(p.name, Tensor(data, DType::FP32, {static_cast<std::int32_t>(p.binding.elements)}));
                if (p.shape.size() == 2) {
                    const WeightParent parent{weight_geometry(QType::FP32, QuantLayout::Contiguous, p.shape),
                                              reinterpret_cast<const std::byte*>(data)};
                    weights_.emplace(p.name, native_weight({p.shape, {{&parent, 0, p.binding.elements}}}));
                }
            }
        }
    } else {
        storage_ = std::make_unique<GgufStorage>(artifact::Json::parse(resource("gguf_storage.json")), config_);
        storage_->validate_files();
    }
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
    if (!embedding_ram_.empty()) {
        bytes = std::span<const std::byte>(embedding_ram_).subspan(at, embedding_row_bytes_);
    } else if (embedding_map_ && embedding_file_offset_ + at + embedding_row_bytes_ <= embedding_map_->mapped_bytes().size()) {
        bytes = embedding_map_->mapped_bytes().subspan(embedding_file_offset_ + at, embedding_row_bytes_);
    } else {
        read  = reader_->read_range(embedding_offset_ + at, embedding_row_bytes_);
        bytes = read;
    }
    if (embedding_format_ == QType::BF16) {
        expand_bf16(bytes, out);
    } else if (embedding_format_ == QType::FP32) {
        std::memcpy(out.data(), bytes.data(), bytes.size());
    } else {
        ops::gguf::decode_blocks(embedding_format_, bytes, out);
    }
}

} // namespace infernix::models::mistral5
