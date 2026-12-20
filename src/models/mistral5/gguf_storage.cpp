#include "models/mistral5/gguf_storage.h"

#include "core/weight_view.h"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <stdexcept>
#include <tuple>

namespace infernix::models::mistral5 {
namespace {

using artifact::checked_add;
using artifact::checked_mul;
using artifact::require_members;
using artifact::require_u64;

// Formats the routed expert kernels read: DwarfStar's release quantisations.
QType stored_format(const artifact::Json& value) {
    switch (require_u64(value, "GGML type")) {
    case 0: return QType::FP32; // synthetic test models
    case 10: return QType::GGUF_Q2_K;
    case 16: return QType::GGUF_IQ2_XXS;
    case 39: return QType::GGUF_MXFP4;
    default: throw std::invalid_argument("unsupported Mistral 5 expert block type");
    }
}

} // namespace

GgufStorage::GgufStorage(const artifact::Json& resource, const TextConfig& config) {
    require_members(resource, {"version", "files", "experts", "mtp_experts", "vision"}, {},
                    "Mistral 5 GGUF storage");
    if (require_u64(resource.at("version"), "GGUF storage version") != 1) {
        throw std::invalid_argument("unsupported Mistral 5 GGUF storage version");
    }
    experts_ = config.moe.experts;
    const auto& file_records = resource.at("files");
    if (!file_records.is_array() || file_records.size() != 1) {
        throw std::invalid_argument("Mistral 5 storage requires exactly one source file");
    }
    for (const auto& record : file_records) {
        require_members(record, {"path", "bytes", "header_bytes", "header_sha256", "header_fnv1a64"},
                        {}, "GGUF source file");
        File file;
        file.path         = std::filesystem::u8path(record.at("path").get<std::string>());
        file.bytes        = require_u64(record.at("bytes"), "GGUF source bytes", true);
        file.header_bytes = require_u64(record.at("header_bytes"), "GGUF header bytes", true);
        const auto fingerprint = record.at("header_fnv1a64").get<std::string>();
        const auto parsed = std::from_chars(fingerprint.data(), fingerprint.data() + fingerprint.size(),
                                            file.header_fingerprint, 16);
        if (!file.path.is_absolute() || file.header_bytes > 64ULL * 1024 * 1024 ||
            file.header_bytes > file.bytes || fingerprint.size() != 16 || parsed.ec != std::errc{} ||
            parsed.ptr != fingerprint.data() + fingerprint.size()) {
            throw std::invalid_argument("invalid Mistral 5 source file identity");
        }
        files_.push_back(std::move(file));
    }

    std::vector<std::tuple<std::uint64_t, std::uint64_t>> extents;
    const auto extent = [&](std::uint64_t offset, std::uint64_t bytes) {
        const File& file = files_.front();
        if (offset < file.header_bytes || offset > file.bytes || bytes > file.bytes - offset) {
            throw std::invalid_argument("Mistral 5 source extent is outside the file");
        }
        extents.emplace_back(offset, offset + bytes);
    };
    const auto bank = [&](const artifact::Json& record, const artifact::Shape& shape) {
        require_members(record, {"file", "offset", "bytes", "expert_bytes", "ggml_type", "shape"}, {},
                        "GGUF expert stack");
        const auto offset = require_u64(record.at("offset"), "expert stack offset");
        const auto bytes  = require_u64(record.at("bytes"), "expert stack bytes", true);
        if (record.at("shape") != artifact::Json(shape) ||
            require_u64(record.at("file"), "GGUF file index") != 0) {
            throw std::invalid_argument("Mistral 5 expert stack shape differs from the config");
        }
        const auto format = stored_format(record.at("ggml_type"));
        const std::array flattened{checked_mul(shape[0], shape[1], "expert rows"), shape[2]};
        const auto expected = format == QType::FP32
                                  ? checked_mul(checked_mul(flattened[0], flattened[1], "expert"), 4, "expert")
                                  : weight_geometry(format, QuantLayout::GgufBlocks, flattened).bytes;
        if (expected != bytes ||
            checked_mul(require_u64(record.at("expert_bytes"), "expert bytes", true), experts_,
                        "expert stride") != bytes) {
            throw std::invalid_argument("Mistral 5 expert stack byte count differs from its blocks");
        }
        extent(offset, bytes);
        return StoredMatrix{0, offset, bytes, format, flattened};
    };
    const auto pair = [&](const artifact::Json& record) {
        return Pair{bank(record.at("up"), {experts_, config.moe.width, config.moe.latent}),
                    bank(record.at("down"), {experts_, config.moe.latent, config.moe.width})};
    };

    const auto& stacks = resource.at("experts");
    if (!stacks.is_array() || stacks.size() != config.count(Ffn::Moe)) {
        throw std::invalid_argument("one expert pair is required per Mistral 5 MoE block");
    }
    block_to_pair_.assign(config.blocks.size(), -1);
    std::uint64_t previous = 0;
    for (const auto& record : stacks) {
        require_members(record, {"block", "up", "down"}, {}, "Mistral 5 expert block");
        const auto block = require_u64(record.at("block"), "expert block");
        if (block >= config.blocks.size() || config.blocks[block].ffn != Ffn::Moe ||
            (!pairs_.empty() && block <= previous)) {
            throw std::invalid_argument("Mistral 5 expert blocks must be MoE blocks in model order");
        }
        previous              = block;
        block_to_pair_[block] = static_cast<std::int32_t>(pairs_.size());
        pairs_.push_back(pair(record));
    }
    const auto& mtp = resource.at("mtp_experts");
    if (mtp.is_null() != (config.mtp_layers == 0)) {
        throw std::invalid_argument("Mistral 5 MTP expert stacks differ from the config");
    }
    if (!mtp.is_null()) {
        require_members(mtp, {"up", "down"}, {}, "Mistral 5 MTP experts");
        mtp_ = pair(mtp);
    }
    const auto& vision = resource.at("vision");
    if (!vision.is_null()) {
        require_members(vision, {"offset", "bytes"}, {}, "Mistral 5 vision extent");
        vision_ = StoredExtent{require_u64(vision.at("offset"), "vision offset"),
                               require_u64(vision.at("bytes"), "vision bytes", true)};
        extent(vision_->offset, vision_->bytes);
    }

    std::sort(extents.begin(), extents.end());
    for (std::size_t index = 1; index < extents.size(); ++index) {
        if (std::get<1>(extents[index - 1]) > std::get<0>(extents[index])) {
            throw std::invalid_argument("Mistral 5 stored extents overlap");
        }
    }
    const Pair& first = pairs_.empty() ? *mtp_ : pairs_.front();
    expert_bytes_     = (first.up.bytes + first.down.bytes) / experts_;
    const auto same = [&](const Pair& other) {
        return other.up.bytes == first.up.bytes && other.down.bytes == first.down.bytes &&
               other.up.format == first.up.format && other.down.format == first.down.format;
    };
    if (!std::all_of(pairs_.begin(), pairs_.end(), same) || (mtp_ && !same(*mtp_))) {
        throw std::invalid_argument("Mistral 5 expert stacks must share one format and size");
    }
}

StoredExpert GgufStorage::slice(const Pair& pair, std::uint32_t expert) const {
    if (expert >= experts_) { throw std::out_of_range("Mistral 5 expert id exceeds the stack"); }
    const auto one = [&](const StoredMatrix& stack) {
        const auto rows   = stack.shape[0] / experts_;
        const auto stride = stack.bytes / experts_;
        return StoredMatrix{stack.file,
                            checked_add(stack.offset, checked_mul(expert, stride, "expert"), "expert"),
                            stride, stack.format, {rows, stack.shape[1]}};
    };
    return {one(pair.up), one(pair.down)};
}

StoredExpert GgufStorage::expert(std::uint32_t block, std::uint32_t expert_id) const {
    if (block >= block_to_pair_.size() || block_to_pair_[block] < 0) {
        throw std::out_of_range("no routed experts at this Mistral 5 block");
    }
    return slice(pairs_[static_cast<std::size_t>(block_to_pair_[block])], expert_id);
}

StoredExpert GgufStorage::mtp_expert(std::uint32_t expert_id) const {
    if (!mtp_) { throw std::out_of_range("this Mistral 5 model has no MTP experts"); }
    return slice(*mtp_, expert_id);
}

const std::filesystem::path& GgufStorage::file_path(std::size_t file) const {
    return files_.at(file).path;
}

void GgufStorage::validate_files() const {
    std::array<char, 65536> buffer{};
    for (const auto& file : files_) {
        if (std::filesystem::file_size(file.path) != file.bytes) {
            throw std::runtime_error("Mistral 5 GGUF source file size changed: " + file.path.string());
        }
        std::ifstream stream(file.path, std::ios::binary);
        auto remaining            = file.header_bytes;
        std::uint64_t fingerprint = 14695981039346656037ULL;
        while (remaining) {
            const auto count = std::min<std::uint64_t>(remaining, buffer.size());
            stream.read(buffer.data(), static_cast<std::streamsize>(count));
            if (stream.gcount() != static_cast<std::streamsize>(count)) {
                throw std::runtime_error("cannot read Mistral 5 GGUF source header: " + file.path.string());
            }
            for (std::uint64_t index = 0; index < count; ++index) {
                fingerprint = (fingerprint ^ static_cast<unsigned char>(buffer[index])) * 1099511628211ULL;
            }
            remaining -= count;
        }
        if (fingerprint != file.header_fingerprint) {
            throw std::runtime_error("Mistral 5 GGUF source header changed: " + file.path.string());
        }
    }
}

} // namespace infernix::models::mistral5
