#include "models/deepseek_v41/gguf_storage.h"

#include "core/weight_view.h"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <set>
#include <stdexcept>
#include <tuple>

namespace infernix::models::deepseek_v41 {
namespace {

using artifact::checked_add;
using artifact::checked_mul;
using artifact::require_members;
using artifact::require_u64;

QType stored_format(const artifact::Json& value) {
    switch (require_u64(value, "GGML type")) {
    case 8: return QType::GGUF_Q8_0;
    case 10: return QType::GGUF_Q2_K;
    case 13: return QType::GGUF_Q5_K;
    case 14: return QType::GGUF_Q6_K;
    case 16: return QType::GGUF_IQ2_XXS;
    case 17: return QType::GGUF_IQ2_XS;
    case 18: return QType::GGUF_IQ3_XXS;
    case 19: return QType::GGUF_IQ1_S;
    case 20: return QType::GGUF_IQ4_NL;
    case 21: return QType::GGUF_IQ3_S;
    case 22: return QType::GGUF_IQ2_S;
    case 29: return QType::GGUF_IQ1_M;
    case 39: return QType::GGUF_MXFP4;
    default: throw std::invalid_argument("unsupported DeepSeek GGML block type");
    }
}

StoredMatrix rows(const StoredMatrix& bank, std::uint64_t first, std::uint64_t count) {
    if (first >= bank.shape[0] || !count || count > bank.shape[0] - first) {
        throw std::out_of_range("DeepSeek stored rows exceed the bank");
    }
    const auto row_bytes = bank.bytes / bank.shape[0];
    return {bank.file, checked_add(bank.offset, checked_mul(first, row_bytes, "stored row"), "stored row"),
            checked_mul(count, row_bytes, "stored rows"), bank.format, {count, bank.shape[1]}};
}

} // namespace

std::uint64_t StoredExpert::bytes() const {
    return checked_add(checked_add(gate.bytes, up.bytes, "expert bytes"), down.bytes, "expert bytes");
}

GgufStorage::GgufStorage(const artifact::Json& resource, const TextConfig& config) {
    require_members(resource, {"version", "files", "experts", "engram"}, {}, "DeepSeek GGUF storage");
    if (require_u64(resource.at("version"), "GGUF storage version") != 1) {
        throw std::invalid_argument("unsupported DeepSeek GGUF storage version");
    }
    const auto layer_count = config.num_hidden_layers;
    experts_ = config.num_experts;
    const auto hidden = config.hidden_size;
    const auto width = config.moe_intermediate_size;
    const auto table_width = config.engram.head_dim;
    const auto& file_records = resource.at("files");
    if (!file_records.is_array() || file_records.empty()) {
        throw std::invalid_argument("DeepSeek storage requires source files");
    }
    std::set<std::filesystem::path> paths;
    for (const auto& record : file_records) {
        require_members(record, {"path", "bytes", "header_bytes", "header_sha256", "header_fnv1a64"},
                        {}, "GGUF source file");
        File file;
        file.path = std::filesystem::u8path(record.at("path").get<std::string>());
        file.bytes = require_u64(record.at("bytes"), "GGUF source bytes", true);
        file.header_bytes = require_u64(record.at("header_bytes"), "GGUF header bytes", true);
        const auto fingerprint = record.at("header_fnv1a64").get<std::string>();
        const auto parsed = std::from_chars(fingerprint.data(), fingerprint.data() + fingerprint.size(),
                                            file.header_fingerprint, 16);
        if (!file.path.is_absolute() || !paths.insert(file.path.lexically_normal()).second ||
            file.header_bytes > 64ULL * 1024 * 1024 || file.header_bytes > file.bytes ||
            fingerprint.size() != 16 || parsed.ec != std::errc{} ||
            parsed.ptr != fingerprint.data() + fingerprint.size()) {
            throw std::invalid_argument("invalid DeepSeek source file identity");
        }
        files_.push_back(std::move(file));
    }
    std::vector<std::tuple<std::size_t, std::uint64_t, std::uint64_t>> extents;
    const auto bank = [&](const artifact::Json& record, const artifact::Shape& shape) {
        require_members(record, {"file", "offset", "bytes", "ggml_type", "shape"}, {"layer"}, "GGUF bank");
        const auto file = require_u64(record.at("file"), "GGUF file index");
        const auto offset = require_u64(record.at("offset"), "GGUF bank offset");
        const auto bytes = require_u64(record.at("bytes"), "GGUF bank bytes", true);
        if (record.at("shape") != artifact::Json(shape) || file >= files_.size() ||
            offset < files_[file].header_bytes || offset > files_[file].bytes ||
            bytes > files_[file].bytes - offset) {
            throw std::invalid_argument("DeepSeek bank shape or source extent is invalid");
        }
        const auto format = stored_format(record.at("ggml_type"));
        const auto columns = shape.back();
        const auto row_count = weight_element_count(shape) / columns;
        const std::array flattened{row_count, columns};
        const auto geometry = weight_geometry(format, QuantLayout::GgufBlocks, flattened);
        if (geometry.bytes != bytes) { throw std::invalid_argument("DeepSeek bank byte count differs from blocks"); }
        extents.emplace_back(file, offset, offset + bytes);
        return StoredMatrix{static_cast<std::size_t>(file), offset, bytes, format, flattened};
    };
    const auto& expert_layers = resource.at("experts");
    if (!expert_layers.is_array() || expert_layers.size() != layer_count) {
        throw std::invalid_argument("one stored expert bank is required per DeepSeek layer");
    }
    for (std::uint32_t layer = 0; layer < layer_count; ++layer) {
        const auto& record = expert_layers[layer];
        require_members(record, {"layer", "gate", "up", "down"}, {}, "DeepSeek expert layer");
        if (require_u64(record.at("layer"), "expert layer") != layer) {
            throw std::invalid_argument("DeepSeek expert layers must be stored in model order");
        }
        layers_.push_back({bank(record.at("gate"), {experts_, width, hidden}),
                           bank(record.at("up"), {experts_, width, hidden}),
                           bank(record.at("down"), {experts_, hidden, width})});
    }
    const auto& tables = resource.at("engram");
    const auto& table_layers = config.engram.layers;
    const auto& table_rows = config.engram.layer_rows;
    if (!tables.is_array() ||
        tables.size() != table_layers.size() || tables.size() != table_rows.size()) {
        throw std::invalid_argument("DeepSeek Engram table counts differ from config");
    }
    std::set<std::uint32_t> seen_layers;
    for (std::size_t index = 0; index < tables.size(); ++index) {
        const auto layer = require_u64(tables[index].at("layer"), "Engram layer");
        if (layer >= layer_count || table_layers[index] != layer ||
            !seen_layers.insert(static_cast<std::uint32_t>(layer)).second) {
            throw std::invalid_argument("DeepSeek Engram layers differ from config");
        }
        auto matrix = bank(tables[index], {table_rows[index], table_width});
        if (!EngramRowFormat::supported(matrix.format) ||
            (!tables_.empty() && tables_.front().matrix.format != matrix.format)) {
            throw std::invalid_argument(
                "DeepSeek Engram rows must share one of IQ4_NL, Q5_K, Q6_K or Q8_0");
        }
        tables_.push_back({static_cast<std::uint32_t>(layer), matrix});
    }
    std::sort(extents.begin(), extents.end());
    for (std::size_t index = 1; index < extents.size(); ++index) {
        if (std::get<0>(extents[index - 1]) == std::get<0>(extents[index]) &&
            std::get<2>(extents[index - 1]) > std::get<1>(extents[index])) {
            throw std::invalid_argument("DeepSeek stored banks overlap");
        }
    }
}

StoredExpert GgufStorage::expert(std::uint32_t layer, std::uint32_t expert_id) const {
    if (layer >= layers_.size() || expert_id >= experts_) {
        throw std::out_of_range("DeepSeek expert address exceeds the model");
    }
    const auto& bank = layers_[layer];
    const auto slice = [&](const StoredMatrix& matrix) {
        const auto count = matrix.shape[0] / experts_;
        return rows(matrix, expert_id * count, count);
    };
    return {slice(bank.gate), slice(bank.up), slice(bank.down)};
}

StoredMatrix GgufStorage::engram_row(std::uint32_t layer, std::uint64_t row) const {
    const auto table = std::find_if(tables_.begin(), tables_.end(),
                                    [&](const Table& candidate) { return candidate.layer == layer; });
    if (table == tables_.end()) { throw std::out_of_range("no Engram table at this DeepSeek layer"); }
    return rows(table->matrix, row, 1);
}

const std::filesystem::path& GgufStorage::file_path(std::size_t file) const { return files_.at(file).path; }

void GgufStorage::validate_files() const {
    std::array<char, 65536> buffer{};
    for (const auto& file : files_) {
        if (std::filesystem::file_size(file.path) != file.bytes) {
            throw std::runtime_error("DeepSeek GGUF source file size changed: " + file.path.string());
        }
        std::ifstream stream(file.path, std::ios::binary);
        auto remaining = file.header_bytes;
        std::uint64_t fingerprint = 14695981039346656037ULL;
        while (remaining) {
            const auto count = std::min<std::uint64_t>(remaining, buffer.size());
            stream.read(buffer.data(), static_cast<std::streamsize>(count));
            if (stream.gcount() != static_cast<std::streamsize>(count)) {
                throw std::runtime_error("cannot read DeepSeek GGUF source header: " + file.path.string());
            }
            for (std::uint64_t index = 0; index < count; ++index) {
                fingerprint = (fingerprint ^ static_cast<unsigned char>(buffer[index])) * 1099511628211ULL;
            }
            remaining -= count;
        }
        if (fingerprint != file.header_fingerprint) {
            throw std::runtime_error("DeepSeek GGUF source header changed: " + file.path.string());
        }
    }
}

} // namespace infernix::models::deepseek_v41
