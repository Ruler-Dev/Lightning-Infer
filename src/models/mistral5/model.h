// Mistral 5 weights on their devices: dense parameters materialised per block segment, routed
// experts left in GGUF or Nano shards, the token embedding read row by row from the file.
#pragma once

#include "artifact/binder.h"
#include "core/arena.h"
#include "core/read_only_file.h"
#include "models/mistral5/config.h"
#include "models/mistral5/gguf_storage.h"

#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace infernix::models::mistral5 {

struct DeviceSegment {
    std::uint32_t begin, end; // blocks [begin, end)
    int device;
};

class Model {
public:
    // One device per segment; segment_ends are block indices, the last equal to the block count.
    Model(const std::filesystem::path& path, std::span<DeviceContext* const> devices,
          std::span<const std::uint32_t> segment_ends, bool load_mtp = false, bool mx8 = false, bool compact_head = false,
          bool ram_embedding = false);
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    const TextConfig& config() const noexcept { return config_; }
    bool nano() const noexcept { return nano_; }
    const artifact::Reader& reader() const noexcept { return *reader_; }
    const GgufStorage& storage() const;
    std::span<const DeviceSegment> segments() const noexcept { return segments_; }
    struct PackedMatrix {
        DeviceBuffer data;
        int rows, cols, device;
    };
    std::span<const std::byte> host_head() const noexcept { return host_head_; }
    const auto& packed_matrices() const noexcept { return packed_; }
    const Weight& weight(const std::string& name) const { return weights_.at(name); }
    const float* values(const std::string& name) const {
        return static_cast<const float*>(tensors_.at(name).data);
    }
    // Host copy of a small FP32 parameter (residual scalars, router bias).
    const std::vector<float>& host(const std::string& name) const { return host_.at(name); }
    const std::string& vocabulary() const noexcept { return vocabulary_; }
    // One token embedding row, decoded exactly from its stored blocks. Safe from several threads.
    void embedding(std::int32_t token, std::span<float> out) const;

private:
    TextConfig config_;
    bool nano_ = false;
    std::vector<std::byte> host_head_;
    std::map<std::string, PackedMatrix, std::less<>> packed_;
    std::vector<DeviceBuffer> nano_vectors_;
    std::unique_ptr<artifact::Reader> reader_;
    std::vector<DeviceSegment> segments_;
    artifact::MaterializedArtifact backing_;
    std::map<std::string, Weight, std::less<>> weights_;
    std::map<std::string, Tensor, std::less<>> tensors_;
    std::map<std::string, std::vector<float>, std::less<>> host_;
    std::unique_ptr<GgufStorage> storage_;
    std::string vocabulary_;
    std::vector<std::byte> embedding_ram_;
    QType embedding_format_          = QType::FP32;
    std::uint64_t embedding_offset_  = 0;
    std::uint64_t embedding_row_bytes_ = 0;
    // The table through a mapped view of its file: rows are read by any thread and stay in the
    // file cache (a direct read per row is a disk access every time).
    std::unique_ptr<ReadOnlyFile> embedding_map_;
    std::uint64_t embedding_file_offset_ = 0;
};

} // namespace infernix::models::mistral5
