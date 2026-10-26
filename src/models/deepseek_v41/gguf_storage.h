#pragma once

#include "models/deepseek_v41/config.h"
#include "core/weight.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace infernix::models::deepseek_v41 {

struct StoredMatrix {
    std::size_t file = 0;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
    QType format = QType::GGUF_IQ1_M;
    std::array<std::uint64_t, 2> shape{};
};

struct StoredExpert {
    StoredMatrix gate;
    StoredMatrix up;
    StoredMatrix down;

    [[nodiscard]] std::uint64_t bytes() const;
};

class GgufStorage {
public:
    GgufStorage(const artifact::Json& resource, const TextConfig& config);

    [[nodiscard]] StoredExpert expert(std::uint32_t layer, std::uint32_t expert) const;
    [[nodiscard]] StoredMatrix engram_row(std::uint32_t layer, std::uint64_t row) const;
    [[nodiscard]] const std::filesystem::path& file_path(std::size_t file) const;
    void validate_files() const;

private:
    struct File {
        std::filesystem::path path;
        std::uint64_t bytes = 0;
        std::uint64_t header_bytes = 0;
        std::uint64_t header_fingerprint = 0;
    };
    struct Table {
        std::uint32_t layer = 0;
        StoredMatrix matrix;
    };
    std::vector<File> files_;
    std::vector<StoredExpert> layers_;
    std::vector<Table> tables_;
    std::uint32_t experts_ = 0;
};

} // namespace infernix::models::deepseek_v41
