// Routed expert stacks of a Mistral 5 GGUF, read in place.
//
// Each MoE block stores two stacked tensors, `ffn_up_exps` [experts, width, latent] and
// `ffn_down_exps` [experts, latent, width]; one expert is a contiguous slice of each at a
// uniform stride. There is no gate matrix: the expert is down(sqrelu(up(x))).
#pragma once

#include "core/weight.h"
#include "models/mistral5/config.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace infernix::models::mistral5 {

struct StoredMatrix {
    std::size_t file     = 0;
    std::uint64_t offset = 0;
    std::uint64_t bytes  = 0;
    QType format         = QType::GGUF_IQ2_XXS;
    std::array<std::uint64_t, 2> shape{}; // rows, columns
};

struct StoredExpert {
    StoredMatrix up;   // [width, latent]
    StoredMatrix down; // [latent, width]

    [[nodiscard]] std::uint64_t bytes() const noexcept { return up.bytes + down.bytes; }
};

struct StoredExtent {
    std::uint64_t offset = 0;
    std::uint64_t bytes  = 0;
};

class GgufStorage {
public:
    GgufStorage(const artifact::Json& resource, const TextConfig& config);

    // `block` is the model block index; it must be a MoE block.
    [[nodiscard]] StoredExpert expert(std::uint32_t block, std::uint32_t expert) const;
    [[nodiscard]] StoredExpert mtp_expert(std::uint32_t expert) const;
    [[nodiscard]] bool has_mtp() const noexcept { return mtp_.has_value(); }
    // Bytes of one expert pair; every routed expert of the model has this size.
    [[nodiscard]] std::uint64_t expert_bytes() const noexcept { return expert_bytes_; }
    // The appended vision GGUF, when the file has one.
    [[nodiscard]] const std::optional<StoredExtent>& vision() const noexcept { return vision_; }
    [[nodiscard]] const std::filesystem::path& file_path(std::size_t file) const;
    void validate_files() const;

private:
    struct File {
        std::filesystem::path path;
        std::uint64_t bytes              = 0;
        std::uint64_t header_bytes       = 0;
        std::uint64_t header_fingerprint = 0;
    };
    struct Pair {
        StoredMatrix up, down;
    };
    [[nodiscard]] StoredExpert slice(const Pair& pair, std::uint32_t expert) const;

    std::vector<File> files_;
    std::vector<std::int32_t> block_to_pair_;
    std::vector<Pair> pairs_;
    std::optional<Pair> mtp_;
    std::optional<StoredExtent> vision_;
    std::uint32_t experts_       = 0;
    std::uint64_t expert_bytes_  = 0;
};

} // namespace infernix::models::mistral5
