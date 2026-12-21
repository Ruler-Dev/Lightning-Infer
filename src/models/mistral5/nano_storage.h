#pragma once

#include "artifact/reader.h"
#include "models/mistral5/gguf_storage.h"

#include <span>
#include <string_view>

namespace infernix::models::mistral5 {

// A local projection frame is codes, scales and the scalar FP32 multiplier.
// The NVFP4_MUL tag here describes this runtime frame only.
inline StoredExpert nano_expert_layout() {
    constexpr auto bytes = 4096 * 768 * 9 / 16 + sizeof(float);
    return {{0, 0, bytes, QType::NVFP4_MUL, {4096, 768}},
            {0, 0, bytes, QType::NVFP4_MUL, {768, 4096}}};
}

// Load one block's small offset table once. The reader must outlive the table.
class NanoExpertTable {
public:
    NanoExpertTable(const artifact::Reader& reader, std::string_view table);

    // Destination holds E2M1 pairs followed by E4M3 scales. The FP32 multiplier
    // can live in another shard and is returned separately.
    [[nodiscard]] float read(std::uint32_t expert, bool down, std::span<std::byte> destination) const;

    void read_frame(std::uint32_t expert, bool down, std::span<std::byte> destination) const;

private:
    const artifact::Reader& reader_;
    std::vector<std::byte> offsets_;
};

} // namespace infernix::models::mistral5
