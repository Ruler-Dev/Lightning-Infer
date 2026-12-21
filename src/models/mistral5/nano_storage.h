#pragma once

#include "artifact/reader.h"

#include <span>
#include <string_view>

namespace infernix::models::mistral5 {

// Load one block's small offset table once. The reader must outlive the table.
class NanoExpertTable {
public:
    NanoExpertTable(const artifact::Reader& reader, std::string_view table);

    // Destination holds E2M1 pairs followed by E4M3 scales. The FP32 multiplier
    // can live in another shard and is returned separately.
    [[nodiscard]] float read(std::uint32_t expert, bool down, std::span<std::byte> destination) const;

private:
    const artifact::Reader& reader_;
    std::vector<std::byte> offsets_;
};

} // namespace infernix::models::mistral5
