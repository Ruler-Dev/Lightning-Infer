#include "models/mistral5/nano_storage.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace infernix::models::mistral5 {
namespace {
constexpr std::size_t count = 512;
constexpr std::size_t stride = 6 * sizeof(std::uint64_t);
constexpr std::size_t elements = 4096 * 768;
constexpr std::size_t code_bytes = elements / 2;
constexpr std::size_t scale_bytes = elements / 16;
} // namespace

NanoExpertTable::NanoExpertTable(const artifact::Reader& reader, std::string_view table) : reader_(reader) {
    const auto& config = reader.directory().component("text").config;
    const auto& moe = config.at("moe");
    if (config.at("expert_storage") != "nano_nvfp4_v1" || moe.at("width") != 4096 ||
        moe.at("latent") != 768 || moe.at("experts") != count) {
        throw artifact::ArtifactError("invalid Nano projection layout");
    }
    const auto handle = reader.find(table);
    const auto& object = reader.directory().object(handle);
    if (!std::holds_alternative<artifact::ResourceObject>(object) || artifact::object_bytes(object) != count * stride) {
        throw artifact::ArtifactError("invalid Nano offset table");
    }
    offsets_ = reader.read_object(handle);
    // Up and down have equal sizes. Disallow aliases, even across experts.
    constexpr std::array sizes{code_bytes, scale_bytes, sizeof(float)};
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    ranges.reserve(count * 6);
    for (std::size_t i = 0; i < count * 6; ++i) {
        const auto offset = artifact::read_u64_le(offsets_.data() + i * 8);
        const auto bytes = sizes[i % 3];
        const auto segments = reader.segments(offset, bytes);
        if (segments.size() != 1 || !reader.directory().files[segments.front().file_index].external) {
            throw artifact::ArtifactError("Nano plane outside a single external shard");
        }
        ranges.emplace_back(offset, offset + bytes);
    }
    std::sort(ranges.begin(), ranges.end());
    for (std::size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            throw artifact::ArtifactError("overlapping Nano expert planes");
        }
    }
}

float NanoExpertTable::read(std::uint32_t expert, bool down, std::span<std::byte> destination) const {
    if (expert >= count || destination.size() != code_bytes + scale_bytes) {
        throw artifact::ArtifactError("invalid Nano expert or buffer size");
    }
    const auto* entry = offsets_.data() + expert * stride + (down ? stride / 2 : 0);
    const auto read_plane = [&](int plane, std::span<std::byte> bytes) {
        const auto offset = artifact::read_u64_le(entry + plane * 8);
        reader_.read_into(offset, bytes);
    };
    float multiplier = 0;
    read_plane(2, std::as_writable_bytes(std::span(&multiplier, 1)));
    if (!std::isfinite(multiplier) || multiplier < 0) {
        throw artifact::ArtifactError("invalid Nano global scale");
    }
    read_plane(0, destination.first(code_bytes));
    read_plane(1, destination.last(scale_bytes));
    for (const auto value : destination.last(scale_bytes)) {
        if (value >= std::byte{127} && value != std::byte{128}) {
            throw artifact::ArtifactError("invalid Nano E4M3 scale");
        }
    }
    return multiplier;
}

void NanoExpertTable::read_frame(std::uint32_t expert, bool down, std::span<std::byte> destination) const {
    if (destination.size() != nano_expert_layout().up.bytes) {
        throw artifact::ArtifactError("invalid Nano frame size");
    }
    const auto payload = destination.first(destination.size() - sizeof(float));
    const auto mul = read(expert, down, payload);
    std::memcpy(destination.data() + payload.size(), &mul, sizeof(float));
}

} // namespace infernix::models::mistral5
