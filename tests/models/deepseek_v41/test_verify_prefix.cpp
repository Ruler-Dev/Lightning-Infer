#include "models/deepseek_v41/verification_prefix.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace infernix::models::deepseek_v41;

namespace {

void require(bool valid, const char* message) {
    if (!valid) { throw std::runtime_error(message); }
}

template <typename Function>
void rejects(Function&& function) {
    bool rejected = false;
    try { function(); } catch (const std::exception&) { rejected = true; }
    require(rejected, "invalid verification prefix operand accepted");
}

struct ScalarWrite {
    std::size_t column, word;
    std::int32_t value;
};

void metadata_prefixes() {
    for (std::uint32_t begin = 126; begin <= 129; ++begin) {
        for (std::size_t columns = 1; columns <= 5; ++columns) {
            std::array<std::byte, VerificationPrefixMetadata::bytes> base;
            for (std::size_t index = 0; index < base.size(); ++index) {
                base[index] = std::byte((index * 17 + begin) % 256);
            }
            const auto original = base;
            std::array<std::vector<ScalarWrite>, 3> layers;
            for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                for (std::size_t column = 0; column < columns; ++column) {
                    const auto position = static_cast<std::int32_t>(begin + column);
                    auto& writes = layers[layer];
                    writes.push_back({column, 0, position + 1000});
                    writes.push_back({column, 1, position});
                    if (layer == 0) { writes.push_back({column, 3, position + 1}); }
                    if (layer == 1) {
                        writes.push_back({column, 4, position});
                        writes.push_back({column, 5, position});
                    }
                    if (layer == 2 && (position + 1) % 2 == 0) {
                        writes.push_back({column, 4, position - 1});
                        writes.push_back({column, 5, (position + 1) / 2 - 1});
                    }
                }
            }
            VerificationPrefixMetadata metadata;
            for (const auto& layer : layers) {
                for (const auto& write : layer) {
                    metadata.record(write.column, write.word, write.value);
                }
            }
            auto expected = base;
            require(metadata.prefix(base, 0) == expected, "zero prefix changed metadata");
            for (std::size_t column = 0; column < columns; ++column) {
                for (const auto& layer : layers) {
                    for (const auto& write : layer) {
                        if (write.column == column) {
                            std::memcpy(expected.data() + write.word * sizeof(std::int32_t),
                                        &write.value, sizeof(write.value));
                        }
                    }
                }
                require(metadata.prefix(base, column + 1) == expected,
                        "layer-walk metadata differs from serial prefix bytes");
            }
            require(base == original, "metadata folding changed base bytes");
            auto changed = metadata.prefix(base, columns);
            changed[0] ^= std::byte{255};
            require(metadata.prefix(base, columns) == expected,
                    "prefix metadata images alias mutable storage");
        }
    }
    VerificationPrefixMetadata metadata;
    std::array<std::byte, VerificationPrefixMetadata::bytes> base{};
    rejects([&] { metadata.record(5, 0, 1); });
    rejects([&] { metadata.record(0, 16, 1); });
    rejects([&] { (void)metadata.prefix(base, 6); });
    rejects([&] { (void)metadata.prefix(std::span<const std::byte>(base).first(63), 1); });
}

struct Tap {
    std::uint32_t position;
    std::vector<std::uint32_t> payload;
    bool operator==(const Tap&) const = default;
};

Tap tap(std::uint32_t position) {
    return {position, {0x7fc00001U + position, 0x80000000U, position * 31}};
}

void tap_prefixes() {
    constexpr std::uint32_t begin = 129;
    constexpr std::size_t capacity = 129;
    std::vector<Tap> base;
    for (std::uint32_t position = 0; position < begin; ++position) {
        base.push_back(tap(position));
    }
    for (std::size_t columns = 1; columns <= 5; ++columns) {
        std::vector<Tap> completed;
        for (std::uint32_t position = static_cast<std::uint32_t>(columns);
             position < begin + columns; ++position) {
            completed.push_back(tap(position));
        }
        for (std::size_t prefix = 0; prefix <= columns; ++prefix) {
            auto retained = base;
            merge_verification_prefix_taps<Tap>(retained, completed, begin, prefix, capacity);
            std::vector<Tap> expected;
            for (auto position = static_cast<std::uint32_t>(prefix);
                 position < begin + prefix; ++position) {
                expected.push_back(tap(position));
            }
            require(retained == expected, "prefix taps lost evicted base history or exact bytes");
            retained.front().payload[0] ^= 1;
            require(base.front() == tap(0), "retained taps alias base payload");
            require(completed.front() == tap(static_cast<std::uint32_t>(columns)),
                    "retained taps alias completed payload");
        }
    }
    const std::array<Tap, 1> completed{tap(begin)};
    auto retained = base;
    rejects([&] { merge_verification_prefix_taps<Tap>(retained, completed, begin, 1, 0); });
    rejects([&] { merge_verification_prefix_taps<Tap>(retained, completed, begin, 6, capacity); });
    rejects([&] { merge_verification_prefix_taps<Tap>(retained, completed, begin - 1, 1, capacity); });
    rejects([&] { merge_verification_prefix_taps<Tap>(retained, completed, begin, 2, capacity); });
}

}

int main() {
    try {
        metadata_prefixes();
        tap_prefixes();
        std::puts("DeepSeek exact verification metadata and capped prefix taps: PASS");
        return 0;
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "%s\n", failure.what());
        return 1;
    }
}
