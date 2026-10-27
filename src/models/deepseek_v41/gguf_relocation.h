#pragma once

#include "core/weight.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {

inline Weight relocate_gguf_payload(const Weight& source, const void* destination,
                                    std::uint64_t capacity) {
    const auto parent = reinterpret_cast<std::uintptr_t>(source.payload);
    const auto packed = reinterpret_cast<std::uintptr_t>(source.qdata);
    const auto target = reinterpret_cast<std::uintptr_t>(destination);
    const auto maximum = (std::numeric_limits<std::uintptr_t>::max)();
    if (!is_gguf(source.qtype) || source.layout != QuantLayout::GgufBlocks ||
        !source.payload || !source.qdata || source.scales || source.qhigh ||
        !destination || !source.payload_bytes || source.payload_bytes > maximum - parent ||
        packed < parent || packed - parent >= source.payload_bytes ||
        source.payload_bytes > capacity || source.payload_bytes > maximum - target) {
        throw std::invalid_argument("DeepSeek GGUF relocation: invalid parent or destination");
    }
    const auto offset = packed - parent;
    const auto alignment = source.qtype == QType::GGUF_Q5_K ? 4U : 2U;
    if ((target + offset) % alignment) {
        throw std::invalid_argument("DeepSeek GGUF relocation: misaligned packed blocks");
    }
    auto result = source;
    result.payload = destination;
    result.qdata = static_cast<const std::byte*>(destination) + offset;
    return result;
}

}
