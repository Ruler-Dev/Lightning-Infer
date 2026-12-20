#pragma once

// Lean decode schedule (ProgramToggles::lean_decode, INFERNIX_DEEPSEEK_LEAN_DECODE). Host-only
// helpers of program.cpp, kept free of CUDA so they can be unit tested:
//   - the launch order of one decode layer's GPU routes (VRAM hits first, then the routes that
//     need an upload), the order the CPU-lane overlap path already used for its first expert;
//   - nested acquisition of every CPU route's host lease before the lane starts, so the lane runs
//     all host-tier experts of the layer while this thread launches the GPU routes;
//   - the layout of the per-token Engram row staging of one segment.
// None of them changes which experts are computed, where, or the route-order combine.

#include "models/deepseek_v41/cpu_lane.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41 {

// GPU routes of `kinds` (DecodeRouteKind::gpu) in launch order: the VRAM-resident ones in route
// order, then the others in route order. `resident[r]` is read for GPU routes only.
inline std::vector<std::uint32_t> lean_gpu_launch_order(std::span<const DecodeRouteKind> kinds,
                                                        std::span<const std::uint8_t> resident) {
    if (resident.size() != kinds.size()) {
        throw std::invalid_argument("DeepSeek lean decode: residency flags per route");
    }
    std::vector<std::uint32_t> order;
    for (const bool first : {true, false}) {
        for (std::uint32_t route = 0; route < kinds.size(); ++route) {
            if (kinds[route] == DecodeRouteKind::gpu && (resident[route] != 0) == first) {
                order.push_back(route);
            }
        }
    }
    return order;
}

// The CPU routes of `kinds`, in route order.
inline std::vector<std::uint32_t> lean_cpu_routes(std::span<const DecodeRouteKind> kinds) {
    std::vector<std::uint32_t> routes;
    for (std::uint32_t route = 0; route < kinds.size(); ++route) {
        if (kinds[route] == DecodeRouteKind::cpu) { routes.push_back(route); }
    }
    return routes;
}

// Calls acquire(0, k0), where k0 calls acquire(1, k1), ... and k(count-1) runs body(): every
// acquisition is held (its scope is open) while body runs, and they are released in reverse
// order on every exit, also when body or an acquisition throws. acquire(index, inner) must call
// inner exactly once while its resource is held, or not at all (then body does not run and
// hold_nested returns false).
template <typename Acquire, typename Body>
bool hold_nested(std::size_t count, Acquire&& acquire, Body&& body) {
    bool ran = false;
    std::function<void(std::size_t)> level = [&](std::size_t index) {
        if (index == count) {
            body();
            ran = true;
            return;
        }
        acquire(index, std::function<void()>([&, index] { level(index + 1); }));
    };
    level(0);
    return ran;
}

// Per-token Engram row staging of one segment: one pinned host block and one device block with a
// 256-byte aligned slot per Engram layer of the segment, filled once per token (all rows of the
// token are known from its hashes) and uploaded with one asynchronous copy.
struct EngramStagingLayout {
    std::vector<std::uint32_t> layers;   // Engram layers of the segment, ascending
    std::size_t slot_bytes   = 0;        // bytes of one layer's rows
    std::size_t slot_stride  = 0;        // aligned slot pitch
    std::size_t total_bytes  = 0;

    // Slot index of `layer`, or -1 when the layer has no Engram block in this segment.
    int slot(std::uint32_t layer) const noexcept {
        for (std::size_t index = 0; index < layers.size(); ++index) {
            if (layers[index] == layer) { return static_cast<int>(index); }
        }
        return -1;
    }

    std::size_t offset(std::uint32_t layer) const {
        const auto index = slot(layer);
        if (index < 0) { throw std::out_of_range("DeepSeek Engram staging: layer not staged"); }
        return std::size_t(index) * slot_stride;
    }
};

// `engram_layers` lists every Engram layer of the model; the segment owns [begin, end).
inline EngramStagingLayout engram_staging_layout(std::span<const std::uint32_t> engram_layers,
                                                 std::uint32_t begin, std::uint32_t end,
                                                 std::size_t slot_bytes) {
    if (begin > end) { throw std::invalid_argument("DeepSeek Engram staging: segment range"); }
    EngramStagingLayout layout;
    layout.slot_bytes  = slot_bytes;
    layout.slot_stride = (slot_bytes + 255) / 256 * 256;
    for (const auto layer : engram_layers) {
        if (layer >= begin && layer < end) { layout.layers.push_back(layer); }
    }
    for (std::size_t index = 1; index < layout.layers.size(); ++index) {
        if (layout.layers[index] <= layout.layers[index - 1]) {
            throw std::invalid_argument("DeepSeek Engram staging: layers must ascend");
        }
    }
    layout.total_bytes = layout.layers.size() * layout.slot_stride;
    return layout;
}

} // namespace infernix::models::deepseek_v41
