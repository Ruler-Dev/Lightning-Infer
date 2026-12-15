// Lean decode schedule helpers (host only, models/deepseek_v41/decode_lean.h):
//  1. lean_gpu_launch_order: VRAM hits first, then upload routes, route order within each; CPU
//     and borrowed routes never appear.
//  2. lean_cpu_routes: the CPU routes in route order; together with the GPU order and the plan's
//     remote routes every route is covered exactly once.
//  3. hold_nested: every acquisition is held while the body runs, releases run in reverse order
//     on success and on a throw from the body or from an acquisition; a declined acquisition
//     skips the body.
//  4. engram_staging_layout: per-segment slots for the Engram layers it owns, 256-byte pitch.
#include "models/deepseek_v41/decode_lean.h"

#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>

using namespace infernix::models::deepseek_v41;

namespace {

void require(bool value, const char* what) {
    if (!value) { throw std::runtime_error(std::string("decode lean: ") + what); }
}

template <typename Function>
bool throws(Function&& function) {
    try {
        function();
    } catch (const std::exception&) { return true; }
    return false;
}

using Kind = DecodeRouteKind;

void launch_order() {
    const std::vector<Kind> kinds{Kind::gpu, Kind::cpu, Kind::gpu, Kind::packed_remote, Kind::gpu,
                                  Kind::cpu};
    const std::vector<std::uint8_t> resident{0, 1, 1, 1, 0, 0};
    require(lean_gpu_launch_order(kinds, resident) == std::vector<std::uint32_t>{2, 0, 4},
            "hits first, then uploads, route order");
    require(lean_cpu_routes(kinds) == std::vector<std::uint32_t>{1, 5}, "CPU routes");
    require(lean_gpu_launch_order(std::vector<Kind>{}, std::vector<std::uint8_t>{}).empty(),
            "empty plan");
    require(throws([&] { (void)lean_gpu_launch_order(kinds, std::vector<std::uint8_t>{1}); }),
            "flag count mismatch rejected");

    // Random plans: GPU order + CPU routes + remote routes is a permutation of the routes, the
    // GPU order is stable within each residency class and hits precede uploads.
    std::mt19937 random(0xD5EA);
    for (int trial = 0; trial < 2000; ++trial) {
        const auto top_k = 1 + random() % 8;
        std::vector<Kind> plan(top_k);
        std::vector<std::uint8_t> flags(top_k);
        for (std::size_t route = 0; route < top_k; ++route) {
            plan[route]  = static_cast<Kind>(random() % 4);
            flags[route] = static_cast<std::uint8_t>(random() % 2);
        }
        const auto order = lean_gpu_launch_order(plan, flags);
        const auto cpu   = lean_cpu_routes(plan);
        std::vector<int> seen(top_k, 0);
        for (const auto route : order) {
            require(plan[route] == Kind::gpu, "only GPU routes launched");
            ++seen[route];
        }
        for (const auto route : cpu) {
            require(plan[route] == Kind::cpu, "only CPU routes on the lane");
            ++seen[route];
        }
        for (std::size_t route = 0; route < top_k; ++route) {
            const bool remote = plan[route] == Kind::packed_remote || plan[route] == Kind::slot_remote;
            require(seen[route] == (remote ? 0 : 1), "every local route exactly once");
        }
        bool uploads = false;
        for (std::size_t at = 0; at < order.size(); ++at) {
            if (!flags[order[at]]) { uploads = true; }
            require(!(uploads && flags[order[at]]), "a hit after an upload route");
            if (at && flags[order[at]] == flags[order[at - 1]]) {
                require(order[at] > order[at - 1], "route order within a class");
            }
        }
        for (std::size_t at = 1; at < cpu.size(); ++at) {
            require(cpu[at] > cpu[at - 1], "CPU route order");
        }
    }
}

void nested_holds() {
    for (std::size_t count = 0; count <= 6; ++count) {
        std::vector<int> held(count, 0);
        std::vector<std::string> log;
        bool body_saw_all = false;
        const bool ran = hold_nested(
            count,
            [&](std::size_t index, const std::function<void()>& inner) {
                held[index] = 1;
                log.push_back("+" + std::to_string(index));
                inner();
                held[index] = 0;
                log.push_back("-" + std::to_string(index));
            },
            [&] {
                body_saw_all = std::all_of(held.begin(), held.end(), [](int h) { return h == 1; });
                log.push_back("body");
            });
        require(ran && body_saw_all, "body runs with every lease held");
        std::vector<std::string> expected;
        for (std::size_t index = 0; index < count; ++index) {
            expected.push_back("+" + std::to_string(index));
        }
        expected.push_back("body");
        for (std::size_t index = count; index-- > 0;) {
            expected.push_back("-" + std::to_string(index));
        }
        require(log == expected, "acquire in order, release in reverse order");
    }

    // A throwing body unwinds every scope (RAII releases), in reverse order.
    std::vector<std::size_t> released;
    struct Release {
        std::vector<std::size_t>& log;
        std::size_t index;
        ~Release() { log.push_back(index); }
    };
    require(throws([&] {
                (void)hold_nested(
                    4,
                    [&](std::size_t index, const std::function<void()>& inner) {
                        Release guard{released, index};
                        inner();
                    },
                    [] { throw std::runtime_error("body"); });
            }),
            "body exception propagates");
    require(released == std::vector<std::size_t>{3, 2, 1, 0}, "unwinding releases every lease");

    // A throwing acquisition releases the earlier ones and skips the body.
    released.clear();
    bool body = false;
    require(throws([&] {
                (void)hold_nested(
                    4,
                    [&](std::size_t index, const std::function<void()>& inner) {
                        Release guard{released, index};
                        if (index == 2) { throw std::runtime_error("acquire"); }
                        inner();
                    },
                    [&] { body = true; });
            }),
            "acquisition exception propagates");
    require(!body && released == std::vector<std::size_t>{2, 1, 0}, "partial acquisition unwinds");

    // A declined acquisition (inner not called) skips the body.
    body = false;
    const bool ran = hold_nested(
        3,
        [&](std::size_t index, const std::function<void()>& inner) {
            if (index != 1) { inner(); }
        },
        [&] { body = true; });
    require(!ran && !body, "declined acquisition skips the body");
}

void engram_layout() {
    const std::vector<std::uint32_t> layers{1, 14};
    const auto first = engram_staging_layout(layers, 0, 24, 24 * 144);
    require(first.layers == layers, "segment 0 owns both Engram layers");
    require(first.slot_bytes == 3456 && first.slot_stride == 3584, "256-byte pitch");
    require(first.total_bytes == 2 * 3584, "total bytes");
    require(first.offset(1) == 0 && first.offset(14) == 3584, "slot offsets");
    require(first.slot(2) == -1 && throws([&] { (void)first.offset(2); }), "unstaged layer");
    const auto second = engram_staging_layout(layers, 24, 40, 24 * 144);
    require(second.layers.empty() && second.total_bytes == 0, "segment 1 owns none");
    const auto split = engram_staging_layout(layers, 10, 40, 256);
    require(split.layers == std::vector<std::uint32_t>{14} && split.slot_stride == 256 &&
                split.offset(14) == 0,
            "boundary inside the Engram layers");
    require(throws([&] { (void)engram_staging_layout(std::vector<std::uint32_t>{14, 1}, 0, 40, 8); }),
            "unsorted layers rejected");
    require(throws([&] { (void)engram_staging_layout(layers, 5, 4, 8); }), "inverted range rejected");
}

} // namespace

int main() {
    try {
        launch_order();
        nested_holds();
        engram_layout();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("deepseek_v41 decode lean: PASS\n");
    return 0;
}
