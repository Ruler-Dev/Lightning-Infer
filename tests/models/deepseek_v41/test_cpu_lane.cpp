// WP3 CPU lane qualification (host only).
//  1. The canonical CPU expert computed on the lane thread is bitwise the main-thread result, for
//     real-shaped IQ2_XXS experts (gate/up [2304,5120], down [5120,2304]) and IQ1_M/IQ2_XS, with
//     either thread's MXCSR perturbed (the canonical code establishes its own environment).
//  2. Packed CPU output columns (the pinned [hidden, n_cpu] buffer of ffn_pipelined) equal the
//     per-expert outputs of the previous path.
//  3. DecodeRoutePlan maps every route to the storage the previous path read, so the route-order
//     combine is the same sequence of additions.
//  4. Lane exceptions propagate; CpuLaneJoin keeps a lent buffer alive while unwinding.
//  5. Timing: lane hand-off overhead and one expert on the main thread vs on the lane.
#include "canonical_test_oracle.h"
#include "models/deepseek_v41/cpu_lane.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <immintrin.h>
#include <random>
#include <stdexcept>

using namespace infernix;
using namespace infernix::models::deepseek_v41;
using namespace infernix::models::deepseek_v41::cpu;
using namespace infernix::test::deepseek_canonical;

namespace {

constexpr float swiglu_limit = 10.0F;
constexpr unsigned workers   = 6;

struct Expert {
    PackedMatrix gate, up, down;
};

Expert make_expert(QType format, std::size_t width, std::size_t hidden, std::uint32_t seed) {
    return {make_matrix(format, width, hidden, seed), make_matrix(format, width, hidden, seed + 1),
            make_matrix(format, hidden, width, seed + 2)};
}

void compute(const Expert& expert, std::span<const std::uint16_t> input, std::span<float> output,
             bool fast_blocks) {
    canonical_expert_avx2(expert.gate.view(), expert.up.view(), expert.down.view(), input, output,
                          1, swiglu_limit, workers, fast_blocks);
}

bool same_bits(std::span<const float> left, std::span<const float> right) {
    return left.size() == right.size() &&
           std::memcmp(left.data(), right.data(), left.size_bytes()) == 0;
}

// Flush-to-zero, denormals-are-zero and round-toward-zero: a hostile caller environment.
constexpr unsigned hostile_mxcsr = 0x8040U | 0x6000U;

void lane_bitwise(std::size_t& checks) {
    struct Case {
        QType format;
        std::size_t width, hidden;
    };
    const std::array cases{Case{QType::GGUF_IQ2_XXS, 2304, 5120}, Case{QType::GGUF_IQ1_M, 512, 1024},
                           Case{QType::GGUF_IQ2_XS, 512, 1024}};
    CpuLaneThread lane;
    std::uint32_t seed = 0x5EED;
    for (const auto& item : cases) {
        const auto expert = make_expert(item.format, item.width, item.hidden, seed += 7);
        const auto input  = make_input(item.hidden, 1);
        for (const bool fast_blocks : {false, true}) {
            std::vector<float> main_output(item.hidden), lane_output(item.hidden, -1.0F),
                hostile_output(item.hidden, -2.0F);
            compute(expert, input, main_output, fast_blocks);
            // Lane computes while this thread runs with a hostile environment.
            const auto saved = _mm_getcsr();
            lane.start([&] { compute(expert, input, lane_output, fast_blocks); });
            _mm_setcsr(saved | hostile_mxcsr);
            volatile float spin = 1.0F;
            for (int index = 0; index < 100000; ++index) { spin = spin * 1.0000001F; }
            _mm_setcsr(saved);
            lane.wait();
            require(same_bits(main_output, lane_output), "lane expert differs from main thread");
            // Lane thread itself in a hostile environment.
            lane.start([&] {
                const auto own = _mm_getcsr();
                _mm_setcsr(own | hostile_mxcsr);
                compute(expert, input, hostile_output, fast_blocks);
                require(_mm_getcsr() == (own | hostile_mxcsr),
                        "canonical expert did not restore the lane environment");
                _mm_setcsr(own);
            });
            lane.wait();
            require(same_bits(main_output, hostile_output),
                    "hostile lane environment changed the expert");
            checks += 2;
        }
    }
}

void packed_columns(std::size_t& checks) {
    constexpr std::size_t hidden = 1024, width = 512;
    std::array<Expert, 3> experts{make_expert(QType::GGUF_IQ2_XXS, width, hidden, 11),
                                  make_expert(QType::GGUF_IQ2_XS, width, hidden, 22),
                                  make_expert(QType::GGUF_IQ1_M, width, hidden, 33)};
    const auto input = make_input(hidden, 1);
    std::array<std::vector<float>, 3> separate;
    for (std::size_t index = 0; index < experts.size(); ++index) {
        separate[index].assign(hidden, 0);
        compute(experts[index], input, separate[index], false);
    }
    // ffn_pipelined: CPU slot 0 on the lane, the others on this thread, all into one packed buffer.
    std::vector<float> packed(hidden * experts.size() + 2, 777.0F);
    const auto column = [&](std::size_t slot) {
        return std::span<float>(packed).subspan(1 + slot * hidden, hidden);
    };
    // As in ffn_pipelined, this thread never runs the canonical code while the lane does.
    CpuLaneThread lane;
    lane.start([&] { compute(experts[0], input, column(0), false); });
    {
        CpuLaneJoin join(lane);
        volatile std::uint64_t launches = 0;
        for (int index = 0; index < 200000; ++index) { launches = launches + 1; }
        join.wait();
    }
    compute(experts[1], input, column(1), false);
    compute(experts[2], input, column(2), false);
    for (std::size_t slot = 0; slot < experts.size(); ++slot) {
        require(same_bits(column(slot), separate[slot]), "packed CPU column differs");
    }
    require(packed.front() == 777.0F && packed.back() == 777.0F, "packed column overrun");
    checks += experts.size();
}

float hc_add(float result, float weight, float contribution) {
    volatile float product = weight * contribution;
    volatile float sum     = result + product;
    return sum;
}

void route_plan(std::size_t& checks) {
    std::mt19937 random(4242);
    std::uniform_int_distribution<int> pick(0, 3);
    for (int trial = 0; trial < 20000; ++trial) {
        constexpr std::uint32_t top_k = 6;
        DecodeRoutePlan plan;
        std::array<DecodeRouteKind, top_k> kinds{};
        for (auto& kind : kinds) {
            kind = static_cast<DecodeRouteKind>(pick(random));
            plan.push(kind);
        }
        // Previous path: route r's output is produced into its own place in route order.
        std::array<float, top_k> route_output{}, weight{};
        for (std::uint32_t route = 0; route < top_k; ++route) {
            route_output[route] = float(trial % 97 + 1) * 0.173F + float(route) * -1.37F;
            weight[route]       = 0.0625F * float(route + 1);
        }
        // Pipelined path storage: packed borrowed columns, packed CPU columns, per-route columns.
        std::vector<float> packed_remote(plan.packed_remote), cpu(plan.cpu), slots(top_k);
        std::uint32_t remote_seen = 0, cpu_seen = 0;
        for (std::uint32_t route = 0; route < top_k; ++route) {
            require(plan.kind[route] == kinds[route], "plan kind");
            switch (kinds[route]) {
            case DecodeRouteKind::packed_remote:
                require(plan.index[route] == remote_seen++, "borrowed batch column order");
                packed_remote[plan.index[route]] = route_output[route];
                break;
            case DecodeRouteKind::cpu:
                require(plan.index[route] == cpu_seen++, "CPU column order");
                cpu[plan.index[route]] = route_output[route];
                break;
            default:
                require(plan.index[route] == route, "per-route column");
                slots[route] = route_output[route];
            }
        }
        float previous = 3.25F, pipelined = 3.25F;
        for (std::uint32_t route = 0; route < top_k; ++route) {
            previous = hc_add(previous, weight[route], route_output[route]);
            const auto kind = plan.kind[route];
            const auto contribution = kind == DecodeRouteKind::packed_remote
                                          ? packed_remote[plan.index[route]]
                                      : kind == DecodeRouteKind::cpu ? cpu[plan.index[route]]
                                                                     : slots[route];
            pipelined = hc_add(pipelined, weight[route], contribution);
        }
        require(std::bit_cast<std::uint32_t>(previous) == std::bit_cast<std::uint32_t>(pipelined),
                "route-order combine differs");
        ++checks;
    }
}

void lane_semantics(std::size_t& checks) {
    CpuLaneThread lane;
    lane.start([] { throw std::domain_error("lane failure"); });
    bool propagated = false;
    try {
        lane.wait();
    } catch (const std::domain_error&) { propagated = true; }
    require(propagated, "lane exception was not propagated");
    lane.wait(); // nothing pending: returns
    std::promise<void> release;
    auto gate = release.get_future().share();
    std::atomic<bool> finished{false};
    lane.start([&] {
        gate.wait();
        finished = true;
    });
    bool rejected = false;
    try {
        lane.start([] {});
    } catch (const std::logic_error&) { rejected = true; }
    require(rejected, "second task accepted while busy");
    // CpuLaneJoin must wait during unwinding (the lease of a lent frame outlives the reads).
    bool unwound = false;
    try {
        CpuLaneJoin join(lane);
        release.set_value();
        throw std::runtime_error("launch failure");
    } catch (const std::runtime_error&) { unwound = finished.load(); }
    require(unwound, "CpuLaneJoin released the lane before its task finished");
    rejected = false;
    try {
        lane.start(std::function<void()>{});
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "empty task accepted");
    checks += 5;
}

void timing() {
    const auto expert = make_expert(QType::GGUF_IQ2_XXS, 2304, 5120, 0xBEEF);
    const auto input  = make_input(5120, 1);
    std::vector<float> output(5120);
    CpuLaneThread lane;
    constexpr int handoffs = 2000, experts = 40;
    auto started = std::chrono::steady_clock::now();
    for (int index = 0; index < handoffs; ++index) {
        lane.start([] {});
        lane.wait();
    }
    const auto handoff_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started)
            .count() / handoffs;
    compute(expert, input, output, true); // warm the pool and caches
    started = std::chrono::steady_clock::now();
    for (int index = 0; index < experts; ++index) { compute(expert, input, output, true); }
    const auto main_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count() / experts;
    started = std::chrono::steady_clock::now();
    for (int index = 0; index < experts; ++index) {
        lane.start([&] { compute(expert, input, output, true); });
        lane.wait();
    }
    const auto lane_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count() / experts;
    // A decode layer's shape: this thread blocks in four settle-synchronized VRAM-hit launches
    // (about 125 us each in the baseline profile) while the lane runs the CPU expert.
    const auto busy_wait = [](double microseconds) {
        const auto until = std::chrono::steady_clock::now() +
                           std::chrono::duration<double, std::micro>(microseconds);
        while (std::chrono::steady_clock::now() < until) {}
    };
    started = std::chrono::steady_clock::now();
    for (int index = 0; index < experts; ++index) {
        compute(expert, input, output, true);
        for (int hit = 0; hit < 4; ++hit) { busy_wait(125); }
    }
    const auto serial_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count() / experts;
    started = std::chrono::steady_clock::now();
    for (int index = 0; index < experts; ++index) {
        lane.start([&] { compute(expert, input, output, true); });
        CpuLaneJoin join(lane);
        for (int hit = 0; hit < 4; ++hit) { busy_wait(125); }
        join.wait();
    }
    const auto overlap_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count() / experts;
    std::printf("cpu_lane_layer_model serial_ms=%.3f overlapped_ms=%.3f saved_ms=%.3f\n",
                serial_ms, overlap_ms, serial_ms - overlap_ms);
    std::printf("cpu_lane_timing handoff_us=%.2f expert_main_ms=%.3f expert_lane_ms=%.3f "
                "workers=%u\n",
                handoff_us, main_ms, lane_ms, workers);
}

} // namespace

int main() {
    try {
        if (!canonical_projection_avx2_available()) {
            std::puts("cpu_lane=SKIP no AVX2");
            return 77;
        }
        std::size_t checks = 0;
        lane_bitwise(checks);
        packed_columns(checks);
        route_plan(checks);
        lane_semantics(checks);
        timing();
        std::printf("cpu_lane=PASS checks=%zu\n", checks);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "cpu_lane: %s\n", error.what());
        return 1;
    }
}
