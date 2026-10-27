#include "models/deepseek_v41/cpu_miss_policy.h"
#include "models/deepseek_v41/expert_state.h"

#include <array>
#include <cstdio>
#include <limits>
#include <stdexcept>

using namespace infernix::models::deepseek_v41;

namespace {
void require(bool condition) {
    if (!condition) { throw std::runtime_error("CPU miss policy mismatch"); }
}

template <class Function>
void rejects(Function function) {
    try {
        function();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid CPU policy input admitted");
}
} // namespace

int main() {
    try {
        CpuMissOptions options;
        options.mode                  = CpuMissMode::automatic;
        options.pcie_bytes_per_second = 3.1e9;
        options.calibration_interval  = 0;
        CpuMissPolicy slow(options);
        auto cold = slow.choose(10'229'760, 3ULL * 5120 * 2304, false, true);
        require(!cold.cpu && cold.upload_seconds > 0 && cold.cpu_seconds > cold.upload_seconds);
        require(!slow.choose(10'229'760, 3ULL * 5120 * 2304, true, false).cpu);
        require(slow.choose(10'229'760, 3ULL * 5120 * 2304, false, false).budget_limited);
        require(slow.choose(10'229'760, 3ULL * 5120 * 2304, false, false).cpu);
        options.pcie_bytes_per_second = 28e9;
        CpuMissPolicy fast(options);
        require(fast.choose(10'229'760, 3ULL * 5120 * 2304, false, true).upload_seconds <
                cold.upload_seconds);
        options.cpu_gflops            = 256;
        options.pcie_bytes_per_second = 3.1e9;
        CpuMissPolicy capable(options);
        require(capable.choose(10'229'760, 3ULL * 5120 * 2304, false, true).cpu);
        require(!capable.choose(10'229'760, 3ULL * 5120 * 2304, false, true, .99).cpu);
        options.calibration_interval = 1;
        CpuMissPolicy calibrating(options);
        for (int iteration = 0; iteration < 10; ++iteration) {
            require(calibrating.choose(1000, 1000, false, true).calibration);
        }
        calibrating.observe(1000000, .001);
        require(std::abs(calibrating.cpu_gflops() - 2) < 1e-12);
        rejects([&] { calibrating.observe(10, 0); });
        rejects([&] { calibrating.choose(0, 10, false, true); });
        options.mode = CpuMissMode::upload;
        CpuMissPolicy upload(options);
        require(!upload.choose(100, 100, false, false).cpu);
        options.mode = CpuMissMode::cpu;
        CpuMissPolicy forced(options);
        require(forced.choose(100, 100, true, true).cpu);
        options.workers = cpu_miss_max_workers;
        CpuMissPolicy widest(options);
        options.workers = cpu_miss_max_workers + 1;
        rejects([&] { CpuMissPolicy invalid(options); });
        options.workers = 1;
        // Memory-bound model of the fused kernel: cost = bytes / bandwidth, refined by samples
        // of the expert last passed to choose().
        options.mode                  = CpuMissMode::automatic;
        options.calibration_interval  = 0;
        options.pcie_bytes_per_second = 23e9;
        options.cpu_gflops            = 3;
        options.cpu_bytes_per_second  = fused_cpu_bytes_per_second_prior(10);
        require(options.cpu_bytes_per_second > 0 &&
                fused_cpu_bytes_per_second_prior(11) >= fused_cpu_bytes_per_second_prior(6));
        CpuMissPolicy bandwidth(options);
        const auto memory = bandwidth.choose(8'330'000, 3ULL * 5120 * 2304, false, true);
        require(std::abs(memory.cpu_seconds - 8'330'000 / options.cpu_bytes_per_second) < 1e-12);
        require(memory.cpu == (memory.cpu_seconds < memory.upload_seconds * options.cpu_margin));
        bandwidth.observe(3ULL * 5120 * 2304, 0.5e-3);
        require(std::abs(bandwidth.cpu_bytes_per_second() - 8'330'000 / 0.5e-3) < 1e-3);
        bandwidth.choose(10'000'000, 3ULL * 5120 * 2304, false, true);
        bandwidth.observe(3ULL * 5120 * 2304, 10'000'000, 1e-3);
        require(std::abs(bandwidth.cpu_bytes_per_second() -
                         (0.8 * 8'330'000 / 0.5e-3 + 0.2 * 1e10)) < 1e-3);
        options.cpu_bytes_per_second = -1;
        rejects([&] { CpuMissPolicy invalid(options); });
        options.cpu_bytes_per_second = 0;
        CpuLoadMeter load;
        require(load.observe(100, 200, 100) == 0);
        require(load.observe(150, 250, 150) == .5);
        require(load.observe(150, 250, 150) == 0);
        require(load.observe(0, 0, 0) == 0);
        rejects([&] { load.observe(0, UINT64_MAX, 1); });
        ExpertClassCache::SavedState first{{3, 8, 1, 0}, {1, 0}};
        ExpertClassCache::SavedState second{{3, 8, 7, 2}, {2, 1, 3}};
        const std::array states{first, second};
        const auto merged = merge_expert_device_states(states, 2, 2);
        require(merged.counts == std::vector<std::uint32_t>({3, 8, 7, 2}));
        require(merged.ranked == std::vector<std::uint32_t>({1, 2, 0, 3}));
        const std::array repeated{merged, merged};
        require(merge_expert_device_states(repeated, 2, 2).counts == merged.counts);
        rejects([&] { merge_expert_device_states(states, 1, 2); });
        first.ranked.push_back(4);
        const std::array invalid{first};
        rejects([&] { merge_expert_device_states(invalid, 2, 2); });
        std::puts(
            "PASS CPU/upload costs, byte/time fallback, calibration/load, unified warm state");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
