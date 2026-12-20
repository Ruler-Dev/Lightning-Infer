#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {

// disabled: no CPU experts. automatic: cost policy per miss (observed system load included,
// reuse promotions allowed). cpu: every route of the segment on the CPU, VRAM-resident ones
// included. upload: never the CPU. host (INFERNIX_DEEPSEEK_CPU_MISS[_n]=host): a VRAM-resident
// expert always runs on the GPU; any other expert runs on the CPU (the decode CPU lane) unless
// the cost model clearly favors an upload (CPU estimate above host_upload_advantage x the upload
// estimate). The estimate ignores the sampled system load (the lane's own workers would inflate
// it); a host-mode upload is streamed without moving any expert between tiers (no promotion, no
// demotion; ExpertResidency::load(..., hold_tiers)).
enum class CpuMissMode { disabled, automatic, cpu, upload, host };

// CPU expert workers per call, caller included (cpu::canonical_projection_max_workers).
inline constexpr std::uint32_t cpu_miss_max_workers = 11;

// Prior for the fused CPU expert kernel's memory-bound cost (INFERNIX_DEEPSEEK_CPU_FUSED=1): the
// effective expert-weight bandwidth (expert bytes / canonical_expert_avx2 time) measured with cold
// weights rotated over 1.1 GB on the Ryzen 9 5900X / DDR4-3200, one expert per call, T=1, pinned
// team, 2026-10-27 (1, 6, 8, 10, 11 workers measured, others interpolated, rounded down).
// Online samples replace it (observe).
inline double fused_cpu_bytes_per_second_prior(std::uint32_t workers) {
    constexpr double measured[cpu_miss_max_workers + 1] = {
        0, 3.0e9, 5.5e9, 8.0e9, 10.5e9, 13.0e9, 15.0e9, 17.0e9, 19.0e9, 20.5e9, 22.0e9, 23.5e9};
    return measured[std::min(workers, cpu_miss_max_workers)];
}

// Prior for the ggml CPU expert kernel (INFERNIX_DEEPSEEK_CPU_GGML=1, Q8 activations and integer
// dot products): cold-weight expert bandwidth on the Ryzen 9 5900X / DDR4-3200 with the model's
// format triples, T=1, pinned team, 2026-12-15 (1 worker ~4.0, 10-11 workers ~30 GB/s mean,
// memory-bound; others interpolated, rounded down). Online samples replace it (observe).
inline double ggml_cpu_bytes_per_second_prior(std::uint32_t workers) {
    constexpr double measured[cpu_miss_max_workers + 1] = {
        0, 4.0e9, 7.5e9, 11.0e9, 14.5e9, 18.0e9, 21.0e9, 24.0e9, 26.5e9, 28.5e9, 30.0e9, 30.5e9};
    return measured[std::min(workers, cpu_miss_max_workers)];
}

struct CpuMissOptions {
    CpuMissMode mode                   = CpuMissMode::disabled;
    double pcie_bytes_per_second       = 0;
    double cpu_gflops                  = 8;
    double gpu_gflops                  = 256;
    double cpu_load                    = 0;
    double cpu_margin                  = 0.9;
    std::uint32_t calibration_interval = 64;
    std::uint32_t workers              = 1;
    bool fast_blocks                   = false;
    // Memory-bound cost model: when positive, a CPU miss costs bytes / cpu_bytes_per_second
    // (scaled by load) instead of FLOPs / cpu_gflops, and timing samples update this bandwidth.
    // 0 keeps the FLOP model. Set from fused_cpu_bytes_per_second_prior when fused_kernel is on.
    double cpu_bytes_per_second = 0;
    bool fused_kernel           = false; // INFERNIX_DEEPSEEK_CPU_FUSED: fused CPU expert kernel
    // INFERNIX_DEEPSEEK_CPU_GGML: ggml (Q8 activation, integer dot) CPU expert kernel; not
    // bitwise canonical; takes precedence over fused_kernel.
    bool ggml_kernel = false;
    // Host mode only: an expert that is not VRAM-resident is uploaded instead of computed on the
    // CPU only when cpu_seconds > host_upload_advantage * upload_seconds; 0 never uploads.
    // INFERNIX_DEEPSEEK_CPU_HOST_UPLOAD_ADVANTAGE[_n].
    double host_upload_advantage = 2;
    // Host mode, decode, sync-lean schedule: per layer, up to this many of the CPU routes (the
    // last ones in route order, RAM-resident only) are streamed to the GPU instead (staging
    // upload, no tier move) while the CPU lane computes the others. -1 (auto): the count that
    // balances the lane (cpu_bytes_per_second) against the uploads (pcie_bytes_per_second plus
    // the GPU expert), from the configured rates only (deterministic placement). 0: off.
    // INFERNIX_DEEPSEEK_HOST_SPLIT_UPLOAD[_n] = 0..6 | auto.
    int host_split_upload = 0;
};

class CpuMissPolicy {
public:
    struct Decision {
        bool cpu = false, budget_limited = false, calibration = false;
        double cpu_seconds = 0, upload_seconds = 0;
    };

    explicit CpuMissPolicy(CpuMissOptions options) : options_(options) {
        if (!std::isfinite(options.pcie_bytes_per_second) || options.pcie_bytes_per_second <= 0 ||
            !std::isfinite(options.cpu_gflops) || options.cpu_gflops <= 0 ||
            !std::isfinite(options.gpu_gflops) || options.gpu_gflops <= 0 ||
            !std::isfinite(options.cpu_load) || options.cpu_load < 0 || options.cpu_load >= 1 ||
            !std::isfinite(options.cpu_margin) || options.cpu_margin <= 0 ||
            options.cpu_margin > 1 || !options.workers ||
            options.workers > cpu_miss_max_workers ||
            !std::isfinite(options.cpu_bytes_per_second) || options.cpu_bytes_per_second < 0 ||
            !std::isfinite(options.host_upload_advantage) || options.host_upload_advantage < 0) {
            throw std::invalid_argument("DeepSeek CPU miss: invalid cost options");
        }
    }

    Decision choose(std::uint64_t bytes, std::uint64_t multiply_adds, bool device_resident,
                    bool promotion_allowed, double observed_load = 0) {
        if (!bytes || !multiply_adds || !std::isfinite(observed_load) || observed_load < 0 ||
            observed_load > 1) {
            throw std::invalid_argument("DeepSeek CPU miss: invalid workload");
        }
        const double operations = 2.0 * static_cast<double>(multiply_adds);
        // Host mode: the lane's own CPU workers dominate the sampled system load, so only the
        // configured load counts (otherwise the estimate would feed back into uploads).
        const double load = options_.mode == CpuMissMode::host
                                ? options_.cpu_load
                                : std::max(options_.cpu_load, observed_load);
        Decision result;
        const double available = std::max(0.05, 1 - load);
        result.cpu_seconds     = options_.cpu_bytes_per_second > 0
                                     ? static_cast<double>(bytes) /
                                       (options_.cpu_bytes_per_second * available)
                                     : operations / (options_.cpu_gflops * 1e9 * available);
        last_bytes_            = bytes;
        result.upload_seconds = (device_resident ? 0 : bytes / options_.pcie_bytes_per_second) +
                                operations / (options_.gpu_gflops * 1e9);
        if (options_.mode == CpuMissMode::disabled || options_.mode == CpuMissMode::upload) {
            return result;
        }
        if (options_.mode == CpuMissMode::cpu) {
            result.cpu = true;
            return result;
        }
        if (device_resident) { return result; }
        if (options_.mode == CpuMissMode::host) {
            result.calibration =
                options_.calibration_interval && (misses_++ % options_.calibration_interval == 0);
            result.cpu = result.calibration || options_.host_upload_advantage <= 0 ||
                         result.cpu_seconds <=
                             result.upload_seconds * options_.host_upload_advantage;
            return result;
        }
        result.budget_limited = !promotion_allowed;
        result.calibration =
            options_.calibration_interval && (misses_++ % options_.calibration_interval == 0);
        result.cpu = result.budget_limited || result.calibration ||
                     result.cpu_seconds < result.upload_seconds * options_.cpu_margin;
        return result;
    }

    // A timing sample of the expert last passed to choose() (its bytes feed the bandwidth model).
    void observe(std::uint64_t multiply_adds, double seconds) {
        observe(multiply_adds, last_bytes_, seconds);
    }

    void observe(std::uint64_t multiply_adds, std::uint64_t bytes, double seconds) {
        if (!multiply_adds || !std::isfinite(seconds) || seconds <= 0) {
            throw std::invalid_argument("DeepSeek CPU miss: invalid timing sample");
        }
        const double measured = 2.0 * static_cast<double>(multiply_adds) / (seconds * 1e9);
        options_.cpu_gflops   = sampled_ ? options_.cpu_gflops * 0.8 + measured * 0.2 : measured;
        sampled_              = true;
        if (options_.cpu_bytes_per_second > 0 && bytes) {
            const double bandwidth         = static_cast<double>(bytes) / seconds;
            options_.cpu_bytes_per_second = bytes_sampled_
                                                ? options_.cpu_bytes_per_second * 0.8 +
                                                      bandwidth * 0.2
                                                : bandwidth;
            bytes_sampled_ = true;
        }
    }

    double cpu_gflops() const noexcept { return options_.cpu_gflops; }
    double cpu_bytes_per_second() const noexcept { return options_.cpu_bytes_per_second; }

private:
    CpuMissOptions options_;
    std::uint64_t misses_     = 0;
    std::uint64_t last_bytes_ = 0;
    bool sampled_             = false;
    bool bytes_sampled_       = false;
};

class CpuLoadMeter {
public:
    double observe(std::uint64_t idle, std::uint64_t kernel, std::uint64_t user) {
        if (kernel > std::numeric_limits<std::uint64_t>::max() - user) {
            throw std::invalid_argument("DeepSeek CPU load: counter overflow");
        }
        const auto total = kernel + user;
        double load      = 0;
        if (initialized_ && total > total_ && idle >= idle_) {
            load = 1 - std::min(1.0, static_cast<double>(idle - idle_) / (total - total_));
        }
        idle_        = idle;
        total_       = total;
        initialized_ = true;
        return load;
    }
private:
    std::uint64_t idle_ = 0, total_ = 0;
    bool initialized_ = false;
};

double sample_system_cpu_load(CpuLoadMeter& meter);

} // namespace infernix::models::deepseek_v41
