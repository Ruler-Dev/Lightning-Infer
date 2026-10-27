#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {

enum class CpuMissMode { disabled, automatic, cpu, upload };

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
            options.cpu_margin > 1 || !options.workers || options.workers > 6) {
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
        const double load       = std::max(options_.cpu_load, observed_load);
        Decision result;
        result.cpu_seconds    = operations / (options_.cpu_gflops * 1e9 * std::max(0.05, 1 - load));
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
        result.budget_limited = !promotion_allowed;
        result.calibration =
            options_.calibration_interval && (misses_++ % options_.calibration_interval == 0);
        result.cpu = result.budget_limited || result.calibration ||
                     result.cpu_seconds < result.upload_seconds * options_.cpu_margin;
        return result;
    }

    void observe(std::uint64_t multiply_adds, double seconds) {
        if (!multiply_adds || !std::isfinite(seconds) || seconds <= 0) {
            throw std::invalid_argument("DeepSeek CPU miss: invalid timing sample");
        }
        const double measured = 2.0 * static_cast<double>(multiply_adds) / (seconds * 1e9);
        options_.cpu_gflops   = sampled_ ? options_.cpu_gflops * 0.8 + measured * 0.2 : measured;
        sampled_              = true;
    }

    double cpu_gflops() const noexcept { return options_.cpu_gflops; }

private:
    CpuMissOptions options_;
    std::uint64_t misses_ = 0;
    bool sampled_         = false;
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
