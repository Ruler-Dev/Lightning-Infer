#pragma once

#include "core/device.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::deepseek_v41 {

class AttentionOpProfile {
public:
    struct Timing {
        std::uint64_t calls = 0;
        double seconds = 0;
    };

    AttentionOpProfile(bool enabled, int device) noexcept : enabled_(enabled), device_(device) {}

    ~AttentionOpProfile() noexcept {
        if (samples_.empty()) { return; }
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess) { return; }
        if (previous != device_ && cudaSetDevice(device_) != cudaSuccess) { return; }
        for (const auto& sample : samples_) {
            if (sample.begin) { (void)cudaEventDestroy(sample.begin); }
            if (sample.end) { (void)cudaEventDestroy(sample.end); }
        }
        if (previous != device_) { (void)cudaSetDevice(previous); }
    }

    AttentionOpProfile(const AttentionOpProfile&) = delete;
    AttentionOpProfile& operator=(const AttentionOpProfile&) = delete;
    AttentionOpProfile(AttentionOpProfile&&) = delete;
    AttentionOpProfile& operator=(AttentionOpProfile&&) = delete;

    template <class Callable>
    void measure(const char* label, cudaStream_t stream, Callable&& callable) {
        if (!enabled_) {
            std::forward<Callable>(callable)();
            return;
        }
        if (!label) { throw std::invalid_argument("DeepSeek attention profile: null label"); }
        auto& total = prefix_.empty() ? totals_[label] : totals_[prefix_ + label];

        DeviceScope device(device_);
        if (used_ == samples_.size()) { samples_.emplace_back(); }
        const auto index = used_++;
        auto& sample = samples_[index];
        sample.total = &total;
        sample.complete = false;
        if (!sample.begin) { CUDA_CHECK(cudaEventCreate(&sample.begin)); }
        if (!sample.end) { CUDA_CHECK(cudaEventCreate(&sample.end)); }
        CUDA_CHECK(cudaEventRecord(sample.begin, stream));
        ++active_;
        try {
            std::forward<Callable>(callable)();
            DeviceScope finish_device(device_);
            CUDA_CHECK(cudaEventRecord(samples_[index].end, stream));
            samples_[index].complete = true;
        } catch (...) {
            --active_;
            throw;
        }
        --active_;
    }

    void collect_after_sync() {
        if (!enabled_ || !used_) { return; }
        if (active_) { throw std::logic_error("DeepSeek attention profile: active measurement"); }
        DeviceScope device(device_);
        for (std::size_t index = 0; index < used_; ++index) {
            auto& sample = samples_[index];
            if (!sample.complete) { continue; }
            float milliseconds = 0;
            CUDA_CHECK(cudaEventSynchronize(sample.end));  // the measured stream may still run
            CUDA_CHECK(cudaEventElapsedTime(&milliseconds, sample.begin, sample.end));
            sample.seconds = static_cast<double>(milliseconds) * 0.001;
        }
        for (std::size_t index = 0; index < used_; ++index) {
            auto& sample = samples_[index];
            if (!sample.complete) { continue; }
            auto& total = *sample.total;
            ++total.calls;
            total.seconds += sample.seconds;
            sample.complete = false;
        }
        used_ = 0;
    }

    const std::map<std::string, Timing>& totals() const noexcept { return totals_; }

    // Labels measured from now on are booked as prefix + label (e.g. "verify_" during a
    // decode-shaped verification pass); empty restores the plain labels.
    void set_prefix(std::string prefix) { prefix_ = std::move(prefix); }

private:
    class DeviceScope {
    public:
        explicit DeviceScope(int device) {
            CUDA_CHECK(cudaGetDevice(&previous_));
            if (previous_ != device) {
                CUDA_CHECK(cudaSetDevice(device));
                switched_ = true;
            }
        }

        ~DeviceScope() noexcept {
            if (switched_) { (void)cudaSetDevice(previous_); }
        }

        DeviceScope(const DeviceScope&) = delete;
        DeviceScope& operator=(const DeviceScope&) = delete;

    private:
        int previous_ = 0;
        bool switched_ = false;
    };

    struct Sample {
        cudaEvent_t begin = nullptr;
        cudaEvent_t end = nullptr;
        Timing* total = nullptr;
        double seconds = 0;
        bool complete = false;
    };

    bool enabled_;
    int device_;
    std::map<std::string, Timing> totals_;
    std::string prefix_;
    std::vector<Sample> samples_;
    std::size_t used_ = 0;
    std::size_t active_ = 0;
};

}
