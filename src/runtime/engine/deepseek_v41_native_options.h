#pragma once

#include "infernix/types.h"
#include "models/deepseek_v41/program.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::runtime {

using DeepSeekEnvironment = std::function<std::optional<std::string>(std::string_view)>;

inline models::deepseek_v41::ProgramOptions
deepseek_v41_native_options(const EngineOptions& engine, const DeepSeekEnvironment& environment) {
    namespace native          = models::deepseek_v41;
    const auto unsigned_value = [&](std::string_view key, std::uint64_t fallback) {
        const auto text = environment(key);
        if (!text) { return fallback; }
        std::uint64_t value = 0;
        const auto result   = std::from_chars(text->data(), text->data() + text->size(), value);
        if (result.ec != std::errc{} || result.ptr != text->data() + text->size()) {
            throw std::invalid_argument("invalid DeepSeek unsigned environment option: " +
                                        std::string(key));
        }
        return value;
    };
    const auto real_value = [&](std::string_view key, double fallback) {
        const auto text = environment(key);
        if (!text) { return fallback; }
        double value      = 0;
        const auto result = std::from_chars(text->data(), text->data() + text->size(), value);
        if (result.ec != std::errc{} || result.ptr != text->data() + text->size() ||
            !std::isfinite(value)) {
            throw std::invalid_argument("invalid DeepSeek finite environment option: " +
                                        std::string(key));
        }
        return value;
    };
    const auto flag = [&](std::string_view key, bool fallback) {
        const auto value = unsigned_value(key, fallback ? 1 : 0);
        if (value > 1) {
            throw std::invalid_argument("DeepSeek boolean environment option must be 0 or 1: " +
                                        std::string(key));
        }
        return value != 0;
    };
    const auto cpu_options = [&](native::CpuMissOptions cpu, std::string suffix) {
        const auto key = [&](std::string_view name) {
            return "INFERNIX_DEEPSEEK_" + std::string(name) + suffix;
        };
        if (const auto mode = environment(key("CPU_MISS"))) {
            if (*mode == "disabled") {
                cpu.mode = native::CpuMissMode::disabled;
            } else if (*mode == "automatic") {
                cpu.mode = native::CpuMissMode::automatic;
            } else if (*mode == "cpu") {
                cpu.mode = native::CpuMissMode::cpu;
            } else if (*mode == "upload") {
                cpu.mode = native::CpuMissMode::upload;
            } else {
                throw std::invalid_argument(
                    "DeepSeek CPU_MISS must be disabled/automatic/cpu/upload");
            }
        }
        cpu.pcie_bytes_per_second =
            real_value(key("PCIE_BYTES_PER_SECOND"), cpu.pcie_bytes_per_second);
        cpu.cpu_gflops = real_value(key("CPU_GFLOPS"), cpu.cpu_gflops);
        cpu.gpu_gflops = real_value(key("GPU_GFLOPS"), cpu.gpu_gflops);
        cpu.cpu_load   = real_value(key("CPU_LOAD"), cpu.cpu_load);
        cpu.cpu_margin = real_value(key("CPU_MARGIN"), cpu.cpu_margin);
        cpu.fast_blocks = flag(key("CPU_FAST_BLOCKS"), cpu.fast_blocks);
        const auto calibration =
            unsigned_value(key("CPU_CALIBRATION_INTERVAL"), cpu.calibration_interval);
        const auto workers = unsigned_value(key("CPU_WORKERS"), cpu.workers);
        if (cpu.pcie_bytes_per_second < 0 || cpu.cpu_gflops <= 0 || cpu.gpu_gflops <= 0 ||
            cpu.cpu_load < 0 || cpu.cpu_load > 1 || cpu.cpu_margin <= 0 || cpu.cpu_margin > 1 ||
            !workers || workers > 6 || calibration > UINT32_MAX) {
            throw std::invalid_argument("DeepSeek CPU miss environment option outside its domain");
        }
        cpu.workers              = static_cast<std::uint32_t>(workers);
        cpu.calibration_interval = static_cast<std::uint32_t>(calibration);
        return cpu;
    };
    native::ProgramOptions options;
    options.experts.host_reserve_bytes = unsigned_value(
        "INFERNIX_DEEPSEEK_RAM_RESERVE_BYTES",
        (std::max<std::uint64_t>)(engine.ram_headroom_bytes, 4ULL << 30));
    if (options.experts.host_reserve_bytes < (4ULL << 30) ||
        options.experts.host_reserve_bytes > (64ULL << 30)) {
        throw std::invalid_argument("DeepSeek RAM reserve must be between 4 and 64 GiB");
    }
    options.experts.host_auto    = !engine.expert_ram_bytes;
    options.experts.host_bytes   = engine.expert_ram_bytes.value_or(0);
    options.experts.device_bytes = unsigned_value("INFERNIX_DEEPSEEK_EXPERT_VRAM_BYTES", 0);
    options.experts.device_auto  = !environment("INFERNIX_DEEPSEEK_EXPERT_VRAM_BYTES").has_value();
    options.experts.prefetch     = flag("INFERNIX_DEEPSEEK_EXPERT_PREFETCH", true);
    options.experts.exclusive_tiers = flag("INFERNIX_DEEPSEEK_EXCLUSIVE_TIERS", false);
    const auto queue             = unsigned_value("INFERNIX_DEEPSEEK_PREFETCH_QUEUE", 32);
    if (!queue || queue > UINT32_MAX) {
        throw std::invalid_argument("DeepSeek prefetch queue outside uint32 domain");
    }
    options.experts.prefetch_queue_capacity = static_cast<std::uint32_t>(queue);
    options.experts.promotion_bytes_per_round =
        unsigned_value("INFERNIX_DEEPSEEK_PROMOTION_BYTES", 0);
    options.experts.promotion_seconds_per_round =
        real_value("INFERNIX_DEEPSEEK_PROMOTION_SECONDS", 0);
    if (options.experts.promotion_seconds_per_round < 0) {
        throw std::invalid_argument("DeepSeek negative promotion duration");
    }
    if (environment("INFERNIX_DEEPSEEK_ENGRAM_HOT_BYTES")) {
        options.engram_hot_bytes = unsigned_value("INFERNIX_DEEPSEEK_ENGRAM_HOT_BYTES", 0);
    }
    options.host_runtime_bytes = unsigned_value("INFERNIX_DEEPSEEK_HOST_RUNTIME_BYTES",
                                                options.host_runtime_bytes);
    if (options.host_runtime_bytes > (64ULL << 30)) {
        throw std::invalid_argument("DeepSeek Host runtime allowance exceeds 64 GiB");
    }
    options.prefill_headroom_bytes = engine.vram_headroom_bytes.value_or(1ULL << 30);
    options.prefill_scratch_bytes  = unsigned_value("INFERNIX_DEEPSEEK_PREFILL_SCRATCH_BYTES", 0);
    options.layer_walk_prefill     = flag("INFERNIX_DEEPSEEK_LAYER_WALK_PREFILL", true);
    options.profile_attention_ops = flag("INFERNIX_DEEPSEEK_PROFILE_ATTENTION_OPS", false);
    options.profile = flag("INFERNIX_DEEPSEEK_PROFILE", false) || options.profile_attention_ops;
    options.fast_experts           = flag("INFERNIX_DEEPSEEK_FAST_EXPERTS", false);
    options.fast_dense             = flag("INFERNIX_DEEPSEEK_FAST_DENSE", false);
    options.attention_fp32 = flag("INFERNIX_DEEPSEEK_ATTENTION_FP32", false);
    options.attention_prefill_batch = flag("INFERNIX_DEEPSEEK_ATTENTION_PREFILL_BATCH", false);
    options.reuse_promotions       = flag("INFERNIX_DEEPSEEK_REUSE_PROMOTIONS", false);
    options.batch_borrowed_decode = flag("INFERNIX_DEEPSEEK_BATCH_BORROWED_DECODE", false);
    if (const auto device = environment("INFERNIX_DEEPSEEK_PREFILL_MOE_DEVICE")) {
        int ordinal = -1;
        const auto result =
            std::from_chars(device->data(), device->data() + device->size(), ordinal);
        if (result.ec != std::errc{} || result.ptr != device->data() + device->size() ||
            ordinal < 0) {
            throw std::invalid_argument(
                "DeepSeek prefill MoE device must be a nonnegative ordinal");
        }
        options.prefill_moe_device = ordinal;
    }
    native::CpuMissOptions defaults;
    defaults.cpu_gflops = 3;
    defaults.mode       = native::CpuMissMode::automatic;
    options.cpu_miss    = cpu_options(defaults, "");
    for (std::size_t segment = 0; segment < engine.devices.size(); ++segment) {
        options.segment_cpu_miss.push_back(
            cpu_options(options.cpu_miss, "_" + std::to_string(segment)));
    }
    bool segment_budgets = false;
    for (std::size_t segment = 0; segment < engine.devices.size(); ++segment) {
        auto budget       = options.experts;
        budget.host_auto  = options.experts.host_auto;
        budget.host_bytes = options.experts.host_bytes / engine.devices.size();
        if (segment + 1 == engine.devices.size()) {
            budget.host_bytes += options.experts.host_bytes % engine.devices.size();
        }
        const auto suffix = "_" + std::to_string(segment);
        for (const auto field :
             {"EXPERT_VRAM_BYTES", "EXPERT_RAM_BYTES", "PROMOTION_BYTES", "PROMOTION_SECONDS"}) {
            if (environment("INFERNIX_DEEPSEEK_" + std::string(field) + suffix)) {
                segment_budgets = true;
            }
        }
        budget.device_bytes =
            unsigned_value("INFERNIX_DEEPSEEK_EXPERT_VRAM_BYTES" + suffix, budget.device_bytes);
        if (environment("INFERNIX_DEEPSEEK_EXPERT_VRAM_BYTES" + suffix)) {
            budget.device_auto = false;
        }
        const auto ram_key = "INFERNIX_DEEPSEEK_EXPERT_RAM_BYTES" + suffix;
        if (environment(ram_key)) {
            budget.host_bytes = unsigned_value(ram_key, budget.host_bytes);
            budget.host_auto  = false;
        }
        budget.promotion_bytes_per_round = unsigned_value(
            "INFERNIX_DEEPSEEK_PROMOTION_BYTES" + suffix, budget.promotion_bytes_per_round);
        budget.promotion_seconds_per_round = real_value(
            "INFERNIX_DEEPSEEK_PROMOTION_SECONDS" + suffix, budget.promotion_seconds_per_round);
        if (budget.promotion_seconds_per_round < 0) {
            throw std::invalid_argument("DeepSeek negative segment promotion duration");
        }
        options.segment_experts.push_back(budget);
    }
    if (!segment_budgets) { options.segment_experts.clear(); }
    return options;
}

} // namespace infernix::runtime
