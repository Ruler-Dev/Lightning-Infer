#pragma once

#include "infernix/types.h"
#include "models/deepseek_v41/program.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::runtime {

using DeepSeekEnvironment = std::function<std::optional<std::string>(std::string_view)>;

struct DeepSeekDSparkOptions {
    bool enabled = false;
    bool active = true;
    bool fixed_draft_window = false;
    bool expert_upload_pipeline = false;
    // Batched rounds (INFERNIX_DEEPSEEK_DSPARK_BATCHED): the round's unfed anchor and its drafts
    // are verified in one pass (Program::verify_columns), rejected columns are truncated
    // (Program::retain_verified) instead of restored and replayed, and the last emitted token
    // stays unfed as the next round's anchor (no separate anchor decode step).
    bool batched = false;
    // INFERNIX_DEEPSEEK_DSPARK_MIN_CONFIDENCE (0: off, runtime): the drafts stop before the first
    // whose confidence head (sigmoid, ds4 --dspark-confidence; ~0.4 greedy) is below the value.
    float min_confidence = 0;
    // INFERNIX_DEEPSEEK_DSPARK_EXPERTS_DEVICE (construction-only; unset/-1: host-resident experts
    // uploaded per draft): every drafter routed expert resident on this CUDA device (~7.2 GB).
    // The drafter loads before the target, so the automatic expert VRAM tier of that device
    // shrinks by the same amount; dense drafter weights stay on the head device.
    int experts_device = -1;
    // INFERNIX_DEEPSEEK_LOOKUP_DRAFT (runtime, default 0): prompt-lookup drafting. The longest
    // suffix of the context (LOOKUP_NGRAM down to min(3, LOOKUP_NGRAM) tokens) found earlier in
    // the context proposes the up to LOOKUP_MAX tokens that followed it; without a match DSpark
    // drafts (when active). Verified by the batched round (requires DSPARK_BATCHED=1).
    bool lookup = false;
    std::uint32_t lookup_ngram = 4;
    std::uint32_t lookup_max = 5;
    // INFERNIX_DEEPSEEK_DSPARK_MAX_DRAFTS (runtime, 0 = off, 1..5): caps the drafts of a batched
    // round (DSpark or lookup) below the construction-time --draft-tokens, so one process can
    // compare verification rounds of 2..6 columns.
    std::uint32_t max_drafts = 0;
    // INFERNIX_DEEPSEEK_DSPARK_EXPERT_CACHE_MIB (construction-only, 0 = off, up to 16384): a
    // device cache on the head device of routed drafter experts behind the upload pipeline
    // (least recently used out); allocated before the target, so that device's automatic expert
    // VRAM tier shrinks by the same amount. 7,219,445,760 bytes (6885 MiB) hold all 384 experts.
    std::uint32_t expert_cache_mib = 0;
    // INFERNIX_DEEPSEEK_DSPARK_PROFILE (construction-only, 0/1): per-phase draft timing on stderr.
    bool profile = false;
    std::filesystem::path path;
};

inline DeepSeekDSparkOptions deepseek_v41_dspark_options(
    const DeepSeekEnvironment& environment, const EngineOptions* engine = nullptr) {
    const auto enabled = environment("INFERNIX_DEEPSEEK_DSPARK");
    const auto path = environment("INFERNIX_DEEPSEEK_DSPARK_PATH");
    const auto active = environment("INFERNIX_DEEPSEEK_DSPARK_ACTIVE");
    const auto fixed = environment("INFERNIX_DEEPSEEK_DSPARK_FIXED_WINDOW");
    const auto upload = environment("INFERNIX_DEEPSEEK_DSPARK_UPLOAD_PIPELINE");
    const auto batched = environment("INFERNIX_DEEPSEEK_DSPARK_BATCHED");
    const auto min_confidence = environment("INFERNIX_DEEPSEEK_DSPARK_MIN_CONFIDENCE");
    const auto experts_device = environment("INFERNIX_DEEPSEEK_DSPARK_EXPERTS_DEVICE");
    const auto lookup = environment("INFERNIX_DEEPSEEK_LOOKUP_DRAFT");
    const auto lookup_ngram = environment("INFERNIX_DEEPSEEK_LOOKUP_NGRAM");
    const auto lookup_max = environment("INFERNIX_DEEPSEEK_LOOKUP_MAX");
    const auto verify_lean = environment("INFERNIX_DEEPSEEK_DSPARK_VERIFY_LEAN");
    const auto max_drafts = environment("INFERNIX_DEEPSEEK_DSPARK_MAX_DRAFTS");
    const auto expert_cache = environment("INFERNIX_DEEPSEEK_DSPARK_EXPERT_CACHE_MIB");
    const auto profile = environment("INFERNIX_DEEPSEEK_DSPARK_PROFILE");
    if (profile && *profile != "0" && *profile != "1") {
        throw std::invalid_argument("INFERNIX_DEEPSEEK_DSPARK_PROFILE must be 0 or 1");
    }
    if (verify_lean && *verify_lean != "0" && *verify_lean != "1") {
        throw std::invalid_argument("INFERNIX_DEEPSEEK_DSPARK_VERIFY_LEAN must be 0 or 1");
    }
    if (lookup && *lookup != "0" && *lookup != "1") {
        throw std::invalid_argument("INFERNIX_DEEPSEEK_LOOKUP_DRAFT must be 0 or 1");
    }
    const auto bounded = [](const std::optional<std::string>& text, const char* key, long low,
                            long high, long fallback) {
        if (!text || text->empty()) { return fallback; }
        std::size_t used = 0;
        long value = 0;
        try { value = std::stol(*text, &used); } catch (const std::exception&) { used = 0; }
        if (used != text->size() || value < low || value > high) {
            throw std::invalid_argument(std::string(key) + " must be an integer in [" +
                                        std::to_string(low) + ", " + std::to_string(high) + "]");
        }
        return value;
    };
    if (batched && *batched != "0" && *batched != "1") {
        throw std::invalid_argument("INFERNIX_DEEPSEEK_DSPARK_BATCHED must be 0 or 1");
    }
    if (enabled && *enabled != "0" && *enabled != "1") {
        throw std::invalid_argument("INFERNIX_DEEPSEEK_DSPARK must be 0 or 1");
    }
    if (active && *active != "0" && *active != "1") {
        throw std::invalid_argument("INFERNIX_DEEPSEEK_DSPARK_ACTIVE must be 0 or 1");
    }
    if (fixed && *fixed != "0" && *fixed != "1") {
        throw std::invalid_argument("INFERNIX_DEEPSEEK_DSPARK_FIXED_WINDOW must be 0 or 1");
    }
    if (upload && *upload != "0" && *upload != "1") {
        throw std::invalid_argument("INFERNIX_DEEPSEEK_DSPARK_UPLOAD_PIPELINE must be 0 or 1");
    }
    DeepSeekDSparkOptions result;
    if (engine && engine->speculative.backend == SpeculativeBackend::DSpark) {
        result.enabled = true;
        result.path = engine->speculative.draft_model;
        if (enabled && *enabled == "0") {
            throw std::invalid_argument("DeepSeek DSpark public backend conflicts with disabled environment");
        }
        if (path && std::filesystem::path(*path) != result.path) {
            throw std::invalid_argument("DeepSeek DSpark public and environment paths differ");
        }
    }
    result.enabled = result.enabled || (enabled && *enabled == "1");
    result.active = !active || *active == "1";
    result.fixed_draft_window = fixed && *fixed == "1";
    result.expert_upload_pipeline = upload ? *upload == "1" : result.enabled;
    result.batched = batched && *batched == "1";
    result.lookup = lookup && *lookup == "1";
    // DSPARK_VERIFY_LEAN=1 (decode-shaped verification) implies the batched round structure
    // whenever there is something to verify (a drafter or prompt-lookup drafting).
    if (verify_lean && *verify_lean == "1" && (result.enabled || result.lookup)) {
        result.batched = true;
    }
    result.lookup_ngram = static_cast<std::uint32_t>(
        bounded(lookup_ngram, "INFERNIX_DEEPSEEK_LOOKUP_NGRAM", 2, 8, 4));
    result.lookup_max = static_cast<std::uint32_t>(
        bounded(lookup_max, "INFERNIX_DEEPSEEK_LOOKUP_MAX", 1, 5, 5));
    result.max_drafts = static_cast<std::uint32_t>(
        bounded(max_drafts, "INFERNIX_DEEPSEEK_DSPARK_MAX_DRAFTS", 0, 5, 0));
    result.experts_device = static_cast<int>(
        bounded(experts_device, "INFERNIX_DEEPSEEK_DSPARK_EXPERTS_DEVICE", -1, 15, -1));
    result.expert_cache_mib = static_cast<std::uint32_t>(
        bounded(expert_cache, "INFERNIX_DEEPSEEK_DSPARK_EXPERT_CACHE_MIB", 0, 16384, 0));
    result.profile = profile && *profile == "1";
    if (min_confidence && !min_confidence->empty()) {
        std::size_t used = 0;
        float value = -1;
        try { value = std::stof(*min_confidence, &used); } catch (const std::exception&) { used = 0; }
        if (used != min_confidence->size() || !(value >= 0 && value < 1)) {
            throw std::invalid_argument("INFERNIX_DEEPSEEK_DSPARK_MIN_CONFIDENCE must be in [0, 1)");
        }
        result.min_confidence = value;
    }
    if (result.batched && !result.enabled && !result.lookup) {
        throw std::invalid_argument(
            "DeepSeek DSpark batched rounds require a loaded drafter or LOOKUP_DRAFT=1");
    }
    if (result.lookup && !result.batched) {
        throw std::invalid_argument("INFERNIX_DEEPSEEK_LOOKUP_DRAFT requires DSPARK_BATCHED=1");
    }
    if (result.experts_device >= 0 && !result.enabled) {
        throw std::invalid_argument("DeepSeek DSpark experts device requires a loaded drafter");
    }
    if (path) { result.path = *path; }
    if (result.enabled && result.path.empty()) {
        throw std::invalid_argument("DeepSeek DSpark requires a drafter path");
    }
    if (active && *active == "1" && !result.enabled) {
        throw std::invalid_argument("DeepSeek DSpark activation requires a loaded drafter");
    }
    if (result.fixed_draft_window && !result.enabled) {
        throw std::invalid_argument("DeepSeek DSpark fixed window requires a loaded drafter");
    }
    if (result.expert_upload_pipeline && !result.enabled) {
        throw std::invalid_argument("DeepSeek DSpark upload pipeline requires a loaded drafter");
    }
    if (result.expert_cache_mib && !result.expert_upload_pipeline) {
        throw std::invalid_argument(
            "DeepSeek DSpark expert cache requires a loaded drafter and its upload pipeline");
    }
    if (result.enabled && engine && engine->purpose != EnginePurpose::Generation) {
        throw std::invalid_argument("DeepSeek DSpark is a generation backend, not causal scoring");
    }
    return result;
}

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
            } else if (*mode == "host") {
                cpu.mode = native::CpuMissMode::host;
            } else {
                throw std::invalid_argument(
                    "DeepSeek CPU_MISS must be disabled/automatic/cpu/upload/host");
            }
        }
        cpu.pcie_bytes_per_second =
            real_value(key("PCIE_BYTES_PER_SECOND"), cpu.pcie_bytes_per_second);
        cpu.cpu_gflops = real_value(key("CPU_GFLOPS"), cpu.cpu_gflops);
        cpu.gpu_gflops = real_value(key("GPU_GFLOPS"), cpu.gpu_gflops);
        cpu.cpu_load   = real_value(key("CPU_LOAD"), cpu.cpu_load);
        cpu.cpu_margin = real_value(key("CPU_MARGIN"), cpu.cpu_margin);
        cpu.fast_blocks = flag(key("CPU_FAST_BLOCKS"), cpu.fast_blocks);
        cpu.host_upload_advantage =
            real_value(key("CPU_HOST_UPLOAD_ADVANTAGE"), cpu.host_upload_advantage);
        if (const auto split = environment(key("HOST_SPLIT_UPLOAD"))) {
            if (*split == "auto") {
                cpu.host_split_upload = -1;
            } else {
                const auto count = unsigned_value(key("HOST_SPLIT_UPLOAD"), 0);
                if (count > 6) {
                    throw std::invalid_argument(
                        "DeepSeek HOST_SPLIT_UPLOAD must be 0..6 or auto: " +
                        key("HOST_SPLIT_UPLOAD"));
                }
                cpu.host_split_upload = static_cast<int>(count);
            }
        }
        const auto calibration =
            unsigned_value(key("CPU_CALIBRATION_INTERVAL"), cpu.calibration_interval);
        const auto workers = unsigned_value(key("CPU_WORKERS"), cpu.workers);
        // Fused CPU expert kernel (process-wide, read again by the CPU library) and its
        // memory-bound cost model; CPU_BYTES_PER_SECOND overrides the measured prior.
        cpu.fused_kernel = flag("INFERNIX_DEEPSEEK_CPU_FUSED", cpu.fused_kernel);
        // ggml CPU expert kernel (process-wide, Q8 activations; precedence over CPU_FUSED).
        cpu.ggml_kernel = flag("INFERNIX_DEEPSEEK_CPU_GGML", cpu.ggml_kernel);
        cpu.cpu_bytes_per_second =
            real_value(key("CPU_BYTES_PER_SECOND"), cpu.cpu_bytes_per_second);
        if (cpu.pcie_bytes_per_second < 0 || cpu.cpu_gflops <= 0 || cpu.gpu_gflops <= 0 ||
            cpu.cpu_load < 0 || cpu.cpu_load > 1 || cpu.cpu_margin <= 0 || cpu.cpu_margin > 1 ||
            !workers || workers > native::cpu_miss_max_workers || calibration > UINT32_MAX ||
            cpu.cpu_bytes_per_second < 0 || cpu.host_upload_advantage < 0) {
            throw std::invalid_argument("DeepSeek CPU miss environment option outside its domain");
        }
        cpu.workers              = static_cast<std::uint32_t>(workers);
        cpu.calibration_interval = static_cast<std::uint32_t>(calibration);
        if ((cpu.fused_kernel || cpu.ggml_kernel) && !environment(key("CPU_BYTES_PER_SECOND")) &&
            !environment("INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND")) {
            cpu.cpu_bytes_per_second = cpu.ggml_kernel
                                           ? native::ggml_cpu_bytes_per_second_prior(cpu.workers)
                                           : native::fused_cpu_bytes_per_second_prior(cpu.workers);
        }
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
    // Decode source-miss staging and one-layer route lookahead (ExpertCacheOptions::miss_*).
    options.experts.miss_prefetch  = flag("INFERNIX_DEEPSEEK_MISS_PREFETCH", false);
    options.experts.miss_lookahead = flag("INFERNIX_DEEPSEEK_MISS_LOOKAHEAD", true);
    options.experts.miss_prefetch_bytes = unsigned_value(
        "INFERNIX_DEEPSEEK_MISS_PREFETCH_BYTES", options.experts.miss_prefetch_bytes);
    const auto miss_depth = unsigned_value("INFERNIX_DEEPSEEK_MISS_PREFETCH_DEPTH",
                                           options.experts.miss_prefetch_depth);
    options.experts.miss_prefetch_piece_bytes = unsigned_value(
        "INFERNIX_DEEPSEEK_MISS_PREFETCH_PIECE_BYTES", options.experts.miss_prefetch_piece_bytes);
    if (options.experts.miss_prefetch_bytes > (1ULL << 30) || !miss_depth || miss_depth > 64 ||
        options.experts.miss_prefetch_piece_bytes < (64ULL << 10) ||
        options.experts.miss_prefetch_piece_bytes > (64ULL << 20) ||
        options.experts.miss_prefetch_piece_bytes % 4096) {
        throw std::invalid_argument("DeepSeek miss prefetch option outside its domain");
    }
    options.experts.miss_prefetch_depth = static_cast<std::uint32_t>(miss_depth);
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
    // WP2 residency switches (ExpertCacheOptions); the _<segment> keys below override them.
    const auto exchange_options = [&](native::ExpertCacheOptions& target,
                                      const std::string& suffix) {
        const auto count = unsigned_value("INFERNIX_DEEPSEEK_PROMOTION_COUNT" + suffix,
                                          target.promotion_count_per_round);
        if (count > UINT32_MAX) {
            throw std::invalid_argument("DeepSeek promotion count outside uint32 domain");
        }
        target.promotion_count_per_round = static_cast<std::uint32_t>(count);
        target.promotion_margin =
            real_value("INFERNIX_DEEPSEEK_PROMOTION_MARGIN" + suffix, target.promotion_margin);
        if (target.promotion_margin < 1) {
            throw std::invalid_argument("DeepSeek promotion margin must be at least 1");
        }
        target.transactional_exchange = flag("INFERNIX_DEEPSEEK_TRANSACTIONAL_EXCHANGE" + suffix,
                                             target.transactional_exchange);
        target.background_promotions = flag("INFERNIX_DEEPSEEK_BACKGROUND_PROMOTIONS" + suffix,
                                            target.background_promotions);
        target.background_chunk_bytes = unsigned_value(
            "INFERNIX_DEEPSEEK_BACKGROUND_CHUNK_BYTES" + suffix, target.background_chunk_bytes);
        target.background_link_seconds = real_value(
            "INFERNIX_DEEPSEEK_BACKGROUND_LINK_SECONDS" + suffix, target.background_link_seconds);
        target.background_margin =
            real_value("INFERNIX_DEEPSEEK_BACKGROUND_MARGIN" + suffix, target.background_margin);
        target.background_bytes_per_round = unsigned_value(
            "INFERNIX_DEEPSEEK_BACKGROUND_BYTES" + suffix, target.background_bytes_per_round);
        if (!target.background_chunk_bytes || target.background_link_seconds < 0 ||
            target.background_margin < 1) {
            throw std::invalid_argument("DeepSeek background promotion option outside its domain");
        }
        // Experts in the unwritten tails of the compressed KV banks (construction only).
        target.pin_limit_bytes = unsigned_value(
            "INFERNIX_DEEPSEEK_EXPERT_PIN_LIMIT_BYTES" + suffix, target.pin_limit_bytes);
        target.kv_tail_experts =
            flag("INFERNIX_DEEPSEEK_KV_TAIL_EXPERTS" + suffix, target.kv_tail_experts);
        const auto tail_slots = unsigned_value("INFERNIX_DEEPSEEK_KV_TAIL_MAX_SLOTS" + suffix,
                                               target.kv_tail_max_slots);
        if (tail_slots > UINT32_MAX) {
            throw std::invalid_argument("DeepSeek KV tail slot limit outside uint32 domain");
        }
        target.kv_tail_max_slots = static_cast<std::uint32_t>(tail_slots);
    };
    exchange_options(options.experts, "");
    options.experts.freeze_prompt = flag("INFERNIX_DEEPSEEK_PREFILL_FREEZE", false);
    if (environment("INFERNIX_DEEPSEEK_ENGRAM_HOT_BYTES")) {
        options.engram_hot_bytes = unsigned_value("INFERNIX_DEEPSEEK_ENGRAM_HOT_BYTES", 0);
    }
    // Engram hot-row cache in MiB (total over the Engram segments); ENGRAM_HOT_BYTES wins.
    if (!environment("INFERNIX_DEEPSEEK_ENGRAM_HOT_BYTES") &&
        environment("INFERNIX_DEEPSEEK_ENGRAM_CACHE_MIB")) {
        const auto mib = unsigned_value("INFERNIX_DEEPSEEK_ENGRAM_CACHE_MIB", 0);
        if (mib > (64ULL << 10)) {
            throw std::invalid_argument("DeepSeek Engram cache exceeds 64 GiB");
        }
        options.engram_hot_bytes = mib << 20;
    }
    if (const auto state = environment("INFERNIX_DEEPSEEK_ENGRAM_STATE_FILE")) {
        options.engram_state_file = std::string(*state);
    }
    if (const auto trace = environment("INFERNIX_DEEPSEEK_ENGRAM_TRACE")) {
        options.engram_trace_file = std::string(*trace);
    }
    {
        const auto depth = unsigned_value("INFERNIX_DEEPSEEK_ENGRAM_QD", options.engram_queue_depth);
        if (depth == 0 || depth > 1024) {
            throw std::invalid_argument("DeepSeek Engram queue depth must be in [1, 1024]");
        }
        options.engram_queue_depth = static_cast<std::uint32_t>(depth);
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
    const auto gemv_v2_mode        = unsigned_value("INFERNIX_DEEPSEEK_GEMV_V2", 0);
    if (gemv_v2_mode > 2) {
        throw std::invalid_argument("DeepSeek GEMV v2 mode must be 0, 1 or 2");
    }
    options.gemv_v2_mode = static_cast<std::uint32_t>(gemv_v2_mode);
    options.attention_fp64_partitioned =
        flag("INFERNIX_DEEPSEEK_ATTENTION_FP64_PARTITIONED", false);
    options.attention_fp32 = flag("INFERNIX_DEEPSEEK_ATTENTION_FP32", false);
    if (options.attention_fp32 && options.attention_fp64_partitioned) {
        throw std::invalid_argument("DeepSeek FP32 and partitioned FP64 attention are exclusive");
    }
    options.attention_prefill_batch = flag("INFERNIX_DEEPSEEK_ATTENTION_PREFILL_BATCH", false);
    options.reuse_promotions       = flag("INFERNIX_DEEPSEEK_REUSE_PROMOTIONS", false);
    options.batch_borrowed_decode = flag("INFERNIX_DEEPSEEK_BATCH_BORROWED_DECODE", false);
    options.check_layer_finite = flag("INFERNIX_DEEPSEEK_CHECK_LAYER_FINITE", true);
    {
        // WP3 exact schedule switches (ProgramToggles). DECODE_PIPELINE=1 turns on the
        // sync-free decode set by default; each individual key still overrides it.
        const bool pipeline = flag("INFERNIX_DEEPSEEK_DECODE_PIPELINE", false);
        auto& toggles             = options.toggles;
        toggles.event_profile     = flag("INFERNIX_DEEPSEEK_EVENT_PROFILE", pipeline);
        toggles.step_profile      = flag("INFERNIX_DEEPSEEK_STEP_PROFILE", false);
        toggles.device_finite_check =
            flag("INFERNIX_DEEPSEEK_DEVICE_FINITE_CHECK", pipeline);
        toggles.async_routing     = flag("INFERNIX_DEEPSEEK_ASYNC_ROUTING", pipeline);
        toggles.cpu_lane_io       = flag("INFERNIX_DEEPSEEK_CPU_LANE_IO", pipeline);
        toggles.cpu_lane_overlap  = flag("INFERNIX_DEEPSEEK_CPU_LANE_OVERLAP", pipeline);
        toggles.prefill_local_moe = flag("INFERNIX_DEEPSEEK_PREFILL_LOCAL_MOE", false);
        // Lean decode step (ProgramToggles::lean_decode); independent of DECODE_PIPELINE.
        toggles.lean_decode       = flag("INFERNIX_DEEPSEEK_LEAN_DECODE", false);
        // Sync-lean decode (ProgramToggles::sync_lean): device-gated CPU lane, no host lane join.
        toggles.sync_lean         = flag("INFERNIX_DEEPSEEK_SYNC_LEAN", false);
        // Lane prefetch (ProgramToggles::lane_prefetch): predicted host experts read ahead.
        toggles.lane_prefetch     = flag("INFERNIX_DEEPSEEK_LANE_PREFETCH", false);
        // Exact fast decode-layer attention/HC kernels (ProgramToggles::fast_layer).
        toggles.fast_layer        = flag("INFERNIX_DEEPSEEK_FAST_LAYER", false);
        // Unbuffered queue-depth Engram row reads (ProgramToggles::engram_direct).
        toggles.engram_direct     = flag("INFERNIX_DEEPSEEK_ENGRAM_DIRECT", false);
        // Speculative next-token Engram reads from an early-exit head (ProgramToggles).
        toggles.engram_spec_layer = static_cast<std::uint32_t>(
            unsigned_value("INFERNIX_DEEPSEEK_ENGRAM_SPEC_LAYER", 0));
        toggles.engram_spec_topk = static_cast<std::uint32_t>(
            unsigned_value("INFERNIX_DEEPSEEK_ENGRAM_SPEC_TOPK", 3));
        if (toggles.engram_spec_layer > 4096 || toggles.engram_spec_topk == 0 ||
            toggles.engram_spec_topk > 8) {
            throw std::invalid_argument(
                "DeepSeek Engram speculation: SPEC_LAYER <= 4096, SPEC_TOPK in [1, 8]");
        }
        toggles.engram_spec_all = flag("INFERNIX_DEEPSEEK_ENGRAM_SPEC_ALL", false);
        toggles.engram_spec_qd  = static_cast<std::uint32_t>(
            unsigned_value("INFERNIX_DEEPSEEK_ENGRAM_SPEC_QD", 4));
        if (toggles.engram_spec_qd > 1024) {
            throw std::invalid_argument("DeepSeek Engram speculation: SPEC_QD <= 1024");
        }
        toggles.engram_spec_final = flag("INFERNIX_DEEPSEEK_ENGRAM_SPEC_FINAL", false);
        {
            const auto hedge = unsigned_value("INFERNIX_DEEPSEEK_ENGRAM_HEDGE_US", 0);
            if (hedge > 10'000'000) {
                throw std::invalid_argument("DeepSeek Engram hedge: HEDGE_US <= 10000000");
            }
            toggles.engram_hedge_us = static_cast<std::uint32_t>(hedge);
        }
        toggles.engram_project_early = flag("INFERNIX_DEEPSEEK_ENGRAM_PROJECT_EARLY", false);
        toggles.engram_spec_gate     = flag("INFERNIX_DEEPSEEK_ENGRAM_SPEC_GATE", false);
        // Prompt-adaptive expert placement after each turn's prefill (Program::replace_experts).
        {
            const auto bounded = [&](const char* name, std::uint64_t fallback, std::uint64_t low,
                                     std::uint64_t high) {
                const auto value = unsigned_value(name, fallback);
                if (value < low || value > high) {
                    throw std::invalid_argument(std::string(name) + " out of range");
                }
                return static_cast<std::uint32_t>(value);
            };
            toggles.expert_replace_alpha =
                bounded("INFERNIX_DEEPSEEK_EXPERT_REPLACE_AFTER_PREFILL", 0, 0, 100);
            toggles.expert_replace_max_mib =
                bounded("INFERNIX_DEEPSEEK_EXPERT_REPLACE_MAX_MIB", 8192, 0, 1U << 20U);
            toggles.expert_replace_route_us =
                bounded("INFERNIX_DEEPSEEK_EXPERT_REPLACE_ROUTE_US", 300, 1, 100000);
            toggles.expert_replace_gbps =
                bounded("INFERNIX_DEEPSEEK_EXPERT_REPLACE_GBPS", 10, 1, 1000);
            toggles.expert_replace_transfer_pct =
                bounded("INFERNIX_DEEPSEEK_EXPERT_REPLACE_TRANSFER_PCT", 50, 0, 100);
            toggles.expert_replace_min_tokens =
                bounded("INFERNIX_DEEPSEEK_EXPERT_REPLACE_MIN_TOKENS", 16, 1, 1U << 24U);
        }
        // Expert-major prefill MoE (ProgramToggles::prefill_expert_major) and its tunables.
        toggles.prefill_expert_major = flag("INFERNIX_DEEPSEEK_PREFILL_EXPERT_MAJOR", false);
        {
            auto& em = toggles.prefill_em;
            em.cpu   = flag("INFERNIX_DEEPSEEK_PREFILL_EM_CPU", em.cpu);
            const auto span = unsigned_value("INFERNIX_DEEPSEEK_PREFILL_EM_SPAN", em.span);
            if (span > 0x7fffffffU) {
                throw std::invalid_argument("DeepSeek PREFILL_EM_SPAN outside its domain");
            }
            em.span = static_cast<std::uint32_t>(span);
            em.cpu_row_seconds =
                real_value("INFERNIX_DEEPSEEK_PREFILL_EM_CPU_ROW_US", em.cpu_row_seconds * 1e6) *
                1e-6;
            em.remote = flag("INFERNIX_DEEPSEEK_PREFILL_EM_REMOTE", em.remote);
            const auto remote_rows = unsigned_value("INFERNIX_DEEPSEEK_PREFILL_EM_REMOTE_ROWS",
                                                    em.remote_rows_per_column);
            if (remote_rows > 64) {
                throw std::invalid_argument("DeepSeek PREFILL_EM_REMOTE_ROWS outside its domain");
            }
            em.remote_rows_per_column = static_cast<std::uint32_t>(remote_rows);
            const auto default_row = real_value("INFERNIX_DEEPSEEK_PREFILL_EM_GPU_ROW_US", 0);
            const auto default_link = real_value("INFERNIX_DEEPSEEK_PREFILL_EM_LINK_GBPS", 0);
            for (std::size_t device = 0; device < em.gpu_row_seconds.size(); ++device) {
                const auto suffix = "_" + std::to_string(device);
                em.gpu_row_seconds[device] =
                    real_value("INFERNIX_DEEPSEEK_PREFILL_EM_GPU_ROW_US" + suffix, default_row) *
                    1e-6;
                em.link_bytes_per_second[device] =
                    real_value("INFERNIX_DEEPSEEK_PREFILL_EM_LINK_GBPS" + suffix, default_link) *
                    1e9;
            }
            const auto staging_mib = unsigned_value("INFERNIX_DEEPSEEK_PREFILL_EM_STAGING_MIB",
                                                    em.staging_bytes >> 20);
            const auto tile = unsigned_value("INFERNIX_DEEPSEEK_PREFILL_EM_TILE", em.tile_tokens);
            const auto down = unsigned_value("INFERNIX_DEEPSEEK_PREFILL_EM_DOWN_ROWS", em.down_rows);
            if (em.cpu_row_seconds < 0 || staging_mib < 32 || staging_mib > 4096 ||
                (tile != 4 && tile != 8) || (down != 1 && down != 2 && down != 4) ||
                std::any_of(em.gpu_row_seconds.begin(), em.gpu_row_seconds.end(),
                            [](double value) { return value < 0; }) ||
                std::any_of(em.link_bytes_per_second.begin(), em.link_bytes_per_second.end(),
                            [](double value) { return value < 0; })) {
                throw std::invalid_argument("DeepSeek PREFILL_EM option outside its domain");
            }
            em.staging_bytes = staging_mib << 20;
            em.tile_tokens   = static_cast<int>(tile);
            em.down_rows     = static_cast<int>(down);
            if (const auto kernel = environment("INFERNIX_DEEPSEEK_PREFILL_EM_KERNEL")) {
                if (*kernel == "auto") {
                    em.gpu_kernel = -1;
                } else if (*kernel == "exact") {
                    em.gpu_kernel = 0;
                } else if (*kernel == "ds4") {
                    em.gpu_kernel = 1;
                } else {
                    throw std::invalid_argument(
                        "DeepSeek PREFILL_EM_KERNEL must be auto, exact or ds4");
                }
            }
            em.shared_grouped = flag("INFERNIX_DEEPSEEK_PREFILL_EM_SHARED", em.shared_grouped);
            em.profile        = flag("INFERNIX_DEEPSEEK_PREFILL_EM_PROFILE", em.profile);
        }
        if (const auto text = environment("INFERNIX_DEEPSEEK_FAST_LAYER_MASK")) {
            // decimal or 0x-prefixed hexadecimal FastLayerBit mask
            const bool hex = text->size() > 2 && (*text)[0] == '0' &&
                             ((*text)[1] == 'x' || (*text)[1] == 'X');
            const auto* first  = text->data() + (hex ? 2 : 0);
            std::uint32_t mask = 0;
            const auto result =
                std::from_chars(first, text->data() + text->size(), mask, hex ? 16 : 10);
            if (result.ec != std::errc{} || result.ptr != text->data() + text->size()) {
                throw std::invalid_argument(
                    "invalid DeepSeek option INFERNIX_DEEPSEEK_FAST_LAYER_MASK");
            }
            toggles.fast_layer_mask = mask;
        }
        toggles.fast_layer_check = flag("INFERNIX_DEEPSEEK_FAST_LAYER_CHECK", false);
        toggles.prefill_attention_batched =
            flag("INFERNIX_DEEPSEEK_PREFILL_ATTENTION_BATCHED", false);
        toggles.prefill_attention_fast = flag("INFERNIX_DEEPSEEK_PREFILL_ATTENTION_FAST", false);
        toggles.cpu_layer_batch = flag("INFERNIX_DEEPSEEK_CPU_LAYER_BATCH", false);
        toggles.attention_graph = flag("INFERNIX_DEEPSEEK_ATTENTION_GRAPH", false);
        toggles.index_score_int = flag("INFERNIX_DEEPSEEK_INDEX_SCORE_INT", false);
        toggles.routed_grouped  = flag("INFERNIX_DEEPSEEK_ROUTED_GROUPED", false);
        toggles.prefill_columns_batched = flag("INFERNIX_DEEPSEEK_PREFILL_COLUMNS_BATCHED", false);
        toggles.hc_tail_parallel = flag("INFERNIX_DEEPSEEK_HC_TAIL_PARALLEL", false);
        toggles.head_gemv_v2     = flag("INFERNIX_DEEPSEEK_HEAD_GEMV_V2", false);
        toggles.prefill_engram_batched =
            flag("INFERNIX_DEEPSEEK_PREFILL_ENGRAM_BATCHED", false);
        toggles.prefill_mma_mqa = flag("INFERNIX_DEEPSEEK_PREFILL_MMA_MQA", false);
        toggles.prefill_pair_mqa = flag("INFERNIX_DEEPSEEK_PREFILL_PAIR_MQA", false);
        toggles.prefill_q5 = flag("INFERNIX_DEEPSEEK_PREFILL_Q5", false);
        toggles.prefill_early_engram = flag("INFERNIX_DEEPSEEK_PREFILL_EARLY_ENGRAM", false);
        toggles.prefill_early_upload = flag("INFERNIX_DEEPSEEK_PREFILL_EARLY_UPLOAD", false);
        toggles.prefill_balance = flag("INFERNIX_DEEPSEEK_PREFILL_BALANCE", false);
        toggles.prefill_skip_carry = flag("INFERNIX_DEEPSEEK_PREFILL_SKIP_CARRY", false);
        toggles.prefill_prompt_skip = flag("INFERNIX_DEEPSEEK_PREFILL_PROMPT_SKIP", false);
        toggles.prefill_compressor_batched =
            flag("INFERNIX_DEEPSEEK_PREFILL_COMPRESSOR_BATCHED", false);
        toggles.prefill_direct_columns =
            flag("INFERNIX_DEEPSEEK_PREFILL_DIRECT_COLUMNS", false);
        toggles.prefill_indexer_batched =
            flag("INFERNIX_DEEPSEEK_PREFILL_INDEXER_BATCHED", false);
        toggles.prefill_attention_tiled =
            flag("INFERNIX_DEEPSEEK_PREFILL_ATTENTION_TILED", false);
        toggles.expert_cpu_cost_rank = static_cast<std::uint32_t>(
            unsigned_value("INFERNIX_DEEPSEEK_EXPERT_CPU_COST_RANK", 0));
        if (toggles.expert_cpu_cost_rank > 2) {
            throw std::invalid_argument("DeepSeek EXPERT_CPU_COST_RANK must be 0, 1 or 2");
        }
        // Decode-shaped batched verification (ProgramToggles::verify_lean).
        toggles.verify_lean       = flag("INFERNIX_DEEPSEEK_DSPARK_VERIFY_LEAN", false);
        toggles.verify_lean_column_attention =
            flag("INFERNIX_DEEPSEEK_DSPARK_VERIFY_LEAN_COLUMN_ATTENTION", false);
        const auto verify_cpu_experts = environment("INFERNIX_DEEPSEEK_DSPARK_VERIFY_CPU_EXPERTS");
        if (verify_cpu_experts && *verify_cpu_experts != "0" && *verify_cpu_experts != "1") {
            throw std::invalid_argument(
                "INFERNIX_DEEPSEEK_DSPARK_VERIFY_CPU_EXPERTS must be 0 or 1");
        }
        toggles.verify_cpu_experts = !verify_cpu_experts || *verify_cpu_experts == "1";
        toggles.verify_cpu_overlap = flag("INFERNIX_DEEPSEEK_DSPARK_VERIFY_OVERLAP",
                                          flag("INFERNIX_DEEPSEEK_DSPARK_BATCHED", false));
        const auto batch_reuse = environment("INFERNIX_DEEPSEEK_CPU_BATCH_REUSE");
        if (batch_reuse && *batch_reuse != "0" && *batch_reuse != "1") {
            throw std::invalid_argument("INFERNIX_DEEPSEEK_CPU_BATCH_REUSE must be 0 or 1");
        }
        toggles.cpu_batch_reuse = batch_reuse && *batch_reuse == "1";
        const auto attention_batch = environment("INFERNIX_DEEPSEEK_ATTENTION_BATCH_FP64");
        if (attention_batch && *attention_batch != "0" && *attention_batch != "1") {
            throw std::invalid_argument("INFERNIX_DEEPSEEK_ATTENTION_BATCH_FP64 must be 0 or 1");
        }
        toggles.attention_batch_fp64 = attention_batch && *attention_batch == "1";
        for (std::size_t segment = 0; segment < engine.devices.size(); ++segment) {
            if (environment("INFERNIX_DEEPSEEK_ATTENTION_BATCH_FP64_" + std::to_string(segment))) {
                throw std::invalid_argument(
                    "INFERNIX_DEEPSEEK_ATTENTION_BATCH_FP64 is global; segment overrides are invalid");
            }
        }
        toggles.validate_attention_batch_fp64(options.attention_prefill_batch,
                                              options.attention_fp64_partitioned,
                                              options.attention_fp32);
    }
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
             {"EXPERT_VRAM_BYTES", "EXPERT_RAM_BYTES", "PROMOTION_BYTES", "PROMOTION_SECONDS",
              "PROMOTION_COUNT", "PROMOTION_MARGIN", "TRANSACTIONAL_EXCHANGE",
              "BACKGROUND_PROMOTIONS", "BACKGROUND_CHUNK_BYTES", "BACKGROUND_LINK_SECONDS",
              "BACKGROUND_MARGIN", "BACKGROUND_BYTES", "KV_TAIL_EXPERTS",
              "KV_TAIL_MAX_SLOTS", "EXPERT_PIN_LIMIT_BYTES"}) {
            if (environment("INFERNIX_DEEPSEEK_" + std::string(field) + suffix)) {
                segment_budgets = true;
            }
        }
        exchange_options(budget, suffix);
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

// Runtime option reload (benchmark variant passes, WP5). Keys listed here are applied between
// requests by Program::update_runtime_options (CPU keys also accept a _<segment> suffix); every
// other key read above is construction-only and a reload that changes it is rejected. To make a
// new option runtime-switchable, copy its field in Program::update_runtime_options AND list it here.
inline bool deepseek_v41_runtime_switchable(std::string_view key) {
    constexpr std::string_view prefix = "INFERNIX_DEEPSEEK_";
    if (!key.starts_with(prefix)) { return false; }
    key.remove_prefix(prefix.size());
    // CPU_FUSED (WP1) and CPU_GGML are process-wide; update_runtime_options sets the CPU library
    // default kernel.
    static constexpr std::array<std::string_view, 21> global{
        "PROFILE",          "PROFILE_COUNTERS",          "FAST_EXPERTS",       "FAST_DENSE",
        "REUSE_PROMOTIONS", "BATCH_BORROWED_DECODE",     "CHECK_LAYER_FINITE", "CPU_FUSED",
        "GEMV_V2",          "ATTENTION_FP64_PARTITIONED", "ATTENTION_FP32", "DSPARK_ACTIVE", "DSPARK_FIXED_WINDOW",
        "DSPARK_UPLOAD_PIPELINE", "CPU_GGML", "DSPARK_BATCHED", "DSPARK_MIN_CONFIDENCE",
        "LOOKUP_DRAFT", "LOOKUP_NGRAM", "LOOKUP_MAX", "DSPARK_MAX_DRAFTS"};
    static constexpr std::array<std::string_view, 14> per_segment{
        "CPU_MISS",   "CPU_WORKERS", "CPU_FAST_BLOCKS",          "CPU_GFLOPS",           "GPU_GFLOPS",
        "CPU_LOAD",   "CPU_MARGIN",  "CPU_CALIBRATION_INTERVAL", "PCIE_BYTES_PER_SECOND",
        "CPU_BYTES_PER_SECOND", "CPU_HOST_UPLOAD_ADVANTAGE", "HOST_SPLIT_UPLOAD",
        "PREFILL_EM_GPU_ROW_US", "PREFILL_EM_LINK_GBPS"};
    if (std::find(global.begin(), global.end(), key) != global.end()) { return true; }
    // WP3 exact schedule switches (ProgramToggles, copied by update_runtime_options).
    static constexpr std::array<std::string_view, 68> schedule{
        "PREFILL_PROMPT_SKIP",
        "DECODE_PIPELINE", "EVENT_PROFILE", "STEP_PROFILE",     "DEVICE_FINITE_CHECK",
        "ASYNC_ROUTING",   "CPU_LANE_IO",   "CPU_LANE_OVERLAP", "PREFILL_LOCAL_MOE",
        "DSPARK_VERIFY_CPU_EXPERTS", "CPU_BATCH_REUSE", "ATTENTION_BATCH_FP64", "LEAN_DECODE",
        "DSPARK_VERIFY_OVERLAP", "SYNC_LEAN", "DSPARK_VERIFY_LEAN",
        "DSPARK_VERIFY_LEAN_COLUMN_ATTENTION", "LANE_PREFETCH", "FAST_LAYER",
        "FAST_LAYER_MASK", "ENGRAM_DIRECT", "ENGRAM_SPEC_LAYER", "ENGRAM_SPEC_TOPK",
        "ENGRAM_SPEC_ALL", "ENGRAM_SPEC_QD", "ENGRAM_SPEC_FINAL", "ENGRAM_HEDGE_US", "ENGRAM_PROJECT_EARLY", "ENGRAM_SPEC_GATE", "EXPERT_REPLACE_AFTER_PREFILL", "EXPERT_REPLACE_MAX_MIB", "EXPERT_REPLACE_ROUTE_US", "EXPERT_REPLACE_GBPS", "EXPERT_REPLACE_TRANSFER_PCT", "EXPERT_REPLACE_MIN_TOKENS", "FAST_LAYER_CHECK", "PREFILL_EXPERT_MAJOR",
        "PREFILL_EM_SPAN", "PREFILL_EM_CPU", "PREFILL_EM_CPU_ROW_US", "PREFILL_EM_REMOTE", "PREFILL_EM_REMOTE_ROWS",
        "PREFILL_EM_STAGING_MIB",
        "PREFILL_EM_TILE", "PREFILL_EM_DOWN_ROWS", "PREFILL_EM_KERNEL", "PREFILL_EM_SHARED",
        "PREFILL_EM_PROFILE", "PREFILL_ATTENTION_BATCHED", "PREFILL_ATTENTION_FAST",
        "CPU_LAYER_BATCH", "ATTENTION_GRAPH", "INDEX_SCORE_INT",
        "ROUTED_GROUPED", "PREFILL_COLUMNS_BATCHED",
        "HC_TAIL_PARALLEL", "HEAD_GEMV_V2", "PREFILL_INDEXER_BATCHED",
        "PREFILL_ATTENTION_TILED", "PREFILL_ENGRAM_BATCHED", "PREFILL_DIRECT_COLUMNS",
        "PREFILL_COMPRESSOR_BATCHED", "PREFILL_PAIR_MQA", "PREFILL_Q5", "PREFILL_EARLY_ENGRAM", "PREFILL_EARLY_UPLOAD", "PREFILL_BALANCE", "PREFILL_SKIP_CARRY"};
    if (std::find(schedule.begin(), schedule.end(), key) != schedule.end()) { return true; }
    for (const auto name : per_segment) {
        if (key == name) { return true; }
        if (key.size() > name.size() + 1 && key.starts_with(name) && key[name.size()] == '_' &&
            std::all_of(key.begin() + static_cast<std::ptrdiff_t>(name.size()) + 1, key.end(),
                        [](char c) { return c >= '0' && c <= '9'; })) {
            return true;
        }
    }
    return false;
}

} // namespace infernix::runtime
