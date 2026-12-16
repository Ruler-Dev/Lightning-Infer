#pragma once

#include "models/deepseek_v41/program.h"
#include "models/deepseek_v41/expert_tier_profile.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::runtime {

// FNV-1a 64 over the little-endian bytes of the sorted keys: an order-independent set identity.
inline std::uint64_t deepseek_v41_key_set_hash(std::vector<std::uint32_t> keys) {
    std::sort(keys.begin(), keys.end());
    std::uint64_t hash = 14695981039346656037ULL;
    for (const auto key : keys) {
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= (key >> shift) & 0xffu;
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

// Hex bitmap of a key set: key k sets bit (k % 4) of hex digit k / 4 (digit 0 printed first).
inline std::string deepseek_v41_key_bitmap(const std::vector<std::uint32_t>& keys) {
    static constexpr char digits[] = "0123456789abcdef";
    std::uint64_t end = 0;
    for (const auto key : keys) { end = (std::max)(end, std::uint64_t(key) + 1); }
    std::vector<unsigned char> nibbles(static_cast<std::size_t>((end + 3) / 4), 0);
    for (const auto key : keys) { nibbles[key / 4] |= static_cast<unsigned char>(1u << (key % 4)); }
    std::string text(nibbles.size(), '0');
    for (std::size_t index = 0; index < nibbles.size(); ++index) {
        text[index] = digits[nibbles[index]];
    }
    return text.empty() ? std::string("-") : text;
}

// ExpertTierUsage::resident_keys lists every GPU-ready key first (one per ready device frame),
// then host-ready keys that have no GPU copy. Splits them into {GPU, host-only}.
inline std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>>
deepseek_v41_tier_keys(const models::deepseek_v41::ExpertTierUsage& tier) {
    std::size_t device = 0;
    for (const auto& usage : tier.device) { device += usage.ready; }
    device = (std::min)(device, tier.resident_keys.size());
    const auto split = tier.resident_keys.begin() + static_cast<std::ptrdiff_t>(device);
    return {std::vector<std::uint32_t>(tier.resident_keys.begin(), split),
            std::vector<std::uint32_t>(split, tier.resident_keys.end())};
}

// Residency identity per segment (WP5 pass comparability): key counts plus set hashes every
// phase; full bitmaps (about 4 KB per tier) only when `keys` is set (initial fill, pass reload).
inline void emit_deepseek_v41_residency(
    const std::vector<models::deepseek_v41::ExpertTierUsage>& tiers, const char* phase,
    bool keys) {
    for (std::size_t index = 0; index < tiers.size(); ++index) {
        const auto [gpu, host] = deepseek_v41_tier_keys(tiers[index]);
        std::fprintf(stderr,
                     "deepseek_residency_fingerprint phase=%s segment=%zu gpu_keys=%zu "
                     "gpu_set=%016llx host_keys=%zu host_set=%016llx\n",
                     phase, index, gpu.size(),
                     static_cast<unsigned long long>(deepseek_v41_key_set_hash(gpu)), host.size(),
                     static_cast<unsigned long long>(deepseek_v41_key_set_hash(host)));
        if (keys) {
            std::fprintf(stderr,
                         "deepseek_residency_keys phase=%s segment=%zu tier=gpu bitmap=%s\n",
                         phase, index, deepseek_v41_key_bitmap(gpu).c_str());
            std::fprintf(stderr,
                         "deepseek_residency_keys phase=%s segment=%zu tier=host bitmap=%s\n",
                         phase, index, deepseek_v41_key_bitmap(host).c_str());
        }
    }
}

// Cumulative counter snapshot. The per-segment deepseek_profile line keeps every historical field
// in place and appends (WP5): trace_s (record_layer finite check/trace), prefetch_wait_s (demand
// wait on a pending RAM prefetch), promotion_s (subset of upload_s), and the WP3 attribution
// counters. The total line appends trace_s and the same WP3 counters.
inline void emit_deepseek_v41_profile_records(
    const std::vector<models::deepseek_v41::ProgramStats>& segments,
    const models::deepseek_v41::ProgramStats& total,
    const std::vector<models::deepseek_v41::ExpertTierUsage>& tiers, const char* phase) noexcept {
    try {
        models::deepseek_v41::emit_expert_tier_profile(tiers);
        std::uint64_t segment_keys = 0;
        std::vector<std::uint32_t> covered;
        for (const auto& tier : tiers) {
            segment_keys += tier.unique_keys;
            covered.insert(covered.end(), tier.resident_keys.begin(), tier.resident_keys.end());
        }
        std::sort(covered.begin(), covered.end());
        covered.erase(std::unique(covered.begin(), covered.end()), covered.end());
        const auto unique_keys = covered.size();
        std::fprintf(stderr,
                     "deepseek_expert_global_coverage unique_keys=%llu cross_segment_duplicates=%llu\n",
                     static_cast<unsigned long long>(unique_keys),
                     static_cast<unsigned long long>(segment_keys - unique_keys));
        for (std::size_t index = 0; index < segments.size(); ++index) {
            const auto& state = segments[index];
            for (const auto& operation : state.attention_ops) {
                std::fprintf(stderr,
                             "deepseek_attention_op cumulative=1 phase=%s segment=%zu op=%s "
                             "calls=%llu gpu_stream_s=%.9f nested_scopes=1\n",
                             phase, index, operation.label.c_str(),
                             static_cast<unsigned long long>(operation.calls), operation.seconds);
            }
            std::fprintf(stderr,
                         "deepseek_cpu_policy cumulative=1 phase=%s segment=%zu "
                         "budget_misses=%llu calibrations=%llu reuse_promotions=%llu predicted_cpu_s=%.9f "
                         "predicted_upload_s=%.9f observed_load=%.6f cpu_gflops=%.6f\n",
                         phase, index, static_cast<unsigned long long>(state.cpu_budget_misses),
                         static_cast<unsigned long long>(state.cpu_calibrations),
                         static_cast<unsigned long long>(state.cpu_reuse_promotions),
                         state.predicted_cpu_seconds, state.predicted_upload_seconds,
                         state.observed_cpu_load, state.calibrated_cpu_gflops);
            std::fprintf(stderr,
                         "deepseek_expert_exchange cumulative=1 phase=%s segment=%zu demotions=%llu demotion_bytes=%llu demotion_s=%.9f denials=%llu\n",
                         phase, index, static_cast<unsigned long long>(state.experts.demotions),
                         static_cast<unsigned long long>(state.experts.demotion_bytes),
                         state.experts.demotion_seconds,
                         static_cast<unsigned long long>(state.experts.demotion_denials));
            // Residency exchange/copy counters (WP2/WP3). host_copy_s includes copies made by the
            // background prefetch reader, so it is reported, not added to the critical path.
            std::fprintf(stderr,
                         "deepseek_residency_exchange cumulative=1 phase=%s segment=%zu "
                         "promotion_count=%llu exchange_moves=%llu exchange_swaps=%llu "
                         "wasted_writebacks=%llu wasted_writeback_bytes=%llu host_copy_bytes=%llu "
                         "host_copy_count=%llu host_copy_s=%.9f prompt_frozen=%llu "
                         "exchange_rollbacks=%llu peer_host_dma_bytes=%llu\n",
                         phase, index, static_cast<unsigned long long>(state.experts.promotion_count),
                         static_cast<unsigned long long>(state.experts.exchange_moves),
                         static_cast<unsigned long long>(state.experts.exchange_swaps),
                         static_cast<unsigned long long>(state.experts.wasted_writebacks),
                         static_cast<unsigned long long>(state.experts.wasted_writeback_bytes),
                         static_cast<unsigned long long>(state.experts.host_copy_bytes),
                         static_cast<unsigned long long>(state.experts.host_copy_count),
                         state.experts.host_copy_seconds,
                         static_cast<unsigned long long>(state.experts.prompt_frozen),
                         static_cast<unsigned long long>(state.experts.exchange_rollbacks),
                         static_cast<unsigned long long>(state.experts.peer_host_dma_bytes));
            std::fprintf(stderr, "deepseek_host_memory segment=%zu pinned_bytes=%llu pageable_bytes=%llu\n",
                         index, static_cast<unsigned long long>(state.experts.host_pinned_bytes),
                         static_cast<unsigned long long>(state.experts.host_pageable_bytes));
            std::fprintf(stderr,
                         "deepseek_engram segment=%zu hot_bytes=%llu hits=%llu misses=%llu "
                         "mapped_row_bytes=%llu physical_disk_bytes=unknown\n",
                         index, static_cast<unsigned long long>(state.engram_hot_bytes),
                         static_cast<unsigned long long>(state.engram_hits),
                         static_cast<unsigned long long>(state.engram_misses),
                         static_cast<unsigned long long>(state.engram_mapped_bytes));
            if (state.engram_direct_gathers != 0) {
                std::fprintf(stderr,
                             "deepseek_engram_direct segment=%zu rows=%llu pages=%llu reads=%llu "
                             "max_qd=%llu mean_qd=%.2f gathers=%llu blocked=%llu wait_ms=%.3f "
                             "batch_ms=%.3f spec_steps=%llu spec_hits=%llu spec_misses=%llu "
                             "spec_late=%llu spec_rows=%llu spec_inserted=%llu spec_wait_ms=%.3f "
                             "loaded_rows=%llu final_steps=%llu final_hits=%llu spec_dropped=%llu "
                             "spec_used=%llu spec_cancelled=%llu spec_max_qd=%llu hedged=%llu "
                             "hedge_wins=%llu early=%llu issue_ms=%.3f max_issue_ms=%.3f "
                             "read_ms=%.3f\n",
                             index, static_cast<unsigned long long>(state.engram_direct_rows),
                             static_cast<unsigned long long>(state.engram_direct_pages),
                             static_cast<unsigned long long>(state.engram_direct_reads),
                             static_cast<unsigned long long>(state.engram_direct_max_depth),
                             state.engram_direct_reads
                                 ? double(state.engram_direct_depth_sum) /
                                       double(state.engram_direct_reads)
                                 : 0.0,
                             static_cast<unsigned long long>(state.engram_direct_gathers),
                             static_cast<unsigned long long>(state.engram_direct_blocked),
                             state.engram_direct_wait_seconds * 1e3,
                             state.engram_direct_batch_seconds * 1e3,
                             static_cast<unsigned long long>(state.engram_spec_steps),
                             static_cast<unsigned long long>(state.engram_spec_hits),
                             static_cast<unsigned long long>(state.engram_spec_misses),
                             static_cast<unsigned long long>(state.engram_spec_late),
                             static_cast<unsigned long long>(state.engram_spec_rows),
                             static_cast<unsigned long long>(state.engram_spec_inserted),
                             state.engram_spec_wait_seconds * 1e3,
                             static_cast<unsigned long long>(state.engram_loaded_rows),
                             static_cast<unsigned long long>(state.engram_spec_final_steps),
                             static_cast<unsigned long long>(state.engram_spec_final_hits),
                             static_cast<unsigned long long>(state.engram_spec_dropped),
                             static_cast<unsigned long long>(state.engram_spec_used),
                             static_cast<unsigned long long>(state.engram_spec_cancelled),
                             static_cast<unsigned long long>(state.engram_spec_max_depth),
                             static_cast<unsigned long long>(state.engram_hedged_reads),
                             static_cast<unsigned long long>(state.engram_hedge_wins),
                             static_cast<unsigned long long>(state.engram_early_projections),
                             state.engram_direct_issue_seconds * 1e3,
                             state.engram_direct_max_issue_seconds * 1e3,
                             state.engram_direct_read_seconds * 1e3);
            }
            std::fprintf(
                stderr,
                "deepseek_profile cumulative=1 overlapping_scopes=1 phase=%s segment=%zu attention_s=%.6f "
                "shared_s=%.6f gpu_experts_s=%.6f cpu_miss_s=%.6f cpu_transfer_s=%.6f "
                "source_s=%.6f upload_s=%.6f wait_s=%.6f cpu_misses=%llu gpu_choices=%llu "
                "requests=%llu source_loads=%llu read_bytes=%llu upload_bytes=%llu device_hits=%llu host_hits=%llu "
                "host_requests=%llu host_ready_hits=%llu borrowed_hits=%llu upload_budget_overrides=%llu "
                "demotion_s=%.9f demotion_bytes=%llu demotions=%llu demotion_denials=%llu "
                "peer_device_read_s=%.9f peer_device_read_bytes=%llu "
                "trace_s=%.6f prefetch_wait_s=%.9f promotion_s=%.9f promotion_bytes=%llu "
                "cpu_transfer_bytes=%llu steps=%llu step_wall_s=%.6f span_s=%.6f host_syncs=%llu "
                "expert_loads=%llu cpu_lane_wait_s=%.6f cpu_lane_overlaps=%llu "
                "miss_staged=%llu miss_staged_used=%llu miss_stage_dropped=%llu "
                "lookahead_issued=%llu lookahead_hits=%llu lookahead_wasted_bytes=%llu "
                "miss_wasted_bytes=%llu miss_wait_s=%.6f miss_read_s=%.6f miss_stall_s=%.6f "
                "miss_staged_waits=%llu miss_unstaged_reads=%llu staged_copy_s=%.6f "
                "route_predictions=%llu route_prediction_hits=%llu\n",
                phase, index, state.attention_seconds, state.shared_expert_seconds,
                state.routed_compute_seconds, state.cpu_miss_seconds, state.cpu_transfer_seconds,
                state.experts.source_seconds, state.experts.upload_seconds,
                state.experts.wait_seconds, static_cast<unsigned long long>(state.cpu_misses),
                static_cast<unsigned long long>(state.gpu_expert_choices),
                static_cast<unsigned long long>(state.experts.requests),
                static_cast<unsigned long long>(state.experts.source_loads),
                static_cast<unsigned long long>(state.experts.read_bytes),
                static_cast<unsigned long long>(state.experts.upload_bytes),
                static_cast<unsigned long long>(state.experts.device_hits),
                static_cast<unsigned long long>(state.experts.host_hits),
                static_cast<unsigned long long>(state.experts.host_requests),
                static_cast<unsigned long long>(state.experts.host_ready_hits),
                static_cast<unsigned long long>(state.borrowed_decode_hits),
                static_cast<unsigned long long>(state.experts.upload_budget_overrides),
                state.experts.demotion_seconds,
                static_cast<unsigned long long>(state.experts.demotion_bytes),
                static_cast<unsigned long long>(state.experts.demotions),
                static_cast<unsigned long long>(state.experts.demotion_denials),
                state.experts.peer_device_read_seconds,
                static_cast<unsigned long long>(state.experts.peer_device_read_bytes),
                state.trace_seconds, state.experts.prefetch_wait_seconds,
                state.experts.promotion_seconds,
                static_cast<unsigned long long>(state.experts.promotion_bytes),
                static_cast<unsigned long long>(state.cpu_transfer_bytes),
                static_cast<unsigned long long>(state.steps), state.step_wall_seconds,
                state.span_seconds, static_cast<unsigned long long>(state.host_syncs),
                static_cast<unsigned long long>(state.expert_loads), state.cpu_lane_wait_seconds,
                static_cast<unsigned long long>(state.cpu_lane_overlaps),
                static_cast<unsigned long long>(state.experts.miss_staged),
                static_cast<unsigned long long>(state.experts.miss_staged_used),
                static_cast<unsigned long long>(state.experts.miss_stage_dropped),
                static_cast<unsigned long long>(state.experts.lookahead_issued),
                static_cast<unsigned long long>(state.experts.lookahead_hits),
                static_cast<unsigned long long>(state.experts.lookahead_wasted_bytes),
                static_cast<unsigned long long>(state.experts.miss_wasted_bytes),
                state.experts.miss_wait_seconds, state.experts.miss_read_seconds,
                state.experts.miss_wait_seconds + state.experts.miss_read_seconds,
                static_cast<unsigned long long>(state.experts.miss_staged_waits),
                static_cast<unsigned long long>(state.experts.miss_unstaged_reads),
                state.experts.staged_copy_seconds,
                static_cast<unsigned long long>(state.route_predictions),
                static_cast<unsigned long long>(state.route_prediction_hits));
        }
        std::fprintf(stderr,
                     "deepseek_profile cumulative=1 phase=%s handoff_s=%.6f handoff_bytes=%llu "
                     "prefill_chunks=%llu max_chunk=%llu handoff_calls=%llu "
                     "handoff_boundary_s=%.6f handoff_boundary_bytes=%llu handoff_boundary_calls=%llu "
                     "handoff_borrowed_s=%.6f handoff_borrowed_bytes=%llu handoff_borrowed_calls=%llu "
                     "handoff_kv_s=%.6f handoff_kv_bytes=%llu handoff_kv_calls=%llu "
                     "trace_s=%.6f steps=%llu step_wall_s=%.6f host_syncs=%llu expert_loads=%llu "
                     "cpu_lane_wait_s=%.6f cpu_lane_overlaps=%llu\n",
                     phase, total.handoff_seconds, static_cast<unsigned long long>(total.handoff_bytes),
                     static_cast<unsigned long long>(total.prefill_chunks),
                     static_cast<unsigned long long>(total.maximum_prefill_chunk),
                     static_cast<unsigned long long>(total.handoff_calls),
                     total.handoff_boundary_seconds,
                     static_cast<unsigned long long>(total.handoff_boundary_bytes),
                     static_cast<unsigned long long>(total.handoff_boundary_calls),
                     total.handoff_borrowed_seconds,
                     static_cast<unsigned long long>(total.handoff_borrowed_bytes),
                     static_cast<unsigned long long>(total.handoff_borrowed_calls),
                     total.handoff_kv_seconds,
                     static_cast<unsigned long long>(total.handoff_kv_bytes),
                     static_cast<unsigned long long>(total.handoff_kv_calls), total.trace_seconds,
                     static_cast<unsigned long long>(total.steps), total.step_wall_seconds,
                     static_cast<unsigned long long>(total.host_syncs),
                     static_cast<unsigned long long>(total.expert_loads),
                     total.cpu_lane_wait_seconds,
                     static_cast<unsigned long long>(total.cpu_lane_overlaps));
        const std::string_view name(phase ? phase : "");
        emit_deepseek_v41_residency(tiers, phase, name == "initial" || name == "reload");
        std::fflush(stderr);
    } catch (...) {}
}

inline void emit_deepseek_v41_profile(const models::deepseek_v41::Program& program,
                                       const char* phase = "finish") noexcept {
    try {
        emit_deepseek_v41_profile_records(program.segment_stats(), program.stats(),
                                          program.expert_tiers(), phase);
    } catch (...) {}
}

} // namespace infernix::runtime
