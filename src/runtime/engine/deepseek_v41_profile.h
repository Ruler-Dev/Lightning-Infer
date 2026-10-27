#pragma once

#include "models/deepseek_v41/program.h"
#include "models/deepseek_v41/expert_tier_profile.h"

#include <algorithm>
#include <cstdio>

namespace infernix::runtime {

inline void emit_deepseek_v41_profile(const models::deepseek_v41::Program& program,
                                       const char* phase = "finish") noexcept {
    try {
        const auto tiers = program.expert_tiers();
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
        const auto segments = program.segment_stats();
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
            std::fprintf(
                stderr,
                "deepseek_profile cumulative=1 overlapping_scopes=1 phase=%s segment=%zu attention_s=%.6f "
                "shared_s=%.6f gpu_experts_s=%.6f cpu_miss_s=%.6f cpu_transfer_s=%.6f "
                "source_s=%.6f upload_s=%.6f wait_s=%.6f cpu_misses=%llu gpu_choices=%llu "
                "requests=%llu source_loads=%llu read_bytes=%llu upload_bytes=%llu device_hits=%llu host_hits=%llu "
                "host_requests=%llu host_ready_hits=%llu borrowed_hits=%llu upload_budget_overrides=%llu "
                "demotion_s=%.9f demotion_bytes=%llu demotions=%llu demotion_denials=%llu "
                "peer_device_read_s=%.9f peer_device_read_bytes=%llu\n",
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
                static_cast<unsigned long long>(state.experts.peer_device_read_bytes));
        }
        const auto total = program.stats();
        std::fprintf(stderr,
                     "deepseek_profile cumulative=1 phase=%s handoff_s=%.6f handoff_bytes=%llu "
                     "prefill_chunks=%llu max_chunk=%llu handoff_calls=%llu "
                     "handoff_boundary_s=%.6f handoff_boundary_bytes=%llu handoff_boundary_calls=%llu "
                     "handoff_borrowed_s=%.6f handoff_borrowed_bytes=%llu handoff_borrowed_calls=%llu "
                     "handoff_kv_s=%.6f handoff_kv_bytes=%llu handoff_kv_calls=%llu\n",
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
                     static_cast<unsigned long long>(total.handoff_kv_calls));
    } catch (...) {}
}

} // namespace infernix::runtime
