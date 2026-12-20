#pragma once

// Persistent worker team for the canonical CPU expert path (pattern of the Qwen CpuExpertTeam,
// src/ops/offloaded_sparse_moe/cpu/expert_team.cpp). The calling thread is worker 0 and starts at
// once; helpers are optionally pinned one per physical core, alternating L3 domains (CCDs) and
// leaving the lowest core of each domain free. Idle helpers spin for a bounded time, then park on
// std::atomic::wait. A round is a sequence of phases; items of a phase are claimed through an
// atomic counter, and a phase starts once every item of the previous phase has completed (a
// completion barrier, not a participation barrier, so a helper that wakes late only takes fewer
// items). Each item's arithmetic is independent of which worker computes it, so results do not
// depend on the worker count, pinning or timing.

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::deepseek_v41::cpu {

struct CanonicalTeamOptions {
    bool pin                    = true; // INFERNIX_DEEPSEEK_CPU_PIN
    std::uint32_t spin_us       = 200;  // INFERNIX_DEEPSEEK_CPU_SPIN_US, idle spin before parking
    std::uint32_t prefetch_rows = 2;    // INFERNIX_DEEPSEEK_CPU_PREFETCH_ROWS, 0 disables
    std::uint32_t gate_up_rows  = 16;   // INFERNIX_DEEPSEEK_CPU_GATE_UP_ROWS, rows per item (1..64)
    std::uint32_t down_rows     = 32;   // INFERNIX_DEEPSEEK_CPU_DOWN_ROWS, rows per item (>= 1)
    std::vector<int> cpus;              // INFERNIX_DEEPSEEK_CPU_CPUS, explicit helper CPU list
};

// Options read once from the environment (defaults above), then replaceable for tests and
// benchmarks. Pinning and CPU lists apply to helpers started after the change.
[[nodiscard]] CanonicalTeamOptions canonical_team_options();
void set_canonical_team_options(const CanonicalTeamOptions& options);

// Wake-ahead: starts missing helpers for `workers` and wakes parked ones into a fresh spin
// (spin_us), without waiting or computing. A caller that knows CPU experts are coming (e.g. at the
// start of a layer's MoE, before the routing sync) hides the OS wake-up latency of parked helpers.
// Cheap when helpers are already spinning; never changes results.
void canonical_cpu_team_prepare(unsigned workers);

// Helper CPUs used for workers 1..count in default pinning order (empty if unknown).
[[nodiscard]] std::vector<int> canonical_team_default_cpus(unsigned count);

// L3-domain affinity (INFERNIX_DEEPSEEK_LANE_PREFETCH, process-wide, default off). When on, a
// phase with TeamPhase::affine_items > 0 is claimed per L3 domain (CCD): each job's items are
// cut into one contiguous chunk per domain and a worker takes the items of its own domain's
// chunks first (then helps the others), so a prefetch round and the later compute round of the
// same weights read each row on the same CCD. Changes only which worker runs an item.
void set_canonical_team_affinity(bool enabled);
[[nodiscard]] bool canonical_team_affinity();

namespace detail {

// A 0/1 environment flag (INFERNIX_DEEPSEEK_*); throws std::invalid_argument for other values.
[[nodiscard]] bool environment_flag(const char* name, bool fallback);

struct TeamPhase {
    std::size_t items                                           = 0;
    void (*run)(const void* context, std::size_t item) noexcept = nullptr;
    const void* context                                         = nullptr;
    // Items per job (items is a multiple) for L3-domain claiming (set_canonical_team_affinity);
    // 0: plain claiming.
    std::size_t affine_items = 0;
};

// The L3 domain of the calling thread's current CPU and the number of domains (1 if unknown).
[[nodiscard]] unsigned current_l3_domain() noexcept;
[[nodiscard]] unsigned l3_domain_count() noexcept;

// Runs the phases with `workers` workers (caller included), serialized against other callers.
// The calling thread must already hold the canonical floating-point environment; helpers set it
// themselves.
void team_run(unsigned workers, std::span<const TeamPhase> phases);

} // namespace detail

} // namespace infernix::models::deepseek_v41::cpu
