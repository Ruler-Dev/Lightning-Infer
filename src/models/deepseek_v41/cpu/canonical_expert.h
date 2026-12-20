#pragma once

#include "models/deepseek_v41/cpu/canonical_projection.h"

#include <atomic>
#include <cstdint>
#include <span>

namespace infernix::models::deepseek_v41::cpu {

// CPU expert kernels. Both produce identical bits for every input (canonical 64-lane order).
//  tile:  8-row x 6-token tiles, block decode to memory, condition-variable fork-join per
//         projection, serial scalar SwiGLU (the original path).
//  fused: register-resident row kernel, gate and up of the same rows in one item, exact vector
//         SwiGLU per item, one persistent-team round per call (gate/up phase, then down phase).
//  ggml:  NOT canonical (INFERNIX_DEEPSEEK_CPU_GGML=1, ggml_expert.h): activations quantized to
//         Q8_K/Q8_0 and llama.cpp AVX2 integer dot kernels on the stored weights, same persistent
//         team (input quantization, gate/up+SwiGLU, activation quantization, down). Close to but
//         not bitwise equal to tile/fused/GPU. Without AVX2/FMA/F16C/BMI2 it falls back to fused.
enum class CanonicalCpuKernel : std::uint8_t { tile, fused, ggml };

struct CanonicalExpertOptions {
    unsigned workers          = 1;     // 1..canonical_projection_max_workers, caller included
    bool fast_blocks          = false; // tile kernel's AVX2 block decoder (fused ignores it)
    CanonicalCpuKernel kernel = CanonicalCpuKernel::tile;
    bool batch_reuse          = false;
};

// One routed expert of a layer: gate/up [M,K], down [K,M] original packed weights, BF16 input
// [T,K] and FP32 output [T,K]. Every job of a call must have the same K and M.
struct CanonicalExpertJob {
    Weight gate, up, down;
    std::span<const std::uint16_t> input_tk;
    std::span<float> output_tn;
};

// Defaults used by canonical_expert_avx2: INFERNIX_DEEPSEEK_CPU_GGML=1 (ggml, takes precedence),
// else INFERNIX_DEEPSEEK_CPU_FUSED (0 = tile, 1 = fused), and
// INFERNIX_DEEPSEEK_CPU_BATCH_REUSE (0 = off, 1 = on), both default 0 and read on first use.
// The corresponding setters override the process defaults (runtime options, tests, benchmarks).
[[nodiscard]] CanonicalCpuKernel canonical_cpu_default_kernel();
void set_canonical_cpu_default_kernel(CanonicalCpuKernel kernel);

[[nodiscard]] bool canonical_cpu_default_batch_reuse();
void set_canonical_cpu_default_batch_reuse(bool enabled);

// Batched entry point: all CPU experts of one layer in one call. With the fused kernel this is a
// single team round, so gate/up items of every job run before the shared completion barrier and
// the down items of every job after it. Jobs may share one input span (widened once). Outputs
// must be disjoint from each other, from every input and from every weight. Throws
// std::invalid_argument before writing any output if a job is invalid.
void canonical_experts_avx2(std::span<const CanonicalExpertJob> jobs, std::size_t tokens_t,
                            float swiglu_limit, const CanonicalExpertOptions& options);

// Lane prefetch (INFERNIX_DEEPSEEK_LANE_PREFETCH): reads every cache line of the experts'
// gate/up/down rows with the persistent team, split into the same items as the ggml compute
// rounds (and, with set_canonical_team_affinity, claimed on the same L3 domains), so a later
// canonical_experts_avx2 / canonical_expert_avx2 of these experts finds its rows in the caches
// of the CCD that computes them. Writes nothing; stops between items once *stop is true. All
// experts must share one shape (else nothing is read). Returns the bytes read.
struct CanonicalExpertWeights {
    Weight gate, up, down;
};
std::uint64_t canonical_experts_prefetch(std::span<const CanonicalExpertWeights> experts,
                                         unsigned workers, const std::atomic<bool>* stop);

// One expert with canonical_cpu_default_kernel() and canonical_cpu_default_batch_reuse().
void canonical_expert_avx2(const Weight& gate, const Weight& up, const Weight& down,
                           std::span<const std::uint16_t> input_tk,
                           std::span<float> output_tn, std::size_t tokens_t,
                           float swiglu_limit, unsigned workers = 1, bool fast_blocks = false);

} // namespace infernix::models::deepseek_v41::cpu
