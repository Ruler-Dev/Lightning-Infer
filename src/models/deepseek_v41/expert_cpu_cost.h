#pragma once

#include "models/deepseek_v41/gguf_storage.h"

namespace infernix::models::deepseek_v41 {

// CPU time of one routed expert at T=1 on the ggml CPU lane (CPU_GGML=1, 11 workers, cold
// 1.1 GB pool, test_cpu_ggml_expert --bench, mean of two runs, +-10%), per 2304x5120 matrix by
// stored format: the costs rank_experts_by_cpu_cost (expert_initial_state.h) weighs routing
// counts with. Formats without a measurement cost their bytes at 30 GB/s.
inline double expert_matrix_cpu_seconds(const StoredMatrix& matrix) {
    switch (matrix.format) {
    case QType::GGUF_IQ1_M: return 95e-6;  // 0.286 ms per IQ1_M expert
    case QType::GGUF_IQ2_XXS: return 98e-6;  // 0.293 ms per IQ2_XXS expert
    case QType::GGUF_IQ2_XS: return 126e-6; // 0.377 ms per IQ2_XS expert
    default: return double(matrix.bytes) / 30e9;
    }
}

inline double expert_cpu_seconds(const StoredExpert& expert) {
    return expert_matrix_cpu_seconds(expert.gate) + expert_matrix_cpu_seconds(expert.up) +
           expert_matrix_cpu_seconds(expert.down);
}

} // namespace infernix::models::deepseek_v41
