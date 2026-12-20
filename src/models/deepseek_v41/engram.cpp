#include "models/deepseek_v41/engram.h"

#include "models/deepseek_v41/gguf_storage.h"
#include "ops/gguf_decode_fast/gemv_v2.h"

#include "infernix/ops/embedding.h"
#include "infernix/ops/normalized_key_gate.h"
#include "infernix/ops/projection_fp32.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {
namespace {

void matrix(const Tensor& value, DType dtype, int features, int tokens) {
    if (value.data == nullptr || value.dtype != dtype || value.ne[0] != features ||
        value.ne[1] != tokens || value.ne[2] != 1 || value.ne[3] != 1 || !value.is_contiguous()) {
        throw std::invalid_argument("DeepSeek Engram: malformed activation matrix");
    }
}

}

EngramBlock::EngramBlock(Weight projection, Tensor gate, std::int32_t streams, float eps)
    : projection_(projection), gate_(gate), streams_(streams), hidden_(0), eps_(eps) {
    if (streams < 1 || streams > 4 || projection.k <= 0 || projection.k % 256 != 0 ||
        projection.n <= 0 || projection.n % (streams + 1) != 0 || !is_gguf(projection.qtype) ||
        projection.layout != QuantLayout::GgufBlocks || !std::isfinite(eps) || eps <= 0) {
        throw std::invalid_argument("DeepSeek Engram: invalid projection, streams or epsilon");
    }
    hidden_ = projection.n / (streams + 1);
    matrix(gate, DType::FP32, hidden_ * streams, 1);
}

void EngramBlock::execute(const Weight& packed_rows, const Tensor& row_ids, Tensor& residual,
                          Tensor& row_vectors, Tensor& keys_values, cudaStream_t stream, int gemv_v2_mode) const {
    const int tokens = residual.ne[1];
    matrix(residual, DType::FP32, streams_ * hidden_, tokens);
    project(packed_rows, row_ids, tokens, row_vectors, keys_values, stream, gemv_v2_mode);
    gate(keys_values, residual, stream);
}

void EngramBlock::gate(const Tensor& keys_values, Tensor& residual, cudaStream_t stream) const {
    const int tokens = residual.ne[1];
    matrix(residual, DType::FP32, streams_ * hidden_, tokens);
    matrix(keys_values, DType::FP32, projection_.n, tokens);
    ops::normalized_key_gate(keys_values, gate_, streams_, eps_, residual, stream);
}

void EngramBlock::project(const Weight& packed_rows, const Tensor& row_ids, int tokens,
                          Tensor& row_vectors, Tensor& keys_values, cudaStream_t stream,
                          int gemv_v2_mode) const {
    const auto count = std::int64_t(tokens) * rows_per_token();
    if (tokens <= 0 || count > std::numeric_limits<std::int32_t>::max() ||
        !EngramRowFormat::supported(packed_rows.qtype) || packed_rows.k != 256 ||
        packed_rows.n <= 0 ||
        packed_rows.layout != QuantLayout::GgufBlocks) {
        throw std::invalid_argument("DeepSeek Engram: invalid packed row table or token extent");
    }
    matrix(row_ids, DType::I32, static_cast<int>(count), 1);
    matrix(row_vectors, DType::BF16, projection_.k, tokens);
    matrix(keys_values, DType::FP32, projection_.n, tokens);
    Tensor gathered = row_vectors.reshape({256, static_cast<int>(count)});
    ops::embedding(row_ids, packed_rows, gathered, stream);
    if (gemv_v2_mode == 0 ||
        !ops::detail::try_gguf_gemv_v2(row_vectors, projection_, keys_values, stream,
                                       static_cast<ops::detail::GemvV2Mode>(gemv_v2_mode))) {
        ops::projection_fp32(row_vectors, projection_, keys_values, stream);
    }
}

}
