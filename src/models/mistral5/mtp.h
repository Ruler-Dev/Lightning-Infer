// Optional single-row MTP head. Model must be loaded with load_mtp=true.
// The head owns an independent FP32 KV history and resident expert stacks.
#pragma once

#include "models/mistral5/model.h"

namespace infernix::models::mistral5 {

class MtpHead {
public:
    // Zero keeps all draft experts resident. A smaller cache streams the
    // selected original GGUF bytes from a page-locked host stack.
    MtpHead(const Model& model, DeviceContext& device, std::uint32_t capacity, unsigned expert_slots = 0);
    std::uint64_t uploads() const noexcept;
    std::uint64_t pinned_bytes() const noexcept;
    ~MtpHead();
    void reset();
    // Only the proposal chain is restricted. Target verification always uses all logits.
    void set_chain_threshold(float threshold);
    void set_nano_fp4(int terms);
    void set_draft_vocab(std::span<const int> ids);
    // Given h(t) and the committed target token t+1, predict t+2.
    std::int32_t predict(std::span<const float> hidden, std::int32_t token,
                         std::vector<float>* logits = nullptr, float* margin = nullptr);
    // Speculate from the normalized head state. Only the known token enters
    // permanent history. Replay each accepted draft with the real target state.
    std::vector<std::int32_t> predict_chain(std::span<const float> hidden, std::int32_t token, std::size_t count);
    // After accepting a draft, append (hidden of first verified row, draft)
    // to the private cache without computing attention readout or logits.
    void advance(std::span<const float> hidden, std::int32_t token);
    const std::vector<std::uint32_t>& routed() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::mistral5
