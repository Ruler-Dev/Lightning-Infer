#pragma once

#include "models/deepseek_v41/model.h"

#include <functional>
#include <memory>

namespace infernix::models::deepseek_v41 {

struct LayerTrace {
    std::uint32_t position, segment, layer;
    std::span<const float> residual;
};

class Program {
public:
    using Trace = std::function<void(const LayerTrace&)>;
    Program(const Model& model, DeviceContext& device, std::uint32_t context, Trace trace = {});
    ~Program();
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;
    void reset();
    std::vector<float> step(std::int32_t token);
    std::vector<float> prefill(std::span<const std::int32_t> tokens);
    std::uint32_t position() const noexcept;
    std::uint64_t expert_read_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::deepseek_v41
