#pragma once

#include "models/deepseek_v41/model.h"

#include <functional>
#include <memory>

namespace infernix::models::deepseek_v41 {

struct LayerTrace {
    std::uint32_t position, segment, layer;
    std::span<const float> residual;
};

struct SublayerTrace {
    std::uint32_t position, layer;
    bool attention;
    std::span<const float> before, input, output, pre, post, comb, after;
    std::span<const std::int32_t> routes;
    std::span<const float> route_weights;
};

class Program {
public:
    using Trace = std::function<void(const LayerTrace&)>;
    using Audit = std::function<void(const SublayerTrace&)>;
    Program(const Model& model, DeviceContext& device, std::uint32_t context, Trace trace = {},
            Audit audit = {});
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
