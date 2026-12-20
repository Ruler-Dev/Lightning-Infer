// Diagnosis: one real routed expert, GPU (ops::projection_fp32) and CPU lane against FP64 over
// exactly decoded weights.   infernix_mistral5_expert_check <model.infernix> <block> <expert>
#include "core/arena.h"
#include "core/device.h"
#include "core/read_only_file.h"
#include "models/mistral5/cpu/expert.h"
#include "models/mistral5/kernels.h"
#include "models/mistral5/model.h"
#include "ops/linear/gguf/blocks_cpu.h"

#include <infernix/ops/projection_fp32.h>

#include <cmath>
#include <iostream>
#include <random>

using namespace infernix;
using namespace infernix::models::mistral5;

namespace {
double relative(const std::vector<float>& got, const std::vector<double>& want) {
    double error = 0, norm = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        error += (got[i] - want[i]) * (got[i] - want[i]);
        norm += want[i] * want[i];
    }
    return std::sqrt(error / norm);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 4) { return 77; }
    const artifact::Reader reader(argv[1]);
    const TextConfig config = parse_text_config(reader.directory().component("text").config);
    artifact::Binder binder(reader);
    const auto json = binder.host_object(binder.resource("text", "gguf_storage.json"));
    const GgufStorage storage(
        artifact::Json::parse(std::string(reinterpret_cast<const char*>(json.data()), json.size())), config);
    const StoredExpert stored = storage.expert(static_cast<std::uint32_t>(std::stoul(argv[2])),
                                               static_cast<std::uint32_t>(std::stoul(argv[3])));
    const ReadOnlyFile file(storage.file_path(0));
    const auto bytes = file.mapped_bytes();
    const std::size_t latent = config.moe.latent, width = config.moe.width;
    const auto up_bytes = bytes.subspan(stored.up.offset, stored.up.bytes);
    const auto down_bytes = bytes.subspan(stored.down.offset, stored.down.bytes);
    std::vector<float> up(width * latent), down(latent * width);
    ops::gguf::decode_blocks(stored.up.format, up_bytes, up);
    ops::gguf::decode_blocks(stored.down.format, down_bytes, down);

    for (const double scale : {1.0, 0.05}) {
        std::mt19937_64 rng(7);
        std::normal_distribution<float> normal(0.0F, static_cast<float>(scale));
        std::vector<float> x(latent);
        for (float& value : x) { value = normal(rng); }
        std::vector<double> hidden(width), out(latent);
        std::vector<float> hidden_exact(width);
        for (std::size_t r = 0; r < width; ++r) {
            double sum = 0;
            for (std::size_t c = 0; c < latent; ++c) { sum += static_cast<double>(up[r * latent + c]) * x[c]; }
            hidden[r] = sum;
        }
        std::vector<double> activated(width);
        for (std::size_t r = 0; r < width; ++r) {
            const double v  = config.moe.clamp_scale * std::tanh(hidden[r] / config.moe.clamp_scale);
            activated[r]    = v > 0 ? v * v : 0;
            hidden_exact[r] = static_cast<float>(activated[r]);
        }
        for (std::size_t r = 0; r < latent; ++r) {
            double sum = 0;
            for (std::size_t c = 0; c < width; ++c) { sum += static_cast<double>(down[r * width + c]) * activated[c]; }
            out[r] = sum;
        }

        DeviceContext context(0);
        const auto device_weight = [&](const StoredMatrix& matrix, std::span<const std::byte> data, DeviceBuffer& buffer,
                                       WeightParent& parent) {
            buffer = DeviceBuffer(data.size());
            buffer.copy_from_host(data.data(), data.size());
            const std::array shape{matrix.shape[0], matrix.shape[1]};
            parent.geometry = weight_geometry(matrix.format, QuantLayout::GgufBlocks, shape);
            parent.data     = static_cast<const std::byte*>(buffer.p);
            return native_weight(WeightView{{shape[0], shape[1]}, {{&parent, 0, shape[0] * shape[1]}}});
        };
        DeviceBuffer up_buffer, down_buffer, dx(latent * 4), dh(width * 4), dexact(width * 4), dout(latent * 4), dout2(latent * 4);
        WeightParent up_parent, down_parent;
        const Weight up_weight = device_weight(stored.up, up_bytes, up_buffer, up_parent);
        const Weight down_weight = device_weight(stored.down, down_bytes, down_buffer, down_parent);
        dx.copy_from_host(x.data(), latent * 4);
        dexact.copy_from_host(hidden_exact.data(), width * 4);
        const auto project = [&](const Weight& weight, DeviceBuffer& in, DeviceBuffer& result) {
            const Tensor input(in.p, DType::FP32, {weight.k, 1});
            Tensor output(result.p, DType::FP32, {weight.n, 1});
            ops::projection_fp32(input, weight, output, context.stream);
        };
        project(up_weight, dx, dh);
        std::vector<float> gpu_hidden(width), gpu_out(latent), gpu_down_only(latent), cpu_out(latent);
        CUDA_CHECK(cudaStreamSynchronize(context.stream));
        CUDA_CHECK(cudaMemcpy(gpu_hidden.data(), dh.p, width * 4, cudaMemcpyDeviceToHost));
        kernels::sqrelu(static_cast<float*>(dh.p), static_cast<int>(width), config.moe.clamp_scale, context.stream);
        project(down_weight, dh, dout);
        project(down_weight, dexact, dout2);
        CUDA_CHECK(cudaStreamSynchronize(context.stream));
        CUDA_CHECK(cudaMemcpy(gpu_out.data(), dout.p, latent * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_down_only.data(), dout2.p, latent * 4, cudaMemcpyDeviceToHost));

        cpu::ExpertLane lane(latent, width, config.moe.clamp_scale, 1);
        const cpu::ExpertView view{stored.up.format, stored.down.format, up_bytes.data(), down_bytes.data(), 1.0F};
        lane.run(std::span(&view, 1), x.data(), cpu_out.data(), 11);
        double biggest = 0;
        for (const double value : activated) { biggest = std::max(biggest, value); }
        std::cout << "input scale " << scale << ", largest activation " << biggest << ": relative L2 error  GPU up "
                  << relative(gpu_hidden, hidden) << "  GPU down (exact input) " << relative(gpu_down_only, out)
                  << "  GPU whole " << relative(gpu_out, out) << "  CPU lane whole " << relative(cpu_out, out) << '\n';
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
