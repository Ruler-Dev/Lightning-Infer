#include "artifact/reader.h"
#include "core/decode_graph.h"
#include "core/weight_view.h"
#include "models/deepseek_v41/engram.h"
#include "models/deepseek_v41/engram_hash.h"
#include "models/deepseek_v41/engram_rows.h"
#include "ops/linear/gguf/blocks_cpu.h"
#include "ops/op_tester.h"

#include <array>
#include <numeric>

using namespace infernix;
using namespace infernix::models::deepseek_v41;
using namespace infernix::test;

namespace {

constexpr std::size_t kIq4NlRowBytes = 144;

double projection_ratio = 0, gate_ratio = 0;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

Weight weight_view(const WeightGeometry& geometry, const void* data) {
    const WeightParent parent{geometry, static_cast<const std::byte*>(data)};
    return native_weight({geometry.shape, {{&parent, 0, geometry.elements}}});
}

void qualify(const std::vector<std::byte>& projection_bytes, const WeightGeometry& geometry,
             const std::vector<float>& gate, int streams, int tokens,
             const std::vector<std::byte>& codes, const std::vector<std::int32_t>& ids,
             bool graph) {
    const int outputs = static_cast<int>(geometry.shape[0]);
    const int inputs  = static_cast<int>(geometry.shape[1]);
    const int hidden  = outputs / (streams + 1);
    const int columns = inputs / 256;
    require(ids.size() == static_cast<std::size_t>(columns) * tokens &&
                codes.size() % kIq4NlRowBytes == 0,
            "invalid qualification fixture");
    auto device_projection = to_device(projection_bytes), device_gate = to_device(gate);
    auto device_codes = to_device(codes), device_ids = to_device(ids);
    const auto projection = weight_view(geometry, device_projection.p);
    const auto row_geometry =
        weight_geometry(QType::GGUF_IQ4_NL, QuantLayout::GgufBlocks,
                        std::array<std::uint64_t, 2>{codes.size() / kIq4NlRowBytes, 256});
    const auto rows = weight_view(row_geometry, device_codes.p);
    std::vector<float> initial(static_cast<std::size_t>(streams) * hidden * tokens);
    fill_uniform(initial, 933 + inputs + tokens, -2, 2);
    auto device_initial = to_device(initial);
    GuardedDeviceBuffer device_residual(initial.size() * 4);
    GuardedDeviceBuffer device_vectors(static_cast<std::size_t>(inputs) * tokens * 2);
    GuardedDeviceBuffer device_kv(static_cast<std::size_t>(outputs) * tokens * 4);
    device_residual.copy_from_host(initial.data(), initial.size() * 4);
    Tensor gate_tensor(device_gate.p, DType::FP32, {streams * hidden});
    Tensor indices(device_ids.p, DType::I32, {static_cast<int>(ids.size())});
    Tensor residual(device_residual.data(), DType::FP32, {streams * hidden, tokens});
    Tensor vectors(device_vectors.data(), DType::BF16, {inputs, tokens});
    Tensor kv(device_kv.data(), DType::FP32, {outputs, tokens});
    const EngramBlock block(projection, gate_tensor, streams, 1e-20F);
    require(block.rows_per_token() == columns, "Engram block selected a different row count");
    const auto launch = [&](cudaStream_t stream) {
        block.execute(rows, indices, residual, vectors, kv, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    std::vector<std::uint16_t> actual_vectors(static_cast<std::size_t>(inputs) * tokens);
    std::vector<float> actual_kv(static_cast<std::size_t>(outputs) * tokens),
        actual(initial.size());
    device_vectors.copy_to_host(actual_vectors.data(), actual_vectors.size() * 2);
    device_kv.copy_to_host(actual_kv.data(), actual_kv.size() * 4);
    device_residual.copy_to_host(actual.data(), actual.size() * 4);
    std::vector<float> row(256), input(actual_vectors.size());
    for (std::size_t index = 0; index < ids.size(); ++index) {
        ops::gguf::decode_blocks(QType::GGUF_IQ4_NL,
                                 std::span<const std::byte>(codes).subspan(
                                     static_cast<std::size_t>(ids[index]) * kIq4NlRowBytes,
                                     kIq4NlRowBytes),
                                 row);
        for (std::size_t feature = 0; feature < row.size(); ++feature) {
            const auto output_index = index * 256 + feature;
            const auto expected     = f32_to_bf16(row[feature]);
            require(actual_vectors[output_index] == expected,
                    "Engram row decoding/order differs from qualified CPU codec");
            input[output_index] = bf16_to_f32(expected);
        }
    }
    const auto row_bytes = projection_bytes.size() / outputs;
    std::vector<float> decoded(inputs);
    for (int output = 0; output < outputs; ++output) {
        ops::gguf::decode_blocks(
            geometry.format,
            std::span<const std::byte>(projection_bytes)
                .subspan(static_cast<std::size_t>(output) * row_bytes, row_bytes),
            decoded);
        for (int token = 0; token < tokens; ++token) {
            double expected = 0, magnitude = 0;
            for (int feature = 0; feature < inputs; ++feature) {
                const double product = double(decoded[feature]) *
                                       input[static_cast<std::size_t>(token) * inputs + feature];
                expected += product;
                magnitude += std::abs(product);
            }
            const double error =
                std::abs(actual_kv[static_cast<std::size_t>(token) * outputs + output] - expected);
            const double limit =
                inputs * std::ldexp(1.0, -24) * magnitude + (inputs + 1) * std::ldexp(1.0, -150);
            const double ratio = limit == 0
                                     ? (error == 0 ? 0 : std::numeric_limits<double>::infinity())
                                     : error / limit;
            projection_ratio   = std::max(projection_ratio, ratio);
            require(ratio <= 1, "Engram projection differs from independently decoded FP64 dot");
        }
    }
    for (int token = 0; token < tokens; ++token) {
        for (int branch = 0; branch < streams; ++branch) {
            double dot = 0, hh = 0, kk = 0;
            for (int feature = 0; feature < hidden; ++feature) {
                const auto index =
                    static_cast<std::size_t>(token) * streams * hidden + branch * hidden + feature;
                const double old = initial[index];
                const double key =
                    bf16_to_f32(f32_to_bf16(actual_kv[static_cast<std::size_t>(token) * outputs +
                                                      branch * hidden + feature]));
                dot += old * gate[branch * hidden + feature] * key;
                hh += old * old;
                kk += key * key;
            }
            const double normalized = dot / std::sqrt(hh / hidden + double(1e-20F)) /
                                      std::sqrt(kk / hidden + double(1e-20F)) /
                                      std::sqrt(double(hidden));
            const double factor =
                1 / (1 + std::exp(-std::copysign(std::sqrt(std::max(std::abs(normalized), 1e-6)),
                                                 normalized)));
            for (int feature = 0; feature < hidden; ++feature) {
                const auto index =
                    static_cast<std::size_t>(token) * streams * hidden + branch * hidden + feature;
                const double value =
                    bf16_to_f32(f32_to_bf16(actual_kv[static_cast<std::size_t>(token) * outputs +
                                                      streams * hidden + feature]));
                const double expected = double(initial[index]) + factor * value;
                const double limit    = 3 * std::ldexp(1.0, -24) *
                                        (1 + std::abs(double(initial[index])) + std::abs(value));
                const double ratio    = std::abs(actual[index] - expected) / limit;
                gate_ratio            = std::max(gate_ratio, ratio);
                require(ratio <= 1, "Engram composed gate differs from FP64 public-input oracle");
            }
        }
    }
    for (int token : std::array<int, 3>{0, tokens / 2, tokens - 1}) {
        device_residual.copy_from_host(initial.data(), initial.size() * 4);
        auto column_ids = indices.slice(0, token * columns, columns);
        auto column_h   = residual.slice(1, token, 1);
        auto column_e   = vectors.slice(1, token, 1);
        auto column_kv  = kv.slice(1, token, 1);
        block.execute(rows, column_ids, column_h, column_e, column_kv, nullptr);
        cuda_synchronize();
        std::vector<float> column(static_cast<std::size_t>(streams) * hidden);
        device_residual.copy_to_host(column.data(), column.size() * 4, token * column.size() * 4);
        require(std::memcmp(column.data(), actual.data() + token * column.size(),
                            column.size() * 4) == 0,
                "Engram batch/column residual mismatch");
        // Batched prefill tiles (engram_prompt_tile): the batch (T = tokens, projection_fp32) is
        // bitwise the per-column GEMV v2 path (T = 1) that decode and per-column prefill run.
        {
            device_residual.copy_from_host(initial.data(), initial.size() * 4);
            block.execute(rows, column_ids, column_h, column_e, column_kv, nullptr, 1);
            cuda_synchronize();
            std::vector<float> fast(column.size());
            device_residual.copy_to_host(fast.data(), fast.size() * 4, token * fast.size() * 4);
            require(std::memcmp(fast.data(), actual.data() + token * fast.size(),
                                fast.size() * 4) == 0,
                    "Engram batch differs from the per-column GEMV v2 path");
        }
        // Split path (project early, gate later; ENGRAM_PROJECT_EARLY): bitwise execute()'s,
        // also with the GEMV v2 projection at T=1.
        for (const int mode : {0, 1}) {
            device_residual.copy_from_host(initial.data(), initial.size() * 4);
            block.execute(rows, column_ids, column_h, column_e, column_kv, nullptr, mode);
            cuda_synchronize();
            std::vector<float> whole(column.size()), split(column.size());
            device_residual.copy_to_host(whole.data(), whole.size() * 4, token * whole.size() * 4);
            device_residual.copy_from_host(initial.data(), initial.size() * 4);
            block.project(rows, column_ids, 1, column_e, column_kv, nullptr, mode);
            block.gate(column_kv, column_h, nullptr);
            cuda_synchronize();
            device_residual.copy_to_host(split.data(), split.size() * 4, token * split.size() * 4);
            require(std::memcmp(whole.data(), split.data(), whole.size() * 4) == 0,
                    "Engram project+gate differs from execute");
        }
    }
    if (graph) {
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                   "create Engram graph stream");
        try {
            DecodeGraphDefinition definition;
            DecodeGraphExecutable executable;
            definition.capture(stream, [&] {
                cuda_check(cudaMemcpyAsync(residual.data, device_initial.p, initial.size() * 4,
                                           cudaMemcpyDeviceToDevice, stream),
                           "reset Engram graph input");
                launch(stream);
            });
            executable.instantiate(definition);
            for (int repeat = 0; repeat < 3; ++repeat) { executable.launch(stream); }
            cuda_synchronize(stream);
        } catch (...) {
            (void)cudaStreamDestroy(stream);
            throw;
        }
        cuda_check(cudaStreamDestroy(stream), "destroy Engram graph stream");
        std::vector<float> replay(actual.size());
        device_residual.copy_to_host(replay.data(), replay.size() * 4);
        require(replay == actual, "Engram graph changed residual output");
    }
    require(device_residual.verify_guards("Engram residual") == 0 &&
                device_vectors.verify_guards("Engram row vectors") == 0 &&
                device_kv.verify_guards("Engram projected KV") == 0,
            "Engram block corrupted device guards");
    require(from_device<std::byte>(device_projection, projection_bytes.size()) ==
                    projection_bytes &&
                from_device<std::byte>(device_codes, codes.size()) == codes &&
                from_device<float>(device_gate, gate.size()) == gate &&
                from_device<std::int32_t>(device_ids, ids.size()) == ids,
            "Engram block changed a read-only operand");
    std::printf("Engram forward S=%d H=%d T=%d columns=%d format=%u graph=%d: PASS\n", streams,
                hidden, tokens, columns, unsigned(geometry.format), graph);
}

void synthetic(int streams, int hidden, int tokens, int columns) {
    const int inputs = columns * 256, outputs = (streams + 1) * hidden;
    const auto geometry =
        weight_geometry(QType::GGUF_Q8_0, QuantLayout::GgufBlocks,
                        std::array<std::uint64_t, 2>{static_cast<unsigned>(outputs),
                                                     static_cast<unsigned>(inputs)});
    std::vector<std::byte> projection(geometry.bytes);
    for (std::size_t offset = 0; offset < projection.size(); offset += 34) {
        const std::uint16_t scale = 0x2800;
        std::memcpy(projection.data() + offset, &scale, 2);
        for (std::size_t value = 2; value < 34; ++value) {
            projection[offset + value] = std::byte((offset * 7 + value * 13) % 256);
        }
    }
    std::vector<std::byte> rows(static_cast<std::size_t>(columns) * tokens * kIq4NlRowBytes);
    for (std::size_t offset = 0; offset < rows.size(); offset += 18) {
        const std::uint16_t scale = 0x3000;
        std::memcpy(rows.data() + offset, &scale, 2);
        for (std::size_t value = 2; value < 18; ++value) {
            rows[offset + value] = std::byte((offset * 31 + value * 11) % 256);
        }
    }
    std::vector<float> gate(static_cast<std::size_t>(streams) * hidden);
    fill_uniform(gate, 9123 + streams, -1, 1);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(columns) * tokens);
    for (std::size_t index = 0; index < ids.size(); ++index) {
        ids[index] = static_cast<std::int32_t>((index * 13 + 3) % ids.size());
    }
    qualify(projection, geometry, gate, streams, tokens, rows, ids, true);
}

void actual(const std::filesystem::path& artifact) {
    artifact::Reader reader(artifact);
    const auto& text    = reader.directory().component("text");
    const auto config   = parse_text_config(text.config);
    const auto bytes    = reader.read_object(text.resources.at("gguf_storage.json"));
    const auto resource = artifact::parse_json(
        std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()),
        "GGUF storage");
    const GgufStorage storage(resource, config);
    storage.validate_files();
    EngramRows service(storage, config.engram);
    const auto packed = reader.read_object(text.resources.at("engram_token_map"));
    std::vector<std::int32_t> map(config.vocab_size);
    require(packed.size() == map.size() * 4, "Engram token map size differs");
    std::memcpy(map.data(), packed.data(), packed.size());
    EngramHasher hasher(config.engram, std::move(map));
    constexpr int tokens = 3;
    const std::array<std::int32_t, tokens> token_ids{42, 257, 10042};
    EngramHasher::History history;
    std::vector<std::uint64_t> hashed(tokens * hasher.rows_per_token());
    hasher.rows(history, token_ids, hashed);
    const auto columns = config.engram.columns();
    EngramRows::Workspace workspace(tokens * columns);
    const auto object = [&](const std::string& parameter) {
        const auto& binding = reader.directory().bindings.at(parameter);
        require(binding.parts.size() == 1 && binding.parts[0].begin == 0,
                "actual Engram parameter is not a complete native tensor");
        return binding.parts[0].object;
    };
    for (std::size_t layer = 0; layer < config.engram.layers.size(); ++layer) {
        const auto prefix =
            "text/layers/" + std::to_string(config.engram.layers[layer]) + "/engram/";
        const auto projection_object = object(prefix + "projection");
        const auto projection        = reader.read_object(projection_object);
        const auto geometry          = reader.geometry(projection_object);
        const auto gate_bytes        = reader.read_object(object(prefix + "gate"));
        std::vector<float> gate(static_cast<std::size_t>(config.hc_mult) * config.hidden_size);
        require(gate_bytes.size() == gate.size() * 4, "actual Engram gate size differs");
        std::memcpy(gate.data(), gate_bytes.data(), gate_bytes.size());
        std::vector<std::uint64_t> rows(tokens * columns);
        for (int token = 0; token < tokens; ++token) {
            for (std::size_t column = 0; column < columns; ++column) {
                rows[token * columns + column] =
                    hashed[(token * config.engram.layers.size() + layer) * columns + column];
            }
        }
        std::vector<std::byte> codes(rows.size() * kIq4NlRowBytes);
        service.read(config.engram.layers[layer], rows, codes, workspace);
        std::vector<std::int32_t> ids(rows.size());
        std::iota(ids.begin(), ids.end(), 0);
        qualify(projection, geometry, gate, config.hc_mult, tokens, codes, ids, true);
        std::printf(
            "Actual Engram layer=%u native projection bytes=%zu, original table bytes=%zu: PASS\n",
            config.engram.layers[layer], projection.size(), codes.size());
    }
}

}

int main(int argc, char** argv) {
    try {
        if (cuda_unavailable()) { return 77; }
        const auto* selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        cuda_check(cudaSetDevice(selected ? std::stoi(selected) : 0), "select CUDA device");
        synthetic(1, 1, 1, 2);
        synthetic(2, 33, 17, 2);
        synthetic(3, 128, 9, 24);
        synthetic(4, 33, 257, 2);
        if (argc == 2) { actual(argv[1]); }
        std::printf("Engram forward qualification: PASS; worst criterion ratios projection=%.9g "
                    "gate=%.9g\n",
                    projection_ratio, gate_ratio);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
