#include "core/decode_graph.h"
#include "infernix/ops/sparse_mqa.h"
#include "ops/op_tester.h"

#include <array>

using namespace infernix;
using namespace infernix::test;

namespace {

double worst_ratio = 0;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("sparse MQA accepted malformed metadata");
}

template <class Callback>
void graph_replay(Callback callback) {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "create MQA graph stream");
    try {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        definition.capture(stream, [&] { callback(stream); });
        executable.instantiate(definition);
        for (int repeat = 0; repeat < 3; ++repeat) { executable.launch(stream); }
        cuda_synchronize(stream);
    } catch (...) {
        (void)cudaStreamDestroy(stream);
        throw;
    }
    cuda_check(cudaStreamDestroy(stream), "destroy MQA graph stream");
}

void attention(int width, int heads, int tokens, int ring, int window_size, int compressed_rows,
               int selected_count, float sink) {
    constexpr int sequences = 3;
    const int query_pitch = width * heads + 7, output_pitch = width * heads + 11;
    const int window_pitch = width * ring + 9, compressed_pitch = width * compressed_rows + 13;
    std::vector<float> query(static_cast<std::size_t>(query_pitch) * tokens);
    std::vector<float> window(static_cast<std::size_t>(window_pitch) * sequences);
    std::vector<float> compressed(static_cast<std::size_t>(compressed_pitch) * sequences);
    std::vector<float> sinks(heads, sink);
    fill_uniform(query, 512 + heads, -1, 1);
    fill_uniform(window, 822 + tokens, -2, 2);
    fill_uniform(compressed, 621 + width, -2, 2);
    round_to_bf16(query);
    round_to_bf16(window);
    round_to_bf16(compressed);
    std::vector<std::int32_t> positions(tokens), sequence_ids(tokens);
    const std::array<int, 7> samples{0,    window_size - 1, window_size, ring - 1,
                                     ring, 65536,           1048575};
    for (int token = 0; token < tokens; ++token) {
        positions[token]    = samples[token % samples.size()];
        sequence_ids[token] = token % sequences;
    }
    std::vector<std::int32_t> selected(static_cast<std::size_t>(selected_count) * tokens);
    for (int token = 0; token < tokens; ++token) {
        for (int index = 0; index < selected_count; ++index) {
            selected[static_cast<std::size_t>(token) * selected_count + index] =
                index % 3 == 0 ? -1 : (index * 17 + token) % compressed_rows;
        }
    }
    auto device_query = to_device_bf16(query), device_window = to_device_bf16(window);
    auto device_compressed = to_device_bf16(compressed), device_sinks = to_device(sinks);
    auto device_positions = to_device(positions), device_sequences = to_device(sequence_ids);
    DeviceBuffer device_selected;
    if (!selected.empty()) { device_selected = to_device(selected); }
    GuardedDeviceBuffer device_out(static_cast<std::size_t>(output_pitch) * tokens * 2);
    Tensor input(device_query.p, DType::BF16, {width, heads, tokens});
    input.nb[2] = query_pitch * 2;
    Tensor window_bank(device_window.p, DType::BF16, {width, ring, sequences});
    window_bank.nb[2] = window_pitch * 2;
    Tensor compressed_bank(device_compressed.p, DType::BF16, {width, compressed_rows, sequences});
    compressed_bank.nb[2] = compressed_pitch * 2;
    Tensor list;
    if (selected_count) { list = Tensor(device_selected.p, DType::I32, {selected_count, tokens}); }
    Tensor pos(device_positions.p, DType::I32, {tokens});
    Tensor seq(device_sequences.p, DType::I32, {tokens});
    Tensor sink_values(device_sinks.p, DType::FP32, {heads});
    Tensor output(device_out.data(), DType::BF16, {width, heads, tokens});
    output.nb[2]      = output_pitch * 2;
    const float scale = 1.0F / std::sqrt(float(width));
    const auto launch = [&](cudaStream_t stream) {
        ops::sparse_mqa(input, window_bank, pos, seq, sink_values, window_size,
                        selected_count ? &compressed_bank : nullptr,
                        selected_count ? &list : nullptr, scale, output, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    std::vector<std::uint16_t> actual(static_cast<std::size_t>(output_pitch) * tokens);
    device_out.copy_to_host(actual.data(), actual.size() * 2);
    for (int token = 0; token < tokens; ++token) {
        std::vector<const float*> keys;
        for (int position = std::max(0, positions[token] - window_size + 1);
             position <= positions[token]; ++position) {
            keys.push_back(window.data() +
                           static_cast<std::size_t>(sequence_ids[token]) * window_pitch +
                           position % ring * width);
        }
        for (int index = 0; index < selected_count; ++index) {
            const int row = selected[static_cast<std::size_t>(token) * selected_count + index];
            if (row >= 0) {
                keys.push_back(compressed.data() +
                               static_cast<std::size_t>(sequence_ids[token]) * compressed_pitch +
                               row * width);
            }
        }
        std::vector<double> scores(keys.size());
        for (int head = 0; head < heads; ++head) {
            double maximum = sinks[head];
            for (std::size_t row = 0; row < keys.size(); ++row) {
                double dot = 0;
                for (int feature = 0; feature < width; ++feature) {
                    dot += double(query[static_cast<std::size_t>(token) * query_pitch +
                                        head * width + feature]) *
                           keys[row][feature];
                }
                scores[row] = dot * scale;
                maximum     = std::max(maximum, scores[row]);
            }
            double denominator = std::exp(double(sinks[head]) - maximum);
            std::vector<double> numerator(width, 0);
            for (std::size_t row = 0; row < keys.size(); ++row) {
                const double mass = std::exp(scores[row] - maximum);
                denominator += mass;
                for (int feature = 0; feature < width; ++feature) {
                    numerator[feature] += mass * keys[row][feature];
                }
            }
            for (int feature = 0; feature < width; ++feature) {
                const double expected = numerator[feature] / denominator;
                const auto index =
                    static_cast<std::size_t>(token) * output_pitch + head * width + feature;
                const double ratio = std::abs(bf16_to_f32(actual[index]) - expected) /
                                     (2e-6 + std::abs(expected) / 256);
                worst_ratio        = std::max(worst_ratio, ratio);
                if (!(ratio <= 1)) {
                    std::fprintf(stderr,
                                 "MQA D=%d H=%d T=%d token=%d head=%d d=%d got=%.12g "
                                 "expected=%.12g ratio=%.12g\n",
                                 width, heads, tokens, token, head, feature,
                                 bf16_to_f32(actual[index]), expected, ratio);
                    throw std::runtime_error(
                        "sparse MQA differs from independently materialized FP64 softmax");
                }
            }
        }
        for (int feature = width * heads; feature < output_pitch; ++feature) {
            require(actual[static_cast<std::size_t>(token) * output_pitch + feature] == 0xa5a5,
                    "sparse MQA overwrote output padding");
        }
    }
    graph_replay(launch);
    std::vector<std::uint16_t> replay(actual.size());
    device_out.copy_to_host(replay.data(), replay.size() * 2);
    require(replay == actual, "sparse MQA graph changed output");
    for (int token : std::array<int, 3>{0, tokens / 2, tokens - 1}) {
        auto input_column = input.slice(2, token, 1), output_column = output.slice(2, token, 1);
        auto position = pos.slice(0, token, 1), sequence = seq.slice(0, token, 1);
        auto selection = selected_count ? list.slice(1, token, 1) : Tensor{};
        ops::sparse_mqa(input_column, window_bank, position, sequence, sink_values, window_size,
                        selected_count ? &compressed_bank : nullptr,
                        selected_count ? &selection : nullptr, scale, output_column, nullptr);
        cuda_synchronize();
    }
    device_out.copy_to_host(replay.data(), replay.size() * 2);
    require(replay == actual, "sparse MQA batch/column mismatch");
    const auto unchanged = [](const DeviceBuffer& device, const std::vector<float>& host) {
        const auto actual = from_device_bf16(device, host.size());
        return std::equal(actual.begin(), actual.end(), host.begin());
    };
    require(unchanged(device_query, query) && unchanged(device_window, window) &&
                unchanged(device_compressed, compressed),
            "sparse MQA changed query or cache");
    require(from_device<float>(device_sinks, sinks.size()) == sinks &&
                from_device<std::int32_t>(device_positions, positions.size()) == positions &&
                from_device<std::int32_t>(device_sequences, sequence_ids.size()) == sequence_ids,
            "sparse MQA changed read-only coefficients");
    if (selected_count) {
        require(from_device<std::int32_t>(device_selected, selected.size()) == selected,
                "sparse MQA changed row list");
    }
    require(device_out.verify_guards("sparse MQA") == 0, "sparse MQA corrupted output guards");
    rejects([&] {
        ops::sparse_mqa(input, window_bank, pos, seq, sink_values, ring + 1, nullptr, nullptr,
                        scale, output, nullptr);
    });
    rejects([&] {
        ops::sparse_mqa(input, window_bank, pos, seq, sink_values, window_size, &compressed_bank,
                        nullptr, scale, output, nullptr);
    });
    rejects([&] {
        ops::sparse_mqa(input, window_bank, pos, seq, sink_values, window_size, nullptr, nullptr,
                        std::numeric_limits<float>::infinity(), output, nullptr);
    });
    auto malformed = output;
    malformed.nb[1] += 2;
    rejects([&] {
        ops::sparse_mqa(input, window_bank, pos, seq, sink_values, window_size, nullptr, nullptr,
                        scale, malformed, nullptr);
    });
    std::printf("sparse MQA D=%d H=%d T=%d ring=%d window=%d selected=%d sink=%g: PASS\n", width,
                heads, tokens, ring, window_size, selected_count, sink);
}

void ring_write(int width, int tokens, int ring, int batches) {
    const int row_pitch = width + 7, bank_pitch = width * ring + 11;
    std::vector<std::uint16_t> rows(static_cast<std::size_t>(row_pitch) * tokens);
    std::vector<std::uint16_t> initial(static_cast<std::size_t>(bank_pitch) * batches, 0xa5a5);
    for (std::size_t index = 0; index < rows.size(); ++index) {
        rows[index] = static_cast<std::uint16_t>(index * 97);
    }
    std::vector<std::int32_t> positions(tokens), sequences(tokens);
    auto expected = initial;
    for (int token = 0; token < tokens; ++token) {
        positions[token] = token / batches + ring - 3;
        sequences[token] = token % batches;
        for (int feature = 0; feature < width; ++feature) {
            expected[static_cast<std::size_t>(sequences[token]) * bank_pitch +
                     positions[token] % ring * width + feature] =
                rows[static_cast<std::size_t>(token) * row_pitch + feature];
        }
    }
    auto device_rows = to_device(rows), device_pos = to_device(positions),
         device_seq     = to_device(sequences);
    auto device_initial = to_device(initial);
    GuardedDeviceBuffer device_bank(initial.size() * 2);
    device_bank.copy_from_host(initial.data(), initial.size() * 2);
    Tensor input(device_rows.p, DType::BF16, {width, tokens});
    input.nb[1] = row_pitch * 2;
    Tensor pos(device_pos.p, DType::I32, {tokens}), seq(device_seq.p, DType::I32, {tokens});
    Tensor bank(device_bank.data(), DType::BF16, {width, ring, batches});
    bank.nb[2]        = bank_pitch * 2;
    const auto launch = [&](cudaStream_t stream) {
        ops::mqa_ring_write(input, pos, seq, bank, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    std::vector<std::uint16_t> actual(initial.size());
    device_bank.copy_to_host(actual.data(), actual.size() * 2);
    require(actual == expected, "MQA ring write differs from exact logical row assignment");
    graph_replay([&](cudaStream_t stream) {
        cuda_check(cudaMemcpyAsync(bank.data, device_initial.p, initial.size() * 2,
                                   cudaMemcpyDeviceToDevice, stream),
                   "reset graph ring");
        launch(stream);
    });
    device_bank.copy_to_host(actual.data(), actual.size() * 2);
    require(actual == expected, "MQA ring write graph mismatch");
    require(from_device<std::uint16_t>(device_rows, rows.size()) == rows &&
                from_device<std::int32_t>(device_pos, positions.size()) == positions &&
                from_device<std::int32_t>(device_seq, sequences.size()) == sequences,
            "MQA ring write changed read-only input");
    require(device_bank.verify_guards("MQA ring write") == 0, "MQA ring write corrupted guards");
    auto malformed  = input;
    malformed.dtype = DType::FP32;
    rejects([&] { ops::mqa_ring_write(malformed, pos, seq, bank, nullptr); });
    std::printf("MQA ring write D=%d T=%d ring=%d sequences=%d: PASS\n", width, tokens, ring,
                batches);
}

}

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        const auto* selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        cuda_check(cudaSetDevice(selected ? std::stoi(selected) : 0), "select CUDA device");
        attention(1, 1, 1, 1, 1, 1, 0, 0);
        attention(33, 3, 17, 17, 7, 41, 23, 0);
        attention(512, 64, 1, 256, 128, 1, 0, 0);
        attention(512, 64, 9, 256, 128, 1, 0, 0);
        attention(512, 64, 2, 256, 128, 2048, 1024, 0);
        attention(128, 32, 17, 129, 128, 41, 512, -1000);
        attention(512, 3, 9, 256, 128, 41, 512, 1000);
        attention(1, 1, 65537, 1, 1, 1, 0, 0);
        attention(1, 4, 65537, 1, 1, 1, 0, 0);
        ring_write(1, 1, 4, 1);
        ring_write(33, 257, 257, 3);
        ring_write(512, 513, 1024, 3);
        ring_write(1, 65537, 65537, 1);
        ring_write(512, 16385, 16385, 1);
        std::printf("Sparse MQA qualification: PASS; worst FP64 criterion ratio=%.9g\n",
                    worst_ratio);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
