#include "core/decode_graph.h"
#include "infernix/ops/prefix_topk.h"
#include "infernix/ops/weighted_relu_scores.h"
#include "ops/op_tester.h"

#include <array>
#include <bit>

using namespace infernix;
using namespace infernix::test;

namespace {

double worst_ratio = 0;
int cases          = 0;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("weighted ReLU scores accepted malformed metadata");
}

template <class Callback>
void graph_replay(Callback callback) {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "create index graph stream");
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
    cuda_check(cudaStreamDestroy(stream), "destroy index graph stream");
}

void evaluate(int width, int heads, int tokens, int rows, bool masked, int mode, float scale) {
    constexpr int batches = 3, block_size = 8;
    const int query_pitch = width * heads + 7, weight_pitch = heads + 5;
    const int key_pitch = width * rows + 9, output_pitch = rows + 11;
    const int words      = ((rows + block_size - 1) / block_size + 31) / 32;
    const int mask_pitch = words + 3, keep = std::min(rows + 3, 512);
    std::vector<float> query(std::size_t(query_pitch) * tokens),
        weights(std::size_t(weight_pitch) * tokens);
    std::vector<float> keys(std::size_t(key_pitch) * batches);
    fill_uniform(query, 181 + width, -1.0f, 1.0f);
    fill_uniform(weights, 393 + heads, -1.0f, 1.0f);
    fill_uniform(keys, 714 + rows, -1.0f, 1.0f);
    std::vector<std::int32_t> counts(tokens), sequences(tokens);
    std::vector<std::uint32_t> mask(std::size_t(mask_pitch) * tokens, 0xa5a5a5a5u);
    const std::array<int, 7> visible{
        rows, 0, 1, rows / 2, rows - 1, std::min(rows, 255), std::min(rows, 257)};
    for (int token = 0; token < tokens; ++token) {
        counts[token]    = visible[token % visible.size()];
        sequences[token] = token % batches;
        for (int word = 0; word < words; ++word) {
            mask[std::size_t(token) * mask_pitch + word] = token % 3 == 0   ? 0xffffffffu
                                                           : token % 3 == 1 ? 0u
                                                                            : 0x5a5a5a5au;
        }
        for (int head = 0; head < heads; ++head) {
            if (mode == 1) {
                weights[std::size_t(token) * weight_pitch + head] = head % 2 ? -1.0f : 1.0f;
            }
            if (mode == 4) {
                weights[std::size_t(token) * weight_pitch + head] =
                    std::numeric_limits<float>::denorm_min() * float(head + 1);
            }
            if (mode == 5) { weights[std::size_t(token) * weight_pitch + head] = 1.0f; }
            for (int feature = 0; feature < width; ++feature) {
                float& value = query[std::size_t(token) * query_pitch + head * width + feature];
                if (mode == 1) { value = feature % 2 ? -1.0f : 1.0f; }
                if (mode == 2) { value = 0.0f; }
                if (mode == 3) { value = std::ldexp(value, head % 2 ? -20 : 20); }
                if (mode == 4) { value = 1.0f; }
                if (mode == 5) { value = std::ldexp(1.0f, 120); }
            }
        }
    }
    if (mode == 1 || mode == 4) {
        for (int batch = 0; batch < batches; ++batch) {
            for (int row = 0; row < rows; ++row) {
                for (int feature = 0; feature < width; ++feature) {
                    keys[std::size_t(batch) * key_pitch + row * width + feature] =
                        mode == 4              ? 0.5f
                        : feature == width - 1 ? (row % 3 == 0   ? 1.0078125f
                                                  : row % 3 == 1 ? 0.99609375f
                                                                 : 1.0f)
                                               : 1.0f;
                }
            }
        }
    }
    round_to_bf16(query);
    if (mode == 5) { std::fill(keys.begin(), keys.end(), std::ldexp(1.0f, 120)); }
    round_to_bf16(keys);
    std::vector<float> initial(std::size_t(output_pitch) * tokens, -123456.75f);
    std::vector<double> expected(initial.begin(), initial.end()), criterion(initial.size(), 0.0);
    for (int token = 0; token < tokens; ++token) {
        for (int row = 0; row < counts[token]; ++row) {
            const auto output_index = std::size_t(token) * output_pitch + row;
            const int block         = row / block_size;
            if (masked &&
                ((mask[std::size_t(token) * mask_pitch + block / 32] >> (block % 32)) & 1u) == 0) {
                expected[output_index] = -INFINITY;
                continue;
            }
            double sum = 0, magnitude = 0;
            for (int head = 0; head < heads; ++head) {
                double dot = 0, dot_magnitude = 0;
                for (int feature = 0; feature < width; ++feature) {
                    const double product =
                        double(query[std::size_t(token) * query_pitch + head * width + feature]) *
                        keys[std::size_t(sequences[token]) * key_pitch + row * width + feature];
                    dot += product;
                    dot_magnitude += std::abs(product);
                }
                const float scaled_weight =
                    weights[std::size_t(token) * weight_pitch + head] * scale;
                sum += std::max(dot, 0.0) * scaled_weight;
                magnitude += std::abs(double(scaled_weight)) * dot_magnitude;
            }
            expected[output_index] = sum;
            criterion[output_index] =
                std::abs(sum) * std::ldexp(1.0, -24) + std::ldexp(1.0, -150) + 2e-12 * magnitude;
        }
    }
    auto device_query = to_device_bf16(query), device_weights = to_device(weights),
         device_keys   = to_device_bf16(keys);
    auto device_counts = to_device(counts), device_sequences = to_device(sequences),
         device_mask    = to_device(mask);
    auto original_query = from_device<std::uint16_t>(device_query, query.size());
    auto original_keys  = from_device<std::uint16_t>(device_keys, keys.size());
    auto device_initial = to_device(initial);
    GuardedDeviceBuffer device_output(initial.size() * 4),
        device_selected(std::size_t(keep) * tokens * 4);
    device_output.copy_from_host(initial.data(), initial.size() * 4);
    Tensor input(device_query.p, DType::BF16, {width, heads, tokens});
    input.nb[2] = query_pitch * 2;
    Tensor weight(device_weights.p, DType::FP32, {heads, tokens});
    weight.nb[1] = weight_pitch * 4;
    Tensor bank(device_keys.p, DType::BF16, {width, rows, batches});
    bank.nb[2] = key_pitch * 2;
    Tensor count(device_counts.p, DType::I32, {tokens}),
        sequence(device_sequences.p, DType::I32, {tokens});
    Tensor candidates(device_mask.p, DType::I32, {words, tokens});
    candidates.nb[1] = mask_pitch * 4;
    Tensor output(device_output.data(), DType::FP32, {rows, tokens});
    output.nb[1] = output_pitch * 4;
    Tensor selected(device_selected.data(), DType::I32, {keep, tokens});
    const auto launch = [&](cudaStream_t stream) {
        ops::weighted_relu_scores(input, weight, bank, count, sequence, scale,
                                  masked ? &candidates : nullptr, block_size, output, stream);
        ops::prefix_topk(output, count, selected, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    std::vector<float> actual(initial.size());
    device_output.copy_to_host(actual.data(), actual.size() * 4);
    const auto first_result = actual;
    std::vector<std::int32_t> actual_selected(std::size_t(keep) * tokens);
    device_selected.copy_to_host(actual_selected.data(), actual_selected.size() * 4);
    for (std::size_t index = 0; index < actual.size(); ++index) {
        if (criterion[index] > 0.0 && std::isinf(static_cast<float>(expected[index]))) {
            require(actual[index] == static_cast<float>(expected[index]),
                    "index score FP32 storage overflow has incorrect sign or classification");
        } else if (criterion[index] == 0.0) {
            require(double(actual[index]) == expected[index],
                    "index score changed excluded/unwritten row or padding");
        } else {
            const double ratio =
                std::abs(double(actual[index]) - expected[index]) / criterion[index];
            if (!std::isfinite(ratio) || ratio > 1.0) {
                std::fprintf(
                    stderr,
                    "index score idx=%zu actual=%.12g ideal=%.12g bound=%.12g ratio=%.12g\n", index,
                    double(actual[index]), expected[index], criterion[index], ratio);
                throw std::runtime_error("index score exceeds declared FP64 error criterion");
            }
            worst_ratio = std::max(worst_ratio, ratio);
        }
    }
    for (int token = 0; token < tokens; ++token) {
        std::vector<std::int32_t> order;
        const auto* row = actual.data() + std::size_t(token) * output_pitch;
        for (int index = 0; index < counts[token]; ++index) {
            if (row[index] != -INFINITY) { order.push_back(index); }
        }
        std::sort(order.begin(), order.end(), [&](int left, int right) {
            return row[left] == row[right] ? left < right : row[left] > row[right];
        });
        if (order.size() > std::size_t(keep)) { order.resize(keep); }
        std::sort(order.begin(), order.end());
        order.resize(keep, -1);
        require(std::equal(order.begin(), order.end(),
                           actual_selected.begin() + std::size_t(token) * keep),
                "native score/selection composition differs from exact sort of represented scores");
    }
    graph_replay([&](cudaStream_t stream) {
        cuda_check(cudaMemcpyAsync(output.data, device_initial.p, initial.size() * 4,
                                   cudaMemcpyDeviceToDevice, stream),
                   "reset graph index scores");
        cuda_check(cudaMemsetAsync(selected.data, 0x7f, actual_selected.size() * 4, stream),
                   "poison graph selection");
        launch(stream);
    });
    device_output.copy_to_host(actual.data(), actual.size() * 4);
    require(std::memcmp(actual.data(), first_result.data(), actual.size() * 4) == 0,
            "score/selection graph changed score words");
    std::vector<std::int32_t> graph_selected(actual_selected.size());
    device_selected.copy_to_host(graph_selected.data(), graph_selected.size() * 4);
    require(graph_selected == actual_selected, "score/selection graph changed selected IDs");
    for (int token : {0, tokens / 2, tokens - 1}) {
        auto input_column = input.slice(2, token, 1), weight_column = weight.slice(1, token, 1);
        auto count_column = count.slice(0, token, 1), sequence_column = sequence.slice(0, token, 1);
        auto candidate_column = candidates.slice(1, token, 1);
        std::vector<float> single_initial(rows, initial[0]);
        auto device_single = to_device(single_initial);
        Tensor single(device_single.p, DType::FP32, {rows, 1});
        ops::weighted_relu_scores(input_column, weight_column, bank, count_column, sequence_column,
                                  scale, masked ? &candidate_column : nullptr, block_size, single,
                                  nullptr);
        const auto values = from_device<float>(device_single, rows);
        require(std::memcmp(values.data(), first_result.data() + std::size_t(token) * output_pitch,
                            std::size_t(rows) * 4) == 0,
                "index scores batch differs from one-column execution");
        device_single.copy_from_host(single_initial.data(), single_initial.size() * 4);
        const auto bounded = [&](cudaStream_t stream) {
            ops::weighted_relu_scores(input_column, weight_column, bank, count_column,
                sequence_column, scale, masked ? &candidate_column : nullptr, block_size,
                single, stream, counts[token]);
        };
        bounded(nullptr);
        const auto bounded_values = from_device<float>(device_single, rows);
        require(std::memcmp(bounded_values.data(), values.data(), std::size_t(rows) * 4) == 0,
                "bounded visible-prefix scheduling changed score or suffix words");
        graph_replay(bounded);
        require(from_device<float>(device_single, rows) == bounded_values,
                "bounded visible-prefix graph changed scores");
    }
    require(from_device<std::uint16_t>(device_query, query.size()) == original_query &&
                from_device<std::uint16_t>(device_keys, keys.size()) == original_keys &&
                from_device<float>(device_weights, weights.size()) == weights &&
                from_device<std::int32_t>(device_counts, counts.size()) == counts &&
                from_device<std::int32_t>(device_sequences, sequences.size()) == sequences &&
                from_device<std::uint32_t>(device_mask, mask.size()) == mask,
            "index scores changed read-only operands");
    require(device_output.verify_guards("index scores") == 0 &&
                device_selected.verify_guards("index selection") == 0,
            "index score/selection composition corrupted guards");
    auto malformed = input;
    malformed.nb[1] += 2;
    rejects([&] {
        ops::weighted_relu_scores(malformed, weight, bank, count, sequence, scale, nullptr,
                                  block_size, output, nullptr);
    });
    malformed       = weight;
    malformed.dtype = DType::BF16;
    rejects([&] {
        ops::weighted_relu_scores(input, malformed, bank, count, sequence, scale, nullptr,
                                  block_size, output, nullptr);
    });
    malformed = candidates;
    malformed.ne[0] += 1;
    rejects([&] {
        ops::weighted_relu_scores(input, weight, bank, count, sequence, scale, &malformed,
                                  block_size, output, nullptr);
    });
    rejects([&] {
        ops::weighted_relu_scores(input, weight, bank, count, sequence, NAN, nullptr, block_size,
                                  output, nullptr);
    });
    rejects([&] {
        ops::weighted_relu_scores(input, weight, bank, count, sequence, scale, nullptr, 0, output,
                                  nullptr);
    });
    for (const int bound : {-2, rows + 1}) {
        rejects([&] {
            ops::weighted_relu_scores(input, weight, bank, count, sequence, scale, nullptr,
                                      block_size, output, nullptr, bound);
        });
    }
    ++cases;
    std::printf("weighted ReLU scores D=%d H=%d T=%d C=%d mask=%d mode=%d scale=%g: PASS\n", width,
                heads, tokens, rows, int(masked), mode, double(scale));
}

}

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        const auto* device = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        cuda_check(cudaSetDevice(device ? std::stoi(device) : 0), "select CUDA device");
        evaluate(1, 1, 1, 1, false, 0, 1.0f);
        evaluate(33, 3, 17, 41, true, 0, 0.375f);
        evaluate(128, 32, 9, 257, false, 0, 0.015625f);
        evaluate(128, 32, 2, 2048, true, 0, 0.015625f);
        evaluate(1, 1, 65537, 1, true, 0, 1.0f);
        evaluate(1, 1, 16385, 17, false, 0, 1.0f);
        evaluate(128, 32, 17, 41, false, 1, 1.5f);
        evaluate(127, 31, 17, 41, true, 1, 1.5f);
        evaluate(128, 32, 17, 41, true, 2, -0.25f);
        evaluate(128, 32, 17, 41, false, 3, -0.25f);
        evaluate(128, 32, 9, 41, true, 4, 1.0f);
        evaluate(33, 3, 17, 41, false, 0, 0.0f);
        evaluate(128, 32, 9, 41, false, 5, 1.0f);
        evaluate(33, 3, 9, 41, true, 5, -1.0f);
        std::printf(
            "Weighted ReLU score qualification: PASS; %d cases; worst FP64 criterion ratio=%.9g\n",
            cases, worst_ratio);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
