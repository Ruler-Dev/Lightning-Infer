#include "artifact/reader.h"
#include "core/decode_graph.h"
#include "core/weight_view.h"
#include "infernix/ops/latent_compress.h"
#include "models/deepseek_v41/compressor.h"
#include "models/deepseek_v41/config.h"
#include "ops/op_tester.h"

#include <array>
#include <numeric>

using namespace infernix;
using namespace infernix::models::deepseek_v41;
using namespace infernix::test;

namespace {

double worst_pool_ratio = 0, worst_projection_ratio = 0;
int cases = 0;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("compressor accepted malformed metadata");
}

template <class Callback>
void replay(Callback callback) {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "compress graph stream");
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
    cuda_check(cudaStreamDestroy(stream), "destroy compress graph stream");
}

void check_pool(const std::vector<float>& values, const std::vector<float>& logits,
                const std::vector<float>& norm, const std::vector<std::int32_t>& positions,
                const std::vector<std::int32_t>& sequences, const std::vector<float>& old_values,
                const std::vector<float>& old_logits, int ratio, int value_pitch, int logit_pitch,
                int bank_pitch, int ring, float eps, const std::vector<std::uint16_t>& actual,
                int output_pitch, std::uint16_t sentinel) {
    const int width = static_cast<int>(norm.size()), tokens = static_cast<int>(positions.size());
    std::vector<float> pooled(width);
    for (int token = 0; token < tokens; ++token) {
        const bool complete = ratio == 1 || positions[token] % 2 == 1;
        double squares      = 0;
        for (int feature = 0; feature < width; ++feature) {
            double value = values[std::size_t(token) * value_pitch + feature];
            if (ratio == 2 && complete) {
                const bool adjacent  = token > 0 && positions[token - 1] == positions[token] - 1 &&
                                       sequences[token - 1] == sequences[token];
                const auto old_index = std::size_t(sequences[token]) * bank_pitch +
                                       std::size_t((positions[token] - 1) % ring) * width + feature;
                const double previous = adjacent
                                            ? values[std::size_t(token - 1) * value_pitch + feature]
                                            : old_values[old_index];
                const double left     = adjacent
                                            ? logits[std::size_t(token - 1) * logit_pitch + feature]
                                            : old_logits[old_index];
                const double right    = logits[std::size_t(token) * logit_pitch + feature];
                const double difference = right - left;
                const double left_mass  = difference > 0
                                              ? std::exp(-difference) / (1 + std::exp(-difference))
                                              : 1 / (1 + std::exp(difference));
                value                   = previous * left_mass + value * (1 - left_mass);
            }
            pooled[feature] = complete ? bf16_to_f32(f32_to_bf16(static_cast<float>(value))) : 0.0f;
            squares += double(pooled[feature]) * pooled[feature];
        }
        for (int feature = 0; feature < output_pitch; ++feature) {
            const auto word = actual[std::size_t(token) * output_pitch + feature];
            if (feature >= width) {
                require(word == sentinel, "compressor touched token padding");
                continue;
            }
            if (!complete) {
                require(word == 0, "incomplete compression pair did not produce zero");
                continue;
            }
            const double ideal =
                double(pooled[feature]) * norm[feature] / std::sqrt(squares / width + double(eps));
            const double bound     = std::abs(ideal) / 256 + 2e-6 * (1 + std::abs(ideal));
            const double criterion = std::abs(double(bf16_to_f32(word)) - ideal) / bound;
            worst_pool_ratio       = std::max(worst_pool_ratio, criterion);
            if (!std::isfinite(bf16_to_f32(word)) || criterion > 1) {
                std::fprintf(stderr,
                             "pool D=%d T=%d ratio=%d token=%d d=%d actual=%.12g ideal=%.12g "
                             "criterion=%.12g\n",
                             width, tokens, ratio, token, feature, double(bf16_to_f32(word)), ideal,
                             criterion);
                throw std::runtime_error(
                    "compressor differs from independent FP64 pooling/RMS oracle");
            }
        }
    }
}

void pooling(int width, int tokens, int ratio, int mode, bool interleaved) {
    constexpr int ring = 16, batches = 3;
    constexpr float eps              = 1e-20F;
    constexpr std::uint16_t sentinel = 0x4567;
    const int value_pitch = width + 7, logit_pitch = width + 9, output_pitch = width + 11;
    const int bank_pitch = width * ring + 13;
    std::vector<float> values(std::size_t(value_pitch) * tokens),
        logits(std::size_t(logit_pitch) * tokens), norm(width),
        old_values(std::size_t(bank_pitch) * batches), old_logits(old_values.size());
    fill_uniform(values, 1947 + width, -2, 2);
    fill_uniform(logits, 227 + tokens, -4, 4);
    fill_uniform(norm, 99 + width, -2, 2);
    fill_uniform(old_values, 642, -2, 2);
    fill_uniform(old_logits, 811, -4, 4);
    std::vector<std::int32_t> positions(tokens), sequences(tokens);
    for (int token = 0; token < tokens; ++token) {
        positions[token] = token + (mode == 1 ? 1048575 : 17);
        sequences[token] = interleaved ? token % batches : 0;
        for (int feature = 0; feature < width; ++feature) {
            auto& value = values[std::size_t(token) * value_pitch + feature];
            auto& score = logits[std::size_t(token) * logit_pitch + feature];
            if (mode == 1) { score = token % 2 ? 1000.0f : -1000.0f; }
            if (mode == 2) { value = 0.0f; }
            if (mode == 3) { value = std::ldexp(value, token % 2 ? 100 : -100); }
            if (mode == 4) {
                value = std::numeric_limits<float>::denorm_min() * float(feature % 7 + 1);
            }
        }
    }
    if (mode == 2 || mode == 4) {
        std::fill(old_values.begin(), old_values.end(),
                  mode == 2 ? 0.0f : std::numeric_limits<float>::denorm_min());
    }
    auto device_values = to_device(values), device_logits = to_device(logits),
         device_norm       = to_device(norm);
    auto device_old_values = to_device(old_values), device_old_logits = to_device(old_logits);
    auto device_positions = to_device(positions), device_sequences = to_device(sequences);
    std::vector<std::uint16_t> initial(std::size_t(output_pitch) * tokens, sentinel);
    GuardedDeviceBuffer output(initial.size() * 2);
    output.copy_from_host(initial.data(), initial.size() * 2);
    Tensor val(device_values.p, DType::FP32, {width, tokens}),
        score(device_logits.p, DType::FP32, {width, tokens});
    val.nb[1]   = value_pitch * 4;
    score.nb[1] = logit_pitch * 4;
    Tensor weights(device_norm.p, DType::FP32, {width}),
        pos(device_positions.p, DType::I32, {tokens}),
        seq(device_sequences.p, DType::I32, {tokens});
    Tensor old_val(device_old_values.p, DType::FP32, {width, ring, batches}),
        old_score(device_old_logits.p, DType::FP32, {width, ring, batches});
    old_val.nb[2] = old_score.nb[2] = bank_pitch * 4;
    Tensor out(output.data(), DType::BF16, {width, tokens});
    out.nb[1]         = output_pitch * 2;
    const auto launch = [&](cudaStream_t stream) {
        ops::latent_compress(val, ratio == 2 ? &score : nullptr, weights, pos, seq, ratio,
                             ratio == 2 ? &old_val : nullptr, ratio == 2 ? &old_score : nullptr,
                             eps, out, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    const auto actual = from_device<std::uint16_t>(out.data, initial.size());
    check_pool(values, logits, norm, positions, sequences, old_values, old_logits, ratio,
               value_pitch, logit_pitch, bank_pitch, ring, eps, actual, output_pitch, sentinel);
    replay(launch);
    require(from_device<std::uint16_t>(out.data, actual.size()) == actual,
            "compress graph mismatch");
    auto single_out = to_device(initial);
    for (int token = 0; token < tokens; ++token) {
        if (tokens > 513 && token != 0 && token != tokens / 2 && token != tokens - 1) { continue; }
        auto one_val = val.slice(1, token, 1), one_score = score.slice(1, token, 1);
        auto one_pos = pos.slice(0, token, 1), one_seq = seq.slice(0, token, 1);
        auto one_out = out.slice(1, token, 1);
        one_out.data =
            static_cast<std::uint16_t*>(single_out.p) + std::size_t(token) * output_pitch;
        auto tails = old_values, tail_scores = old_logits;
        if (ratio == 2 && token > 0 && positions[token - 1] == positions[token] - 1 &&
            sequences[token - 1] == sequences[token]) {
            const auto slot = std::size_t(sequences[token]) * bank_pitch +
                              std::size_t((positions[token] - 1) % ring) * width;
            std::copy_n(values.data() + std::size_t(token - 1) * value_pitch, width,
                        tails.data() + slot);
            std::copy_n(logits.data() + std::size_t(token - 1) * logit_pitch, width,
                        tail_scores.data() + slot);
        }
        auto tail_device = to_device(tails), score_device = to_device(tail_scores);
        auto tail_view = old_val, tail_score_view = old_score;
        tail_view.data       = tail_device.p;
        tail_score_view.data = score_device.p;
        ops::latent_compress(one_val, ratio == 2 ? &one_score : nullptr, weights, one_pos, one_seq,
                             ratio, ratio == 2 ? &tail_view : nullptr,
                             ratio == 2 ? &tail_score_view : nullptr, eps, one_out, nullptr);
        cuda_synchronize();
        const auto one = from_device<std::uint16_t>(one_out.data, width);
        require(
            std::equal(one.begin(), one.end(), actual.begin() + std::size_t(token) * output_pitch),
            "compressor batch and single-row words differ");
    }
    require(from_device<float>(device_values, values.size()) == values &&
                from_device<float>(device_logits, logits.size()) == logits &&
                from_device<float>(device_norm, norm.size()) == norm &&
                from_device<float>(device_old_values, old_values.size()) == old_values &&
                from_device<float>(device_old_logits, old_logits.size()) == old_logits &&
                from_device<std::int32_t>(device_positions, positions.size()) == positions &&
                from_device<std::int32_t>(device_sequences, sequences.size()) == sequences,
            "compressor changed read-only operands");
    require(output.verify_guards("compressor output") == 0, "compressor corrupted output guards");
    auto malformed  = val;
    malformed.dtype = DType::BF16;
    rejects([&] {
        ops::latent_compress(malformed, nullptr, weights, pos, seq, 1, nullptr, nullptr, eps, out,
                             nullptr);
    });
    rejects([&] {
        ops::latent_compress(val, nullptr, weights, pos, seq, 2, nullptr, nullptr, eps, out,
                             nullptr);
    });
    rejects([&] {
        ops::latent_compress(val, nullptr, weights, pos, seq, 1, nullptr, nullptr, 0, out, nullptr);
    });
    ++cases;
    std::printf("Compressor pooling D=%d T=%d ratio=%d mode=%d interleaved=%d: PASS\n", width,
                tokens, ratio, mode, interleaved);
}

void assignments(int width, int tokens, int batches) {
    const int ring = (tokens + batches - 1) / batches + 3, source_pitch = width + 7,
              bank_pitch = width * ring + 11;
    std::vector<std::uint32_t> values(std::size_t(source_pitch) * tokens), logits(values.size());
    const std::array<std::uint32_t, 8> words{0,           0x80000000u, 0x7fc12345u, 0xffc98765u,
                                             0x7f800000u, 0xff800000u, 1,           0x3f800000u};
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = words[index % words.size()];
        logits[index] = words[(index + 3) % words.size()];
    }
    std::vector<std::int32_t> positions(tokens), sequences(tokens), rows;
    for (int token = 0; token < tokens; ++token) {
        positions[token] = token / batches + 1048576;
        sequences[token] = token % batches;
        if (token % 2 == 0) { rows.push_back(token); }
    }
    std::reverse(rows.begin(), rows.end());
    std::vector<std::uint32_t> initial(std::size_t(bank_pitch) * batches, 0x6badc0deu);
    auto expected_values = initial, expected_logits = initial;
    for (const auto token : rows) {
        const auto offset = std::size_t(sequences[token]) * bank_pitch +
                            std::size_t(positions[token] % ring) * width;
        std::copy_n(values.data() + std::size_t(token) * source_pitch, width,
                    expected_values.data() + offset);
        std::copy_n(logits.data() + std::size_t(token) * source_pitch, width,
                    expected_logits.data() + offset);
    }
    auto device_values = to_device(values), device_logits = to_device(logits),
         device_initial   = to_device(initial);
    auto device_positions = to_device(positions), device_sequences = to_device(sequences),
         device_rows = to_device(rows);
    GuardedDeviceBuffer tail_values(initial.size() * 4), tail_logits(initial.size() * 4);
    tail_values.copy_from_host(initial.data(), initial.size() * 4);
    tail_logits.copy_from_host(initial.data(), initial.size() * 4);
    Tensor val(device_values.p, DType::FP32, {width, tokens}),
        score(device_logits.p, DType::FP32, {width, tokens});
    val.nb[1] = score.nb[1] = source_pitch * 4;
    Tensor pos(device_positions.p, DType::I32, {tokens}),
        seq(device_sequences.p, DType::I32, {tokens}),
        selected(device_rows.p, DType::I32, {static_cast<int>(rows.size())});
    Tensor tail(tail_values.data(), DType::FP32, {width, ring, batches}),
        tail_score(tail_logits.data(), DType::FP32, {width, ring, batches});
    tail.nb[2] = tail_score.nb[2] = bank_pitch * 4;
    const auto launch             = [&](cudaStream_t stream) {
        ops::paired_ring_write(val, score, pos, seq, selected, tail, tail_score, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    require(from_device<std::uint32_t>(tail.data, initial.size()) == expected_values &&
                from_device<std::uint32_t>(tail_score.data, initial.size()) == expected_logits,
            "paired ring assignment changed FP32 words or untouched slots");
    replay([&](cudaStream_t stream) {
        cuda_check(cudaMemcpyAsync(tail.data, device_initial.p, initial.size() * 4,
                                   cudaMemcpyDeviceToDevice, stream),
                   "reset tail values");
        cuda_check(cudaMemcpyAsync(tail_score.data, device_initial.p, initial.size() * 4,
                                   cudaMemcpyDeviceToDevice, stream),
                   "reset tail logits");
        launch(stream);
    });
    require(from_device<std::uint32_t>(tail.data, initial.size()) == expected_values &&
                from_device<std::uint32_t>(tail_score.data, initial.size()) == expected_logits,
            "paired ring graph mismatch");
    require(tail_values.verify_guards("paired tail values") == 0 &&
                tail_logits.verify_guards("paired tail logits") == 0,
            "paired ring corrupted guards");
    require(from_device<std::uint32_t>(device_values, values.size()) == values &&
                from_device<std::uint32_t>(device_logits, logits.size()) == logits &&
                from_device<std::int32_t>(device_rows, rows.size()) == rows &&
                from_device<std::int32_t>(device_positions, positions.size()) == positions &&
                from_device<std::int32_t>(device_sequences, sequences.size()) == sequences,
            "paired ring changed read-only operands");
    auto malformed  = tail;
    malformed.nb[2] = 0;
    rejects([&] {
        ops::paired_ring_write(val, score, pos, seq, selected, malformed, tail_score, nullptr);
    });
    ++cases;
    std::printf("Paired FP32 ring D=%d T=%d B=%d: PASS\n", width, tokens, batches);
}

Weight matrix_weight(const std::vector<float>& host, const DeviceBuffer& device, int width,
                     int inputs) {
    require(host.size() == std::size_t(width) * inputs, "invalid compressor matrix fixture");
    const auto geometry = weight_geometry(
        QType::FP32, QuantLayout::Contiguous,
        std::array<std::uint64_t, 2>{static_cast<unsigned>(width), static_cast<unsigned>(inputs)});
    const WeightParent parent{geometry, static_cast<const std::byte*>(device.p)};
    return native_weight({geometry.shape, {{&parent, 0, geometry.elements}}});
}

void projection_oracle(const std::vector<float>& weights, const std::vector<float>& input,
                       const std::vector<float>& actual, int width, int inputs, int tokens) {
    const double gamma =
        double(inputs) * std::ldexp(1.0, -24) / (1 - double(inputs) * std::ldexp(1.0, -24));
    for (int token = 0; token < tokens; ++token) {
        for (int row = 0; row < width; ++row) {
            double expected = 0, absolute = 0;
            for (int feature = 0; feature < inputs; ++feature) {
                const double product = double(weights[std::size_t(row) * inputs + feature]) *
                                       input[std::size_t(token) * inputs + feature];
                expected += product;
                absolute += std::abs(product);
            }
            const double bound     = gamma * absolute + std::ldexp(1.0, -24) * std::abs(expected) +
                                     (inputs + 1) * std::ldexp(1.0, -150);
            const auto value       = actual[std::size_t(token) * width + row];
            const double criterion = bound == 0 ? (double(value) == expected ? 0 : INFINITY)
                                                : std::abs(double(value) - expected) / bound;
            worst_projection_ratio = std::max(worst_projection_ratio, criterion);
            require(std::isfinite(value) && criterion <= 1,
                    "native compressor projection failed complete FP64 dot oracle");
        }
    }
}

void block(const std::vector<float>& values, const std::vector<float>& logits,
           const std::vector<float>& norm, int inputs, int tokens, int ratio, float eps) {
    const int width    = static_cast<int>(norm.size());
    constexpr int ring = 16;
    std::vector<float> input(std::size_t(inputs) * tokens);
    fill_uniform(input, 799 + inputs, -1, 1);
    round_to_bf16(input);
    auto device_input = to_device_bf16(input), device_values = to_device(values),
         device_norm   = to_device(norm);
    auto device_logits = to_device(logits.empty() ? std::vector<float>{0} : logits);
    auto device_zero   = to_device(std::vector<std::int32_t>{0});
    Tensor zero(device_zero.p, DType::I32, {1});
    const auto val_weight = matrix_weight(values, device_values, width, inputs);
    const auto score_weight =
        logits.empty() ? val_weight : matrix_weight(logits, device_logits, width, inputs);
    Tensor weights(device_norm.p, DType::FP32, {width});
    const CompressorBlock compressor(val_weight, ratio == 2 ? &score_weight : nullptr, weights,
                                     ratio, eps);
    std::vector<std::int32_t> positions(tokens), sequences(tokens, 0);
    std::iota(positions.begin(), positions.end(), 0);
    auto device_positions = to_device(positions), device_sequences = to_device(sequences);
    std::vector<float> initial(std::size_t(width) * ring, 0.0f);
    auto tail_values = to_device(initial), tail_logits = to_device(initial),
         device_initial = to_device(initial);
    GuardedDeviceBuffer projected_values(std::size_t(width) * tokens * 4),
        projected_logits(std::size_t(width) * tokens * 4), latent(std::size_t(width) * tokens * 2);
    Tensor x(device_input.p, DType::BF16, {inputs, tokens}),
        pos(device_positions.p, DType::I32, {tokens}),
        seq(device_sequences.p, DType::I32, {tokens});
    Tensor val(projected_values.data(), DType::FP32, {width, tokens}),
        score(projected_logits.data(), DType::FP32, {width, tokens}),
        out(latent.data(), DType::BF16, {width, tokens});
    Tensor old_val(tail_values.p, DType::FP32, {width, ring, 1}),
        old_score(tail_logits.p, DType::FP32, {width, ring, 1});
    const auto launch = [&](cudaStream_t stream) {
        compressor.execute(x, pos, seq, ratio == 2 ? &old_val : nullptr,
                           ratio == 2 ? &old_score : nullptr, val, ratio == 2 ? &score : nullptr,
                           out, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    const auto actual_values = from_device<float>(val.data, std::size_t(width) * tokens);
    const auto actual_logits =
        ratio == 2 ? from_device<float>(score.data, std::size_t(width) * tokens) : actual_values;
    const auto actual = from_device<std::uint16_t>(out.data, std::size_t(width) * tokens);
    projection_oracle(values, input, actual_values, width, inputs, tokens);
    if (ratio == 2) { projection_oracle(logits, input, actual_logits, width, inputs, tokens); }
    check_pool(actual_values, actual_logits, norm, positions, sequences, initial, initial, ratio,
               width, width, width * ring, ring, eps, actual, width, 0);
    replay(launch);
    require(from_device<std::uint16_t>(out.data, actual.size()) == actual,
            "compressor block graph mismatch");
    const std::array<int, 6> chunks{1, 9, 2, 17, 128, 3};
    const auto chunked = [&](cudaStream_t stream) {
        cuda_check(cudaMemcpyAsync(old_val.data, device_initial.p, initial.size() * 4,
                                   cudaMemcpyDeviceToDevice, stream),
                   "reset compressor values");
        cuda_check(cudaMemcpyAsync(old_score.data, device_initial.p, initial.size() * 4,
                                   cudaMemcpyDeviceToDevice, stream),
                   "reset compressor logits");
        for (int first = 0, chunk = 0; first < tokens; ++chunk) {
            const int count  = std::min(chunks[chunk % chunks.size()], tokens - first);
            auto chunk_input = x.slice(1, first, count), chunk_pos = pos.slice(0, first, count),
                 chunk_seq = seq.slice(0, first, count);
            auto chunk_val = val.slice(1, first, count), chunk_score = score.slice(1, first, count),
                 chunk_out = out.slice(1, first, count);
            compressor.execute(chunk_input, chunk_pos, chunk_seq, ratio == 2 ? &old_val : nullptr,
                               ratio == 2 ? &old_score : nullptr, chunk_val,
                               ratio == 2 ? &chunk_score : nullptr, chunk_out, stream);
            if (ratio == 2) {
                for (int row = std::max(0, count - ring); row < count; ++row) {
                    auto last_val   = chunk_val.slice(1, row, 1),
                         last_score = chunk_score.slice(1, row, 1);
                    auto last_pos   = chunk_pos.slice(0, row, 1),
                         last_seq   = chunk_seq.slice(0, row, 1);
                    ops::paired_ring_write(last_val, last_score, last_pos, last_seq, zero, old_val,
                                           old_score, stream);
                }
            }
            first += count;
        }
    };
    chunked(nullptr);
    cuda_synchronize();
    require(
        from_device<std::uint16_t>(out.data, actual.size()) == actual &&
            from_device<float>(val.data, actual_values.size()) == actual_values &&
            (ratio == 1 || from_device<float>(score.data, actual_logits.size()) == actual_logits),
        "compressor block changed projected/latent words across irregular chunks");
    replay(chunked);
    require(from_device<std::uint16_t>(out.data, actual.size()) == actual,
            "chunked compressor graph mismatch");
    if (ratio == 2) {
        auto expected_values = initial, expected_scores = initial;
        for (int token = std::max(0, tokens - ring); token < tokens; ++token) {
            const auto slot = std::size_t(token % ring) * width;
            std::copy_n(actual_values.data() + std::size_t(token) * width, width,
                        expected_values.data() + slot);
            std::copy_n(actual_logits.data() + std::size_t(token) * width, width,
                        expected_scores.data() + slot);
        }
        require(from_device<float>(tail_values, initial.size()) == expected_values &&
                    from_device<float>(tail_logits, initial.size()) == expected_scores,
                "compressor final tail differs from logical committed frontier");
    }
    // Reuse the already qualified projections. Include tiles starting on an odd
    // position, a pending last token, and a 128-column tile. Check both tail slots
    // and every packed byte against the scalar groups, including untouched suffix.
    std::vector<float> blank(std::size_t(width) * 2, 0.0f);
    auto pval = to_device(blank), pscore = to_device(blank);
    Tensor pv(pval.p, DType::FP32, {width, 2, 1}), ps(pscore.p, DType::FP32, {width, 2, 1});
    std::vector<std::uint16_t> expected(std::size_t(width) * tokens, 0xa5a5);
    auto cache_buffer = to_device(expected);
    Tensor cache(cache_buffer.p, DType::BF16, {width, tokens});
    const auto packed = [&](cudaStream_t stream) {
        for (int first = 0, chunk = 0; first < tokens; ++chunk) {
            const int n = (std::min)(chunks[chunk % chunks.size()], tokens - first);
            auto v = val.slice(1, first, n), g = score.slice(1, first, n);
            auto scratch = out.slice(1, first, n);
            const int count = compressor.prompt(x.slice(1, first, n), pos.slice(0, first, n),
                seq.slice(0, first, n), zero, first, v, ratio == 2 ? &g : nullptr,
                ratio == 2 ? &pv : nullptr, ratio == 2 ? &ps : nullptr, scratch, cache, stream);
            require(count == (first + n) / ratio - first / ratio, "prompt group count");
            first += n;
        }
    };
    for (int i = 0; i < tokens / ratio; ++i) {
        std::copy_n(actual.data() + std::size_t((i + 1) * ratio - 1) * width, width,
                    expected.data() + std::size_t(i) * width);
    }
    packed(nullptr);
    cuda_synchronize();
    require(from_device<std::uint16_t>(cache_buffer, expected.size()) == expected,
            "projected prompt packed wrong rows");
    replay(packed);
    require(from_device<std::uint16_t>(cache_buffer, expected.size()) == expected,
            "projected prompt graph changed completed rows");
    if (ratio == 2) {
        for (const bool gate : {false, true}) {
            auto tail = blank;
            const auto& data = gate ? actual_logits : actual_values;
            for (int i = (std::max)(0, tokens - 2); i < tokens; ++i) {
                std::copy_n(data.data() + std::size_t(i) * width, width,
                            tail.data() + std::size_t(i % 2) * width);
            }
            require(from_device<float>(gate ? pscore : pval, tail.size()) == tail,
                    "projected prompt changed final tail");
        }
    }
    require(projected_values.verify_guards("compress values") == 0 &&
                projected_logits.verify_guards("compress logits") == 0 &&
                latent.verify_guards("compress latent") == 0,
            "native compressor corrupted guards");
    require(from_device<float>(device_values, values.size()) == values &&
                from_device<float>(device_norm, norm.size()) == norm &&
                from_device<float>(device_logits, logits.empty() ? 1 : logits.size()) ==
                    (logits.empty() ? std::vector<float>{0} : logits),
            "native compressor changed immutable weights");
    rejects([&] { CompressorBlock invalid(val_weight, nullptr, weights, 2, eps); });
    rejects([&] { CompressorBlock invalid(val_weight, &score_weight, weights, 1, eps); });
    auto malformed = x;
    malformed.ne[0] += 1;
    rejects([&] {
        compressor.execute(malformed, pos, seq, ratio == 2 ? &old_val : nullptr,
                           ratio == 2 ? &old_score : nullptr, val, ratio == 2 ? &score : nullptr,
                           out, nullptr);
    });
    ++cases;
    std::printf("Native compressor D=%d K=%d T=%d ratio=%d: FP64 dots, pooling, chunks/tails, "
                "graphs PASS\n",
                width, inputs, tokens, ratio);
}

void synthetic_block(int width, int inputs, int tokens, int ratio) {
    std::vector<float> values(std::size_t(width) * inputs), logits(ratio == 2 ? values.size() : 0),
        norm(width);
    fill_uniform(values, 731 + inputs, -0.1f, 0.1f);
    if (!logits.empty()) { fill_uniform(logits, 88 + inputs, -0.3f, 0.3f); }
    fill_uniform(norm, 147 + width, -2, 2);
    block(values, logits, norm, inputs, tokens, ratio, 1e-20F);
}

void actual(const std::filesystem::path& path) {
    artifact::Reader reader(path);
    const auto config = parse_text_config(reader.directory().component("text").config);
    const auto read   = [&](const std::string& name) {
        const auto& binding = reader.directory().bindings.at(name);
        require(binding.parts.size() == 1 && binding.parts[0].begin == 0,
                "compressor parameter must be complete");
        const auto object = binding.parts[0].object;
        require(reader.geometry(object).format == QType::FP32,
                "compressor parameter is not original widened FP32");
        const auto bytes = reader.read_object(object);
        require(bytes.size() % 4 == 0, "invalid original compressor bytes");
        std::vector<float> result(bytes.size() / 4);
        std::memcpy(result.data(), bytes.data(), bytes.size());
        return result;
    };
    for (const auto layer : {2u, 20u}) {
        const auto prefix = "text/layers/" + std::to_string(layer) + "/attention/compressor/";
        const auto values = read(prefix + "kv"), norm = read(prefix + "norm");
        const int ratio   = config.compress_ratios[layer];
        const auto logits = ratio == 2 ? read(prefix + "gate") : std::vector<float>{};
        block(values, logits, norm, static_cast<int>(config.hidden_size), 3, ratio,
              config.rms_norm_eps);
        std::printf("Original native compressor layer=%u: PASS\n", layer);
    }
}


} // namespace

int main(int argc, char** argv) {
    try {
        if (cuda_unavailable()) { return 77; }
        const auto* selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        cuda_check(cudaSetDevice(selected ? std::stoi(selected) : 0), "select CUDA device");
        pooling(1, 1, 1, 0, false);
        pooling(33, 17, 1, 0, true);
        pooling(512, 257, 1, 0, false);
        pooling(1, 65537, 1, 0, false);
        pooling(1, 1, 2, 0, false);
        pooling(33, 17, 2, 0, true);
        pooling(512, 513, 2, 0, false);
        pooling(1, 262145, 2, 0, true);
        pooling(512, 9, 2, 1, true);
        pooling(128, 9, 2, 2, false);
        pooling(512, 9, 2, 3, false);
        pooling(33, 9, 1, 4, false);
        assignments(1, 1, 1);
        assignments(33, 257, 3);
        assignments(512, 513, 3);
        assignments(1, 262145, 1);
        synthetic_block(1, 1, 1, 1);
        synthetic_block(33, 33, 17, 2);
        synthetic_block(512, 33, 513, 2);
        synthetic_block(512, 33, 257, 1);
        if (argc == 2) { actual(argv[1]); }
        std::printf("Compressor qualification: PASS; %d cases; worst FP64 ratios projection=%.9g "
                    "pooling=%.9g\n",
                    cases, worst_projection_ratio, worst_pool_ratio);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
