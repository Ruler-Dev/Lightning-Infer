#include "core/decode_graph.h"
#include "infernix/ops/rotary_tail.h"
#include "infernix/ops/sparse_mqa_prefill.h"
#include "ops/op_tester.h"
#include "ops/sparse_mqa/candidate.h"

#include <array>
#include <limits>
#include <string_view>

using namespace infernix;
using namespace infernix::test;

namespace {

double worst_ratio = 0;

struct ArithmeticProfile {
    ops::SparseMqaPrecision precision;
    bool fp64_partitioned;
    const char* name;
    bool mma = false;
};

constexpr ArithmeticProfile arithmetic_profiles[] = {
    {ops::SparseMqaPrecision::fp64, false, "fp64"},
    {ops::SparseMqaPrecision::fp32, false, "fp32"},
    {ops::SparseMqaPrecision::fp64, true, "fp64-partitioned"},
    {ops::SparseMqaPrecision::fp32, false, "mma", true},
};

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("sparse MQA prefill accepted malformed metadata");
}

void geometry(int ring, int window_size, int begin, int tokens) {
    const auto first_history = std::max(std::int64_t(0), std::int64_t(begin) - ring);
    std::vector<std::int64_t> snapshot(ring, -1), chunk(tokens), serial;
    for (auto position = first_history; position < begin; ++position) {
        snapshot[position % ring] = position;
    }
    serial = snapshot;
    auto overwritten = snapshot;
    for (int token = 0; token < tokens; ++token) {
        chunk[token] = std::int64_t(begin) + token;
        overwritten[chunk[token] % ring] = chunk[token];
    }
    bool observed_overwrite = false;
    for (int token = 0; token < tokens; ++token) {
        const auto position = std::int64_t(begin) + token;
        serial[position % ring] = position;
        const auto first = std::max(std::int64_t(0), position - window_size + 1);
        for (auto global = first; global <= position; ++global) {
            const auto virtual_row = global < begin ? snapshot[global % ring]
                                                   : chunk[global - begin];
            require(virtual_row == global && virtual_row == serial[global % ring],
                    "immutable virtual window differs from chronological ring");
            require(global < begin || global - begin <= token,
                    "virtual window contains a future chunk column");
            observed_overwrite |= overwritten[global % ring] != global;
        }
    }
    auto committed = snapshot;
    for (int token = std::max(0, tokens - window_size); token < tokens; ++token) {
        committed[chunk[token] % ring] = chunk[token];
    }
    const auto last = std::int64_t(begin) + tokens - 1;
    for (auto global = std::max(std::int64_t(0), last - window_size + 1);
         global <= last; ++global) {
        require(committed[global % ring] == serial[global % ring],
                "final min(T,W) suffix does not preserve the next decode window");
    }
    if (tokens > ring) {
        require(observed_overwrite, "geometry case failed to expose prewritten-ring corruption");
    }
}

struct Metadata {
    std::array<std::uint64_t, 8> storage{};
    Tensor query{storage.data(), DType::BF16, {33, 3, 5}};
    Tensor ring{storage.data(), DType::BF16, {33, 7, 1}};
    Tensor chunk{storage.data(), DType::BF16, {33, 5}};
    Tensor sinks{storage.data(), DType::FP32, {3}};
    Tensor compressed{storage.data(), DType::BF16, {33, 11, 1}};
    Tensor selected{storage.data(), DType::I32, {9, 5}};
    Tensor counts{storage.data(), DType::I32, {5}};
    Tensor output{storage.data(), DType::BF16, {33, 3, 5}};
    int begin = 6, window = 7;
    float scale = 0.25F;
    bool bank_present = true, list_present = true, counts_present = true;
    bool fp64_partitioned = false;
    ops::SparseMqaPrecision precision = ops::SparseMqaPrecision::fp64;

    void launch() {
        ops::sparse_mqa_prefill(query, ring, chunk, begin, sinks, window,
                               bank_present ? &compressed : nullptr,
                               list_present ? &selected : nullptr,
                               counts_present ? &counts : nullptr, scale, output, nullptr,
                               precision, fp64_partitioned);
    }
};

void host_validation() {
    const auto invalid = [](auto mutation) {
        for (const bool fp64_partitioned : {false, true}) {
            Metadata value;
            value.fp64_partitioned = fp64_partitioned;
            mutation(value);
            rejects([&] { value.launch(); });
        }
    };
    invalid([](Metadata& value) { value.begin = -1; });
    invalid([](Metadata& value) { value.begin = std::numeric_limits<std::int32_t>::max() - 3; });
    invalid([](Metadata& value) { value.window = 0; });
    invalid([](Metadata& value) { value.window = 8; });
    invalid([](Metadata& value) { value.query.ne[0] = 513; });
    invalid([](Metadata& value) { value.query.ne[0] = 0; });
    invalid([](Metadata& value) { value.query.ne[1] = 0; });
    invalid([](Metadata& value) { value.query.ne[2] = 0; });
    invalid([](Metadata& value) { value.query.ne[3] = 2; });
    invalid([](Metadata& value) { value.query.data = nullptr; });
    invalid([](Metadata& value) { value.query.dtype = DType::FP32; });
    invalid([](Metadata& value) { value.query.nb[0] = 4; });
    invalid([](Metadata& value) { value.query.nb[1] += 2; });
    invalid([](Metadata& value) { value.query.nb[2] -= 2; });
    invalid([](Metadata& value) { value.query.nb[2] += 1; });
    invalid([](Metadata& value) {
        value.query.nb[2] = std::numeric_limits<std::int64_t>::max() - 1;
    });
    invalid([](Metadata& value) { value.output.ne[1] -= 1; });
    invalid([](Metadata& value) { value.output.data = nullptr; });
    invalid([](Metadata& value) { value.output.nb[2] = -2; });
    invalid([](Metadata& value) { value.ring.ne[2] = 2; });
    invalid([](Metadata& value) { value.ring.ne[1] = 0; });
    invalid([](Metadata& value) { value.ring.nb[1] += 2; });
    invalid([](Metadata& value) { value.chunk.ne[1] -= 1; });
    invalid([](Metadata& value) { value.chunk.nb[1] -= 2; });
    invalid([](Metadata& value) { value.chunk.nb[1] += 1; });
    invalid([](Metadata& value) {
        value.chunk.nb[1] = std::numeric_limits<std::int64_t>::max() - 1;
    });
    invalid([](Metadata& value) { value.sinks.dtype = DType::BF16; });
    invalid([](Metadata& value) { value.sinks.nb[0] = 8; });
    invalid([](Metadata& value) { value.bank_present = false; });
    invalid([](Metadata& value) { value.list_present = false; });
    invalid([](Metadata& value) { value.bank_present = value.list_present = false; });
    invalid([](Metadata& value) { value.compressed.ne[0] -= 1; });
    invalid([](Metadata& value) { value.compressed.ne[1] = 0; });
    invalid([](Metadata& value) { value.selected.ne[0] = 0; });
    invalid([](Metadata& value) { value.selected.ne[1] -= 1; });
    invalid([](Metadata& value) { value.selected.ne[2] = 2; });
    invalid([](Metadata& value) { value.selected.nb[0] = 8; });
    invalid([](Metadata& value) { value.selected.nb[1] -= 4; });
    invalid([](Metadata& value) { value.selected.nb[1] += 2; });
    invalid([](Metadata& value) {
        value.selected.nb[1] = std::numeric_limits<std::int64_t>::max() - 3;
    });
    invalid([](Metadata& value) { value.counts.ne[0] -= 1; });
    invalid([](Metadata& value) { value.counts.dtype = DType::FP32; });
    invalid([](Metadata& value) { value.counts.data = nullptr; });
    invalid([](Metadata& value) { value.counts.ne[1] = 2; });
    invalid([](Metadata& value) { value.counts.nb[0] = 8; });
    invalid([](Metadata& value) { value.scale = std::numeric_limits<float>::infinity(); });
    invalid([](Metadata& value) { value.scale = std::numeric_limits<float>::quiet_NaN(); });
    invalid([](Metadata& value) { value.precision = static_cast<ops::SparseMqaPrecision>(-1); });
    Metadata conflicting;
    conflicting.precision = ops::SparseMqaPrecision::fp32;
    conflicting.fp64_partitioned = true;
    rejects([&] { conflicting.launch(); });
}

void cpu_geometry() {
    geometry(1, 1, 0, 9);
    geometry(7, 3, 0, 23);
    geometry(7, 7, 6, 23);
    geometry(17, 7, 33, 41);
    geometry(128, 128, 127, 257);
    geometry(256, 128, 513, 31);
    geometry(7, 7, std::numeric_limits<std::int32_t>::max() - 18, 19);
    for (int tokens = 1; tokens <= 6; ++tokens) {
        geometry(128, 128, 0, tokens);
        geometry(128, 128, 127, tokens);
        geometry(256, 128, 255, tokens);
    }
    require((5 + 0) / 8 != (5 + 13) / 8,
            "logical selected length must affect the partition boundaries");
    host_validation();
    std::printf("Sparse MQA prefill CPU geometry and host rejection cases: PASS\n");
}

template <class Callback>
void graph_replay(Callback callback) {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create prefill stream");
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
    cuda_check(cudaStreamDestroy(stream), "destroy prefill stream");
}

float history_value(std::int64_t position, int feature, bool extreme) {
    const int code = static_cast<int>(((position % 997) * 37 + feature * 11) % 257) - 128;
    const float value = extreme ? (code < 0 ? -1.0e20F : 1.0e20F) : float(code) / 96.0F;
    return bf16_to_f32(f32_to_bf16(value));
}

std::vector<std::uint16_t> bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> result(values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
        result[index] = f32_to_bf16(values[index]);
    }
    return result;
}

struct Case {
    int width, heads, tokens, ring, window, begin, slots;
    bool counts;
    float sink = 0;
    bool extreme = false;
    int ratio = 0;
};

void attention(const Case& config) {
    const int compressed_rows = std::max(37, config.slots);
    const int width = config.width, heads = config.heads, tokens = config.tokens;
    const int query_pitch = width * heads + 7, output_pitch = width * heads + 11;
    const int chunk_pitch = width + 3, selected_pitch = config.slots + 5;
    std::vector<float> query(std::size_t(query_pitch) * tokens);
    std::vector<float> window(std::size_t(width) * config.ring, 31.0F);
    std::vector<float> chunk(std::size_t(chunk_pitch) * tokens, 29.0F);
    std::vector<float> compressed(std::size_t(width) * compressed_rows), sinks(heads);
    fill_uniform(query, 731, -0.8F, 0.8F);
    fill_uniform(compressed, 291, -1.3F, 1.3F);
    if (config.extreme) {
        for (auto& value : query) { value = value < 0 ? -1.0e20F : 1.0e20F; }
    }
    round_to_bf16(query);
    round_to_bf16(compressed);
    for (int head = 0; head < heads; ++head) { sinks[head] = config.sink + head * 0.02F; }
    for (auto global = std::max(std::int64_t(0), std::int64_t(config.begin) - config.ring);
         global < config.begin; ++global) {
        for (int feature = 0; feature < width; ++feature) {
            window[(global % config.ring) * width + feature] =
                history_value(global, feature, config.extreme);
        }
    }
    for (int token = 0; token < tokens; ++token) {
        for (int feature = 0; feature < width; ++feature) {
            chunk[std::size_t(token) * chunk_pitch + feature] =
                history_value(std::int64_t(config.begin) + token, feature, config.extreme);
        }
    }
    std::vector<std::int32_t> positions(tokens), sequences(tokens, 0), counts(tokens);
    std::vector<std::int32_t> selected(std::size_t(selected_pitch) * tokens, compressed_rows - 1);
    for (int token = 0; token < tokens; ++token) {
        positions[token] = config.begin + token;
        const std::array<int, 5> lengths{0, std::min(1, config.slots),
                                       std::min(64, config.slots), std::min(128, config.slots),
                                       config.slots};
        counts[token] = !config.counts ? config.slots
                         : config.ratio ? static_cast<int>(std::min<std::int64_t>(
                               config.slots, (std::int64_t(positions[token]) + 1) / config.ratio))
                                        : lengths[token % lengths.size()];
        for (int index = 0; index < counts[token]; ++index) {
            selected[std::size_t(token) * selected_pitch + index] =
                token % 7 == 0 || (index + token) % 4 == 0
                    ? -1 : (index / 2 + token) % compressed_rows;
        }
    }
    const auto first_history = std::max(std::int64_t(0),
                                      std::int64_t(config.begin) - config.window + 1);
    const auto history_rows = std::int64_t(config.begin) + tokens - first_history;
    std::vector<float> history(std::size_t(history_rows) * width);
    for (std::int64_t row = 0; row < history_rows; ++row) {
        for (int feature = 0; feature < width; ++feature) {
            history[std::size_t(row) * width + feature] =
                history_value(first_history + row, feature, config.extreme);
        }
    }
    const float scale = 1.0F / std::sqrt(float(width));
    std::vector<double> ideal(std::size_t(output_pitch) * tokens, 0);
    for (int token = 0; token < tokens; ++token) {
        std::vector<const float*> keys;
        for (auto global = std::max(std::int64_t(0),
                                   std::int64_t(positions[token]) - config.window + 1);
             global <= positions[token]; ++global) {
            keys.push_back(history.data() + (global - first_history) * width);
        }
        for (int index = 0; index < counts[token]; ++index) {
            const int row = selected[std::size_t(token) * selected_pitch + index];
            if (row >= 0) { keys.push_back(compressed.data() + std::size_t(row) * width); }
        }
        for (int head = 0; head < heads; ++head) {
            const auto* query_row = query.data() + std::size_t(token) * query_pitch + head * width;
            std::vector<double> scores(keys.size());
            double maximum = sinks[head];
            for (std::size_t row = 0; row < keys.size(); ++row) {
                double dot = 0;
                for (int feature = 0; feature < width; ++feature) {
                    dot += double(query_row[feature]) * keys[row][feature];
                }
                scores[row] = dot * scale;
                maximum = std::max(maximum, scores[row]);
            }
            double denominator = std::exp(double(sinks[head]) - maximum);
            for (auto& score : scores) {
                score = std::exp(score - maximum);
                denominator += score;
            }
            for (int feature = 0; feature < width; ++feature) {
                double numerator = 0;
                for (std::size_t row = 0; row < keys.size(); ++row) {
                    numerator += scores[row] * keys[row][feature];
                }
                ideal[std::size_t(token) * output_pitch + head * width + feature] =
                    numerator / denominator;
            }
        }
    }
    auto device_query = to_device_bf16(query), device_window = to_device_bf16(window);
    auto device_chunk = to_device_bf16(chunk), device_compressed = to_device_bf16(compressed);
    auto device_selected = to_device(selected), device_counts = to_device(counts);
    auto device_sinks = to_device(sinks), device_positions = to_device(positions);
    auto device_sequences = to_device(sequences);
    Tensor input(device_query.p, DType::BF16, {width, heads, tokens});
    input.nb[2] = std::int64_t(query_pitch) * 2;
    Tensor old_window(device_window.p, DType::BF16, {width, config.ring, 1});
    Tensor rows(device_chunk.p, DType::BF16, {width, tokens});
    rows.nb[1] = std::int64_t(chunk_pitch) * 2;
    Tensor bank(device_compressed.p, DType::BF16, {width, compressed_rows, 1});
    Tensor list(device_selected.p, DType::I32, {std::max(1, config.slots), tokens});
    list.nb[1] = std::int64_t(selected_pitch) * 4;
    Tensor lengths(device_counts.p, DType::I32, {tokens});
    Tensor sink_values(device_sinks.p, DType::FP32, {heads});
    const auto chunk_bits = bits(chunk);
    for (const auto& profile : arithmetic_profiles) {
        const auto precision = profile.precision;
        if (profile.mma && (width != 512 || heads % 16)) { continue; }
        const auto tile = profile.mma ? ops::sparse_mqa_prefill_tile_mma : ops::sparse_mqa_prefill_tile;
        if (config.extreme && precision == ops::SparseMqaPrecision::fp32) { continue; }
        const auto elements = std::size_t(output_pitch) * tokens;
        GuardedDeviceBuffer device_out(elements * 2), device_reference(elements * 2);
        GuardedDeviceBuffer device_single(elements * 2);
        Tensor output(device_out.data(), DType::BF16, {width, heads, tokens});
        output.nb[2] = std::int64_t(output_pitch) * 2;
        const auto launch = [&](cudaStream_t stream) {
            tile(input, old_window, rows, config.begin, 0, sink_values,
                                   config.window, config.slots ? &bank : nullptr,
                                   config.slots ? &list : nullptr,
                                   config.counts ? &lengths : nullptr, scale, output, stream,
                                   precision, profile.fp64_partitioned, nullptr);
        };
        launch(nullptr);
        cuda_synchronize();
        const auto actual = from_device<std::uint16_t>(device_out.data(), elements);
        for (int token = 0; token < tokens; ++token) {
            for (int offset = 0; offset < output_pitch; ++offset) {
                const auto index = std::size_t(token) * output_pitch + offset;
                if (offset >= width * heads) {
                    require(actual[index] == 0xa5a5, "prefill wrote output token padding");
                    continue;
                }
                const double value = bf16_to_f32(actual[index]);
                const double tolerance = 2.0e-6 + std::abs(ideal[index]) / 256.0;
                const double ratio = std::abs(value - ideal[index]) / tolerance;
                worst_ratio = std::max(worst_ratio, ratio);
                if (!std::isfinite(value) || ratio > 1) {
                    throw std::runtime_error("prefill disagrees with independent FP64 oracle: D=" +
                        std::to_string(width) + " T=" + std::to_string(tokens) +
                        " token=" + std::to_string(token) + " ratio=" + std::to_string(ratio) + " profile=" + profile.name);
                }
            }
        }
        auto rolling = bits(window);
        auto device_rolling = to_device(rolling);
        Tensor decode_ring(device_rolling.p, DType::BF16, {width, config.ring, 1});
        for (int token = 0; token < tokens; ++token) {
            std::copy_n(chunk_bits.data() + std::size_t(token) * chunk_pitch, width,
                        rolling.data() + std::size_t(positions[token] % config.ring) * width);
            device_rolling.copy_from_host(rolling.data(), rolling.size() * 2);
            Tensor column(static_cast<std::uint16_t*>(device_query.p) +
                              std::size_t(token) * query_pitch, DType::BF16, {width, heads, 1});
            Tensor position(static_cast<std::int32_t*>(device_positions.p) + token,
                            DType::I32, {1});
            Tensor sequence(static_cast<std::int32_t*>(device_sequences.p) + token,
                            DType::I32, {1});
            Tensor decode_list(static_cast<std::int32_t*>(device_selected.p) +
                                   std::size_t(token) * selected_pitch,
                               DType::I32, {std::max(1, counts[token]), 1});
            Tensor reference(static_cast<std::uint16_t*>(device_reference.data()) +
                                 std::size_t(token) * output_pitch,
                             DType::BF16, {width, heads, 1});
            if (profile.fp64_partitioned) {
                ops::detail::sparse_mqa_candidate(
                    false, column, decode_ring, position, sequence, sink_values, config.window,
                    counts[token] ? &bank : nullptr, counts[token] ? &decode_list : nullptr,
                    scale, reference, nullptr, false, false, false, true);
            } else if (!profile.mma) {
                ops::sparse_mqa(column, decode_ring, position, sequence, sink_values, config.window,
                                counts[token] ? &bank : nullptr,
                                counts[token] ? &decode_list : nullptr,
                                scale, reference, nullptr, precision);
            }
            Tensor single_rows(static_cast<std::uint16_t*>(device_chunk.p) +
                                   std::size_t(token) * chunk_pitch, DType::BF16, {width, 1});
            Tensor single_list(static_cast<std::int32_t*>(device_selected.p) +
                                   std::size_t(token) * selected_pitch,
                               DType::I32, {std::max(1, config.slots), 1});
            single_list.nb[1] = std::int64_t(selected_pitch) * 4;
            Tensor single_count(static_cast<std::int32_t*>(device_counts.p) + token,
                                DType::I32, {1});
            Tensor single_output(static_cast<std::uint16_t*>(device_single.data()) +
                                     std::size_t(token) * output_pitch,
                                 DType::BF16, {width, heads, 1});
            tile(column, decode_ring, single_rows, positions[token], 0, sink_values,
                                   config.window, config.slots ? &bank : nullptr,
                                   config.slots ? &single_list : nullptr,
                                   config.counts ? &single_count : nullptr,
                                   scale, single_output, nullptr, precision,
                                   profile.fp64_partitioned, nullptr);
        }
        cuda_synchronize();
        require(profile.mma || actual == from_device<std::uint16_t>(device_reference.data(), elements),
                "prefill differs in raw BF16 bits from per-column decode of the same profile");
        require(actual == from_device<std::uint16_t>(device_single.data(), elements),
                "prefill batch differs bitwise from one-column prefill calls");
        if (tokens > 1) {
            auto changed = chunk_bits;
            for (int feature = 0; feature < width; ++feature) {
                changed[std::size_t(tokens - 1) * chunk_pitch + feature] = f32_to_bf16(-23.0F);
            }
            device_chunk.copy_from_host(changed.data(), changed.size() * 2);
            launch(nullptr);
            cuda_synchronize();
            const auto future_changed = from_device<std::uint16_t>(device_out.data(), elements);
            require(std::equal(actual.begin(), actual.begin() + std::size_t(tokens - 1) * output_pitch,
                               future_changed.begin()), "future KV row changed an earlier column");
            device_chunk.copy_from_host(chunk_bits.data(), chunk_bits.size() * 2);
        }
        if (profile.fp64_partitioned && tokens > 1 && tokens <= 6) {
            for (int last_visible = 0; last_visible < tokens - 1; ++last_visible) {
                auto poisoned = chunk_bits;
                for (int future = last_visible + 1; future < tokens; ++future) {
                    for (int feature = 0; feature < width; ++feature) {
                        poisoned[std::size_t(future) * chunk_pitch + feature] =
                            feature % 2 == 0 ? 0x7f7f : 0xff7f;
                    }
                }
                device_chunk.copy_from_host(poisoned.data(), poisoned.size() * 2);
                launch(nullptr);
                cuda_synchronize();
                const auto poisoned_actual = from_device<std::uint16_t>(device_out.data(), elements);
                require(std::equal(actual.begin(),
                                   actual.begin() + std::size_t(last_visible + 1) * output_pitch,
                                   poisoned_actual.begin()),
                        "poisoned future KV suffix changed an earlier column's raw BF16 bits");
            }
            device_chunk.copy_from_host(chunk_bits.data(), chunk_bits.size() * 2);
        }
        graph_replay(launch);
        require(actual == from_device<std::uint16_t>(device_out.data(), elements),
                "prefill graph replay differs bitwise");
        if (precision == ops::SparseMqaPrecision::fp32 && width == 512 && heads % 2 == 0 &&
            (tokens == 3 || tokens == 129 || tokens == 257)) {
            std::vector<float> frequencies(32);
            for (int i = 0; i < 32; ++i) { frequencies[i] = 1.0F / (i + 1); }
            auto device_frequency = to_device(frequencies);
            Tensor frequency(device_frequency.p, DType::FP32, {32});
            Tensor pos(device_positions.p, DType::I32, {tokens});
            ops::rotary_tail(output, pos, frequency, 64, true, output, nullptr);
            cuda_synchronize();
            const auto rotated = from_device<std::uint16_t>(device_out.data(), elements);
            cuda_check(cudaMemset(device_out.data(), 0xa5, elements * 2), "reset fused output");
            graph_replay([&](cudaStream_t stream) {
                for (int first : {0, 1}) {
                    const int n = first == 0 ? 1 : tokens - 1;
                    auto q = input.slice(2, first, n);
                    auto result = output.slice(2, first, n);
                    auto prefix = rows.slice(1, 0, first + n);
                    auto selected = list.slice(1, first, n);
                    auto counts_view = lengths.slice(0, first, n);
                    tile(q, old_window, prefix, config.begin, first,
                        sink_values, config.window, config.slots ? &bank : nullptr,
                        config.slots ? &selected : nullptr, config.counts ? &counts_view : nullptr,
                        scale, result, stream, precision, false, &frequency);
                }
            });
            require(rotated == from_device<std::uint16_t>(device_out.data(), elements),
                    "fused inverse rotary differs from separate rotation of the same profile");
        }
        require(device_out.verify_guards("prefill") == 0 &&
                    device_reference.verify_guards("decode control") == 0 &&
                    device_single.verify_guards("single prefill") == 0,
                "prefill or control changed allocation guards");
        std::printf("Prefill D=%d H=%d T=%d R=%d W=%d begin=%d K=%d counts=%d %s: PASS\n",
                    width, heads, tokens, config.ring, config.window, config.begin, config.slots,
                    int(config.counts), profile.name);
    }
    require(from_device<std::uint16_t>(device_query, query.size()) == bits(query) &&
                from_device<std::uint16_t>(device_window, window.size()) == bits(window) &&
                from_device<std::uint16_t>(device_chunk, chunk.size()) == chunk_bits &&
                from_device<std::uint16_t>(device_compressed, compressed.size()) == bits(compressed) &&
                from_device<std::int32_t>(device_selected, selected.size()) == selected &&
                from_device<std::int32_t>(device_counts, counts.size()) == counts &&
                from_device<float>(device_sinks, sinks.size()) == sinks,
            "prefill changed a read-only operand");
}

void grid_stride() {
    constexpr int tokens = 65537, heads = 4;
    std::vector<float> query(std::size_t(tokens) * heads, 0), rows(tokens), sinks(heads, 0);
    for (int token = 0; token < tokens; ++token) {
        rows[token] = float(token % 257 - 128) / 128.0F;
    }
    auto device_query = to_device_bf16(query), device_rows = to_device_bf16(rows);
    auto device_sinks = to_device(sinks), device_ring = to_device_bf16(std::vector<float>{29});
    Tensor input(device_query.p, DType::BF16, {1, heads, tokens});
    Tensor chunk(device_rows.p, DType::BF16, {1, tokens});
    Tensor ring(device_ring.p, DType::BF16, {1, 1, 1});
    Tensor sink(device_sinks.p, DType::FP32, {heads});
    for (const auto& profile : arithmetic_profiles) {
        if (profile.mma) { continue; }
        GuardedDeviceBuffer device_output(std::size_t(tokens) * heads * 2);
        Tensor output(device_output.data(), DType::BF16, {1, heads, tokens});
        ops::sparse_mqa_prefill(input, ring, chunk, 0, sink, 1, nullptr, nullptr, nullptr,
                               1.0F, output, nullptr, profile.precision, profile.fp64_partitioned);
        cuda_synchronize();
        const auto actual = from_device<std::uint16_t>(device_output.data(), query.size());
        for (int token = 0; token < tokens; ++token) {
            for (int head = 0; head < heads; ++head) {
                require(actual[std::size_t(token) * heads + head] == f32_to_bf16(rows[token] / 2),
                        "prefill grid-stride traversal missed a job or changed its exact result");
            }
        }
        require(device_output.verify_guards("prefill grid stride") == 0,
                "prefill grid stride overwrote guards");
    }
    std::printf("Sparse MQA prefill capped-grid traversal: PASS\n");
}

}

int main(int argc, char** argv) {
    try {
        if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--geometry-only")) {
            throw std::invalid_argument("usage: infernix_sparse_mqa_prefill_test [--geometry-only]");
        }
        cpu_geometry();
        if (argc == 2) { return 0; }
        if (cuda_unavailable()) { return 77; }
        const auto* device = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        cuda_check(cudaSetDevice(device ? std::stoi(device) : 0), "select CUDA device");
        const Case cases[] = {
            {1, 1, 1, 1, 1, 0, 0, false},
            {1, 3, 19, 1, 1, 0, 9, true},
            {31, 3, 23, 7, 7, 6, 13, true},
            {32, 2, 19, 17, 7, 0, 0, false},
            {33, 3, 23, 7, 3, 31, 17, false},
            {65, 5, 9, 17, 17, 16, 23, true, -1000},
            {65, 3, 35, 17, 17, 16, 23, true},
            {511, 3, 3, 128, 128, 127, 0, false},
            {512, 64, 3, 128, 128, 127, 0, false},
            {512, 64, 3, 128, 128, 127, 512, false},
            {512, 64, 129, 128, 128, 127, 512, true},
            {512, 64, 257, 128, 128, 255, 512, true},
            {512, 64, 3, 256, 128, 255, 512, true, 0, false, 2},
            {128, 32, 9, 129, 128, 0, 512, true, 1000, false, 2},
            {1, 1, 11, 7, 7, 0, 8, true, 0, false, 1},
            {33, 3, 19, 7, 7, std::numeric_limits<std::int32_t>::max() - 18, 13, true},
            {33, 3, 9, 7, 7, 6, 13, true, 0, true},
        };
        for (const auto& config : cases) { attention(config); }
        for (int tokens = 1; tokens <= 6; ++tokens) {
            attention({tokens, 3, tokens, 7, 7, 6, 13, true});
            attention({512, 64, tokens, 128, 128, 0, 512, true, 0, false, 2});
            attention({512, 64, tokens, 128, 128, 127, 512, true, 0, false, 2});
            attention({512, 64, tokens, 256, 128, 255, 512, false});
        }
        grid_stride();
        std::printf("Sparse MQA prefill qualification: PASS; worst FP64-oracle ratio=%.9g\n",
                    worst_ratio);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
