#include "core/decode_graph.h"
#include "infernix/ops/sparse_mqa.h"
#include "ops/op_tester.h"
#include "ops/sparse_mqa/candidate.h"

#include <array>
#include <chrono>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr int profile_count = 7;
constexpr std::array<const char*, profile_count> names{
    "baseline", "candidate-baseline", "lane0", "fp32-partitioned", "fp32-serial", "fp64-one-warp",
    "fp64-partitioned"};
std::array<double, profile_count> worst_ratio{};
std::array<std::size_t, profile_count> failures{};
std::size_t partitioned_difference_cases = 0, partitioned_difference_words = 0;
double partitioned_difference_max_abs = 0;
int case_count = 0;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct Spec {
    int width = 512, heads = 64, tokens = 1, ring = 17, window_size = 9;
    int compressed_rows = 13, selected_count = 23, position = -1, valid = -1;
    int pattern = 0, mask = 0;
    bool pitched = false, mixed_sinks = true, prefix_selected = false;
    float sink = 0;
};

struct Fixture {
    Spec spec;
    int query_pitch, output_pitch, window_pitch, compressed_pitch;
    float scale;
    std::vector<std::uint16_t> query, window, compressed;
    std::vector<std::int32_t> positions, sequences, selected;
    std::vector<float> sinks;

    explicit Fixture(Spec value)
        : spec(value), query_pitch(value.width * value.heads + (value.pitched ? 7 : 0)),
          output_pitch(value.width * value.heads + (value.pitched ? 11 : 0)),
          window_pitch(value.width * value.ring + (value.pitched ? 9 : 0)),
          compressed_pitch(value.width * value.compressed_rows + (value.pitched ? 13 : 0)),
          scale(value.pattern ? std::ldexp(1.0F, -120) : 1.0F / std::sqrt(float(value.width))),
          query(static_cast<std::size_t>(query_pitch) * value.tokens, 0xa5a5),
          window(static_cast<std::size_t>(window_pitch) * 3, 0xa5a5),
          compressed(static_cast<std::size_t>(compressed_pitch) * 3, 0xa5a5),
          positions(value.tokens), sequences(value.tokens),
          selected(value.mask == 1 ? 0 : static_cast<std::size_t>(value.selected_count) *
                                            value.tokens, -1), sinks(value.heads) {
        std::mt19937 generator(7919 + value.width * 17 + value.heads * 3 + value.tokens);
        std::uniform_real_distribution<float> random(-1.0F, 1.0F);
        const std::array<int, 6> samples{value.ring, 0, 1, value.ring - 1,
                                        value.ring * 2, 1048575};
        for (int token = 0; token < value.tokens; ++token) {
            positions[token] = value.position >= 0 ? value.position : samples[token % 6];
            sequences[token] = (token * 2 + 1) % 3;
            for (int head = 0; head < value.heads; ++head) {
                for (int feature = 0; feature < value.width; ++feature) {
                    const float sign = (feature + head + token) % 2 ? -1.0F : 1.0F;
                    const int exponent = (feature * 37 + head * 11 + token * 7) % 121 - 60;
                    query[static_cast<std::size_t>(token) * query_pitch + head * value.width +
                          feature] = f32_to_bf16(value.pattern ? std::ldexp(sign, exponent)
                                                              : random(generator));
                }
            }
            if (value.valid >= 0) {
                require(value.valid <= value.selected_count && value.valid <= value.compressed_rows,
                        "selected count exceeds capacity");
                for (int index = 0; index < value.valid; ++index) {
                    selected[static_cast<std::size_t>(token) * value.selected_count +
                             (value.prefix_selected ? index : (index * 37 + 11) % value.selected_count)] = index;
                }
            } else if (value.mask == 0) {
                for (int index = 0; index < value.selected_count; ++index) {
                    selected[static_cast<std::size_t>(token) * value.selected_count + index] =
                        index % 4 == 0 ? -1 : ((index - 1) / 2 + token) % value.compressed_rows;
                }
            }
        }
        for (int head = 0; head < value.heads; ++head) {
            sinks[head] = value.mixed_sinks ? float((head % 3 - 1) * 100) : value.sink;
        }
        const auto populate = [&](std::vector<std::uint16_t>& bank, int rows, int pitch,
                                  bool compressed_bank) {
            for (int sequence = 0; sequence < 3; ++sequence) {
                for (int row = 0; row < rows; ++row) {
                    for (int feature = 0; feature < value.width; ++feature) {
                        float sample = random(generator);
                        if (value.pattern) {
                            const float sign = feature % 2 ? -1.0F : 1.0F;
                            const int exponent = (feature * 29 + row * 17 + sequence * 7) % 121 - 60;
                            sample = std::ldexp(sign, exponent);
                            if (value.pattern == 2) {
                                if (!compressed_bank || row == 3 || row == 5) { sample = 0; }
                                else if (row < 2) { sample = sign * 0.25F; }
                            }
                        }
                        bank[static_cast<std::size_t>(sequence) * pitch + row * value.width +
                             feature] = f32_to_bf16(sample);
                    }
                }
            }
        };
        populate(window, value.ring, window_pitch, false);
        populate(compressed, value.compressed_rows, compressed_pitch, true);
    }

    std::size_t output_words() const {
        return static_cast<std::size_t>(output_pitch) * spec.tokens;
    }

    std::string label() const {
        return "D=" + std::to_string(spec.width) + " H=" + std::to_string(spec.heads) +
               " T=" + std::to_string(spec.tokens) + " pitch=" + std::to_string(spec.pitched) +
               " pattern=" + std::to_string(spec.pattern) + " mask=" + std::to_string(spec.mask);
    }
};

template <class Value>
struct GuardedInput {
    const std::vector<Value>& host;
    GuardedDeviceBuffer buffer;
    explicit GuardedInput(const std::vector<Value>& value)
        : host(value), buffer(value.size() * sizeof(Value)) {
        buffer.copy_from_host(value.data(), value.size() * sizeof(Value));
    }
    void verify(const char* label) const {
        std::vector<Value> actual(host.size());
        buffer.copy_to_host(actual.data(), actual.size() * sizeof(Value));
        require(actual == host && buffer.verify_guards(label) == 0, label);
    }
};

struct Stream {
    cudaStream_t value = nullptr;
    Stream() {
        cuda_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create MQA stream");
    }
    ~Stream() { (void)cudaStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct Uploaded {
    const Fixture& host;
    GuardedInput<std::uint16_t> query, window, compressed;
    GuardedInput<std::int32_t> positions, sequences, selected;
    GuardedInput<float> sinks;
    std::array<GuardedDeviceBuffer, profile_count> buffers;
    Tensor input, window_bank, compressed_bank, pos, seq, list, sink_values;
    std::array<Tensor, profile_count> outputs;

    explicit Uploaded(const Fixture& value)
        : host(value), query(value.query), window(value.window), compressed(value.compressed),
          positions(value.positions), sequences(value.sequences), selected(value.selected),
          sinks(value.sinks),
          buffers{GuardedDeviceBuffer(value.output_words() * 2),
                  GuardedDeviceBuffer(value.output_words() * 2),
                  GuardedDeviceBuffer(value.output_words() * 2),
                  GuardedDeviceBuffer(value.output_words() * 2),
                  GuardedDeviceBuffer(value.output_words() * 2),
                  GuardedDeviceBuffer(value.output_words() * 2),
                  GuardedDeviceBuffer(value.output_words() * 2)},
          input(query.buffer.data(), DType::BF16,
                {value.spec.width, value.spec.heads, value.spec.tokens}),
          window_bank(window.buffer.data(), DType::BF16, {value.spec.width, value.spec.ring, 3}),
          compressed_bank(compressed.buffer.data(), DType::BF16,
                          {value.spec.width, value.spec.compressed_rows, 3}),
          pos(positions.buffer.data(), DType::I32, {value.spec.tokens}),
          seq(sequences.buffer.data(), DType::I32, {value.spec.tokens}),
          sink_values(sinks.buffer.data(), DType::FP32, {value.spec.heads}) {
        input.nb[2] = value.query_pitch * 2;
        window_bank.nb[2] = value.window_pitch * 2;
        compressed_bank.nb[2] = value.compressed_pitch * 2;
        if (!value.selected.empty()) {
            list = Tensor(selected.buffer.data(), DType::I32,
                          {value.spec.selected_count, value.spec.tokens});
        }
        for (int profile = 0; profile < profile_count; ++profile) {
            outputs[profile] = Tensor(buffers[profile].data(), DType::BF16,
                                      {value.spec.width, value.spec.heads, value.spec.tokens});
            outputs[profile].nb[2] = value.output_pitch * 2;
        }
        const auto input_bytes = (value.query.size() + value.window.size() +
                                  value.compressed.size()) * 2 +
                                 (value.positions.size() + value.sequences.size() +
                                  value.selected.size()) * 4 + value.sinks.size() * 4;
        require(input_bytes * 2 + value.output_words() * 2 * profile_count * 3 +
                    static_cast<std::size_t>(value.spec.width) * value.spec.heads *
                        value.spec.tokens * sizeof(double) + 1024 * 1024 < 100000000,
                "sparse MQA fixture exceeds 100 MB payload budget");
    }

    void launch(int profile, cudaStream_t stream, int token = -1) {
        auto query_view = token < 0 ? input : input.slice(2, token, 1);
        auto position_view = token < 0 ? pos : pos.slice(0, token, 1);
        auto sequence_view = token < 0 ? seq : seq.slice(0, token, 1);
        auto selected_view = token < 0 || host.selected.empty() ? list : list.slice(1, token, 1);
        auto output_view = token < 0 ? outputs[profile] : outputs[profile].slice(2, token, 1);
        const Tensor* bank = host.selected.empty() ? nullptr : &compressed_bank;
        const Tensor* rows = host.selected.empty() ? nullptr : &selected_view;
        if (profile == 0 || profile == 3) {
            ops::sparse_mqa(query_view, window_bank, position_view, sequence_view, sink_values,
                            host.spec.window_size, bank, rows, host.scale, output_view, stream,
                            profile == 3 ? ops::SparseMqaPrecision::fp32
                                         : ops::SparseMqaPrecision::fp64);
        } else {
            ops::detail::sparse_mqa_candidate(profile != 1 && profile != 5 && profile != 6, query_view,
                                             window_bank, position_view,
                                             sequence_view, sink_values, host.spec.window_size,
                                             bank, rows, host.scale, output_view, stream,
                                             profile == 4, false, profile == 5, profile == 6);
        }
    }

    void reset(int profile, cudaStream_t stream) {
        cuda_check(cudaMemsetAsync(buffers[profile].data(), 0xa5, host.output_words() * 2, stream),
                   "reset MQA output");
    }

    std::vector<std::uint16_t> read(int profile) const {
        std::vector<std::uint16_t> actual(host.output_words());
        buffers[profile].copy_to_host(actual.data(), actual.size() * 2);
        require(buffers[profile].verify_guards(names[profile]) == 0, "MQA output guard overwritten");
        for (int token = 0; token < host.spec.tokens; ++token) {
            for (int feature = host.spec.width * host.spec.heads; feature < host.output_pitch;
                 ++feature) {
                require(actual[static_cast<std::size_t>(token) * host.output_pitch + feature] ==
                            0xa5a5, "MQA output padding overwritten");
            }
        }
        return actual;
    }

    void verify_inputs() const {
        query.verify("MQA changed query/guards/padding");
        window.verify("MQA changed window/guards/padding");
        compressed.verify("MQA changed compressed bank/guards/padding");
        positions.verify("MQA changed positions/guards");
        sequences.verify("MQA changed sequences/guards");
        selected.verify("MQA changed selections/guards");
        sinks.verify("MQA changed sinks/guards");
    }
};

std::vector<double> closed_form(const Fixture& host) {
    const auto& spec = host.spec;
    std::vector<double> result(static_cast<std::size_t>(spec.width) * spec.heads * spec.tokens);
    for (int token = 0; token < spec.tokens; ++token) {
        std::vector<const std::uint16_t*> keys;
        for (int position = std::max(0, host.positions[token] - spec.window_size + 1);
             position <= host.positions[token]; ++position) {
            keys.push_back(host.window.data() +
                           static_cast<std::size_t>(host.sequences[token]) * host.window_pitch +
                           position % spec.ring * spec.width);
        }
        for (int index = 0; !host.selected.empty() && index < spec.selected_count; ++index) {
            const int row = host.selected[static_cast<std::size_t>(token) * spec.selected_count +
                                          index];
            if (row >= 0) {
                keys.push_back(host.compressed.data() +
                               static_cast<std::size_t>(host.sequences[token]) *
                                   host.compressed_pitch + row * spec.width);
            }
        }
        std::vector<double> scores(keys.size()), masses(keys.size());
        for (int head = 0; head < spec.heads; ++head) {
            double maximum = host.sinks[head];
            for (std::size_t row = 0; row < keys.size(); ++row) {
                double dot = 0;
                for (int feature = 0; feature < spec.width; ++feature) {
                    dot += double(bf16_to_f32(host.query[static_cast<std::size_t>(token) *
                                                            host.query_pitch +
                                                        head * spec.width + feature])) *
                           double(bf16_to_f32(keys[row][feature]));
                }
                scores[row] = dot * double(host.scale);
                maximum = std::max(maximum, scores[row]);
            }
            double denominator = std::exp(double(host.sinks[head]) - maximum);
            for (std::size_t row = 0; row < keys.size(); ++row) {
                masses[row] = std::exp(scores[row] - maximum);
                denominator += masses[row];
            }
            for (int feature = 0; feature < spec.width; ++feature) {
                double numerator = 0;
                for (std::size_t row = 0; row < keys.size(); ++row) {
                    numerator += masses[row] * double(bf16_to_f32(keys[row][feature]));
                }
                result[(static_cast<std::size_t>(token) * spec.heads + head) * spec.width +
                       feature] = numerator / denominator;
            }
        }
    }
    return result;
}

void check_bits(const Fixture& host, const std::vector<std::uint16_t>& actual,
                const std::vector<std::uint16_t>& expected, const char* context) {
    require(actual.size() == expected.size(), "MQA comparison size mismatch");
    for (std::size_t index = 0; index < actual.size(); ++index) {
        if (actual[index] != expected[index]) {
            std::fprintf(stderr, "BITWISE FAIL %s %s word=%zu got=%04x expected=%04x\n", context,
                         host.label().c_str(), index, unsigned(actual[index]),
                         unsigned(expected[index]));
            throw std::runtime_error("sparse MQA BF16 bitwise mismatch");
        }
    }
}

void check_oracle(const Fixture& host, int profile, const std::vector<std::uint16_t>& actual,
                  const std::vector<double>& ideal) {
    for (int token = 0; token < host.spec.tokens; ++token) {
        for (int head = 0; head < host.spec.heads; ++head) {
            for (int feature = 0; feature < host.spec.width; ++feature) {
                const auto logical = (static_cast<std::size_t>(token) * host.spec.heads + head) *
                                         host.spec.width + feature;
                const auto physical = static_cast<std::size_t>(token) * host.output_pitch +
                                      head * host.spec.width + feature;
                const double observed = bf16_to_f32(actual[physical]);
                const double ratio = std::abs(observed - ideal[logical]) /
                                     (2e-6 + std::abs(ideal[logical]) / 256);
                worst_ratio[profile] = std::isfinite(ratio)
                                           ? std::max(worst_ratio[profile], ratio)
                                           : std::numeric_limits<double>::infinity();
                if (!(ratio <= 1)) {
                    if (failures[profile] < 8) {
                        std::fprintf(stderr,
                                     "ORACLE FAIL %s %s token=%d head=%d d=%d got=%.17g "
                                     "ideal=%.17g criterion_ratio=%.17g\n",
                                     names[profile], host.label().c_str(), token, head, feature,
                                     observed, ideal[logical], ratio);
                    }
                    ++failures[profile];
                }
            }
        }
    }
}

void qualify(Uploaded& device) {
    const auto& host = device.host;
    const auto ideal = closed_form(host);
    const auto failures_before = failures;
    Stream stream;
    std::array<std::vector<std::uint16_t>, profile_count> eager;
    for (int profile = 0; profile < profile_count; ++profile) {
        device.reset(profile, stream.value);
        device.launch(profile, stream.value);
    }
    cuda_synchronize(stream.value);
    for (int profile = 0; profile < profile_count; ++profile) {
        eager[profile] = device.read(profile);
        check_oracle(host, profile, eager[profile], ideal);
    }
    check_bits(host, eager[1], eager[0], "candidate-baseline/public-baseline");
    check_bits(host, eager[2], eager[0], "lane0/public-baseline");
    check_bits(host, eager[5], eager[0], "fp64-one-warp/public-baseline");
    std::size_t difference_words = 0;
    double difference_max_abs = 0;
    for (int token = 0; token < host.spec.tokens; ++token) {
        for (int feature = 0; feature < host.spec.width * host.spec.heads; ++feature) {
            const auto index = static_cast<std::size_t>(token) * host.output_pitch + feature;
            if (eager[6][index] != eager[0][index]) {
                ++difference_words;
                const double difference = std::abs(double(bf16_to_f32(eager[6][index])) -
                                                   double(bf16_to_f32(eager[0][index])));
                difference_max_abs = std::isfinite(difference)
                                         ? std::max(difference_max_abs, difference)
                                         : std::numeric_limits<double>::infinity();
            }
        }
    }
    if (difference_words != 0) {
        ++partitioned_difference_cases;
        partitioned_difference_words += difference_words;
        partitioned_difference_max_abs = std::max(partitioned_difference_max_abs, difference_max_abs);
        std::printf("ORDER_DIFF fp64-partitioned/public-baseline %s bf16_words=%zu max_abs=%.17g "
                    "(informational; serial bitidentity not required)\n",
                    host.label().c_str(), difference_words, difference_max_abs);
    }
    if (case_count == 0) {
        for (const int profile : {5, 6}) {
            for (int conflict = 0; conflict < 4; ++conflict) {
                bool rejected = false;
                try {
                    ops::detail::sparse_mqa_candidate(
                        conflict == 0, device.input, device.window_bank, device.pos, device.seq,
                        device.sink_values, host.spec.window_size,
                        host.selected.empty() ? nullptr : &device.compressed_bank,
                        host.selected.empty() ? nullptr : &device.list, host.scale,
                        device.outputs[profile], stream.value, conflict == 1, conflict == 2,
                        profile == 5 || conflict == 3, profile == 6 || conflict == 3);
                } catch (const std::invalid_argument&) { rejected = true; }
                require(rejected, "FP64 candidate accepted conflicting profile flags");
            }
        }
    }
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    definition.capture(stream.value, [&] {
        for (int profile = 0; profile < profile_count; ++profile) {
            device.reset(profile, stream.value);
            device.launch(profile, stream.value);
        }
    });
    executable.instantiate(definition);
    for (int replay = 0; replay < 3; ++replay) {
        executable.launch(stream.value);
        cuda_synchronize(stream.value);
        for (int profile = 0; profile < profile_count; ++profile) {
            check_bits(host, device.read(profile), eager[profile], names[profile]);
        }
    }
    for (int token = 0; token < host.spec.tokens; ++token) {
        for (int profile = 0; profile < profile_count; ++profile) {
            device.reset(profile, stream.value);
            device.launch(profile, stream.value, token);
        }
        cuda_synchronize(stream.value);
        for (int profile = 0; profile < profile_count; ++profile) {
            std::vector<std::uint16_t> expected(host.output_words(), 0xa5a5);
            const auto begin = static_cast<std::size_t>(token) * host.output_pitch;
            std::copy_n(eager[profile].begin() + begin, host.spec.width * host.spec.heads,
                        expected.begin() + begin);
            check_bits(host, device.read(profile), expected, names[profile]);
        }
    }
    device.verify_inputs();
    ++case_count;
    std::printf("Sparse MQA uniform %s: %s; self-bitwise/graph/column/guards PASS\n",
                host.label().c_str(), failures_before == failures ? "PASS" : "ORACLE FAIL");
}

void qualify(Spec spec) {
    Fixture host(spec);
    Uploaded device(host);
    qualify(device);
}

void qualify_visible_bound(int visible) {
    Spec original;
    original.selected_count = original.compressed_rows = 512;
    original.valid = visible;
    original.position = std::max(0, 2 * visible - 1);
    original.prefix_selected = true;
    Spec bounded = original;
    bounded.selected_count = std::max(visible, 1);
    if (visible == 0) { bounded.mask = 1; }
    Fixture original_host(original), bounded_host(bounded);
    Uploaded original_device(original_host), bounded_device(bounded_host);
    Stream stream;
    original_device.reset(0, stream.value);
    bounded_device.reset(0, stream.value);
    original_device.launch(0, stream.value);
    bounded_device.launch(0, stream.value);
    cuda_synchronize(stream.value);
    check_bits(original_host, bounded_device.read(0), original_device.read(0),
               "visible-bound/public-fp64");
    original_device.verify_inputs();
    bounded_device.verify_inputs();
    std::printf("VISIBLE_BOUND valid=%d position=%d FP64 bitwise PASS\n", visible, original.position);
}

struct Events {
    cudaEvent_t begin = nullptr, end = nullptr;
    Events() {
        cuda_check(cudaEventCreate(&begin), "create MQA start event");
        try { cuda_check(cudaEventCreate(&end), "create MQA stop event"); }
        catch (...) { (void)cudaEventDestroy(begin); throw; }
    }
    ~Events() { (void)cudaEventDestroy(end); (void)cudaEventDestroy(begin); }
    Events(const Events&) = delete;
    Events& operator=(const Events&) = delete;
};

void benchmark(Spec spec, const std::chrono::steady_clock::time_point& deadline) {
    Fixture host(spec);
    Uploaded device(host);
    qualify(device);
    Stream stream;
    Events events;
    constexpr int measured_count = 6;
    constexpr std::array<int, measured_count> measured{0, 2, 4, 3, 5, 6};
    constexpr int rounds = 3, launches = 6;
    std::array<std::array<double, rounds>, measured_count> samples{};
    for (const int profile : measured) {
        for (int warmup = 0; warmup < 2; ++warmup) { device.launch(profile, stream.value); }
    }
    cuda_synchronize(stream.value);
    for (int round = 0; round < rounds; ++round) {
        for (int order = 0; order < measured_count; ++order) {
            require(std::chrono::steady_clock::now() < deadline,
                    "MQA benchmark exceeded bounded 30-second device budget");
            const int index = (round + order) % measured_count;
            cuda_check(cudaEventRecord(events.begin, stream.value), "record MQA start");
            for (int launch = 0; launch < launches; ++launch) {
                device.launch(measured[index], stream.value);
            }
            cuda_check(cudaEventRecord(events.end, stream.value), "record MQA stop");
            cuda_check(cudaEventSynchronize(events.end), "wait MQA timing");
            float milliseconds = 0;
            cuda_check(cudaEventElapsedTime(&milliseconds, events.begin, events.end),
                       "read MQA timing");
            samples[index][round] = double(milliseconds) * 1000 / launches;
        }
    }
    std::array<double, measured_count> median{};
    for (int index = 0; index < measured_count; ++index) {
        std::sort(samples[index].begin(), samples[index].end());
        median[index] = samples[index][rounds / 2];
    }
    std::printf("TIMING D=512 H=64 T=1 W=%d ring=%d K=%d C=%d position=%d valid=%d "
                "baseline_us=%.6f lane0_us=%.6f fp32_serial_us=%.6f fp32_us=%.6f "
                "ratio_lane0/baseline=%.6f ratio_fp32/baseline=%.6f "
                "fp64_one_warp_us=%.6f ratio_fp64_one_warp/baseline=%.6f "
                "fp64_partitioned_us=%.6f ratio_fp64_partitioned/baseline=%.6f\n",
                spec.window_size, spec.ring, spec.selected_count, spec.compressed_rows,
                spec.position, spec.valid, median[0], median[1], median[2], median[3],
                median[1] / median[0], median[3] / median[0], median[4], median[4] / median[0],
                median[5], median[5] / median[0]);
    device.verify_inputs();
}

}

int main(int argc, char** argv) {
    try {
        require(argc <= 2, "usage: test_sparse_mqa_uniform [device]");
        if (cuda_unavailable()) { return 77; }
        const char* selected_device = argc == 2 ? argv[1] : std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        const std::string argument = selected_device ? selected_device : "0";
        std::size_t consumed = 0;
        const int device = std::stoi(argument, &consumed);
        require(device >= 0 && consumed == argument.size(), "invalid CUDA device argument");
        cuda_check(cudaSetDevice(device), "select CUDA device");
        cudaDeviceProp properties{};
        cuda_check(cudaGetDeviceProperties(&properties, device), "read CUDA device");
        std::printf("Sparse MQA uniform device=%d name=%s; pattern 0=random 1=exponents "
                    "2=late-exponents; mask 0=holes/repeats 1=absent 2=all-negative\n",
                    device, properties.name);
        for (const int width : std::array<int, 6>{1, 31, 32, 64, 127, 512}) {
            for (const int heads : std::array<int, 2>{3, 64}) {
                for (const int tokens : std::array<int, 3>{1, 2, 6}) {
                    Spec spec;
                    spec.width = width;
                    spec.heads = heads;
                    spec.tokens = tokens;
                    spec.pitched = tokens != 1;
                    qualify(spec);
                    spec.pattern = 1;
                    spec.pitched = !spec.pitched;
                    qualify(spec);
                }
            }
            for (const int mask : std::array<int, 3>{0, 1, 2}) {
                Spec spec;
                spec.width = width;
                spec.heads = 3;
                spec.tokens = 6;
                spec.pitched = true;
                spec.pattern = 2;
                spec.mask = mask;
                qualify(spec);
            }
        }
        for (const float sink : std::array<float, 3>{-100, 0, 100}) {
            Spec spec;
            spec.width = 1;
            spec.heads = 1;
            spec.tokens = 2;
            spec.ring = spec.window_size = 1;
            spec.pitched = true;
            spec.mixed_sinks = false;
            spec.sink = sink;
            qualify(spec);
        }
        Spec batched;
        batched.heads = 3;
        batched.tokens = 6;
        batched.ring = 256;
        batched.window_size = 128;
        batched.selected_count = batched.compressed_rows = 512;
        batched.pitched = true;
        qualify(batched);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(28);
        for (const int position : std::array<int, 4>{8, 64, 256, 511}) {
            Spec spec;
            spec.ring = 512;
            spec.window_size = 128;
            spec.selected_count = 2048;
            spec.compressed_rows = 128;
            spec.position = position;
            spec.valid = position / 4;
            spec.mixed_sinks = false;
            benchmark(spec, deadline);
        }
        for (const int valid : std::array<int, 5>{0, 16, 64, 128, 512}) {
            Spec spec;
            spec.ring = 512;
            spec.window_size = 128;
            spec.selected_count = spec.compressed_rows = 512;
            spec.position = 2048;
            spec.valid = valid;
            spec.mixed_sinks = false;
            benchmark(spec, deadline);
        }
        for (const int visible : std::array<int, 4>{0, 16, 64, 128}) {
            qualify_visible_bound(visible);
            Spec spec;
            spec.ring = 512;
            spec.window_size = 128;
            spec.selected_count = spec.compressed_rows = 512;
            spec.position = std::max(0, 2 * visible - 1);
            spec.valid = visible;
            spec.prefix_selected = true;
            spec.mixed_sinks = false;
            benchmark(spec, deadline);
            spec.selected_count = std::max(visible, 1);
            if (visible == 0) { spec.mask = 1; }
            benchmark(spec, deadline);
        }
        std::printf("ORDER_DIFF_TOTAL fp64-partitioned/public-baseline cases=%zu bf16_words=%zu "
                    "max_abs=%.17g (informational; serial bitidentity not required)\n",
                    partitioned_difference_cases, partitioned_difference_words,
                    partitioned_difference_max_abs);
        bool passed = true;
        for (int profile = 0; profile < profile_count; ++profile) {
            std::printf("ORACLE %s: %s failures=%zu worst_criterion_ratio=%.12g\n", names[profile],
                        failures[profile] ? "FAIL" : "PASS", failures[profile], worst_ratio[profile]);
            passed = passed && failures[profile] == 0;
        }
        std::printf("Sparse MQA uniform qualification: %s cases=%d device=%d\n",
                    passed ? "PASS" : "FAIL", case_count, device);
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Sparse MQA uniform: FAIL: %s\n", error.what());
        return 1;
    }
}
