#include "artifact/reader.h"
#include "core/decode_graph.h"
#include "core/weight_view.h"
#include "models/deepseek_v41/cpu/canonical_expert.h"
#include "models/deepseek_v41/expert.h"
#include "models/deepseek_v41/gguf_storage.h"
#include "ops/linear/gguf/blocks_cpu.h"
#include "ops/op_tester.h"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <tuple>

using namespace infernix;
using namespace infernix::models::deepseek_v41;
using namespace infernix::test;

namespace {

double worst_projection = 0, worst_activation = 0;
int cases           = 0;
int canonical_cases = 0, canonical_grouped_cases = 0;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expert accepted malformed metadata");
}

struct Matrix {
    WeightGeometry geometry;
    std::vector<std::byte> bytes;
};

Weight view(const Matrix& matrix, const DeviceBuffer& device) {
    const WeightParent parent{matrix.geometry, static_cast<const std::byte*>(device.p)};
    return native_weight({matrix.geometry.shape, {{&parent, 0, matrix.geometry.elements}}});
}

Weight host_view(const Matrix& matrix) {
    const WeightParent parent{matrix.geometry, matrix.bytes.data()};
    return native_weight({matrix.geometry.shape, {{&parent, 0, matrix.geometry.elements}}});
}

bool canonical_format(QType format) {
    return format == QType::GGUF_IQ1_M || format == QType::GGUF_IQ2_XXS ||
           format == QType::GGUF_IQ2_XS || format == QType::GGUF_IQ2_S ||
           format == QType::GGUF_IQ3_XXS || format == QType::GGUF_IQ3_S ||
           format == QType::GGUF_MXFP4;
}

std::vector<float> expert_input(int hidden, int tokens, bool zero) {
    std::vector<float> input(std::size_t(hidden) * tokens);
    if (!zero) { fill_uniform(input, 889 + hidden + tokens, -1, 1); }
    round_to_bf16(input);
    return input;
}

struct ScopedCanonicalKernel {
    cpu::CanonicalCpuKernel saved = cpu::canonical_cpu_default_kernel();

    explicit ScopedCanonicalKernel(cpu::CanonicalCpuKernel kernel) {
        cpu::set_canonical_cpu_default_kernel(kernel);
        require(cpu::canonical_cpu_default_kernel() == kernel,
                "canonical expert default kernel override ignored");
    }

    ~ScopedCanonicalKernel() { cpu::set_canonical_cpu_default_kernel(saved); }
};

void exact_canonical(std::span<const float> storage, std::span<const std::uint32_t> expected,
                     int tokens, unsigned workers, std::size_t job, const char* route) {
    require(storage.size() == expected.size() + 2, "canonical expert output extent mismatch");
    require(storage.front() == 777.0F && storage.back() == 777.0F,
            "canonical expert corrupted host output guards");
    for (std::size_t index = 0; index < expected.size(); ++index) {
        const auto actual = std::bit_cast<std::uint32_t>(storage[index + 1]);
        if (actual != expected[index]) {
            std::fprintf(stderr,
                         "Canonical CPU/GPU %s T=%d workers=%u job=%zu element=%zu "
                         "CPU=%08x GPU=%08x\n",
                         route, tokens, workers, job, index, actual, expected[index]);
            throw std::runtime_error("canonical expert output is not bitwise equal to GPU");
        }
    }
}

bool qualify_canonical(const Matrix& gate, const Matrix& up, const Matrix& down,
                       std::span<const std::uint16_t> input,
                       std::span<const std::uint32_t> expected, int tokens, float limit) {
    if (tokens != 1 && tokens != 2 && tokens != 5) { return false; }
    if (!canonical_format(gate.geometry.format) || !canonical_format(up.geometry.format) ||
        !canonical_format(down.geometry.format)) {
        std::printf("Canonical CPU/GPU T=%d formats=%u/%u/%u: SKIP CPU-only comparison "
                    "(unsupported CPU qtype; GPU checks retained)\n",
                    tokens, unsigned(gate.geometry.format), unsigned(up.geometry.format),
                    unsigned(down.geometry.format));
        return false;
    }
    if (!cpu::canonical_projection_avx2_available()) {
        std::puts("Canonical CPU/GPU: SKIP CPU-only comparison (AVX2 unavailable)");
        return false;
    }
    const auto original_gate = gate.bytes, original_up = up.bytes, original_down = down.bytes;
    const std::vector<std::uint16_t> original_input(input.begin(), input.end());
    std::vector<float> storage(expected.size() + 2, 777.0F);
    const auto output          = std::span(storage).subspan(1, expected.size());
    const auto original_kernel = cpu::canonical_cpu_default_kernel();
    for (const auto mode : {cpu::CanonicalCpuKernel::tile, cpu::CanonicalCpuKernel::fused}) {
        if (mode == cpu::CanonicalCpuKernel::fused && !cpu::canonical_fused_avx2_available()) {
            std::puts(
                "Canonical CPU/GPU: SKIP fused mode only (required CPU features unavailable)");
            continue;
        }
        const ScopedCanonicalKernel kernel(mode);
        const auto* route = mode == cpu::CanonicalCpuKernel::fused ? "single fused" : "single tile";
        for (const unsigned workers : {1U, 10U}) {
            std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
            cpu::canonical_expert_avx2(host_view(gate), host_view(up), host_view(down), input,
                                       output, tokens, limit, workers);
            exact_canonical(storage, expected, tokens, workers, 0, route);
            require(gate.bytes == original_gate && up.bytes == original_up &&
                        down.bytes == original_down &&
                        std::equal(input.begin(), input.end(), original_input.begin()),
                    "canonical expert changed original host weight or BF16 input bytes");
        }
        std::printf("Canonical CPU/GPU %s H=%llu W=%llu T=%d formats=%u/%u/%u: "
                    "workers=1/10 bitwise PASS\n",
                    route, static_cast<unsigned long long>(gate.geometry.shape[1]),
                    static_cast<unsigned long long>(gate.geometry.shape[0]), tokens,
                    unsigned(gate.geometry.format), unsigned(up.geometry.format),
                    unsigned(down.geometry.format));
    }
    require(cpu::canonical_cpu_default_kernel() == original_kernel,
            "canonical expert qualification changed the default CPU kernel");
    ++canonical_cases;
    return true;
}

void product(const Matrix& matrix, const std::vector<float>& input,
             const std::vector<float>& actual, int tokens, int pitch, int offset) {
    const int rows       = static_cast<int>(matrix.geometry.shape[0]),
              columns    = static_cast<int>(matrix.geometry.shape[1]);
    const auto row_bytes = matrix.bytes.size() / rows;
    const double gamma =
        double(columns) * std::ldexp(1.0, -24) / (1 - double(columns) * std::ldexp(1.0, -24));
    std::vector<float> decoded(columns);
    for (int row = 0; row < rows; ++row) {
        ops::gguf::decode_blocks(matrix.geometry.format,
                                 std::span<const std::byte>(matrix.bytes)
                                     .subspan(std::size_t(row) * row_bytes, row_bytes),
                                 decoded);
        for (int token = 0; token < tokens; ++token) {
            double ideal = 0, absolute = 0;
            for (int feature = 0; feature < columns; ++feature) {
                const double term =
                    double(decoded[feature]) * input[std::size_t(token) * columns + feature];
                ideal += term;
                absolute += std::abs(term);
            }
            const auto value       = actual[std::size_t(token) * pitch + offset + row];
            const double bound     = gamma * absolute;
            const double criterion = bound == 0 ? (double(value) == ideal ? 0 : INFINITY)
                                                : std::abs(double(value) - ideal) / bound;
            worst_projection       = std::max(worst_projection, criterion);
            require(std::isfinite(value) && criterion <= 1,
                    "expert stage failed complete FP64 matrix-product oracle");
        }
    }
}

std::vector<std::uint32_t> qualify(const Matrix& gate, const Matrix& up, const Matrix& down,
                                   int tokens, bool zero) {
    const int hidden      = static_cast<int>(gate.geometry.shape[1]),
              width       = static_cast<int>(gate.geometry.shape[0]);
    constexpr float limit = 10;
    const auto input      = expert_input(hidden, tokens, zero);
    auto device_input = to_device_bf16(input), device_gate = to_device(gate.bytes),
         device_up = to_device(up.bytes), device_down = to_device(down.bytes);
    const auto gate_view = view(gate, device_gate), up_view = view(up, device_up),
               down_view = view(down, device_down);
    const ExpertBlock expert(gate_view, up_view, down_view, limit);
    GuardedDeviceBuffer gate_up(std::size_t(2) * width * tokens * 4),
        middle(std::size_t(width) * tokens * 2), output(std::size_t(hidden) * tokens * 4);
    Tensor x(device_input.p, DType::BF16, {hidden, tokens}),
        projected(gate_up.data(), DType::FP32, {2 * width, tokens}),
        activation(middle.data(), DType::BF16, {width, tokens}),
        out(output.data(), DType::FP32, {hidden, tokens});
    const auto launch = [&](cudaStream_t stream) {
        expert.execute(x, projected, activation, out, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    const auto actual_gate_up = from_device<float>(projected.data, std::size_t(2) * width * tokens);
    const auto actual_activation =
        from_device<std::uint16_t>(activation.data, std::size_t(width) * tokens);
    const auto actual        = from_device<float>(out.data, std::size_t(hidden) * tokens);
    const auto gate_up_words = from_device<std::uint32_t>(projected.data, actual_gate_up.size()),
               output_words  = from_device<std::uint32_t>(out.data, actual.size());
    product(gate, input, actual_gate_up, tokens, 2 * width, 0);
    product(up, input, actual_gate_up, tokens, 2 * width, width);
    std::vector<float> represented(actual_activation.size());
    for (int token = 0; token < tokens; ++token) {
        for (int feature = 0; feature < width; ++feature) {
            const double gate_value =
                std::min(double(bf16_to_f32(f32_to_bf16(
                             actual_gate_up[std::size_t(token) * 2 * width + feature]))),
                         double(limit));
            const double up_value =
                std::clamp(double(bf16_to_f32(f32_to_bf16(
                               actual_gate_up[std::size_t(token) * 2 * width + width + feature]))),
                           -double(limit), double(limit));
            const double silu =
                gate_value >= 0 ? gate_value / (1 + std::exp(-gate_value))
                                : gate_value * std::exp(gate_value) / (1 + std::exp(gate_value));
            const double ideal = silu * up_value;
            const auto index   = std::size_t(token) * width + feature;
            represented[index] = bf16_to_f32(actual_activation[index]);
            const double criterion =
                std::abs(double(represented[index]) - ideal) / (std::abs(ideal) / 256 + 1e-6);
            worst_activation = std::max(worst_activation, criterion);
            require(std::isfinite(represented[index]) && criterion <= 1,
                    "expert activation failed FP64 oracle after semantic BF16 casts");
        }
    }
    product(down, represented, actual, tokens, hidden, 0);
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "expert graph stream");
    try {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        definition.capture(stream, [&] { launch(stream); });
        executable.instantiate(definition);
        for (int repeat = 0; repeat < 3; ++repeat) { executable.launch(stream); }
        cuda_synchronize(stream);
    } catch (...) {
        (void)cudaStreamDestroy(stream);
        throw;
    }
    cuda_check(cudaStreamDestroy(stream), "destroy expert graph stream");
    require(from_device<float>(out.data, actual.size()) == actual &&
                from_device<float>(projected.data, actual_gate_up.size()) == actual_gate_up &&
                from_device<std::uint16_t>(activation.data, actual_activation.size()) ==
                    actual_activation,
            "expert graph changed represented intermediates or output");
    for (const auto token : {0, tokens / 2, tokens - 1}) {
        Tensor one_x(static_cast<std::uint16_t*>(x.data) + std::size_t(token) * hidden, DType::BF16,
                     {hidden, 1});
        Tensor one_gu(projected.data, DType::FP32, {2 * width, 1}),
            one_mid(activation.data, DType::BF16, {width, 1}),
            one_out(out.data, DType::FP32, {hidden, 1});
        expert.execute(one_x, one_gu, one_mid, one_out, nullptr);
        cuda_synchronize();
        const auto one            = from_device<float>(one_out.data, hidden);
        const auto one_activation = from_device<std::uint16_t>(one_mid.data, width);
        require(std::equal(one.begin(), one.end(), actual.begin() + std::size_t(token) * hidden) &&
                    std::equal(one_activation.begin(), one_activation.end(),
                               actual_activation.begin() + std::size_t(token) * width),
                "expert single-column and batch outputs differ");
    }
    for (const int mode : {0, 1, 2}) {
        for (const bool fast_projection : {false, true}) {
            const ExpertBlock selected_expert(gate_view, up_view, down_view, limit,
                                              fast_projection);
            const auto selected_launch = [&](cudaStream_t selected_stream) {
                selected_expert.execute(x, projected, activation, out, selected_stream, mode);
            };
            const auto check_bits = [&] {
                require(from_device<std::uint32_t>(projected.data, gate_up_words.size()) ==
                                gate_up_words &&
                            from_device<std::uint16_t>(activation.data, actual_activation.size()) ==
                                actual_activation &&
                            from_device<std::uint32_t>(out.data, output_words.size()) ==
                                output_words,
                        "expert GEMV v2 mode/fast flag changed gate/up, BF16 activation or output "
                        "bits");
            };
            const auto poison = [&] {
                gate_up.fill(0xff);
                middle.fill(0xff);
                output.fill(0xff);
            };
            poison();
            selected_launch(nullptr);
            cuda_synchronize();
            check_bits();
            cudaStream_t selected_stream = nullptr;
            cuda_check(cudaStreamCreateWithFlags(&selected_stream, cudaStreamNonBlocking),
                       "expert GEMV v2 graph stream");
            try {
                DecodeGraphDefinition definition;
                DecodeGraphExecutable executable;
                definition.capture(selected_stream, [&] { selected_launch(selected_stream); });
                executable.instantiate(definition);
                for (int repeat = 0; repeat < 3; ++repeat) {
                    poison();
                    executable.launch(selected_stream);
                    cuda_synchronize(selected_stream);
                    check_bits();
                }
            } catch (...) {
                (void)cudaStreamDestroy(selected_stream);
                throw;
            }
            cuda_check(cudaStreamDestroy(selected_stream), "destroy expert GEMV v2 graph stream");
        }
    }
    require(from_device<std::byte>(device_gate, gate.bytes.size()) == gate.bytes &&
                from_device<std::byte>(device_up, up.bytes.size()) == up.bytes &&
                from_device<std::byte>(device_down, down.bytes.size()) == down.bytes,
            "expert changed original weight bytes");
    std::vector<std::uint16_t> input_words(input.size());
    for (std::size_t index = 0; index < input.size(); ++index) {
        input_words[index] = f32_to_bf16(input[index]);
    }
    require(from_device<std::uint16_t>(device_input, input_words.size()) == input_words,
            "expert changed input");
    if (qualify_canonical(gate, up, down, input_words, output_words, tokens, limit)) {
        launch(nullptr);
        cuda_synchronize();
        require(from_device<std::uint32_t>(projected.data, gate_up_words.size()) == gate_up_words &&
                    from_device<std::uint16_t>(activation.data, actual_activation.size()) ==
                        actual_activation &&
                    from_device<std::uint32_t>(out.data, output_words.size()) == output_words,
                "canonical CPU qualification changed default GPU expert output bits");
    }
    require(gate_up.verify_guards("expert gate/up") == 0 &&
                middle.verify_guards("expert activation") == 0 &&
                output.verify_guards("expert output") == 0,
            "expert corrupted device guards");
    rejects([&] { ExpertBlock invalid(gate_view, up_view, down_view, 0); });
    auto wrong_down = down_view;
    wrong_down.k += 1;
    rejects([&] { ExpertBlock invalid(gate_view, up_view, wrong_down, limit); });
    auto wrong_input = x;
    wrong_input.ne[0] += 1;
    rejects([&] { expert.execute(wrong_input, projected, activation, out, nullptr); });
    rejects([&] { expert.execute(x, projected, activation, out, nullptr, -1); });
    rejects([&] { expert.execute(x, projected, activation, out, nullptr, 3); });
    ++cases;
    std::printf("Native expert H=%d W=%d T=%d formats=%u/%u/%u zero=%d: FP64 stages, BF16 seams, "
                "graphs, batch, bitwise GEMV v2 OFF/Fused/Plain fast=0/1 PASS\n",
                hidden, width, tokens, unsigned(gate.geometry.format), unsigned(up.geometry.format),
                unsigned(down.geometry.format), zero);
    return output_words;
}

Matrix synthetic(int rows, int columns, int seed, QType format = QType::GGUF_Q8_0) {
    auto geometry = weight_geometry(
        format, QuantLayout::GgufBlocks,
        std::array<std::uint64_t, 2>{static_cast<unsigned>(rows), static_cast<unsigned>(columns)});
    std::vector<std::byte> bytes(geometry.bytes);
    const auto block          = gguf_block_shape(format);
    const std::uint16_t scale = 0x2800;
    for (std::size_t offset = 0; offset < bytes.size(); offset += block.bytes) {
        for (std::size_t code = 0; code < block.bytes; ++code) {
            bytes[offset + code] = std::byte((offset * 7 + code * 13 + seed) % 256);
        }
        if (format == QType::GGUF_MXFP4) {
            bytes[offset] = std::byte{120}; // E8M0 scale 2^-8
        } else if (format == QType::GGUF_IQ1_M) {
            for (int part = 0; part < 4; ++part) {
                std::uint16_t word;
                auto* packed = bytes.data() + offset + 48 + 2 * part;
                std::memcpy(&word, packed, 2);
                word = (word & 0x0fffU) | (((scale >> (4 * part)) & 15U) << 12);
                std::memcpy(packed, &word, 2);
            }
        } else {
            std::memcpy(bytes.data() + offset, &scale, 2);
            if (format == QType::GGUF_Q5_K) { std::memcpy(bytes.data() + offset + 2, &scale, 2); }
        }
    }
    return {std::move(geometry), std::move(bytes)};
}

void grouped_canonical_cases() {
    const std::array formats{QType::GGUF_IQ1_M, QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XS};
    std::array<std::array<Matrix, 3>, 3> experts;
    for (std::size_t job = 0; job < experts.size(); ++job) {
        experts[job] = {synthetic(256, 512, 1 + int(job) * 31, formats[job]),
                        synthetic(256, 512, 7 + int(job) * 31, formats[(job + 1) % 3]),
                        synthetic(512, 256, 13 + int(job) * 31, formats[(job + 2) % 3])};
    }
    const auto originals = experts;
    for (const int tokens : {1, 2, 5}) {
        const auto values = expert_input(512, tokens, false);
        std::vector<std::uint16_t> input(values.size());
        for (std::size_t index = 0; index < input.size(); ++index) {
            input[index] = f32_to_bf16(values[index]);
        }
        const auto original_input = input;
        std::array<std::vector<std::uint32_t>, 3> expected;
        std::array<std::vector<float>, 3> storage;
        std::array<cpu::CanonicalExpertJob, 3> jobs;
        for (std::size_t job = 0; job < experts.size(); ++job) {
            const auto& weights = experts[job];
            expected[job]       = qualify(weights[0], weights[1], weights[2], tokens, false);
            storage[job].assign(expected[job].size() + 2, 777.0F);
            jobs[job] = {host_view(weights[0]), host_view(weights[1]), host_view(weights[2]), input,
                         std::span(storage[job]).subspan(1, expected[job].size())};
        }
        if (!cpu::canonical_projection_avx2_available()) { continue; }
        const auto original_kernel = cpu::canonical_cpu_default_kernel();
        const auto original_reuse = cpu::canonical_cpu_default_batch_reuse();
        for (const auto mode : {cpu::CanonicalCpuKernel::tile, cpu::CanonicalCpuKernel::fused}) {
            if (mode == cpu::CanonicalCpuKernel::fused && !cpu::canonical_fused_avx2_available()) {
                continue;
            }
            const auto* route =
                mode == cpu::CanonicalCpuKernel::fused ? "grouped fused" : "grouped tile";
            for (const unsigned workers : {1U, 10U}) {
                for (int repeat = 0; repeat < 2; ++repeat) {
                    for (auto& job : jobs) {
                        std::fill(job.output_tn.begin(), job.output_tn.end(),
                                  std::numeric_limits<float>::quiet_NaN());
                    }
                    const bool batch_reuse = repeat != 0;
                    cpu::canonical_experts_avx2(jobs, tokens, 10.0F,
                                               {workers, false, mode, batch_reuse});
                    require(cpu::canonical_cpu_default_kernel() == original_kernel,
                            "grouped canonical experts changed the default CPU kernel");
                    require(cpu::canonical_cpu_default_batch_reuse() == original_reuse,
                            "grouped canonical experts changed the default batch mode");
                    std::printf("grouped_cpu_batch_reuse mode=%s tokens=%d workers=%u reuse=%d\n",
                                route, tokens, workers, batch_reuse ? 1 : 0);
                    for (std::size_t job = 0; job < jobs.size(); ++job) {
                        exact_canonical(storage[job], expected[job], tokens, workers, job, route);
                        for (std::size_t projection = 0; projection < 3; ++projection) {
                            require(experts[job][projection].bytes ==
                                        originals[job][projection].bytes,
                                    "grouped canonical experts changed original host weight bytes");
                        }
                    }
                    require(input == original_input,
                            "grouped canonical experts changed shared BF16 input bytes");
                }
            }
            std::printf("Canonical CPU/GPU %s H=512 W=256 T=%d jobs=3: "
                        "mixed IQ1_M/IQ2_XXS/IQ2_XS workers=1/10 bitwise PASS\n",
                        route, tokens);
        }
        ++canonical_grouped_cases;
    }
}

void actual(const std::filesystem::path& path) {
    artifact::Reader reader(path);
    const auto& component = reader.directory().component("text");
    const auto config     = parse_text_config(component.config);
    const auto resource   = reader.read_object(component.resources.at("gguf_storage.json"));
    const GgufStorage storage(
        artifact::parse_json(
            std::string_view(reinterpret_cast<const char*>(resource.data()), resource.size()),
            "expert source"),
        config);
    storage.validate_files();
    const auto read = [&](const StoredMatrix& stored) {
        auto geometry = weight_geometry(stored.format, QuantLayout::GgufBlocks, stored.shape);
        require(geometry.bytes == stored.bytes,
                "original expert extent disagrees with codec geometry");
        std::vector<std::byte> bytes(stored.bytes);
        std::ifstream source(storage.file_path(stored.file), std::ios::binary);
        require(bool(source), "cannot open original expert GGUF");
        source.seekg(static_cast<std::streamoff>(stored.offset));
        source.read(reinterpret_cast<char*>(bytes.data()),
                    static_cast<std::streamsize>(bytes.size()));
        require(bool(source), "short original expert read");
        return Matrix{std::move(geometry), std::move(bytes)};
    };
    std::set<std::tuple<QType, QType, QType, std::uint64_t>> combinations;
    std::set<std::uint64_t> record_sizes;
    for (std::uint32_t layer = 0; layer < config.num_hidden_layers; ++layer) {
        const auto stored = storage.expert(layer, 0);
        record_sizes.insert(stored.bytes());
        if (!combinations
                 .emplace(stored.gate.format, stored.up.format, stored.down.format, stored.bytes())
                 .second) {
            continue;
        }
        const auto gate = read(stored.gate), up = read(stored.up), down = read(stored.down);
        qualify(gate, up, down, 1, false);
        qualify(gate, up, down, 3, false);
        if (canonical_format(stored.gate.format) && canonical_format(stored.up.format) &&
            canonical_format(stored.down.format)) {
            qualify(gate, up, down, 2, false);
            qualify(gate, up, down, 5, false);
        }
        std::printf("Original expert layer=%u expert=0 stored_bytes=%llu: PASS\n", layer,
                    static_cast<unsigned long long>(stored.bytes()));
    }
    require(record_sizes.size() == 8,
            "actual expert fixture did not cover all eight release record sizes");
    std::printf("Original experts: %zu format/size combinations, %zu record sizes qualified\n",
                combinations.size(), record_sizes.size());
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (cuda_unavailable()) { return 77; }
        const auto* selected = std::getenv("INFERNIX_TEST_DEVICE");
        if (!selected || !*selected) { selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE"); }
        std::string device = selected && *selected ? selected : "0";
        std::filesystem::path fixture;
        for (int argument = 1; argument < argc; ++argument) {
            const std::string_view value(argv[argument]);
            if (value == "--device") {
                require(argument + 1 < argc, "--device requires a CUDA ordinal");
                device = argv[++argument];
            } else if (value.starts_with("--device=")) {
                device = value.substr(std::string_view("--device=").size());
            } else {
                require(!value.starts_with('-') && fixture.empty(),
                        "usage: expert_test [--device N|--device=N] [artifact]");
                fixture = argv[argument];
            }
        }
        std::size_t parsed = 0;
        const int ordinal  = std::stoi(device, &parsed);
        require(parsed == device.size() && ordinal >= 0, "invalid CUDA device ordinal");
        cuda_check(cudaSetDevice(ordinal), "select CUDA device");
        std::printf("Expert block qualification: device=%d\n", ordinal);
        const auto gate = synthetic(256, 256, 1), up = synthetic(256, 256, 7),
                   down = synthetic(256, 256, 13);
        qualify(gate, up, down, 1, true);
        qualify(gate, up, down, 17, false);
        for (const auto format : {QType::GGUF_IQ1_M, QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XS,
                                  QType::GGUF_Q5_K, QType::GGUF_Q8_0}) {
            qualify(synthetic(256, 256, 1, format), synthetic(256, 256, 7, format),
                    synthetic(256, 256, 13, format), 1, false);
        }
        // Outside the GPU fast-path gate (generic GPU projection), now inside the canonical CPU
        // path, whose output must equal the GPU bitwise.
        for (const auto format : {QType::GGUF_IQ2_S, QType::GGUF_IQ3_XXS, QType::GGUF_IQ3_S,
                                  QType::GGUF_MXFP4}) {
            const auto generic = synthetic(256, 256, 19, format);
            qualify(generic, generic, generic, 1, false);
        }
        const auto generic_down = synthetic(256, 256, 19, QType::GGUF_IQ2_S);
        qualify(synthetic(256, 256, 1, QType::GGUF_IQ2_XXS),
                synthetic(256, 256, 7, QType::GGUF_IQ2_XS), down, 1, false);
        qualify(gate, up, generic_down, 1, false);
        qualify(synthetic(2304, 5120, 1, QType::GGUF_Q5_K),
                synthetic(2304, 5120, 7, QType::GGUF_Q5_K),
                synthetic(5120, 2304, 13, QType::GGUF_Q5_K), 1, false);
        qualify(synthetic(256, 32768, 1), synthetic(256, 32768, 7), synthetic(32768, 256, 13), 1,
                false);
        qualify(synthetic(256, 256, 1, QType::GGUF_IQ2_XS),
                synthetic(256, 256, 7, QType::GGUF_IQ2_XS),
                synthetic(256, 256, 13, QType::GGUF_IQ2_XS), 6, false);
        grouped_canonical_cases();
        if (!fixture.empty()) { actual(fixture); }
        std::printf("Canonical CPU/GPU qualification: %d single, %d grouped cases\n",
                    canonical_cases, canonical_grouped_cases);
        std::printf("Expert block qualification: PASS; %d cases; worst FP64 ratios projection=%.9g "
                    "activation=%.9g\n",
                    cases, worst_projection, worst_activation);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
