#include "ops/gguf_prefill/gguf_prefill.h"
#include "infernix/ops/projection_fp32.h"
#include "core/decode_graph.h"
#include "ops/op_tester.h"
#include "byte_oracle.h"

#include <array>
#include <bit>
#include <filesystem>
#include <fstream>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr std::array formats = {QType::GGUF_IQ1_M, QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XS,
                                QType::GGUF_Q5_K,  QType::GGUF_IQ2_S,   QType::GGUF_IQ3_XXS,
                                QType::GGUF_MXFP4, QType::GGUF_Q6_K,    QType::GGUF_IQ3_S};
constexpr std::array<std::string_view, 9> names = {"iq1_m", "iq2_xxs", "iq2_xs", "q5_k", "iq2_s",
                                                   "iq3_xxs", "mxfp4", "q6_k", "iq3_s"};
std::size_t baseline_bit_mismatches             = 0;
double worst_oracle_ratio                       = 0;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid GGUF prefill call was accepted");
}

bool same_bits(const std::vector<float>& first, const std::vector<float>& second) {
    return first.size() == second.size() &&
           std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) == 0;
}

std::vector<std::byte> fixture(QType format, int rows, int columns, bool extremes) {
    const auto block = gguf_block_shape(format);
    std::vector<std::byte> bytes(std::size_t(rows) * (columns / block.elements) * block.bytes);
    std::minstd_rand random(473 + static_cast<unsigned>(format));
    for (auto& value : bytes) { value = std::byte(random() & 255); }
    for (std::size_t offset = 0; offset < bytes.size(); offset += block.bytes) {
        const std::uint16_t scale = ((random() & 1) ? 0x2800 : 0xa800) | (random() & 1023);
        if (format == QType::GGUF_MXFP4) {
            const auto number = offset / block.bytes;
            bytes[offset]     = std::byte(extremes ? (number % 3 == 0   ? 0
                                                      : number % 3 == 1 ? 1
                                                                        : 200)
                                                   : 120);
        } else if (format == QType::GGUF_IQ1_M) {
            for (int part = 0; part < 4; ++part) {
                bytes[offset + 49 + 2 * part] = (bytes[offset + 49 + 2 * part] & std::byte{15}) |
                                                std::byte(((scale >> (4 * part)) & 15) << 4);
            }
        } else if (format == QType::GGUF_Q6_K) {
            std::memcpy(bytes.data() + offset + 208, &scale, 2);
        } else {
            std::memcpy(bytes.data() + offset, &scale, 2);
            if (format == QType::GGUF_Q5_K) {
                const std::uint16_t minimum = 0x2400 | (random() & 1023);
                std::memcpy(bytes.data() + offset + 2, &minimum, 2);
            }
        }
    }
    return bytes;
}

struct Oracle {
    std::vector<double> value;
    std::vector<double> magnitude;
};

Oracle oracle(QType format, const std::byte* packed, int rows, int columns, int tokens,
              const std::vector<float>& input, int input_pitch) {
    const auto block = gguf_block_shape(format);
    std::vector<float> decoded(std::size_t(rows) * columns);
    for (std::size_t index = 0; index < decoded.size(); ++index) {
        decoded[index] = gguf_prefill_test::decode(
            format, packed + (index / block.elements) * block.bytes, int(index % block.elements));
        require(std::isfinite(decoded[index]), "fixture contains nonfinite decoded weights");
    }
    Oracle expected{std::vector<double>(std::size_t(rows) * tokens),
                    std::vector<double>(std::size_t(rows) * tokens)};
    for (int token = 0; token < tokens; ++token) {
        for (int row = 0; row < rows; ++row) {
            const auto output_index = std::size_t(token) * rows + row;
            for (int column = 0; column < columns; ++column) {
                const double product = double(decoded[std::size_t(row) * columns + column]) *
                                       input[std::size_t(token) * input_pitch + column];
                expected.value[output_index] += product;
                expected.magnitude[output_index] += std::abs(product);
            }
        }
    }
    return expected;
}

void verify(const std::vector<float>& actual, const Oracle& expected, int columns) {
    const double scaled_roundoffs = (4.0 * columns + 64) * std::ldexp(1.0, -23);
    require(scaled_roundoffs < 1, "oracle bound requires (4K+64)*2^-23 < 1");
    const double gamma = scaled_roundoffs / (1 - scaled_roundoffs);
    const double floor = (4.0 * columns + 64) * std::ldexp(1.0, -149);
    double error_norm = 0, bound_norm = 0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const double error = std::abs(double(actual[index]) - expected.value[index]);
        const double bound = gamma * expected.magnitude[index] + floor;
        require(std::isfinite(actual[index]) && error <= bound,
                "projection exceeds decoded-byte FP64 gross pointwise bound");
        error_norm += error * error;
        bound_norm += bound * bound;
        worst_oracle_ratio = std::max(worst_oracle_ratio, bound ? error / bound : 0);
    }
    require(error_norm <= bound_norm, "projection exceeds decoded-byte FP64 Frobenius bound");
}

std::vector<float> logical_output(GuardedDeviceBuffer& buffer, int rows, int tokens) {
    const int pitch = 2 * rows + 5;
    std::vector<float> physical(std::size_t(pitch) * tokens);
    buffer.copy_to_host(physical.data(), physical.size() * 4);
    std::vector<float> result(std::size_t(rows) * tokens);
    for (int token = 0; token < tokens; ++token) {
        for (int row = 0; row < pitch; ++row) {
            const auto value = physical[std::size_t(token) * pitch + row];
            if (row >= rows && row < 2 * rows) {
                result[std::size_t(token) * rows + row - rows] = value;
            } else {
                require(std::bit_cast<std::uint32_t>(value) == 0xa5a5a5a5U,
                        "projection overwrote sibling gate slice or token padding");
            }
        }
    }
    require(buffer.verify_guards("projection output") == 0, "output outer canary changed");
    return result;
}

void run_case(QType format, int rows, int columns, int tokens, bool basis = false,
              bool extremes = false, const std::vector<std::byte>* original = nullptr) {
    const auto block     = gguf_block_shape(format);
    const auto row_bytes = std::size_t(columns / block.elements) * block.bytes;
    const auto bytes     = original ? *original : fixture(format, rows + 2, columns, extremes);
    const auto offset    = original ? 0 : row_bytes;
    require(bytes.size() >= offset + rows * row_bytes, "short packed fixture");
    auto packed_device = to_device(bytes);
    Weight weight;
    weight.payload       = packed_device.p;
    weight.payload_bytes = bytes.size();
    weight.qdata         = static_cast<const std::byte*>(packed_device.p) + offset;
    weight.qtype         = format;
    weight.layout        = QuantLayout::GgufBlocks;
    weight.ndim          = 2;
    weight.shape[0] = weight.n = rows;
    weight.shape[1] = weight.k = columns;
    const int input_pitch      = columns + 3;
    const int output_pitch     = 2 * rows + 5;
    std::vector<float> input_values(std::size_t(input_pitch) * tokens);
    fill_uniform(input_values, 4531 + tokens, -3, 3);
    if (basis) {
        std::fill(input_values.begin(), input_values.end(), 0.0F);
        for (int token = 0; token < tokens; ++token) {
            input_values[std::size_t(token) * input_pitch + token % columns] = 1.0F;
        }
    } else if (extremes) {
        for (int token = 0; token < tokens; ++token) {
            for (int column = 0; column < columns; ++column) {
                const int largest  = format == QType::GGUF_MXFP4 ? 30 : 45;
                const int exponent = (column % 3 == 0 ? -133 : column % 3 == 1 ? -64 : largest);
                input_values[std::size_t(token) * input_pitch + column] =
                    std::ldexp(column % 2 ? -1.0F : 1.0F, exponent);
            }
        }
    }
    round_to_bf16(input_values);
    auto input_device = to_device_bf16(input_values);
    Tensor input(input_device.p, DType::BF16, {columns, tokens});
    input.nb[1] = std::int64_t(input_pitch) * 2;
    GuardedDeviceBuffer output_device(std::size_t(output_pitch) * tokens * 4);
    Tensor output(static_cast<float*>(output_device.data()) + rows, DType::FP32, {rows, tokens});
    output.nb[1] = std::int64_t(output_pitch) * 4;
    const auto expected =
        oracle(format, bytes.data() + offset, rows, columns, tokens, input_values, input_pitch);
    const auto capacity = ops::detail::gguf_prefill_workspace_bytes(weight);
    require(capacity == std::size_t(std::min(64, rows)) * columns * 4, "incorrect workspace query");
    require(ops::detail::gguf_prefill_workspace_bytes(weight, 1) == std::size_t(columns) * 4,
            "minimum workspace is not one FP32 row");
    GuardedDeviceBuffer workspace(capacity);
    output_device.fill(0xa5);
    workspace.fill(0x9e);
    const auto launch = [&](cudaStream_t stream) {
        ops::detail::gguf_prefill(input, weight, output, workspace.data(), capacity, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    const auto eager = logical_output(output_device, rows, tokens);
    verify(eager, expected, columns);
    if (basis) {
        for (std::size_t index = 0; index < eager.size(); ++index) {
            require(eager[index] == expected.value[index], "basis probe lost decoded weight bits");
        }
    }
    std::vector<float> contiguous_input(std::size_t(columns) * tokens);
    for (int token = 0; token < tokens; ++token) {
        std::copy_n(input_values.data() + std::size_t(token) * input_pitch, columns,
                    contiguous_input.data() + std::size_t(token) * columns);
    }
    auto baseline_input_device = to_device_bf16(contiguous_input);
    Tensor baseline_input(baseline_input_device.p, DType::BF16, {columns, tokens});
    DeviceBuffer baseline_device(std::size_t(rows) * tokens * 4);
    Tensor baseline_output(baseline_device.p, DType::FP32, {rows, tokens});
    ops::projection_fp32(baseline_input, weight, baseline_output, nullptr);
    cuda_synchronize();
    const auto baseline = from_device<float>(baseline_device, eager.size());
    verify(baseline, expected, columns);
    std::size_t differences = 0;
    for (std::size_t index = 0; index < eager.size(); ++index) {
        differences += std::bit_cast<std::uint32_t>(eager[index]) !=
                       std::bit_cast<std::uint32_t>(baseline[index]);
    }
    baseline_bit_mismatches += differences;

    for (const int slab : {1, 15, 16, 17}) {
        const auto bytes_needed = ops::detail::gguf_prefill_workspace_bytes(weight, slab);
        GuardedDeviceBuffer small_workspace(bytes_needed);
        output_device.fill(0xa5);
        ops::detail::gguf_prefill(input, weight, output, small_workspace.data(), bytes_needed,
                                  nullptr, slab);
        cuda_synchronize();
        const auto chunked = logical_output(output_device, rows, tokens);
        verify(chunked, expected, columns);
        require(same_bits(chunked, eager), "row slab changed output bits");
        require(small_workspace.verify_guards("small workspace") == 0,
                "slab workspace canary changed");
    }
    output_device.fill(0xa5);
    for (int token = 0; token < tokens; token += 7) {
        const int count = std::min(7, tokens - token);
        Tensor sub_input(static_cast<std::uint16_t*>(input.data) + std::size_t(token) * input_pitch,
                         DType::BF16, {columns, count});
        sub_input.nb[1] = input.nb[1];
        Tensor sub_output(static_cast<float*>(output.data) + std::size_t(token) * output_pitch,
                          DType::FP32, {rows, count});
        sub_output.nb[1] = output.nb[1];
        ops::detail::gguf_prefill(sub_input, weight, sub_output, workspace.data(), capacity,
                                  nullptr);
    }
    cuda_synchronize();
    require(same_bits(logical_output(output_device, rows, tokens), eager),
            "token chunk changed output bits");

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create capture stream");
    {
        DecodeGraphDefinition definition;
        definition.capture(stream, [&] { launch(stream); });
        DecodeGraphExecutable graph;
        graph.instantiate(definition);
        for (int replay = 0; replay < 2; ++replay) {
            output_device.fill(0xa5);
            workspace.fill(0x71 + replay);
            graph.launch(stream);
            cuda_synchronize(stream);
            require(same_bits(logical_output(output_device, rows, tokens), eager),
                    "graph replay differs from eager projection");
        }
        auto changed_values = input_values;
        std::vector<std::uint16_t> changed_bits(input_values.size());
        for (int token = 0; token < tokens; ++token) {
            for (int column = 0; column < columns; ++column) {
                changed_values[std::size_t(token) * input_pitch + column] *= -0.5F;
            }
        }
        round_to_bf16(changed_values);
        for (std::size_t index = 0; index < changed_bits.size(); ++index) {
            changed_bits[index] = f32_to_bf16(changed_values[index]);
        }
        input_device.copy_from_host(changed_bits.data(), changed_bits.size() * 2);
        output_device.fill(0xa5);
        graph.launch(stream);
        cuda_synchronize(stream);
        const auto changed_expected = oracle(format, bytes.data() + offset, rows, columns, tokens,
                                             changed_values, input_pitch);
        verify(logical_output(output_device, rows, tokens), changed_expected, columns);
        for (std::size_t index = 0; index < changed_bits.size(); ++index) {
            changed_bits[index] = f32_to_bf16(input_values[index]);
        }
        input_device.copy_from_host(changed_bits.data(), changed_bits.size() * 2);
    }
    cuda_check(cudaStreamDestroy(stream), "destroy capture stream");
    require(workspace.verify_guards("workspace") == 0, "workspace canary changed");
    require(from_device<std::byte>(packed_device, bytes.size()) == bytes, "packed weights changed");
    const auto input_bits = from_device<std::uint16_t>(input_device, input_values.size());
    for (std::size_t index = 0; index < input_values.size(); ++index) {
        require(input_bits[index] == f32_to_bf16(input_values[index]),
                "BF16 input or pitch padding changed");
    }
    rejects([&] {
        ops::detail::gguf_prefill(input, weight, output, workspace.data(), capacity - 1, nullptr);
    });
    rejects([&] {
        ops::detail::gguf_prefill(input, weight, output,
                                  static_cast<std::byte*>(workspace.data()) + 4, capacity, nullptr);
    });
    rejects(
        [&] { ops::detail::gguf_prefill(input, weight, output, output.data, capacity, nullptr); });
    rejects([&] { (void)ops::detail::gguf_prefill_workspace_bytes(weight, 0); });
    auto bad_weight          = weight;
    bad_weight.payload_bytes = offset + rows * row_bytes - 1;
    rejects([&] { (void)ops::detail::gguf_prefill_workspace_bytes(bad_weight); });
    auto bad_output  = output;
    bad_output.dtype = DType::BF16;
    rejects([&] {
        ops::detail::gguf_prefill(input, weight, bad_output, workspace.data(), capacity, nullptr);
    });
    auto bad_input  = input;
    bad_input.nb[1] = columns * 2 - 1;
    rejects([&] {
        ops::detail::gguf_prefill(bad_input, weight, output, workspace.data(), capacity, nullptr);
    });
    bad_weight       = weight;
    bad_weight.qtype = QType::FP32;
    rejects([&] { (void)ops::detail::gguf_prefill_workspace_bytes(bad_weight); });
    bad_weight = weight;
    bad_weight.k -= 1;
    rejects([&] { (void)ops::detail::gguf_prefill_workspace_bytes(bad_weight); });
    std::printf("GGUF prefill format=%u N=%d K=%d T=%d basis=%d extremes=%d "
                "baseline_bit_mismatches=%zu PASS\n",
                unsigned(format), rows, columns, tokens, basis, extremes, differences);
}

void original_fixture(int argc, char** argv) {
    require(argc == 7 && std::string_view(argv[1]) == "--fixture",
            "usage: test_gguf_prefill --fixture FORMAT RAW_BLOCKS N K T");
    const auto found = std::find(names.begin(), names.end(), std::string_view(argv[2]));
    require(found != names.end(), "unknown fixture format");
    const auto format = formats[found - names.begin()];
    const int rows = std::stoi(argv[4]), columns = std::stoi(argv[5]), tokens = std::stoi(argv[6]);
    const auto block = gguf_block_shape(format);
    require(rows > 0 && columns > 0 && tokens > 0 && columns % block.elements == 0,
            "invalid fixture shape");
    const auto size = std::filesystem::file_size(argv[3]);
    require(size <= 16 * 1024 * 1024 &&
                size == std::uint64_t(rows) * (columns / block.elements) * block.bytes,
            "raw fixture must exactly match N,K and be at most 16 MiB");
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    std::ifstream source(argv[3], std::ios::binary);
    require(bool(source.read(reinterpret_cast<char*>(bytes.data()), bytes.size())),
            "cannot read raw fixture");
    run_case(format, rows, columns, tokens, false, false, &bytes);
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (cuda_unavailable()) { return 77; }
        const auto* selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        cuda_check(cudaSetDevice(selected ? std::stoi(selected) : 0), "select CUDA device");
        if (argc > 1) {
            original_fixture(argc, argv);
        } else {
            for (const auto format : formats) {
                for (const int tokens : {1, 15, 16, 17, 31, 32, 33, 65}) {
                    run_case(format, 33, 512, tokens);
                }
                run_case(format, 5, 256, 256, true);
                run_case(format, 17, 5120, 17);
                run_case(format, 17, 2304, 17);
                run_case(format, 17, 512, 17, false, true);
            }
            run_case(QType::GGUF_MXFP4, 5, 256, 256, true, true);
        }
        std::printf(
            "GGUF prefill oracle worst_ratio=%.9g baseline_bit_mismatches=%zu; opt-in only\n",
            worst_oracle_ratio, baseline_bit_mismatches);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
