#include "infernix/ops/block_float_round.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/manifold_hyper_connection.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/rotary_tail.h"
#include "ops/op_tester.h"

#include <array>
#include <bit>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr int hidden = 5120, rank = 1280, head_dim = 512, heads = 64;
constexpr int query_width = head_dim * heads, streams = 4, rotary_dim = 64, tile_limit = 128;
constexpr float norm_eps = 1e-20F;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

std::uint32_t random_word(std::uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

void store_half(std::byte* block, int offset, std::uint16_t bits) {
    block[offset] = std::byte(bits & 255);
    block[offset + 1] = std::byte(bits >> 8);
}

std::uint64_t digest(std::span<const std::byte> bytes) {
    std::uint64_t result = 14695981039346656037ULL;
    for (const auto value : bytes) {
        result = (result ^ std::to_integer<unsigned>(value)) * 1099511628211ULL;
    }
    return result;
}

std::size_t weight_bytes(QType format, int rows, int columns) {
    const auto block = gguf_block_shape(format);
    require(block.elements && columns % block.elements == 0, "invalid synthetic GGUF geometry");
    return std::size_t(rows) * (columns / block.elements) * block.bytes;
}

struct SyntheticWeight {
    GuardedDeviceBuffer storage;
    Weight value;
    std::uint64_t expected_digest;

    SyntheticWeight(QType format, int rows, int columns, std::uint32_t seed)
        : storage(weight_bytes(format, rows, columns)) {
        const auto shape = gguf_block_shape(format);
        std::vector<std::byte> packed(storage.bytes());
        for (std::size_t offset = 0; offset < packed.size(); offset += shape.bytes) {
            auto* block = packed.data() + offset;
            for (unsigned field = 0; field < shape.bytes; ++field) {
                block[field] = std::byte(random_word(seed) & 255);
            }
            store_half(block, 0, std::uint16_t(0x1000U | (random_word(seed) & 0x3ffU)));
            if (format == QType::GGUF_Q5_K) {
                store_half(block, 2, std::uint16_t(0x0c00U | (random_word(seed) & 0x3ffU)));
            }
        }
        expected_digest = digest(packed);
        storage.copy_from_host(packed.data(), packed.size());
        value.payload = value.qdata = storage.data();
        value.payload_bytes = storage.bytes();
        value.qtype = format;
        value.layout = QuantLayout::GgufBlocks;
        value.n = value.shape[0] = value.padded_shape[0] = rows;
        value.k = value.shape[1] = value.padded_shape[1] = columns;
        value.ndim = 2;
    }

    void verify(const char* label) const {
        require(storage.verify_guards(label) == 0, "GGUF weight canary corrupted");
        std::vector<std::byte> actual(storage.bytes());
        storage.copy_to_host(actual.data(), actual.size());
        require(digest(actual) == expected_digest, "synthetic GGUF weight was modified");
    }
};

struct Stream {
    cudaStream_t value = nullptr;
    Stream() { cuda_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create stream"); }
    ~Stream() { (void)cudaStreamDestroy(value); }
};

struct Stage {
    const char* name;
    int width;
    DType dtype;
    std::size_t element_bytes() const { return dtype == DType::FP32 ? 4 : 2; }
};

enum FrontStage { Input, Input32, QueryA, Qr, Qr32, KvRaw, KvNorm, KvRope, Kv,
                  QueryRaw, QueryCast, Query, FrontCount };
constexpr std::array<Stage, FrontCount> front_stages{{
    {"input_bf16", hidden, DType::BF16}, {"input32_widen", hidden, DType::FP32},
    {"query_a_fp32", rank, DType::FP32}, {"qr_bf16", rank, DType::BF16},
    {"qr32_widen", rank, DType::FP32}, {"kv_raw_fp32", head_dim, DType::FP32},
    {"kv_norm_bf16", head_dim, DType::BF16}, {"kv_rope_bf16", head_dim, DType::BF16},
    {"kv_round_bf16", head_dim, DType::BF16}, {"query_b_fp32", query_width, DType::FP32},
    {"query_cast_bf16", query_width, DType::BF16}, {"query_rope_bf16", query_width, DType::BF16}
}};

template <std::size_t Count>
struct Arena {
    const std::array<Stage, Count>& stages;
    std::vector<GuardedDeviceBuffer> buffers;

    explicit Arena(const std::array<Stage, Count>& descriptors) : stages(descriptors) {
        buffers.reserve(Count);
        for (const auto& stage : stages) {
            buffers.emplace_back(std::size_t(stage.width) * tile_limit * stage.element_bytes());
        }
    }

    void reset() {
        for (auto& buffer : buffers) { buffer.fill(0xa5); }
    }

    Tensor tensor(int index, int column, int columns) {
        const auto& stage = stages[index];
        auto* address = static_cast<std::byte*>(buffers[index].data()) +
                        std::size_t(column) * stage.width * stage.element_bytes();
        return Tensor(address, stage.dtype, {stage.width, columns});
    }
};

void copy_tensor(const Tensor& source, Tensor& destination, cudaStream_t stream) {
    require(source.dtype == destination.dtype && source.numel() == destination.numel(),
            "stage snapshot geometry mismatch");
    cuda_check(cudaMemcpyAsync(destination.data, source.data, source.bytes(),
                               cudaMemcpyDeviceToDevice, stream), "snapshot stage");
}

struct Metadata {
    DeviceBuffer position, frequency;
    explicit Metadata(int columns) {
        std::vector<std::int32_t> positions(columns);
        for (int column = 0; column < columns; ++column) { positions[column] = 127 + column; }
        std::vector<float> frequencies(rotary_dim / 2);
        for (int pair = 0; pair < rotary_dim / 2; ++pair) {
            frequencies[pair] = std::pow(10000.0F, -2.0F * pair / rotary_dim);
        }
        position = to_device(positions);
        frequency = to_device(frequencies);
    }
    Tensor positions(int first, int columns) {
        return Tensor(static_cast<std::int32_t*>(position.p) + first, DType::I32, {columns});
    }
    Tensor frequencies() { return Tensor(frequency.p, DType::FP32, {rotary_dim / 2}); }
};

struct Inputs {
    Metadata metadata;
    DeviceBuffer residual, mix, input_norm, query_norm, kv_norm;
    explicit Inputs(int count) : metadata(count) {
        std::vector<float> values(std::size_t(hidden) * streams * count), mixes(streams * count);
        std::uint32_t seed = 91007;
        for (std::size_t index = 0; index < values.size(); ++index) {
            values[index] = (int(random_word(seed) % 2049) - 1024) / 256.0F +
                            (int(index % 11) - 5) * 1e-5F;
            if (index % 257 == 0) { values[index] = -0.0F; }
        }
        for (auto& value : mixes) { value = (int(random_word(seed) % 1025) - 128) / 1024.0F; }
        residual = to_device(values);
        mix = to_device(mixes);
        const auto norm = [&](int width) {
            std::vector<float> weights(width);
            for (auto& weight : weights) { weight = 0.5F + (random_word(seed) % 1025) / 1024.0F; }
            return to_device(weights);
        };
        input_norm = norm(hidden);
        query_norm = norm(rank);
        kv_norm = norm(head_dim);
    }
};

void launch_front(Inputs& source, const Weight& query_a_weight, const Weight& kv_weight,
                  const Weight& query_b_weight, Arena<FrontCount>& arena,
                  int global, int local, int columns, bool mixed, cudaStream_t stream) {
    for (int column = 0; column < columns; ++column) {
        Tensor residual(static_cast<float*>(source.residual.p) +
                            std::size_t(global + column) * hidden * streams,
                        DType::FP32, {hidden * streams, 1});
        Tensor mix(static_cast<float*>(source.mix.p) + (global + column) * streams,
                   DType::FP32, {streams, 1});
        Tensor norm(source.input_norm.p, DType::FP32, {hidden});
        auto input = arena.tensor(Input, local + column, 1);
        auto wide = arena.tensor(Input32, local + column, 1);
        ops::manifold_hc_pre_norm(residual, mixed ? &mix : nullptr, norm, streams, norm_eps,
                                  input, &wide, stream);
    }
    auto input = arena.tensor(Input, local, columns);
    auto query_a = arena.tensor(QueryA, local, columns), qr = arena.tensor(Qr, local, columns);
    auto qr32 = arena.tensor(Qr32, local, columns), kv_raw = arena.tensor(KvRaw, local, columns);
    auto kv = arena.tensor(Kv, local, columns), query_raw = arena.tensor(QueryRaw, local, columns);
    auto query = arena.tensor(Query, local, columns);
    auto positions = source.metadata.positions(global, columns);
    auto frequency = source.metadata.frequencies();
    Tensor query_norm(source.query_norm.p, DType::FP32, {rank});
    Tensor kv_norm(source.kv_norm.p, DType::FP32, {head_dim});
    ops::projection_fp32(input, query_a_weight, query_a, stream);
    ops::projection_fp32(input, kv_weight, kv_raw, stream);
    ops::manifold_hc_pre_norm(query_a, nullptr, query_norm, 1, norm_eps, qr, &qr32, stream);
    ops::manifold_hc_pre_norm(kv_raw, nullptr, kv_norm, 1, norm_eps, kv, nullptr, stream);
    auto normalized_kv = arena.tensor(KvNorm, local, columns);
    copy_tensor(kv, normalized_kv, stream);
    auto kv_heads = kv.reshape({head_dim, 1, columns});
    ops::rotary_tail(kv_heads, positions, frequency, rotary_dim, false, kv_heads, stream);
    auto rotated_kv = arena.tensor(KvRope, local, columns);
    copy_tensor(kv, rotated_kv, stream);
    ops::block_float_round(kv, ops::BlockFloatRounding::E4M3_E8M0, kv, stream);
    ops::projection_fp32(qr, query_b_weight, query_raw, stream);
    ops::cast_fp32_to_bf16(query_raw, query, stream);
    auto cast_query = arena.tensor(QueryCast, local, columns);
    copy_tensor(query, cast_query, stream);
    auto query_heads = query.reshape({head_dim, heads, columns});
    ops::rotary_tail(query_heads, positions, frequency, rotary_dim, false, query_heads, stream);
}

using Snapshot = std::vector<std::vector<std::byte>>;

std::vector<std::byte> compare_stage(GuardedDeviceBuffer& batch, GuardedDeviceBuffer& serial,
                                     const Stage& spec, int first, int columns,
                                     const char* context) {
    std::vector<std::byte> actual(batch.bytes()), expected(serial.bytes());
    require(actual.size() == expected.size(), "comparison allocation size mismatch");
    batch.copy_to_host(actual.data(), actual.size());
    serial.copy_to_host(expected.data(), expected.size());
    for (std::size_t offset = 0; offset < actual.size(); ++offset) {
        if (actual[offset] != expected[offset]) {
            const auto word = offset / spec.element_bytes();
            std::fprintf(stderr,
                "BITWISE FAIL %s stage=%s token=%zu feature=%zu byte=%zu got=%02x expected=%02x\n",
                context, spec.name, first + word / spec.width, word % spec.width, offset,
                std::to_integer<unsigned>(actual[offset]),
                std::to_integer<unsigned>(expected[offset]));
            throw std::runtime_error("attention pipeline stage differs from serial expected bytes");
        }
    }
    const auto valid_bytes = std::size_t(columns) * spec.width * spec.element_bytes();
    for (std::size_t offset = valid_bytes; offset < actual.size(); ++offset) {
        require(actual[offset] == std::byte{0xa5}, "unused tile column was overwritten");
    }
    for (std::size_t offset = 0; offset < valid_bytes; offset += spec.element_bytes()) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, actual.data() + offset, spec.element_bytes());
        if (spec.dtype == DType::BF16) { bits <<= 16; }
        require(std::isfinite(std::bit_cast<float>(bits)), "nonfinite pipeline output");
    }
    require(batch.verify_guards(spec.name) == 0 && serial.verify_guards(spec.name) == 0,
            "attention pipeline canary corrupted");
    return actual;
}

template <std::size_t Count>
Snapshot compare(Arena<Count>& batch, Arena<Count>& serial, int first, int columns,
                 const char* context) {
    Snapshot observed(Count);
    for (std::size_t stage = 0; stage < Count; ++stage) {
        observed[stage] = compare_stage(batch.buffers[stage], serial.buffers[stage],
                                        batch.stages[stage], first, columns, context);
    }
    return observed;
}

void check_widening(const Snapshot& snapshot, int narrow, int wide, std::size_t elements) {
    for (std::size_t index = 0; index < elements; ++index) {
        std::uint16_t represented;
        std::uint32_t widened;
        std::memcpy(&represented, snapshot[narrow].data() + index * 2, 2);
        std::memcpy(&widened, snapshot[wide].data() + index * 4, 4);
        if (widened != std::uint32_t(represented) << 16) {
            std::fprintf(stderr, "WIDEN FAIL stage=%d word=%zu bf16=%04x fp32=%08x\n",
                         narrow, index, unsigned(represented), widened);
            throw std::runtime_error("FP32 norm output is not exact widening of semantic BF16");
        }
    }
}

void test_frontend() {
    SyntheticWeight query_a(QType::GGUF_Q8_0, rank, hidden, 41011);
    SyntheticWeight kv(QType::GGUF_Q8_0, head_dim, hidden, 42013);
    SyntheticWeight query_b(QType::GGUF_Q5_K, query_width, rank, 43019);
    Arena<FrontCount> batch(front_stages), serial(front_stages);
    Stream stream;
    for (const int columns : {1, 3, 129}) {
        Inputs source(columns);
        for (const bool mixed : {false, true}) {
            for (int first = 0; first < columns; first += tile_limit) {
                const int count = std::min(tile_limit, columns - first);
                batch.reset();
                serial.reset();
                launch_front(source, query_a.value, kv.value, query_b.value, batch,
                             first, 0, count, mixed, stream.value);
                for (int local = 0; local < count; ++local) {
                    launch_front(source, query_a.value, kv.value, query_b.value, serial,
                                 first + local, local, 1, mixed, stream.value);
                }
                cuda_synchronize(stream.value);
                const auto snapshot = compare(batch, serial, first, count, "frontend");
                check_widening(snapshot, Input, Input32, std::size_t(hidden) * count);
                check_widening(snapshot, Qr, Qr32, std::size_t(rank) * count);
            }
            std::printf("attention frontend bitwise PASS T=%d begin=127 mixed=%d tile=128 stages=%d\n",
                        columns, int(mixed), FrontCount);
        }
    }
    query_a.verify("query_a Q8_0");
    kv.verify("KV Q8_0");
    query_b.verify("query_b Q5_K");
}

Tensor reuse(Arena<FrontCount>& arena, int stage, int width, int column, int columns) {
    const auto& spec = arena.stages[stage];
    require(std::size_t(width) * (column + columns) * spec.element_bytes() <=
                arena.buffers[stage].bytes(), "backend reused arena geometry exceeds allocation");
    auto* pointer = static_cast<std::byte*>(arena.buffers[stage].data()) +
                    std::size_t(width) * column * spec.element_bytes();
    return Tensor(pointer, spec.dtype, {width, columns});
}

void test_backend() {
    constexpr int groups = 8, group_width = 4096, output_rank = 1024, latent_width = 8192;
    SyntheticWeight output_a(QType::GGUF_Q5_K, latent_width, group_width, 51031);
    SyntheticWeight output_b(QType::GGUF_Q5_K, hidden, latent_width, 52057);
    Arena<FrontCount> batch(front_stages), serial(front_stages);
    Stream stream;
    for (const int columns : {1, 3, 129}) {
        Metadata metadata(columns);
        std::vector<std::uint16_t> represented(std::size_t(query_width) * columns);
        std::uint32_t seed = 53069;
        for (auto& value : represented) {
            value = f32_to_bf16((int(random_word(seed) % 2049) - 1024) / 512.0F);
        }
        auto input = to_device(represented);
        for (int first = 0; first < columns; first += tile_limit) {
            const int count = std::min(tile_limit, columns - first);
            batch.reset();
            serial.reset();
            Tensor source(static_cast<std::uint16_t*>(input.p) + std::size_t(first) * query_width,
                          DType::BF16, {query_width, count});
            auto batch_output = batch.tensor(QueryCast, 0, count);
            auto serial_output = serial.tensor(QueryCast, 0, count);
            copy_tensor(source, batch_output, stream.value);
            copy_tensor(source, serial_output, stream.value);
            auto positions = metadata.positions(first, count);
            auto frequency = metadata.frequencies();
            auto shaped = batch_output.reshape({head_dim, heads, count});
            ops::rotary_tail(shaped, positions, frequency, rotary_dim, true, shaped, stream.value);
            for (int local = 0; local < count; ++local) {
                auto output = serial.tensor(QueryCast, local, 1).reshape({head_dim, heads, 1});
                auto position = metadata.positions(first + local, 1);
                ops::rotary_tail(output, position, frequency, rotary_dim, true, output, stream.value);
            }
            cuda_synchronize(stream.value);
            compare_stage(batch.buffers[QueryCast], serial.buffers[QueryCast],
                          {"output_inverse_rope", query_width, DType::BF16}, first, count, "backend");
            ops::block_float_round(batch_output, ops::BlockFloatRounding::E4M3_E8M0,
                                   batch_output, stream.value);
            for (int local = 0; local < count; ++local) {
                auto output = serial.tensor(QueryCast, local, 1);
                ops::block_float_round(output, ops::BlockFloatRounding::E4M3_E8M0,
                                       output, stream.value);
            }
            cuda_synchronize(stream.value);
            compare_stage(batch.buffers[QueryCast], serial.buffers[QueryCast],
                          {"output_round", query_width, DType::BF16}, first, count, "backend");
            for (int group = 0; group < groups; ++group) {
                auto part = output_a.value;
                const auto row_bytes = part.payload_bytes / part.n;
                part.qdata = static_cast<const std::byte*>(part.qdata) +
                             std::size_t(group) * output_rank * row_bytes;
                part.n = part.shape[0] = part.padded_shape[0] = output_rank;
                auto packed = reuse(batch, Input, group_width, 0, count);
                auto group_result = reuse(batch, Input32, output_rank, 0, count);
                auto latent = reuse(batch, QueryRaw, latent_width, 0, count);
                cuda_check(cudaMemcpy2DAsync(packed.data, group_width * 2,
                    static_cast<std::uint16_t*>(batch_output.data) + group * group_width,
                    query_width * 2, group_width * 2, count, cudaMemcpyDeviceToDevice, stream.value),
                    "gather output_a group");
                ops::projection_fp32(packed, part, group_result, stream.value);
                cuda_check(cudaMemcpy2DAsync(
                    static_cast<float*>(latent.data) + group * output_rank, latent_width * 4,
                    group_result.data, output_rank * 4, output_rank * 4, count,
                    cudaMemcpyDeviceToDevice, stream.value), "scatter output_a group");
                for (int local = 0; local < count; ++local) {
                    auto output = serial.tensor(QueryCast, local, 1);
                    auto serial_latent = reuse(serial, QueryRaw, latent_width, local, 1);
                    Tensor grouped(static_cast<std::uint16_t*>(output.data) + group * group_width,
                                   DType::BF16, {group_width, 1});
                    Tensor result(static_cast<float*>(serial_latent.data) + group * output_rank,
                                  DType::FP32, {output_rank, 1});
                    ops::projection_fp32(grouped, part, result, stream.value);
                    auto expected_packed = reuse(serial, Input, group_width, local, 1);
                    auto expected_result = reuse(serial, Input32, output_rank, local, 1);
                    copy_tensor(grouped, expected_packed, stream.value);
                    copy_tensor(result, expected_result, stream.value);
                }
                cuda_synchronize(stream.value);
                const auto label = "backend/group=" + std::to_string(group);
                compare_stage(batch.buffers[Input], serial.buffers[Input],
                              {"packed_bf16", group_width, DType::BF16}, first, count, label.c_str());
                compare_stage(batch.buffers[Input32], serial.buffers[Input32],
                              {"output_a_fp32", output_rank, DType::FP32}, first, count, label.c_str());
            }
            compare_stage(batch.buffers[QueryRaw], serial.buffers[QueryRaw],
                          {"latent_scatter_fp32", latent_width, DType::FP32}, first, count, "backend");
            auto latent = reuse(batch, QueryRaw, latent_width, 0, count);
            auto latent16 = reuse(batch, Query, latent_width, 0, count);
            auto result = reuse(batch, Input32, hidden, 0, count);
            ops::cast_fp32_to_bf16(latent, latent16, stream.value);
            ops::projection_fp32(latent16, output_b.value, result, stream.value);
            for (int local = 0; local < count; ++local) {
                auto serial_latent = reuse(serial, QueryRaw, latent_width, local, 1);
                auto serial_latent16 = reuse(serial, Query, latent_width, local, 1);
                auto serial_result = reuse(serial, Input32, hidden, local, 1);
                ops::cast_fp32_to_bf16(serial_latent, serial_latent16, stream.value);
                ops::projection_fp32(serial_latent16, output_b.value, serial_result, stream.value);
            }
            cuda_synchronize(stream.value);
            compare_stage(batch.buffers[Query], serial.buffers[Query],
                          {"latent_bf16", latent_width, DType::BF16}, first, count, "backend");
            compare_stage(batch.buffers[Input32], serial.buffers[Input32],
                          {"output_b_fp32", hidden, DType::FP32}, first, count, "backend");
        }
        std::printf("attention backend bitwise PASS T=%d begin=127 tile=128 groups=8 reused_arena\n",
                    columns);
    }
    output_a.verify("output_a Q5_K");
    output_b.verify("output_b Q5_K");
}

void geometry_checks() {
    require(weight_bytes(QType::GGUF_Q5_K, query_width, rank) == 28835840,
            "real query_b GGUF byte geometry mismatch");
    std::size_t arena_bytes = 0;
    for (const auto& stage : front_stages) {
        arena_bytes += std::size_t(stage.width) * tile_limit * stage.element_bytes();
    }
    require(std::size_t(query_width) * tile_limit * 4 == 16 * 1024 * 1024,
            "raw query tile must be bounded at 16 MiB");
    const auto weights = weight_bytes(QType::GGUF_Q8_0, rank + head_dim, hidden) +
                         weight_bytes(QType::GGUF_Q5_K, query_width, rank);
    require(2 * arena_bytes + weights + std::size_t(hidden) * streams * 129 * 4 + 1024 * 1024 <
                160 * 1024 * 1024, "frontend fixture exceeds 160 MiB GPU payload allowance");
    std::size_t scratch_bytes = 0;
    for (const int stage : {Input, Input32, QueryA, Qr, Qr32, KvRaw, QueryRaw}) {
        scratch_bytes += std::size_t(front_stages[stage].width) * tile_limit *
                         front_stages[stage].element_bytes();
    }
    require(scratch_bytes == 22609920, "reused frontend scratch exceeds 21.5625 MiB");
    const auto backend_weights = weight_bytes(QType::GGUF_Q5_K, 8192, 4096) +
                                 weight_bytes(QType::GGUF_Q5_K, hidden, 8192);
    require(2 * arena_bytes + backend_weights + std::size_t(query_width) * 129 * 2 + 1024 * 1024 <
                160 * 1024 * 1024, "backend fixture exceeds 160 MiB GPU payload allowance");
    std::printf("attention geometry rawQ=16777216 query_b_bytes=28835840 arena_bytes=%zu\n",
                arena_bytes);
}

}

int main(int argc, char** argv) {
    try {
        require(argc <= 2, "usage: test_deepseek_attention_frontend [device|--geometry-only]");
        geometry_checks();
        if (argc == 2 && std::string_view(argv[1]) == "--geometry-only") { return 0; }
        if (cuda_unavailable()) { return 77; }
        const char* selected = argc == 2 ? argv[1] : std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        const std::string argument = selected ? selected : "0";
        std::size_t consumed = 0;
        const int device = std::stoi(argument, &consumed);
        require(consumed == argument.size() && device >= 0, "invalid CUDA device");
        cuda_check(cudaSetDevice(device), "select CUDA device");
        test_frontend();
        test_backend();
        std::puts("DeepSeek attention frontend/backend: all requested bitwise checks passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "DeepSeek attention frontend: FAIL: %s\n", error.what());
        return 1;
    }
}

