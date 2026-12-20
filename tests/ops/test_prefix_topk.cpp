#include "core/decode_graph.h"
#include "infernix/ops/prefix_topk.h"
#include "ops/op_tester.h"

#include <array>
#include <bit>
#include <numeric>

using namespace infernix;
using namespace infernix::test;

namespace {

int cases = 0;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("prefix selection accepted malformed metadata");
}

template <class Callback>
void graph_replay(Callback callback) {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "create selection stream");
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
    cuda_check(cudaStreamDestroy(stream), "destroy selection stream");
}

struct Fixture {
    int width, tokens, pitch;
    std::vector<float> scores;
    std::vector<std::int32_t> counts;

    Fixture(int input_width, int input_tokens, int mode, int fixed_count)
        : width(input_width), tokens(input_tokens), pitch(width + 7),
          scores(static_cast<std::size_t>(pitch) * tokens), counts(tokens) {
        fill_uniform(scores, 1738 + width, -100.0f, 100.0f);
        const std::array<int, 8> lengths{width,
                                         0,
                                         1,
                                         width / 2,
                                         width - 1,
                                         std::min(width, 255),
                                         std::min(width, 256),
                                         std::min(width, 257)};
        const std::array<std::uint32_t, 16> special{
            0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x7f800000u, 0xff800000u,
            0x7fc12345u, 0xffc12345u, 0x7f7fffffu, 0xff7fffffu, 0x3f800000u, 0xbf800000u,
            0x3f800001u, 0xbf800001u, 0x00800000u, 0x80800000u};
        for (int token = 0; token < tokens; ++token) {
            counts[token] = fixed_count >= 0 ? fixed_count : lengths[token % lengths.size()];
            for (int index = 0; index < width; ++index) {
                float& value = scores[static_cast<std::size_t>(token) * pitch + index];
                if (mode == 1) { value = float((index * 19 + token) % 13 - 6); }
                if (mode == 2) {
                    value = std::bit_cast<float>(special[(index + token) % special.size()]);
                }
                if (mode == 3) {
                    value = index % 2 ? -INFINITY : std::bit_cast<float>(0x7fc12345u);
                }
                if (mode == 4) { value = index % 2 ? -0.0f : 0.0f; }
                if (mode == 5) { value = 1.0f; }
            }
        }
    }
};

std::vector<std::int32_t> sorted_oracle(const float* values, int count, int keep) {
    std::vector<std::int32_t> order;
    for (int index = 0; index < count; ++index) {
        if (!std::isnan(values[index]) && values[index] != -INFINITY) { order.push_back(index); }
    }
    std::sort(order.begin(), order.end(), [&](auto left, auto right) {
        if (values[left] != values[right]) { return values[left] > values[right]; }
        return left < right;
    });
    if (order.size() > static_cast<std::size_t>(keep)) { order.resize(keep); }
    std::sort(order.begin(), order.end());
    return order;
}

void unchanged(const DeviceBuffer& scores, const DeviceBuffer& counts, const Fixture& fixture) {
    const auto actual_scores = from_device<float>(scores, fixture.scores.size());
    require(std::memcmp(actual_scores.data(), fixture.scores.data(), actual_scores.size() * 4) == 0,
            "selection changed read-only score words");
    require(from_device<std::int32_t>(counts, fixture.counts.size()) == fixture.counts,
            "selection changed read-only counts");
}

void topk(int width, int tokens, int keep, int mode, int fixed_count = -1) {
    Fixture fixture(width, tokens, mode, fixed_count);
    const int output_pitch = keep + 11;
    std::vector<std::int32_t> initial(static_cast<std::size_t>(output_pitch) * tokens, 0x13579bdf);
    auto expected = initial;
    for (int token = 0; token < tokens; ++token) {
        const auto order = sorted_oracle(fixture.scores.data() + std::size_t(token) * fixture.pitch,
                                         fixture.counts[token], keep);
        auto* output     = expected.data() + std::size_t(token) * output_pitch;
        std::fill_n(output, keep, -1);
        std::copy(order.begin(), order.end(), output);
    }
    auto device_scores = to_device(fixture.scores), device_counts = to_device(fixture.counts);
    auto device_initial = to_device(initial);
    GuardedDeviceBuffer device_output(initial.size() * 4);
    device_output.copy_from_host(initial.data(), initial.size() * 4);
    Tensor scores(device_scores.p, DType::FP32, {width, tokens});
    scores.nb[1] = fixture.pitch * 4;
    Tensor counts(device_counts.p, DType::I32, {tokens});
    Tensor output(device_output.data(), DType::I32, {keep, tokens});
    output.nb[1]      = output_pitch * 4;
    const auto launch = [&](cudaStream_t stream) {
        ops::prefix_topk(scores, counts, output, stream);
    };
    std::vector<std::int32_t> actual(initial.size());
    launch(nullptr);
    cuda_synchronize();
    device_output.copy_to_host(actual.data(), actual.size() * 4);
    require(actual == expected,
            "prefix top-k differs from complete stable-sort oracle or changed padding");
    graph_replay([&](cudaStream_t stream) {
        cuda_check(cudaMemcpyAsync(output.data, device_initial.p, initial.size() * 4,
                                   cudaMemcpyDeviceToDevice, stream),
                   "reset top-k graph output");
        launch(stream);
    });
    device_output.copy_to_host(actual.data(), actual.size() * 4);
    require(actual == expected, "prefix top-k graph differs from exact oracle");
    for (int token : {0, tokens / 2, tokens - 1}) {
        auto score_column = scores.slice(1, token, 1), count_column = counts.slice(0, token, 1);
        DeviceBuffer device_single(std::size_t(keep) * 4);
        Tensor single(device_single.p, DType::I32, {keep, 1});
        ops::prefix_topk(score_column, count_column, single, nullptr);
        const auto values = from_device<std::int32_t>(device_single, keep);
        require(std::equal(values.begin(), values.end(),
                           expected.begin() + std::size_t(token) * output_pitch),
                "prefix top-k batch differs from one-column execution");
    }
    unchanged(device_scores, device_counts, fixture);
    require(device_output.verify_guards("prefix top-k") == 0, "prefix top-k corrupted guards");
    auto malformed = output;
    malformed.nb[1] += 2;
    rejects([&] { ops::prefix_topk(scores, counts, malformed, nullptr); });
    malformed       = counts;
    malformed.dtype = DType::FP32;
    rejects([&] { ops::prefix_topk(scores, malformed, output, nullptr); });
    malformed       = scores;
    malformed.ne[2] = 2;
    rejects([&] { ops::prefix_topk(malformed, counts, output, nullptr); });
    malformed       = output;
    malformed.nb[1] = std::numeric_limits<std::int64_t>::max();
    rejects([&] { ops::prefix_topk(scores, counts, malformed, nullptr); });
    ++cases;
    std::printf("prefix top-k W=%d T=%d K=%d mode=%d count=%d: PASS\n", width, tokens, keep, mode,
                fixed_count);
}

void candidates(int width, int tokens, int block_size, int keep, int mode, int fixed_count = -1) {
    Fixture fixture(width, tokens, mode, fixed_count);
    const int blocks = (width + block_size - 1) / block_size, words = (blocks + 31) / 32;
    const int mask_pitch = words + 5, scratch_pitch = blocks + 9;
    std::vector<std::uint32_t> initial_mask(std::size_t(mask_pitch) * tokens, 0x13579bdfu);
    std::vector<float> initial_scratch(std::size_t(scratch_pitch) * tokens, -987654.25f);
    auto expected_mask    = initial_mask;
    auto expected_scratch = initial_scratch;
    for (int token = 0; token < tokens; ++token) {
        auto* bits   = expected_mask.data() + std::size_t(token) * mask_pitch;
        auto* maxima = expected_scratch.data() + std::size_t(token) * scratch_pitch;
        std::fill_n(bits, words, 0u);
        const int visible_blocks = (fixture.counts[token] + block_size - 1) / block_size;
        const auto* row          = fixture.scores.data() + std::size_t(token) * fixture.pitch;
        for (int block = 0; block < visible_blocks; ++block) {
            float maximum = -INFINITY;
            for (int index = block * block_size;
                 index < std::min(fixture.counts[token], (block + 1) * block_size); ++index) {
                if (!std::isnan(row[index]) && row[index] > maximum) { maximum = row[index]; }
            }
            maxima[block] = maximum;
        }
        if (visible_blocks > 0) {
            maxima[visible_blocks - 1] = INFINITY;
            bits[(visible_blocks - 1) / 32] |= 1u << ((visible_blocks - 1) % 32);
            if (keep > 1) {
                const auto order = sorted_oracle(maxima, visible_blocks - 1, keep - 1);
                for (int block : order) { bits[block / 32] |= 1u << (block % 32); }
            }
        }
    }
    auto device_scores = to_device(fixture.scores), device_counts = to_device(fixture.counts);
    auto device_initial_mask    = to_device(initial_mask),
         device_initial_scratch = to_device(initial_scratch);
    GuardedDeviceBuffer device_mask(initial_mask.size() * 4),
        device_scratch(initial_scratch.size() * 4);
    device_mask.copy_from_host(initial_mask.data(), initial_mask.size() * 4);
    device_scratch.copy_from_host(initial_scratch.data(), initial_scratch.size() * 4);
    Tensor scores(device_scores.p, DType::FP32, {width, tokens});
    scores.nb[1] = fixture.pitch * 4;
    Tensor counts(device_counts.p, DType::I32, {tokens});
    Tensor mask(device_mask.data(), DType::I32, {words, tokens});
    mask.nb[1] = mask_pitch * 4;
    Tensor scratch(device_scratch.data(), DType::FP32, {blocks, tokens});
    scratch.nb[1]     = scratch_pitch * 4;
    const auto launch = [&](cudaStream_t stream) {
        ops::prefix_block_candidates(scores, counts, block_size, keep, mask, scratch, stream);
    };
    std::vector<std::uint32_t> actual_mask(initial_mask.size());
    std::vector<float> actual_scratch(initial_scratch.size());
    const auto verify = [&] {
        device_mask.copy_to_host(actual_mask.data(), actual_mask.size() * 4);
        device_scratch.copy_to_host(actual_scratch.data(), actual_scratch.size() * 4);
        require(actual_mask == expected_mask,
                "prefix candidate mask differs from exact reduce/sort oracle or padding");
        require(actual_scratch == expected_scratch,
                "prefix candidate maxima or untouched workspace differs from oracle");
    };
    launch(nullptr);
    cuda_synchronize();
    verify();
    graph_replay([&](cudaStream_t stream) {
        cuda_check(cudaMemcpyAsync(mask.data, device_initial_mask.p, initial_mask.size() * 4,
                                   cudaMemcpyDeviceToDevice, stream),
                   "reset candidate mask");
        cuda_check(cudaMemcpyAsync(scratch.data, device_initial_scratch.p,
                                   initial_scratch.size() * 4, cudaMemcpyDeviceToDevice, stream),
                   "reset candidate scratch");
        launch(stream);
    });
    verify();
    for (int token : {0, tokens / 2, tokens - 1}) {
        auto score_column = scores.slice(1, token, 1), count_column = counts.slice(0, token, 1);
        DeviceBuffer device_single_mask(std::size_t(words) * 4),
            device_single_scratch(std::size_t(blocks) * 4);
        Tensor single_mask(device_single_mask.p, DType::I32, {words, 1});
        Tensor single_scratch(device_single_scratch.p, DType::FP32, {blocks, 1});
        ops::prefix_block_candidates(score_column, count_column, block_size, keep, single_mask,
                                     single_scratch, nullptr);
        const auto values = from_device<std::uint32_t>(device_single_mask, words);
        require(std::equal(values.begin(), values.end(),
                           expected_mask.begin() + std::size_t(token) * mask_pitch),
                "prefix candidate batch differs from one-column execution");
    }
    unchanged(device_scores, device_counts, fixture);
    require(device_mask.verify_guards("candidate mask") == 0 &&
                device_scratch.verify_guards("candidate scratch") == 0,
            "prefix candidates corrupted guards");
    rejects([&] { ops::prefix_block_candidates(scores, counts, 0, keep, mask, scratch, nullptr); });
    rejects([&] {
        ops::prefix_block_candidates(scores, counts, block_size, 0, mask, scratch, nullptr);
    });
    auto malformed = scratch;
    malformed.ne[0] += 1;
    rejects([&] {
        ops::prefix_block_candidates(scores, counts, block_size, keep, mask, malformed, nullptr);
    });
    malformed = mask;
    malformed.nb[1] += 2;
    rejects([&] {
        ops::prefix_block_candidates(scores, counts, block_size, keep, malformed, scratch, nullptr);
    });
    ++cases;
    std::printf("prefix candidates W=%d T=%d block=%d keep=%d mode=%d count=%d: PASS\n", width,
                tokens, block_size, keep, mode, fixed_count);
}

}

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        const auto* selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        cuda_check(cudaSetDevice(selected ? std::stoi(selected) : 0), "select CUDA device");
        topk(1, 1, 1, 0);
        topk(1, 17, 5, 0);
        topk(33, 9, 7, 0);
        topk(257, 17, 255, 0);
        topk(1025, 17, 512, 0);
        topk(32769, 9, 1024, 0);
        topk(524288, 1, 512, 0);
        topk(3, 65537, 5, 0);
        topk(1, 65537, 1, 2);
        topk(33, 1, 1, 2, 0);
        for (int mode = 1; mode <= 5; ++mode) {
            topk(4097, 17, 512, mode);
            topk(1025, 1, 257, mode);
        }
        topk(257, 9, 513, 3);
        candidates(1, 1, 8, 1, 0);
        candidates(33, 17, 128, 2048, 0);
        candidates(241, 9, 8, 7, 0);
        candidates(249, 9, 8, 7, 0);
        candidates(257, 17, 8, 7, 0);
        candidates(262145, 1, 8, 2048, 0);
        candidates(1048576, 1, 8, 2048, 0);
        candidates(3, 65537, 1, 2, 0);
        candidates(33, 1, 8, 7, 0, 0);
        for (int mode = 1; mode <= 5; ++mode) { candidates(8193, 17, 8, 512, mode); }
        candidates(513, 17, 1, 512, 2);
        candidates(257, 9, 8, 1, 2);
        candidates(257, 9, 8, 99, 3);
        std::printf("Prefix selection qualification: PASS; %d exact cases\n", cases);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
