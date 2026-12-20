// Decode-shaped DSpark verification helpers (models/deepseek_v41/verify_lean.h):
//  1. plan_verify_lean: union of the pass's routed experts, packed by placement (gpu, remote,
//     cpu), ascending id inside a group, the jobs of one expert in column order; slot/column maps
//     consistent; placement asked once per union expert; invalid extents rejected (host only);
//  2. with --gpu (synthetic, every visible device): verify_copy_columns copies exact columns
//     (aligned and unaligned widths) and verify_routed_combine equals the host rank-order sum
//     RN(old + RN(w * x)) bitwise. Exit 77 with --gpu and no CUDA device.
#include "models/deepseek_v41/verify_lean.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix::models::deepseek_v41;

namespace {

void require(bool value, const char* what) {
    if (!value) { throw std::runtime_error(std::string("verify lean: ") + what); }
}

template <typename Function>
bool throws(Function&& function) {
    try {
        function();
    } catch (const std::exception&) { return true; }
    return false;
}

void plan_tests() {
    // 3 columns x top-3 over 16 experts; expert 5 in every column, 9 in two.
    const std::vector<std::int32_t> ids{5, 9, 1, 9, 5, 12, 3, 5, 14};
    std::map<std::uint32_t, int> asked;
    const auto placement = [&](std::uint32_t id) {
        ++asked[id];
        if (id == 9 || id == 3) { return VerifyPlacement::cpu; }
        if (id == 12) { return VerifyPlacement::remote; }
        return VerifyPlacement::gpu;
    };
    const auto plan = plan_verify_lean(ids, 3, 3, 16, placement);
    require(plan.rows == 9, "rows = columns x top_k");
    require(plan.experts.size() == 6, "union size");
    for (const auto& [id, count] : asked) { require(count == 1, "placement asked once"); }
    require(asked.size() == 6, "placement asked for every union expert");
    // gpu: 1, 5, 14; remote: 12; cpu: 3, 9.
    const std::uint32_t order[] = {1, 5, 14, 12, 3, 9};
    std::size_t at = 0;
    for (const auto& expert : plan.experts) {
        if (at < 6) { require(expert.id == order[at], "packing order"); }
        ++at;
    }
    require(plan.experts_of[std::size_t(VerifyPlacement::gpu)] == 3 &&
                plan.experts_of[std::size_t(VerifyPlacement::remote)] == 1 &&
                plan.experts_of[std::size_t(VerifyPlacement::cpu)] == 2,
            "experts per group");
    require(plan.first_of[std::size_t(VerifyPlacement::gpu)] == 0 &&
                plan.rows_of[std::size_t(VerifyPlacement::gpu)] == 5 &&
                plan.first_of[std::size_t(VerifyPlacement::remote)] == 5 &&
                plan.rows_of[std::size_t(VerifyPlacement::remote)] == 1 &&
                plan.first_of[std::size_t(VerifyPlacement::cpu)] == 6 &&
                plan.rows_of[std::size_t(VerifyPlacement::cpu)] == 3,
            "group extents");
    // Expert 5: rows 1..3 for columns 0, 1, 2.
    require(plan.experts[1].id == 5 && plan.experts[1].first == 1 && plan.experts[1].rows == 3,
            "expert 5 rows");
    require(plan.column[1] == 0 && plan.column[2] == 1 && plan.column[3] == 2, "column order");
    // Every job maps to a row of its own expert and column.
    std::vector<int> used(plan.rows, 0);
    for (std::uint32_t column = 0; column < 3; ++column) {
        for (std::uint32_t rank = 0; rank < 3; ++rank) {
            const auto row = plan.slot[column * 3 + rank];
            require(row >= 0 && std::uint32_t(row) < plan.rows, "slot in range");
            require(plan.column[std::size_t(row)] == std::int32_t(column), "slot column");
            ++used[std::size_t(row)];
            bool owned = false;
            for (const auto& expert : plan.experts) {
                if (std::uint32_t(row) >= expert.first &&
                    std::uint32_t(row) < expert.first + expert.rows) {
                    owned = expert.id == std::uint32_t(ids[column * 3 + rank]);
                }
            }
            require(owned, "slot inside its expert's rows");
        }
    }
    for (const auto count : used) { require(count == 1, "each row used once"); }

    // One column (a plain lean step through the pass): six distinct rows.
    const std::vector<std::int32_t> single{7, 2, 30, 4, 11, 0};
    const auto one = plan_verify_lean(single, 1, 6, 384,
                                      [](std::uint32_t) { return VerifyPlacement::cpu; });
    require(one.rows == 6 && one.experts.size() == 6 &&
                one.rows_of[std::size_t(VerifyPlacement::cpu)] == 6,
            "single column");
    // Full pass: 6 columns x top-8 = 48 rows (the row budget).
    std::vector<std::int32_t> full(48);
    for (std::size_t n = 0; n < full.size(); ++n) { full[n] = std::int32_t(n % 8); }
    const auto wide =
        plan_verify_lean(full, 6, 8, 16, [](std::uint32_t) { return VerifyPlacement::gpu; });
    require(wide.rows == 48 && wide.experts.size() == 8, "full row budget");

    const auto gpu = [](std::uint32_t) { return VerifyPlacement::gpu; };
    require(throws([&] { (void)plan_verify_lean(ids, 3, 3, 13, gpu); }), "id range rejected");
    require(throws([&] { (void)plan_verify_lean(ids, 2, 3, 16, gpu); }), "extent rejected");
    std::vector<std::int32_t> duplicate{5, 5, 1};
    require(throws([&] { (void)plan_verify_lean(duplicate, 1, 3, 16, gpu); }),
            "duplicate rejected");
    std::vector<std::int32_t> too_many(56, 0);
    for (std::size_t n = 0; n < too_many.size(); ++n) { too_many[n] = std::int32_t(n % 8); }
    require(throws([&] { (void)plan_verify_lean(too_many, 7, 8, 16, gpu); }),
            "row budget enforced");
    require(throws([&] {
                (void)plan_verify_lean(single, 1, 6, 384,
                                       [](std::uint32_t) { return VerifyPlacement::none; });
            }),
            "missing placement rejected");
    std::puts("verify lean plan: ok");
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

float host_add(float old, float weight, float value) {
    volatile float product = weight * value;
    volatile float sum     = old + product;
    return sum;
}

void run_device(int device) {
    check(cudaSetDevice(device), "cudaSetDevice");
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    std::mt19937 random(1234 + device);
    std::uniform_real_distribution<float> uniform(-4.0f, 4.0f);

    // Copy columns: 16-byte aligned width (uint4 path) and an odd byte width.
    for (const std::size_t bytes : {std::size_t(4096 * 2), std::size_t(1001)}) {
        const std::size_t columns = 6, pitch = bytes + 48;
        std::vector<std::uint8_t> source(pitch * columns);
        for (auto& value : source) { value = static_cast<std::uint8_t>(random()); }
        const std::vector<std::int32_t> from{4, 0, 4, 2, 5, 1};
        const std::vector<std::int32_t> to{0, 1, 2, 3, 4, 5};
        void *gpu_source = nullptr, *gpu_target = nullptr;
        check(cudaMalloc(&gpu_source, source.size()), "malloc");
        check(cudaMalloc(&gpu_target, pitch * columns), "malloc");
        check(cudaMemset(gpu_target, 0, pitch * columns), "memset");
        check(cudaMemcpy(gpu_source, source.data(), source.size(), cudaMemcpyHostToDevice), "up");
        // Aligned case uses aligned pitches; the odd case uses the odd pitch on purpose.
        const std::size_t step = bytes % 16 ? pitch + 1 : pitch;
        if (step * columns > pitch * columns) {
            check(cudaFree(gpu_target), "free");
            check(cudaMalloc(&gpu_target, step * columns), "malloc");
        }
        verify_copy_columns(gpu_source, pitch, gpu_target, step, bytes, from, to, stream);
        std::vector<std::uint8_t> target(step * columns);
        check(cudaStreamSynchronize(stream), "sync");
        for (std::size_t n = 0; n < columns; ++n) {
            check(cudaMemcpy(target.data() + n * step, static_cast<std::uint8_t*>(gpu_target) + n * step,
                             bytes, cudaMemcpyDeviceToHost),
                  "down");
            require(std::memcmp(target.data() + n * step, source.data() + from[n] * pitch, bytes) == 0,
                    "copied column");
        }
        check(cudaFree(gpu_source), "free");
        check(cudaFree(gpu_target), "free");
    }

    // Routed combine: 5 columns x top-6 over 30 packed rows, against the host rank-order sum.
    const int hidden = 4096, columns = 5, top_k = 6, rows = columns * top_k;
    std::vector<float> result(std::size_t(hidden) * columns), routed(std::size_t(hidden) * rows),
        weights(std::size_t(columns) * top_k);
    for (auto& value : result) { value = uniform(random); }
    for (auto& value : routed) { value = uniform(random); }
    for (auto& value : weights) { value = uniform(random) * 0.25f; }
    std::vector<std::int32_t> slots(std::size_t(columns) * top_k);
    for (std::size_t n = 0; n < slots.size(); ++n) {
        slots[n] = std::int32_t((n * 7 + 3) % std::size_t(rows)); // a permutation of 0..29
    }
    std::vector<float> expected = result;
    for (int column = 0; column < columns; ++column) {
        for (int rank = 0; rank < top_k; ++rank) {
            const auto weight = weights[std::size_t(column) * top_k + rank];
            const auto* x = routed.data() + std::size_t(slots[std::size_t(column) * top_k + rank]) * hidden;
            for (int d = 0; d < hidden; ++d) {
                auto& out = expected[std::size_t(column) * hidden + d];
                out = host_add(out, weight, x[d]);
            }
        }
    }
    float *gpu_result = nullptr, *gpu_routed = nullptr, *gpu_weights = nullptr;
    check(cudaMalloc(&gpu_result, result.size() * 4), "malloc");
    check(cudaMalloc(&gpu_routed, routed.size() * 4), "malloc");
    check(cudaMalloc(&gpu_weights, weights.size() * 4), "malloc");
    check(cudaMemcpy(gpu_result, result.data(), result.size() * 4, cudaMemcpyHostToDevice), "up");
    check(cudaMemcpy(gpu_routed, routed.data(), routed.size() * 4, cudaMemcpyHostToDevice), "up");
    check(cudaMemcpy(gpu_weights, weights.data(), weights.size() * 4, cudaMemcpyHostToDevice), "up");
    verify_routed_combine(gpu_result, gpu_routed, gpu_weights, slots, hidden, columns, top_k, stream);
    check(cudaStreamSynchronize(stream), "sync");
    std::vector<float> got(result.size());
    check(cudaMemcpy(got.data(), gpu_result, got.size() * 4, cudaMemcpyDeviceToHost), "down");
    require(std::memcmp(got.data(), expected.data(), got.size() * 4) == 0,
            "routed combine bitwise equal to the rank-order sum");
    check(cudaFree(gpu_result), "free");
    check(cudaFree(gpu_routed), "free");
    check(cudaFree(gpu_weights), "free");
    check(cudaStreamDestroy(stream), "stream destroy");
    std::printf("verify lean kernels device %d: ok\n", device);
}

} // namespace

int main(int argc, char** argv) {
    try {
        plan_tests();
        if (argc > 1 && std::string(argv[1]) == "--gpu") {
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { return 77; }
            for (int device = 0; device < devices; ++device) { run_device(device); }
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
