// Sync-lean CPU-lane gate (models/deepseek_v41/lane_gate.h), synthetic, every visible device:
//  1. a gate holds the stream until a host thread publishes its sequence number; an upload of a
//     pinned value written before the publish, enqueued behind the gate, reads the new value;
//  2. a gate that is never published gives up after its timeout and reports its sequence;
//  3. sequence numbers wrap (signed distance);
//  4. cost of a gate that is already open (pre-published), per gate;
//  5. lane_gate_self_test (program.cpp's one-time check) passes.
// Exit 77 without a CUDA device.
#include "models/deepseek_v41/lane_gate.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>

using namespace infernix::models::deepseek_v41;
using Clock = std::chrono::steady_clock;

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

void require(bool value, const char* what) {
    if (!value) { throw std::runtime_error(std::string("lane gate: ") + what); }
}

double ms_since(Clock::time_point started) {
    return std::chrono::duration<double, std::milli>(Clock::now() - started).count();
}

void run_device(int device) {
    check(cudaSetDevice(device), "cudaSetDevice");
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    void* raw = nullptr;
    check(cudaMallocHost(&raw, sizeof(LaneGateWords) + 128), "cudaMallocHost");
    auto* words  = new (raw) LaneGateWords{};
    auto* value  = reinterpret_cast<float*>(static_cast<char*>(raw) + sizeof(LaneGateWords));
    auto* alias  = lane_gate_device_alias(words);
    float* gpu   = nullptr;
    // Pinned: a D2H copy into pageable memory would block the host inside cudaMemcpyAsync until
    // the gate opened, before the lane thread even started.
    float& result = *reinterpret_cast<float*>(static_cast<char*>(raw) + sizeof(LaneGateWords) + 64);
    result = 0;
    check(cudaMalloc(&gpu, sizeof(float)), "cudaMalloc");

    // 1. held until published; the upload behind the gate sees the published value.
    *value = 1.0f;
    enqueue_lane_gate(alias, 1, 1'000'000'000ULL, stream);
    check(cudaMemcpyAsync(gpu, value, sizeof(float), cudaMemcpyHostToDevice, stream), "upload");
    check(cudaMemcpyAsync(&result, gpu, sizeof(float), cudaMemcpyDeviceToHost, stream), "readback");
    const auto started = Clock::now();
    (void)cudaStreamQuery(stream); // submit
    std::thread lane([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        *value = 42.0f;
        lane_gate_publish(*words, 1);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const auto early = cudaStreamQuery(stream);
    (void)cudaGetLastError();
    check(cudaStreamSynchronize(stream), "sync 1");
    const auto held_ms = ms_since(started);
    lane.join();
    std::printf("lane_gate device=%d held: early_status=%d result=%.1f timed_out=%u held_ms=%.2f\n",
                device, static_cast<int>(early), result, lane_gate_timed_out(*words), held_ms);
    words->timed_out = 0;
    require(early == cudaErrorNotReady, "stream ran past an unpublished gate");
    require(result == 42.0f, "upload behind the gate read a stale value");
    require(held_ms >= 25, "gate released too early");

    // 1b. the one-time check program.cpp runs before using the gate.
    const auto self_test = lane_gate_self_test(words, alias, stream);
    require(self_test.empty(), ("self-test: " + self_test).c_str());

    // 2. never published: times out after ~50 ms and reports its sequence.
    const auto timeout_started = Clock::now();
    enqueue_lane_gate(alias, 7, 50'000'000ULL, stream);
    check(cudaStreamSynchronize(stream), "sync 2");
    const auto timeout_ms = ms_since(timeout_started);
    require(lane_gate_timed_out(*words) == 7, "timeout not reported");
    require(timeout_ms >= 45 && timeout_ms < 1000, "timeout duration");
    words->timed_out = 0;

    // 3. wrap-around.
    require(lane_gate_reached(0, 0xFFFFFFFFu), "wrap: 0 is after 0xFFFFFFFF");
    require(!lane_gate_reached(0xFFFFFFFFu, 0), "wrap: 0xFFFFFFFF is before 0");
    words->published = 0xFFFFFFF0u;
    enqueue_lane_gate(alias, 0xFFFFFFF0u, 1'000'000'000ULL, stream);
    check(cudaStreamSynchronize(stream), "sync 3");
    require(lane_gate_timed_out(*words) == 0, "wrapped open gate timed out");

    // 4. open-gate cost.
    constexpr int gates = 2000;
    lane_gate_publish(*words, 0x10u + gates);
    check(cudaStreamSynchronize(stream), "sync 4a");
    const auto open_started = Clock::now();
    for (int index = 0; index < gates; ++index) {
        enqueue_lane_gate(alias, 0x10u + index, 1'000'000'000ULL, stream);
    }
    const auto enqueue_ms = ms_since(open_started);
    check(cudaStreamSynchronize(stream), "sync 4b");
    const auto open_ms = ms_since(open_started);
    require(lane_gate_timed_out(*words) == 0, "open gates timed out");

    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, device), "props");
    std::printf("lane_gate device=%d name=\"%s\" held_ms=%.2f timeout_ms=%.2f "
                "open_gate_us=%.2f enqueue_us=%.2f\n",
                device, props.name, held_ms, timeout_ms, open_ms * 1e3 / gates,
                enqueue_ms * 1e3 / gates);
    check(cudaFree(gpu), "cudaFree");
    check(cudaFreeHost(raw), "cudaFreeHost");
    check(cudaStreamDestroy(stream), "stream destroy");
}

} // namespace

int main() {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
            std::puts("lane_gate: no CUDA device, skipped");
            return 77;
        }
        for (int device = 0; device < count; ++device) { run_device(device); }
        std::puts("lane_gate: PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "lane_gate: FAIL %s\n", error.what());
        return 1;
    }
}
