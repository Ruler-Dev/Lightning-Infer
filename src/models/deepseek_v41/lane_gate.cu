#include "models/deepseek_v41/lane_gate.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <stdexcept>
#include <string>

namespace infernix::models::deepseek_v41 {
namespace {

__device__ __forceinline__ std::uint32_t load_acquire_system(const std::uint32_t* word) {
    std::uint32_t value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(word) : "memory");
    return value;
}

__device__ __forceinline__ std::uint64_t global_ns() {
    std::uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

// Bounded by %globaltimer (ns). Forward steps are capped at 1 ms so a timer re-sync cannot expire
// the gate early; a poll (system-memory acquire load + 1 us nanosleep) measured ~1.1 us on the
// RTX PRO 4000, so timeout_ns / 500 polls is a second, looser bound if the timer stalls.
__global__ void lane_gate_kernel(const std::uint32_t* published, std::uint32_t* timed_out,
                                 std::uint32_t sequence, std::uint64_t timeout_ns) {
    constexpr std::uint64_t max_step_ns = 1'000'000;
    auto last             = global_ns();
    std::uint64_t elapsed = 0;
    const auto max_polls  = timeout_ns / 500 + 1;
    for (std::uint64_t polls = 0;; ++polls) {
        const auto value = load_acquire_system(published);
        if (static_cast<std::int32_t>(value - sequence) >= 0) { break; }
        const auto now = global_ns();
        if (now > last) { elapsed += now - last < max_step_ns ? now - last : max_step_ns; }
        last = now;
        if (elapsed > timeout_ns || polls > max_polls) {
            *reinterpret_cast<volatile std::uint32_t*>(timed_out) = sequence;
            __threadfence_system();
            break;
        }
        __nanosleep(1000);
    }
    // Later kernels and copies of the stream read what the lane wrote before publishing.
    __threadfence_system();
}

// Default gate: the polling kernel above. INFERNIX_DEEPSEEK_LANE_GATE_HOST=1 uses a host function
// on the stream (cudaLaunchHostFunc) that waits for the lane instead (no SM spinning, more latency).
bool kernel_gate() {
    static const bool value = [] {
        const char* v = std::getenv("INFERNIX_DEEPSEEK_LANE_GATE_HOST");
        return !(v != nullptr && v[0] == '1');
    }();
    return value;
}

struct HostGate {
    LaneGateWords* words;
    std::uint32_t sequence;
    std::uint64_t timeout_ns;
};

void CUDART_CB host_gate(void* data) {
    const auto gate    = *static_cast<HostGate*>(data);
    delete static_cast<HostGate*>(data);
    const auto started = std::chrono::steady_clock::now();
    for (std::uint32_t spins = 0;; ++spins) {
        if (lane_gate_reached(lane_gate_published(*gate.words), gate.sequence)) { return; }
        if (spins > 64) {
            if (std::chrono::steady_clock::now() - started >
                std::chrono::nanoseconds(gate.timeout_ns)) {
                std::atomic_ref<std::uint32_t>(gate.words->timed_out)
                    .store(gate.sequence, std::memory_order_release);
                return;
            }
            std::this_thread::yield();
        }
    }
}

} // namespace

LaneGateWords* lane_gate_device_alias(LaneGateWords* host_words) {
    if (!kernel_gate()) { return host_words; } // host-function gate uses the host words
    void* device_words = nullptr;
    const auto err     = cudaHostGetDevicePointer(&device_words, host_words, 0);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("DeepSeek lane gate: host word not mapped: ") +
                                 cudaGetErrorString(err));
    }
    return static_cast<LaneGateWords*>(device_words);
}

std::string lane_gate_self_test(LaneGateWords* host_words, LaneGateWords* device_words,
                                cudaStream_t stream) {
    const auto check = [](cudaError_t status, const char* what) {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("DeepSeek lane gate self-test ") + what + ": " +
                                     cudaGetErrorString(status));
        }
    };
    using Clock = std::chrono::steady_clock;
    check(cudaStreamSynchronize(stream), "sync");
    auto& timed_out       = host_words->timed_out;
    const auto published  = lane_gate_published(*host_words);
    std::atomic_ref<std::uint32_t>(timed_out).store(0, std::memory_order_release);
    // Open: the published sequence passes at once.
    enqueue_lane_gate(device_words, published, 1'000'000'000ULL, stream);
    check(cudaStreamSynchronize(stream), "open gate");
    if (lane_gate_timed_out(*host_words) != 0) { return "an open gate timed out"; }
    // Closed: a sequence far ahead holds the stream for its 3 ms timeout and reports itself.
    const auto closed  = published + 0x7FFFFFFFu;
    const auto started = Clock::now();
    enqueue_lane_gate(device_words, closed, 3'000'000ULL, stream);
    const auto early = cudaStreamQuery(stream);
    (void)cudaGetLastError();
    check(cudaStreamSynchronize(stream), "closed gate");
    const auto held_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    const auto reported = lane_gate_timed_out(*host_words);
    std::atomic_ref<std::uint32_t>(timed_out).store(0, std::memory_order_release);
    if (reported != closed || early != cudaErrorNotReady || held_ms < 2.0 || held_ms > 1000.0) {
        return "closed gate: reported=" + std::to_string(reported) + " expected=" +
               std::to_string(closed) + " held_ms=" + std::to_string(held_ms) +
               " early_status=" + std::to_string(static_cast<int>(early));
    }
    return {};
}

void enqueue_lane_gate(LaneGateWords* device_words, std::uint32_t sequence,
                       std::uint64_t timeout_ns, cudaStream_t stream) {
    if (!kernel_gate()) {
        auto* gate = new HostGate{device_words, sequence, timeout_ns};
        const auto err = cudaLaunchHostFunc(stream, host_gate, gate);
        if (err != cudaSuccess) {
            delete gate;
            throw std::runtime_error(std::string("DeepSeek lane gate host function: ") +
                                     cudaGetErrorString(err));
        }
        return;
    }
    auto* base = device_words;
    lane_gate_kernel<<<1, 1, 0, stream>>>(&base->published, &base->timed_out, sequence,
                                          timeout_ns);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("DeepSeek lane gate launch: ") +
                                 cudaGetErrorString(err));
    }
}

} // namespace infernix::models::deepseek_v41
