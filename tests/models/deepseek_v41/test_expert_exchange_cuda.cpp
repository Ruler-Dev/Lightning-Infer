// GPU check of the exclusive-tier exchange mechanics with real CUDA copies (WP2):
//   1. transactional same-class exchanges (exchange_expert) copy real-sized frames byte-exactly
//      between pinned RAM and VRAM, with the synchronous copies the residency issues;
//   2. background moves (ExpertBackgroundMover) on a low-priority copy stream, chunked and
//      fenced behind the compute stream, publish byte-exact frames and keep every key in one tier;
//   3. timings: one exchange, a denial (no copy), the primitive copies of the original exchange
//      (H2D, D2H, D2D, host memcpy), and how long a small critical-path copy waits behind a
//      background chunk (copy-engine sharing under WDDM).
// Uses ~120 MiB of VRAM and ~120 MiB of pinned RAM per device; no model file is read.
#include "models/deepseek_v41/expert_prefetch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using infernix::models::deepseek_v41::ExpertBackgroundIo;
using infernix::models::deepseek_v41::ExpertBackgroundMover;
using infernix::models::deepseek_v41::ExpertClassCache;
using infernix::models::deepseek_v41::ExpertExchangeIo;
using infernix::models::deepseek_v41::ExpertExchangePeers;
using infernix::models::deepseek_v41::ExpertExchangeRequest;
using infernix::models::deepseek_v41::ExpertExchangeResult;
using infernix::models::deepseek_v41::ExpertPrefetch;
using Clock = std::chrono::steady_clock;

namespace {
void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

double since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::byte pattern(std::uint32_t key, std::size_t offset) {
    return std::byte((key * 131 + offset * 7 + (offset >> 12) * 3 + 11) & 0xff);
}

struct Pinned {
    std::byte* data = nullptr;
    explicit Pinned(std::size_t bytes) {
        check(cudaMallocHost(reinterpret_cast<void**>(&data), bytes), "cudaMallocHost");
    }
    ~Pinned() { (void)cudaFreeHost(data); }
};

struct Device {
    std::byte* data = nullptr;
    explicit Device(std::size_t bytes) {
        check(cudaMalloc(reinterpret_cast<void**>(&data), bytes), "cudaMalloc");
    }
    ~Device() { (void)cudaFree(data); }
};

struct Stream {
    cudaStream_t handle = nullptr;
    explicit Stream(int priority) {
        check(cudaStreamCreateWithPriority(&handle, cudaStreamNonBlocking, priority), "stream");
    }
    ~Stream() { (void)cudaStreamDestroy(handle); }
};

struct Event {
    cudaEvent_t handle = nullptr;
    Event() { check(cudaEventCreateWithFlags(&handle, cudaEventDisableTiming), "event"); }
    ~Event() { (void)cudaEventDestroy(handle); }
};

void run_device(int device) {
    check(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, device), "properties");
    std::printf("device=%d name=\"%s\" sms=%d async_engines=%d pci_bus=%d bus_width=%d "
                "unified_addressing=%d\n",
                device, props.name, props.multiProcessorCount, props.asyncEngineCount,
                props.pciBusID, props.memoryBusWidth, props.unifiedAddressing);
    // Three real DeepSeek V4.1 frame classes; four keys per class (12 keys, ~104 MiB).
    const std::uint64_t classes[] = {7741440, 8663040, 9123840};
    std::vector<std::uint64_t> sizes;
    for (std::uint32_t key = 0; key < 12; ++key) { sizes.push_back(classes[key % 3]); }
    // VRAM holds keys 0-5; RAM holds keys 6-11 plus one free frame of each class (the slack
    // background demotions move into).
    std::uint64_t vram_bytes = 0, ram_bytes = classes[0] + classes[1] + classes[2];
    for (std::uint32_t key = 0; key < 12; ++key) { (key < 6 ? vram_bytes : ram_bytes) += sizes[key]; }
    Device vram(vram_bytes), staging(classes[2]), device_scratch(classes[2]);
    Pinned ram(ram_bytes), scratch(classes[2]), check_buffer(classes[2]);
    int least = 0, greatest = 0;
    check(cudaDeviceGetStreamPriorityRange(&least, &greatest), "priority range");
    Stream compute(greatest), background(least);
    Event done, fence;
    const std::array vram_regions{vram_bytes};
    const std::array ram_regions{std::span<std::byte>(ram.data, ram_bytes)};
    ExpertClassCache gpu(sizes, vram_regions);
    ExpertPrefetch host(sizes, ram_regions, [](std::uint32_t, std::span<std::byte>) -> std::uint64_t {
        throw std::runtime_error("exchange read the source");
    });
    const auto fill = [&](std::uint32_t key, std::byte* target) {
        for (std::uint64_t offset = 0; offset < sizes[key]; ++offset) {
            target[offset] = pattern(key, offset);
        }
    };
    for (std::uint32_t key = 0; key < 12; ++key) {
        if (key < 6) {
            const auto lease = gpu.reserve(key, {}, false);
            require(lease.has_value(), "VRAM fill");
            fill(key, scratch.data);
            check(cudaMemcpy(vram.data + lease->offset, scratch.data, sizes[key],
                             cudaMemcpyHostToDevice),
                  "fill upload");
            gpu.publish(*lease);
            gpu.release(*lease);
        } else {
            require(host.store(key, [&](std::span<std::byte> target) { fill(key, target.data()); }),
                    "RAM fill");
        }
    }
    const auto verify_vram = [&](std::uint32_t key, std::uint64_t offset) {
        check(cudaMemcpy(check_buffer.data, vram.data + offset, sizes[key], cudaMemcpyDeviceToHost),
              "verify download");
        for (std::uint64_t index = 0; index < sizes[key]; ++index) {
            if (check_buffer.data[index] != pattern(key, index)) {
                throw std::runtime_error("VRAM frame bytes differ from the original");
            }
        }
    };
    const auto verify_all = [&] {
        for (std::uint32_t key = 0; key < 12; ++key) {
            unsigned copies = 0;
            if (const auto lease = gpu.acquire(key)) {
                ++copies;
                verify_vram(key, lease->offset);
                gpu.release(*lease);
            }
            if (const auto lease = host.lease_ready(key)) {
                ++copies;
                const auto bytes = host.bytes(*lease);
                for (std::uint64_t index = 0; index < bytes.size(); ++index) {
                    if (bytes[index] != pattern(key, index)) {
                        throw std::runtime_error("RAM frame bytes differ from the original");
                    }
                }
                host.release(*lease);
            }
            require(copies == 1, "key duplicated or lost");
        }
    };
    verify_all();
    // Synchronous primitive costs (what the original exchange chains per miss).
    const auto bytes = classes[1];
    const auto time_copy = [&](void* to, const void* from, cudaMemcpyKind kind) {
        check(cudaMemcpyAsync(to, from, bytes, kind, compute.handle), "warm copy");
        check(cudaStreamSynchronize(compute.handle), "warm sync");
        double best = 1e9;
        for (int repeat = 0; repeat < 5; ++repeat) {
            const auto start = Clock::now();
            check(cudaMemcpyAsync(to, from, bytes, kind, compute.handle), "timed copy");
            check(cudaStreamSynchronize(compute.handle), "timed sync");
            best = std::min(best, since(start));
        }
        return best;
    };
    const double h2d = time_copy(staging.data, scratch.data, cudaMemcpyHostToDevice);
    const double d2h = time_copy(scratch.data, staging.data, cudaMemcpyDeviceToHost);
    const double d2d = time_copy(device_scratch.data, staging.data, cudaMemcpyDeviceToDevice);
    double memcpy_ms = 1e9;
    for (int repeat = 0; repeat < 5; ++repeat) {
        const auto start = Clock::now();
        std::memcpy(check_buffer.data, scratch.data, bytes);
        memcpy_ms = std::min(memcpy_ms, since(start));
    }
    std::printf("device=%d frame_bytes=%llu h2d_ms=%.3f d2h_ms=%.3f d2d_ms=%.3f host_memcpy_ms=%.3f "
                "h2d_gbps=%.2f d2h_gbps=%.2f\n",
                device, static_cast<unsigned long long>(bytes), h2d, d2h, d2d, memcpy_ms,
                bytes / h2d / 1e6, bytes / d2h / 1e6);
    verify_all();
    // 1. Transactional exchanges with the residency's synchronous copies.
    ExpertExchangeIo io;
    io.upload = [&](std::span<const std::byte> source,
                    const std::optional<ExpertClassCache::Lease>& frame) {
        check(cudaMemcpyAsync(frame ? vram.data + frame->offset : staging.data, source.data(),
                              source.size(), cudaMemcpyHostToDevice, compute.handle),
              "exchange upload");
        check(cudaStreamSynchronize(compute.handle), "exchange upload sync");
    };
    io.write_back = [&](const ExpertClassCache::Lease& victim, std::span<std::byte> target) {
        check(cudaMemcpyAsync(target.data(), vram.data + victim.offset, target.size(),
                              cudaMemcpyDeviceToHost, compute.handle),
              "exchange writeback");
        check(cudaStreamSynchronize(compute.handle), "exchange writeback sync");
    };
    io.commit = [&](const ExpertClassCache::Lease& frame) {
        check(cudaMemcpyAsync(vram.data + frame.offset, staging.data, frame.bytes,
                              cudaMemcpyDeviceToDevice, compute.handle),
              "exchange commit");
    };
    io.restore = [&](std::span<std::byte> target) {
        check(cudaMemcpyAsync(target.data(), staging.data, target.size(), cudaMemcpyDeviceToHost,
                              compute.handle),
              "exchange restore");
        check(cudaStreamSynchronize(compute.handle), "exchange restore sync");
    };
    const ExpertExchangePeers no_peers;
    double exchange_ms = 0, stream_ms = 0;
    unsigned exchanges = 0, streams = 0;
    for (int round = 0; round < 24; ++round) {
        const std::uint32_t key = 6 + static_cast<std::uint32_t>(round % 6);
        if (const auto hit = gpu.acquire(key)) {
            gpu.release(*hit);
            continue;
        }
        const std::array group{key};
        for (int touch = 0; touch < 3; ++touch) { gpu.touch(group); }
        ExpertExchangeRequest request;
        request.key     = key;
        request.promote = round % 4 != 3;
        const auto start  = Clock::now();
        const auto result = exchange_expert(gpu, host, no_peers, request, io);
        check(cudaStreamSynchronize(compute.handle), "exchange end");
        const auto elapsed = since(start);
        if (result.outcome == ExpertExchangeResult::Outcome::exchanged) {
            exchange_ms += elapsed;
            ++exchanges;
            verify_vram(key, result.frame->offset);
        } else {
            stream_ms += elapsed;
            ++streams;
            check(cudaMemcpy(check_buffer.data, staging.data, sizes[key], cudaMemcpyDeviceToHost),
                  "staging check");
            for (std::uint64_t index = 0; index < sizes[key]; ++index) {
                require(check_buffer.data[index] == pattern(key, index), "staged bytes differ");
            }
        }
        if (result.frame) { gpu.release(*result.frame); }
        verify_all();
    }
    require(exchanges > 0 && streams > 0, "exchange benchmark did not exchange and stream");
    std::printf("device=%d transactional exchanges=%u exchange_ms=%.3f streamed=%u stream_ms=%.3f\n",
                device, exchanges, exchange_ms / exchanges, streams, stream_ms / streams);
    // 2. Background moves with the residency's copy-stream engine.
    bool pending = false;
    ExpertBackgroundIo background_io;
    background_io.copy = [&](bool up, const ExpertClassCache::Lease& frame,
                             std::span<std::byte> host_frame, std::uint64_t offset,
                             std::uint64_t count) {
        auto* device_bytes = vram.data + frame.offset + offset;
        auto* host_bytes   = host_frame.data() + offset;
        check(cudaMemcpyAsync(up ? static_cast<void*>(device_bytes) : host_bytes,
                              up ? static_cast<const void*>(host_bytes) : device_bytes, count,
                              up ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost,
                              background.handle),
              "background copy");
        check(cudaEventRecord(done.handle, background.handle), "background record");
        pending = true;
    };
    background_io.done = [&] {
        if (!pending) { return true; }
        const auto status = cudaEventQuery(done.handle);
        if (status == cudaErrorNotReady) {
            (void)cudaGetLastError();
            return false;
        }
        check(status, "background query");
        pending = false;
        return true;
    };
    background_io.wait = [&] {
        if (pending) { check(cudaEventSynchronize(done.handle), "background wait"); }
        pending = false;
    };
    background_io.fence = [&] {
        check(cudaEventRecord(fence.handle, compute.handle), "fence record");
        check(cudaStreamWaitEvent(background.handle, fence.handle, 0), "fence wait");
    };
    background_io.async_ram = [](const ExpertClassCache::Lease&) { return true; };
    ExpertBackgroundMover::Options options;
    options.margin    = 1;
    options.min_count = 1;
    ExpertBackgroundMover mover(gpu, host, options, background_io);
    unsigned steps = 0;
    const auto background_start = Clock::now();
    for (int round = 0; round < 24; ++round) {
        // The next key that lives in RAM (the transactional phase moved some keys up).
        std::uint32_t key = static_cast<std::uint32_t>(round % 12);
        for (std::uint32_t probe = 0; probe < 12 && !host.contains(key); ++probe) {
            key = (key + 1) % 12;
        }
        const std::array group{key};
        for (int touch = 0; touch < 4; ++touch) { gpu.touch(group); }
        if (const auto hit = gpu.acquire(key)) {
            gpu.release(*hit);
            continue;
        }
        mover.note(key);
        // Steps of one chunk each until the candidate is resident, as idle windows would allow.
        for (int guard = 0; guard < 4000; ++guard) {
            mover.step(1ULL << 20, {});
            ++steps;
            const auto lease = gpu.acquire(key);
            if (lease) { gpu.release(*lease); }
            if (lease && !mover.busy()) { break; }
        }
        verify_all();
    }
    mover.finish();
    check(cudaStreamSynchronize(background.handle), "background end");
    verify_all();
    const auto& moved = mover.stats();
    std::printf("device=%d background up=%llu down=%llu chunks=%llu steps=%u deferred=%llu "
                "wall_ms=%.3f\n",
                device, static_cast<unsigned long long>(moved.committed_up),
                static_cast<unsigned long long>(moved.committed_down),
                static_cast<unsigned long long>(moved.chunks), steps,
                static_cast<unsigned long long>(moved.deferred_commits), since(background_start));
    require(moved.committed_up > 0 && moved.committed_down > 0, "background moves did not commit");
    // 3. A small critical-path copy behind a background chunk on the other stream.
    Device small_device(64 * 1024);
    Pinned small_host(64 * 1024);
    const auto small_copy = [&](cudaMemcpyKind kind, std::size_t count) {
        const auto start = Clock::now();
        check(cudaMemcpyAsync(kind == cudaMemcpyHostToDevice ? static_cast<void*>(small_device.data)
                                                             : small_host.data,
                              kind == cudaMemcpyHostToDevice ? static_cast<const void*>(small_host.data)
                                                             : small_device.data,
                              count, kind, compute.handle),
              "small copy");
        check(cudaStreamSynchronize(compute.handle), "small sync");
        return since(start);
    };
    const auto behind = [&](bool background_up, cudaMemcpyKind kind, std::size_t count,
                            std::size_t chunk) {
        double worst = 0, total = 0;
        for (int repeat = 0; repeat < 5; ++repeat) {
            check(cudaMemcpyAsync(background_up ? static_cast<void*>(staging.data) : scratch.data,
                                  background_up ? static_cast<const void*>(scratch.data) : staging.data,
                                  chunk,
                                  background_up ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost,
                                  background.handle),
                  "background chunk");
            (void)cudaStreamQuery(background.handle);
            (void)cudaGetLastError();
            const auto waited = small_copy(kind, count);
            check(cudaStreamSynchronize(background.handle), "chunk end");
            worst = std::max(worst, waited);
            total += waited;
        }
        return std::pair{total / 5, worst};
    };
    (void)small_copy(cudaMemcpyHostToDevice, 20480);
    (void)small_copy(cudaMemcpyDeviceToHost, 10240);
    double idle_h2d = 1e9, idle_d2h = 1e9;
    for (int repeat = 0; repeat < 5; ++repeat) {
        idle_h2d = std::min(idle_h2d, small_copy(cudaMemcpyHostToDevice, 20480));
        idle_d2h = std::min(idle_d2h, small_copy(cudaMemcpyDeviceToHost, 10240));
    }
    for (const std::size_t chunk : {std::size_t(1) << 20, std::size_t(bytes)}) {
        const auto same_h2d     = behind(true, cudaMemcpyHostToDevice, 20480, chunk);
        const auto opposite_d2h = behind(true, cudaMemcpyDeviceToHost, 10240, chunk);
        const auto down_h2d     = behind(false, cudaMemcpyHostToDevice, 20480, chunk);
        std::printf("device=%d chunk_bytes=%zu idle_h2d_ms=%.3f idle_d2h_ms=%.3f "
                    "h2d_behind_h2d_ms=%.3f(max %.3f) d2h_behind_h2d_ms=%.3f(max %.3f) "
                    "h2d_behind_d2h_ms=%.3f(max %.3f)\n",
                    device, chunk, idle_h2d, idle_d2h, same_h2d.first, same_h2d.second,
                    opposite_d2h.first, opposite_d2h.second, down_h2d.first, down_h2d.second);
    }
    // Event query and fence costs (host side, per call).
    const auto query_start = Clock::now();
    for (int repeat = 0; repeat < 1000; ++repeat) { (void)cudaEventQuery(done.handle); }
    const double query_us = since(query_start);
    const auto fence_start = Clock::now();
    for (int repeat = 0; repeat < 1000; ++repeat) {
        check(cudaEventRecord(fence.handle, compute.handle), "fence record");
        check(cudaStreamWaitEvent(background.handle, fence.handle, 0), "fence wait");
    }
    check(cudaStreamSynchronize(background.handle), "fence end");
    const double fence_us = since(fence_start);
    std::printf("device=%d event_query_us=%.3f fence_us=%.3f\n", device, query_us, fence_us);
}
} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::puts("expert_exchange_cuda=SKIP no CUDA device");
        return 77;
    }
    try {
        for (int device = 0; device < count; ++device) {
            if (const char* only = std::getenv("INFERNIX_TEST_DEVICE");
                only && *only && std::atoi(only) != device) {
                continue;
            }
            run_device(device);
        }
        std::puts("expert_exchange_cuda=PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "expert_exchange_cuda=FAIL %s\n", error.what());
        return 1;
    }
}
