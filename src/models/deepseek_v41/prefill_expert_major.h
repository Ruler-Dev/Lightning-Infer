#pragma once

// Expert-major prefill MoE (ProgramToggles::prefill_expert_major,
// INFERNIX_DEEPSEEK_PREFILL_EXPERT_MAJOR=1): host-only placement and packing of one layer's routed
// experts over the chunk (unit tested without CUDA).
//
// Every routed expert of the layer's union is computed exactly once over all the chunk columns
// that selected it, on one lane: a GPU (its VRAM copy, or its weights uploaded once from the RAM
// tier into a staging ring) or the CPU (canonical/ggml CPU expert on the RAM frame). A VRAM
// expert always runs on the GPU that holds it; every other expert goes to the lane that the cost
// model finishes first (largest experts first, ties to the owner GPU, then the other GPUs in
// segment order, then the CPU). The model uses configured rates only, never timings, so the
// placement is a pure function of the routing and the (frozen) tier state.
//
// Packing: every job (column, rank) gets one row of the owner's row buffer. Lanes are packed in
// lane order (GPUs in segment order, then the CPU); inside a lane the VRAM experts come first,
// then the uploaded / CPU experts, each group in ascending expert id; the jobs of one expert are
// consecutive, in column order. The combine then adds, per column, the six weighted
// contributions in rank order, exactly the layer-walk prefill's manifold_hc_post sequence.

#include "models/deepseek_v41/prefill_plan.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41 {

struct ExpertMajorDevice {
    double link_bytes_per_second = 0; // host -> device (uploads, results into this device)
    double row_seconds           = 0; // grouped expert kernel time per job row
    double expert_seconds        = 0; // fixed time per expert on the device
    bool uploads                 = false; // may receive host experts' weights
    bool remote                  = false; // may compute for another device's layer
    // Rows this device may compute for a layer it does not own (its remote row buffer).
    std::uint64_t row_capacity = std::numeric_limits<std::uint64_t>::max();
};

struct ExpertMajorCosts {
    double cpu_row_seconds    = 0; // CPU expert time per job row; <= 0: no CPU lane
    double cpu_expert_seconds = 0; // fixed time per CPU expert
    double row_bytes          = 0; // bytes of one output row crossing into the owner device
    double input_bytes        = 0; // bytes of the layer input sent once to a remote device
};

struct ExpertMajorExpert {
    std::uint32_t id = 0, rows = 0;
    std::uint64_t bytes = 0;
    int vram = -1; // device (segment index) whose VRAM holds it, -1 none
};

struct ExpertMajorPlacement {
    std::vector<int> lane;              // per expert: device index, or devices.size() for the CPU
    std::vector<std::uint8_t> upload;   // per expert: weights uploaded to the lane's device
    std::vector<double> link, compute;  // per device: predicted seconds
    double cpu = 0, makespan = 0;
};

inline ExpertMajorPlacement place_expert_major(std::span<const ExpertMajorExpert> experts,
                                               std::size_t owner,
                                               std::span<const ExpertMajorDevice> devices,
                                               const ExpertMajorCosts& costs) {
    const auto count = devices.size();
    if (owner >= count) { throw std::invalid_argument("DeepSeek expert-major: owner device"); }
    for (const auto& device : devices) {
        if (device.uploads && !(device.link_bytes_per_second > 0)) {
            throw std::invalid_argument("DeepSeek expert-major: upload lane without link rate");
        }
        if (!(device.row_seconds >= 0) || !(device.expert_seconds >= 0)) {
            throw std::invalid_argument("DeepSeek expert-major: device rates");
        }
    }
    if (!(devices[owner].link_bytes_per_second > 0)) {
        throw std::invalid_argument("DeepSeek expert-major: owner link rate");
    }
    ExpertMajorPlacement result;
    result.lane.assign(experts.size(), -1);
    result.upload.assign(experts.size(), 0);
    result.link.assign(count, 0.0);
    result.compute.assign(count, 0.0);
    std::vector<std::uint8_t> input_sent(count, 0);
    std::vector<std::uint64_t> used(count, 0);
    const auto owner_rate = devices[owner].link_bytes_per_second;
    const auto returned = [&](std::uint32_t rows) {
        return double(rows) * costs.row_bytes / owner_rate;
    };
    const auto input_cost = [&](std::size_t device) {
        return device == owner || input_sent[device]
                   ? 0.0
                   : costs.input_bytes / devices[device].link_bytes_per_second;
    };
    // VRAM experts: fixed placement.
    for (std::size_t index = 0; index < experts.size(); ++index) {
        const auto& expert = experts[index];
        if (expert.vram < 0) { continue; }
        const auto device = static_cast<std::size_t>(expert.vram);
        if (device >= count) { throw std::invalid_argument("DeepSeek expert-major: VRAM device"); }
        result.lane[index] = expert.vram;
        result.compute[device] +=
            double(expert.rows) * devices[device].row_seconds + devices[device].expert_seconds;
        if (device != owner) {
            used[device] += expert.rows;
            if (used[device] > devices[device].row_capacity) {
                throw std::invalid_argument("DeepSeek expert-major: remote VRAM rows over capacity");
            }
            if (!(devices[device].link_bytes_per_second > 0)) {
                throw std::invalid_argument("DeepSeek expert-major: remote device link rate");
            }
            result.link[device] += input_cost(device);
            input_sent[device] = 1;
            result.link[owner] += returned(expert.rows);
        }
    }
    // Every other expert: largest first (rows, then bytes), then ascending id.
    std::vector<std::size_t> order;
    for (std::size_t index = 0; index < experts.size(); ++index) {
        if (experts[index].vram < 0) { order.push_back(index); }
    }
    std::stable_sort(order.begin(), order.end(), [&](std::size_t left, std::size_t right) {
        const auto& a = experts[left];
        const auto& b = experts[right];
        if (a.rows != b.rows) { return a.rows > b.rows; }
        if (a.bytes != b.bytes) { return a.bytes > b.bytes; }
        return a.id < b.id;
    });
    const bool cpu_lane = costs.cpu_row_seconds > 0;
    const auto makespan = [&](const std::vector<double>& link, const std::vector<double>& compute,
                              double cpu) {
        double longest = cpu;
        for (std::size_t device = 0; device < count; ++device) {
            longest = std::max(longest, std::max(link[device], compute[device]));
        }
        return longest;
    };
    std::vector<std::size_t> candidates;
    candidates.push_back(owner);
    for (std::size_t device = 0; device < count; ++device) {
        if (device != owner && devices[device].remote) { candidates.push_back(device); }
    }
    for (const auto index : order) {
        const auto& expert = experts[index];
        int best_lane = -1;
        double best_span = std::numeric_limits<double>::infinity();
        double best_finish = best_span;
        auto link = result.link;
        auto compute = result.compute;
        for (const auto device : candidates) {
            if (!devices[device].uploads) { continue; }
            if (device != owner && used[device] + expert.rows > devices[device].row_capacity) {
                continue;
            }
            link = result.link;
            compute = result.compute;
            link[device] += double(expert.bytes) / devices[device].link_bytes_per_second +
                            input_cost(device);
            compute[device] +=
                double(expert.rows) * devices[device].row_seconds + devices[device].expert_seconds;
            if (device != owner) { link[owner] += returned(expert.rows); }
            const auto span   = makespan(link, compute, result.cpu);
            const auto finish = std::max(link[device], compute[device]);
            if (span < best_span || (span == best_span && finish < best_finish)) {
                best_lane   = static_cast<int>(device);
                best_span   = span;
                best_finish = finish;
            }
        }
        if (cpu_lane) {
            link = result.link;
            link[owner] += returned(expert.rows);
            const auto cpu = result.cpu + double(expert.rows) * costs.cpu_row_seconds +
                             costs.cpu_expert_seconds;
            const auto span = makespan(link, result.compute, cpu);
            if (span < best_span || (span == best_span && cpu < best_finish)) {
                best_lane   = static_cast<int>(count);
                best_span   = span;
                best_finish = cpu;
            }
        }
        if (best_lane < 0) {
            throw std::invalid_argument("DeepSeek expert-major: no lane can take a host expert");
        }
        result.lane[index] = best_lane;
        if (best_lane == static_cast<int>(count)) {
            result.link[owner] += returned(expert.rows);
            result.cpu += double(expert.rows) * costs.cpu_row_seconds + costs.cpu_expert_seconds;
        } else {
            const auto device = static_cast<std::size_t>(best_lane);
            result.upload[index] = 1;
            result.link[device] += double(expert.bytes) / devices[device].link_bytes_per_second +
                                   input_cost(device);
            input_sent[device] = input_sent[device] || device != owner;
            result.compute[device] +=
                double(expert.rows) * devices[device].row_seconds + devices[device].expert_seconds;
            if (device != owner) {
                result.link[owner] += returned(expert.rows);
                used[device] += expert.rows;
            }
        }
    }
    result.makespan = makespan(result.link, result.compute, result.cpu);
    return result;
}

struct ExpertMajorLayout {
    struct Lane {
        std::vector<std::uint32_t> experts; // indices into the placed expert list, packing order
        std::uint32_t first_row = 0, rows = 0, resident = 0; // resident: leading VRAM experts
    };
    std::vector<Lane> lanes;                  // devices..., CPU
    std::vector<std::uint32_t> expert_row;    // per placed expert: first row (global)
    std::vector<std::int32_t> slot;           // [column * top_k + rank] -> global row
    std::vector<std::int32_t> column;         // [global row] -> column
    std::uint32_t rows = 0;
};

// experts/placement as given to and returned by place_expert_major; groups[id]: the jobs of
// expert id (group_expert_routes). Every routed job must belong to a placed expert.
inline ExpertMajorLayout layout_expert_major(const std::vector<std::vector<ExpertRoute>>& groups,
                                             std::span<const ExpertMajorExpert> experts,
                                             const ExpertMajorPlacement& placement,
                                             std::size_t devices, std::uint32_t columns,
                                             std::uint32_t top_k) {
    if (placement.lane.size() != experts.size() || placement.upload.size() != experts.size() ||
        !columns || !top_k) {
        throw std::invalid_argument("DeepSeek expert-major layout: extent");
    }
    ExpertMajorLayout layout;
    layout.lanes.resize(devices + 1);
    layout.expert_row.assign(experts.size(), 0);
    layout.slot.assign(std::size_t(columns) * top_k, -1);
    for (std::size_t lane = 0; lane <= devices; ++lane) {
        auto& target = layout.lanes[lane];
        target.first_row = layout.rows;
        for (const bool resident : {true, false}) {
            std::vector<std::size_t> members;
            for (std::size_t index = 0; index < experts.size(); ++index) {
                if (placement.lane[index] < 0 || std::size_t(placement.lane[index]) > devices) {
                    throw std::invalid_argument("DeepSeek expert-major layout: lane");
                }
                if (std::size_t(placement.lane[index]) != lane) { continue; }
                const bool vram = experts[index].vram >= 0 && placement.upload[index] == 0 &&
                                  lane < devices;
                if (vram == resident) { members.push_back(index); }
            }
            std::stable_sort(members.begin(), members.end(), [&](std::size_t a, std::size_t b) {
                return experts[a].id < experts[b].id;
            });
            for (const auto index : members) {
                const auto id = experts[index].id;
                if (id >= groups.size() || groups[id].size() != experts[index].rows) {
                    throw std::invalid_argument("DeepSeek expert-major layout: expert rows");
                }
                layout.expert_row[index] = layout.rows;
                for (const auto job : groups[id]) {
                    if (job.column >= columns || job.rank >= top_k) {
                        throw std::invalid_argument("DeepSeek expert-major layout: job extent");
                    }
                    auto& slot = layout.slot[std::size_t(job.column) * top_k + job.rank];
                    if (slot >= 0) {
                        throw std::invalid_argument("DeepSeek expert-major layout: duplicate job");
                    }
                    slot = static_cast<std::int32_t>(layout.rows++);
                    layout.column.push_back(static_cast<std::int32_t>(job.column));
                }
                target.experts.push_back(static_cast<std::uint32_t>(index));
                target.resident += resident ? 1 : 0;
            }
        }
        target.rows = layout.rows - target.first_row;
    }
    for (const auto slot : layout.slot) {
        if (slot < 0) { throw std::invalid_argument("DeepSeek expert-major layout: unrouted job"); }
    }
    return layout;
}

// Upload batches of one device lane: consecutive uploaded experts (lane packing order) whose
// bytes fit one half of the staging ring. Returns, per uploaded expert of the lane (in order),
// its batch index and byte offset inside the batch's half.
struct ExpertMajorBatches {
    std::vector<std::uint32_t> batch;  // per uploaded expert
    std::vector<std::uint64_t> offset; // per uploaded expert, inside its half
    std::uint32_t count = 0;
};

inline ExpertMajorBatches batch_expert_uploads(std::span<const std::uint64_t> bytes,
                                               std::uint64_t half_bytes,
                                               std::uint64_t alignment = 256) {
    ExpertMajorBatches result;
    std::uint64_t used = 0;
    for (const auto size : bytes) {
        const auto aligned = (size + alignment - 1) / alignment * alignment;
        if (aligned > half_bytes) {
            throw std::invalid_argument("DeepSeek expert-major: staging half below one expert");
        }
        if (!result.count || used + aligned > half_bytes) {
            ++result.count;
            used = 0;
        }
        result.batch.push_back(result.count - 1);
        result.offset.push_back(used);
        used += aligned;
    }
    return result;
}

} // namespace infernix::models::deepseek_v41
