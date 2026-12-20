// Expert-major prefill placement / packing (prefill_expert_major.h): host only.
#include "models/deepseek_v41/prefill_expert_major.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <random>
#include <stdexcept>

using namespace infernix::models::deepseek_v41;

namespace {
void require(bool value, const char* what) {
    if (!value) { throw std::runtime_error(std::string("expert-major mismatch: ") + what); }
}

template <typename Function> void rejects(Function&& function, const char* what) {
    bool failed = false;
    try {
        function();
    } catch (const std::invalid_argument&) { failed = true; }
    require(failed, what);
}

constexpr std::uint64_t expert_bytes = 8650752;

// Devices: 0 = slow link (PRO, Gen3 x4), 1 = fast link (5080, Gen4 x16).
std::vector<ExpertMajorDevice> two_devices(bool remote_fast) {
    std::vector<ExpertMajorDevice> devices(2);
    devices[0] = {3.1e9, 9e-6, 20e-6, true, false};
    devices[1] = {25e9, 6e-6, 20e-6, true, remote_fast};
    return devices;
}
} // namespace

int main() {
    try {
        const std::uint32_t top_k = 6, experts = 384;
        std::mt19937 random(271828);
        for (const auto columns : {1U, 2U, 7U, 300U, 1500U, 2049U, 8192U}) {
            std::vector<std::int32_t> ids(std::size_t(columns) * top_k);
            for (std::uint32_t column = 0; column < columns; ++column) {
                std::vector<std::int32_t> chosen;
                while (chosen.size() < top_k) {
                    const auto id = std::int32_t(random() % experts);
                    if (std::find(chosen.begin(), chosen.end(), id) == chosen.end()) {
                        chosen.push_back(id);
                    }
                }
                std::copy(chosen.begin(), chosen.end(), ids.begin() + std::size_t(column) * top_k);
            }
            const auto groups = group_expert_routes(ids, columns, top_k, experts);
            for (const std::size_t owner : {0U, 1U}) {
                std::vector<ExpertMajorExpert> list;
                for (std::uint32_t id = 0; id < experts; ++id) {
                    if (groups[id].empty()) { continue; }
                    // A third of the experts in the owner's VRAM, the rest on the host.
                    const int vram = id % 3 == 0 ? int(owner) : -1;
                    list.push_back({id, std::uint32_t(groups[id].size()), expert_bytes, vram});
                }
                auto devices = two_devices(true);
                devices[1].row_capacity = std::uint64_t(columns) * 3;
                ExpertMajorCosts costs;
                costs.cpu_row_seconds    = columns > 2048 ? 0.0 : 0.28e-3;
                costs.cpu_expert_seconds = 20e-6;
                costs.row_bytes          = 5120 * 4;
                costs.input_bytes        = double(columns) * 5120 * 2;
                const auto placement     = place_expert_major(list, owner, devices, costs);
                const auto again         = place_expert_major(list, owner, devices, costs);
                require(placement.lane == again.lane, "deterministic placement");
                std::uint64_t remote_rows = 0;
                for (std::size_t index = 0; index < list.size(); ++index) {
                    const auto lane = placement.lane[index];
                    require(lane >= 0 && lane <= 2, "lane range");
                    if (columns > 2048) {
                        require(lane < 2, "GPU-only wide span");
                        require(bool(placement.upload[index]) == (list[index].vram < 0),
                                "one upload per nonresident expert");
                    }
                    if (list[index].vram >= 0) {
                        require(lane == list[index].vram && !placement.upload[index],
                                "VRAM experts stay on their GPU");
                    } else {
                        require((lane < 2) == (placement.upload[index] != 0), "upload flag");
                    }
                    if (owner == 0 && lane == 1) { remote_rows += list[index].rows; }
                    // The slow-link owner never receives the fast device's work (remote off for
                    // device 0) and the fast owner never sends to the slow one.
                    if (owner == 1) { require(lane != 0, "no remote lane to a slower link"); }
                }
                require(remote_rows <= std::uint64_t(columns) * 3, "remote row capacity");
                const auto layout =
                    layout_expert_major(groups, list, placement, 2, columns, top_k);
                require(layout.rows == columns * top_k, "every job has a row");
                require(layout.column.size() == layout.rows, "row columns");
                // Lanes partition the rows in lane order; every slot is a valid row whose column
                // is the slot's column; rows of one expert are consecutive in column order.
                std::uint32_t next = 0;
                for (const auto& lane : layout.lanes) {
                    require(lane.first_row == next, "lane order");
                    next += lane.rows;
                    std::uint32_t row = lane.first_row;
                    for (std::size_t k = 0; k < lane.experts.size(); ++k) {
                        const auto index = lane.experts[k];
                        require(layout.expert_row[index] == row, "expert rows consecutive");
                        const auto& jobs = groups[list[index].id];
                        for (std::size_t j = 0; j < jobs.size(); ++j) {
                            require(layout.column[row + j] == std::int32_t(jobs[j].column),
                                    "row column");
                            require(layout.slot[std::size_t(jobs[j].column) * top_k +
                                                jobs[j].rank] == std::int32_t(row + j),
                                    "slot row");
                        }
                        row += list[index].rows;
                        if (k < lane.resident) {
                            require(list[index].vram >= 0, "resident experts first");
                        }
                    }
                    require(row == lane.first_row + lane.rows, "lane rows");
                }
                require(next == layout.rows, "all rows");
                if (columns >= 300 && owner == 0) {
                    // Slow-link owner with a fast remote GPU: most host experts leave it.
                    require(remote_rows > 0, "fast remote lane used");
                }
            }
        }
        // CPU lane wins a single-row expert against a slow link only.
        {
            const std::vector<ExpertMajorExpert> list{{5, 1, expert_bytes, -1}};
            auto devices = two_devices(false);
            ExpertMajorCosts costs;
            costs.cpu_row_seconds = 0.28e-3;
            costs.row_bytes       = 5120 * 4;
            costs.input_bytes     = 5120 * 2;
            require(place_expert_major(list, 0, devices, costs).lane[0] == 2, "CPU vs Gen3");
            // Against the Gen4 link the measured CPU row (0.28 ms) still beats a 0.35 ms upload;
            // a slower CPU (fewer workers) loses.
            require(place_expert_major(list, 1, devices, costs).lane[0] == 2, "CPU vs Gen4");
            costs.cpu_row_seconds = 0.5e-3;
            require(place_expert_major(list, 1, devices, costs).lane[0] == 1, "Gen4 vs slow CPU");
            costs.cpu_row_seconds = 0;
            require(place_expert_major(list, 0, devices, costs).lane[0] == 0, "no CPU lane");
        }
        // Upload batches: halves never exceeded, offsets aligned, order kept.
        {
            const std::vector<std::uint64_t> bytes{expert_bytes, 100, expert_bytes, 300,
                                                   expert_bytes};
            const auto batches = batch_expert_uploads(bytes, 2 * expert_bytes);
            require(batches.count == 3, "batch count");
            require(batches.batch == std::vector<std::uint32_t>({0, 0, 1, 1, 2}), "batches");
            require(batches.offset[1] == expert_bytes && batches.offset[3] == expert_bytes,
                    "offsets");
            rejects([&] { (void)batch_expert_uploads(bytes, expert_bytes - 1); }, "small half");
        }
        rejects(
            [&] {
                const std::vector<ExpertMajorExpert> list{{1, 1, expert_bytes, -1}};
                std::vector<ExpertMajorDevice> devices(1);
                (void)place_expert_major(list, 0, devices, ExpertMajorCosts{});
            },
            "owner without link");
        std::puts("deepseek_prefill_expert_major_test ok");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
