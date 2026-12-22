#include "models/deepseek_v41/prefill_plan.h"
#include "models/deepseek_v41/promotion_budget.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <random>
#include <stdexcept>

using namespace infernix::models::deepseek_v41;

namespace {
void require(bool value) {
    if (!value) { throw std::runtime_error("DeepSeek prefill plan mismatch"); }
}

template <typename Function>
void rejects(Function&& function) {
    bool failed = false;
    try {
        function();
    } catch (const std::invalid_argument&) { failed = true; }
    require(failed);
}
} // namespace

int main() {
    try {
        // A prefill call can publish its own prefix, independently of any later calls.
        std::vector<std::uint32_t> ratios(40, 1);
        std::fill_n(ratios.begin(), 20, 2);
        std::vector<bool> sources(40);
        sources[2] = sources[20] = true;
        std::array<std::uint32_t, 2> engram{1, 14};
        const auto limit = [&](std::uint32_t remaining) {
            return prompt_layer_limit(ratios, sources, engram, 128, remaining);
        };
        constexpr auto warm = 19 * 127 + 128;
        require(limit(warm - 1) == 40 && limit(warm) == 21 && limit(warm + 1) == 21);
        require(limit(8191 - 4915) == 21 && limit(8191 - 6553) == 40 && limit(0) == 40);
        engram[1] = 21;
        require(limit(8192) == 40);
        engram[1] = 14;
        ratios[39] = 2;
        require(limit(8192) == 40);
        ratios[39] = 1;
        sources[39] = true;
        require(limit(8192) == 40);
        sources[39] = false;
        sources[20] = false;
        require(limit(8192) == 40);

        ExpertPromotionBudget bytes(40000000, 0.013);
        for (int index = 0; index < 3; ++index) {
            require(bytes.admits(10229760));
            bytes.complete(10229760, 0.003);
        }
        require(!bytes.admits(10229760));
        require(bytes.admits(7741440));
        bytes.complete(7741440, 0.0041);
        require(!bytes.admits(1));
        bytes.begin_round();
        require(bytes.admits(10229760));
        bytes.complete(10229760, 0.02);
        require(!bytes.admits(1));
        rejects([&] { bytes.complete(1, 0); });
        rejects([&] { ExpertPromotionBudget invalid(0, -1); });
        ExpertPromotionBudget unbounded(0, 0);
        unbounded.complete(10229760, 0.02);
        require(unbounded.admits(10229760));
        std::mt19937 random(314159);
        for (const auto columns : {1U, 2U, 6U, 127U, 128U, 129U, 4096U}) {
            std::vector<std::int32_t> ids(std::size_t(columns) * 6);
            for (std::uint32_t column = 0; column < columns; ++column) {
                std::array<std::int32_t, 384> pool;
                for (std::size_t index = 0; index < pool.size(); ++index) {
                    pool[index] = int(index);
                }
                std::shuffle(pool.begin(), pool.end(), random);
                std::copy_n(pool.begin(), 6, ids.begin() + std::size_t(column) * 6);
            }
            const auto groups = group_expert_routes(ids, columns, 6, 384);
            std::vector<unsigned> visits(ids.size());
            std::vector<float> scattered(ids.size());
            std::uint32_t loads = 0;
            for (std::uint32_t expert = 0; expert < groups.size(); ++expert) {
                if (!groups[expert].empty()) { ++loads; }
                for (const auto job : groups[expert]) {
                    const auto offset = std::size_t(job.column) * 6 + job.rank;
                    require(ids[offset] == std::int32_t(expert));
                    require(++visits[offset] == 1);
                    scattered[offset] =
                        float(expert + 1) * (job.rank % 2 ? -0.1234567F : 0.7654321F);
                }
            }
            require(loads <= 384 && loads <= columns * 6);
            require(std::all_of(visits.begin(), visits.end(),
                                [](unsigned count) { return count == 1; }));
            for (std::uint32_t column = 0; column < columns; ++column) {
                float baseline = 0, grouped = 0;
                for (std::uint32_t rank = 0; rank < 6; ++rank) {
                    const auto offset = std::size_t(column) * 6 + rank;
                    baseline += float(ids[offset] + 1) * (rank % 2 ? -0.1234567F : 0.7654321F);
                    grouped += scattered[offset];
                }
                require(std::bit_cast<std::uint32_t>(baseline) ==
                        std::bit_cast<std::uint32_t>(grouped));
            }
        }
        // Residency-aware placement: every (column, rank) job gets one packed slot, owner jobs
        // first, each side in (expert ascending, job) order; the per-column rank-order combine
        // through the slots reproduces the single-device sum bit for bit.
        std::mt19937 placement_random(271828);
        std::size_t placement_cases = 0;
        for (const auto columns : {1U, 2U, 6U, 23U, 127U, 128U, 129U, 1000U}) {
            for (const auto owner_share : {0.0, 0.3, 0.7, 1.0}) {
                std::vector<std::int32_t> ids(std::size_t(columns) * 6);
                for (std::uint32_t column = 0; column < columns; ++column) {
                    std::array<std::int32_t, 256> pool;
                    for (std::size_t index = 0; index < pool.size(); ++index) {
                        pool[index] = int(index);
                    }
                    std::shuffle(pool.begin(), pool.end(), placement_random);
                    std::copy_n(pool.begin(), 6, ids.begin() + std::size_t(column) * 6);
                }
                const auto groups = group_expert_routes(ids, columns, 6, 256);
                std::vector<std::uint8_t> resident(256);
                std::bernoulli_distribution owned(owner_share);
                for (auto& value : resident) { value = owned(placement_random) ? 1 : 0; }
                const auto placement = place_prefill_routes(groups, resident, columns, 6);
                require(placement.owner_slots + placement.worker_slots == columns * 6);
                std::vector<unsigned> seen(std::size_t(columns) * 6);
                std::uint32_t owner_jobs = 0;
                for (std::uint32_t id = 0; id < 256; ++id) {
                    require((placement.on_owner[id] != 0) ==
                            (resident[id] != 0 && !groups[id].empty()));
                    if (placement.on_owner[id]) { owner_jobs += std::uint32_t(groups[id].size()); }
                }
                require(owner_jobs == placement.owner_slots);
                // Visit order of the execution loops: each side, experts ascending, jobs in order.
                for (const bool owner : {true, false}) {
                    std::uint32_t expected = owner ? 0 : placement.owner_slots;
                    for (std::uint32_t id = 0; id < 256; ++id) {
                        if ((placement.on_owner[id] != 0) != owner) { continue; }
                        for (const auto job : groups[id]) {
                            const auto slot =
                                placement.slot[std::size_t(job.column) * 6 + job.rank];
                            require(slot == expected++);
                            require(++seen[slot] == 1);
                        }
                    }
                }
                require(std::all_of(seen.begin(), seen.end(),
                                    [](unsigned count) { return count == 1; }));
                // Emulated execution: each side writes the job value to its packed slot; the
                // owner combine then reads slot[column, rank] in rank order.
                std::vector<float> packed(std::size_t(columns) * 6);
                const auto value = [&](std::uint32_t id, std::uint32_t column) {
                    return float(id + 1) * 0.37F + float(column) * -0.0123F;
                };
                for (std::uint32_t id = 0; id < 256; ++id) {
                    for (const auto job : groups[id]) {
                        packed[placement.slot[std::size_t(job.column) * 6 + job.rank]] =
                            value(id, job.column);
                    }
                }
                for (std::uint32_t column = 0; column < columns; ++column) {
                    float baseline = 1.5F, placed = 1.5F;
                    for (std::uint32_t rank = 0; rank < 6; ++rank) {
                        const auto offset = std::size_t(column) * 6 + rank;
                        const float weight = 0.25F + 0.125F * float(rank);
                        baseline += weight * value(std::uint32_t(ids[offset]), column);
                        placed += weight * packed[placement.slot[offset]];
                    }
                    require(std::bit_cast<std::uint32_t>(baseline) ==
                            std::bit_cast<std::uint32_t>(placed));
                }
                ++placement_cases;
            }
        }
        {
            const std::array<std::int32_t, 2> pair{3, 4};
            const auto groups = group_expert_routes(pair, 1, 2, 8);
            const std::array<std::uint8_t, 7> short_resident{};
            rejects([&] { place_prefill_routes(groups, short_resident, 1, 2); });
            const std::array<std::uint8_t, 8> resident{};
            rejects([&] { place_prefill_routes(groups, resident, 2, 2); });
            rejects([&] { place_prefill_routes(groups, resident, 1, 1); });
            const auto all_worker = place_prefill_routes(groups, resident, 1, 2);
            require(all_worker.owner_slots == 0 && all_worker.worker_slots == 2 &&
                    all_worker.slot[0] == 0 && all_worker.slot[1] == 1);
        }
        for (const auto ratio : {1U, 2U}) {
            for (std::uint32_t begin = 0; begin <= 513; ++begin) {
                for (std::uint32_t length = 1; length <= 131; ++length) {
                    const auto [first, last] = compressed_rows(begin, begin + length, ratio);
                    auto position            = first;
                    for (auto token = begin; token < begin + length; ++token) {
                        const auto [row_begin, row_end] = compressed_rows(token, token + 1, ratio);
                        require(row_begin == position);
                        position = row_end;
                    }
                    require(position == last);
                }
            }
        }
        const std::array<std::int32_t, 2> duplicate{1, 1}, negative{-1, 1}, outside{1, 384};
        rejects([&] { group_expert_routes(duplicate, 1, 2, 384); });
        rejects([&] { group_expert_routes(negative, 1, 2, 384); });
        rejects([&] { group_expert_routes(outside, 1, 2, 384); });
        rejects([&] { group_expert_routes(duplicate, 2, 2, 384); });
        rejects([&] { compressed_rows(2, 1, 2); });
        rejects([&] { compressed_rows(0, 1, 0); });
        std::printf("prefill_plan=PASS route_tiles_and_order compressed_chunk_seams invalid_inputs "
                    "residency_placement=%zu\n",
                    placement_cases);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
