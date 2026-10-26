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
        std::puts("prefill_plan=PASS route_tiles_and_order compressed_chunk_seams invalid_inputs");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
