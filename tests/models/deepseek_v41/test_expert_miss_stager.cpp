// ExpertMissStager (INFERNIX_DEEPSEEK_MISS_PREFETCH) on a synthetic shard: staged frames are
// byte-identical to the residency's source reader (zero frame, matrices at their positions),
// batching/priorities, slot exhaustion, lookahead retirement and waste accounting, failures that
// fall back to the source, and destruction with reads in flight. CPU and disk only.
#include "models/deepseek_v41/expert_miss_stager.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace infernix::models::deepseek_v41;

namespace {
int failures = 0;

void check(bool condition, const std::string& what) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

constexpr std::uint64_t kFileBytes = 24ULL << 20;

std::byte oracle(std::uint64_t at) {
    return static_cast<std::byte>((at * 2654435761ULL >> 13) ^ (at >> 7));
}

std::filesystem::path make_file() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("infernix_expert_miss_stager_test_" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                       ".bin");
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    std::vector<char> chunk(1 << 20);
    for (std::uint64_t at = 0; at < kFileBytes; at += chunk.size()) {
        for (std::size_t i = 0; i < chunk.size(); ++i) {
            chunk[i] = static_cast<char>(oracle(at + i));
        }
        file.write(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    }
    if (!file) { throw std::runtime_error("cannot write the test shard"); }
    return path;
}

std::uint64_t align256(std::uint64_t bytes) { return (bytes + 255) / 256 * 256; }

struct Expert {
    std::array<StagedExtent, 3> extents{};
    std::uint64_t frame = 0;
};

// Three matrices at unaligned offsets, positioned as ExpertResidency's offsets() does.
Expert make_expert(std::mt19937_64& rng, std::uint64_t max_matrix = 3ULL << 20) {
    Expert expert;
    std::uint64_t position = 0;
    for (auto& extent : expert.extents) {
        extent.file     = rng() % 2; // two "shards", both the same test file
        extent.bytes    = 1 + rng() % max_matrix;
        extent.offset   = rng() % (kFileBytes - extent.bytes);
        extent.position = position;
        position += align256(extent.bytes);
    }
    expert.frame = position;
    return expert;
}

// The residency's source reader: a zero frame, then each matrix at its position.
std::vector<std::byte> reference(const Expert& expert) {
    std::vector<std::byte> frame(expert.frame, std::byte{0});
    for (const auto& extent : expert.extents) {
        for (std::uint64_t i = 0; i < extent.bytes; ++i) {
            frame[extent.position + i] = oracle(extent.offset + i);
        }
    }
    return frame;
}

ExpertMissStager::Options options(std::uint64_t slots, std::uint64_t slot_bytes) {
    ExpertMissStager::Options result;
    result.slot_bytes   = slot_bytes;
    result.budget_bytes = slots * ((slot_bytes + 6 * 4096 + 4095) / 4096 * 4096);
    result.depth        = 8;
    result.piece_bytes  = 1ULL << 20;
    return result;
}

void test_batch(const ExpertMissStager::PathOf& path_of) {
    std::mt19937_64 rng(11);
    constexpr std::uint64_t slot_bytes = 10ULL << 20;
    ExpertMissStager stager(path_of, options(8, slot_bytes));
    check(stager.slots() == 8, "eight slots");
    const int owner = 0;
    std::vector<Expert> experts;
    for (int i = 0; i < 6; ++i) { experts.push_back(make_expert(rng)); }
    for (std::size_t i = 0; i < experts.size(); ++i) {
        check(stager.issue(&owner, 100 + i, 3, experts[i].extents, experts[i].frame, i >= 4) ==
                  ExpertMissStager::Issue::issued,
              "issue " + std::to_string(i));
    }
    // A demand issue of an entry already staged as lookahead: present, counted once.
    check(stager.issue(&owner, 104, 3, experts[4].extents, experts[4].frame, false) ==
              ExpertMissStager::Issue::present,
          "re-issue is present");
    const auto stats = stager.stats();
    check(stats.issued == 6 && stats.lookahead_issued == 2 && stats.present == 1,
          "issue counters");
    check(stats.pieces >= 18, "every matrix becomes at least one piece");
    // Consume in landing order, as the decode loop does.
    std::vector<std::uint64_t> keys;
    for (std::size_t i = 0; i < experts.size(); ++i) { keys.push_back(100 + i); }
    std::vector<std::size_t> order(experts.size());
    for (std::size_t i = 0; i < order.size(); ++i) { order[i] = i; }
    std::size_t lookahead_taken = 0;
    while (!keys.empty()) {
        const auto pick = stager.wait_any(keys);
        check(pick < keys.size(), "wait_any index");
        check(!stager.pending(keys[pick]), "wait_any returns a landed key");
        const auto index = order[pick];
        std::vector<std::byte> frame(experts[index].frame, std::byte{0x5a});
        const auto taken = stager.take(keys[pick], frame);
        check(taken.staged, "staged take " + std::to_string(index));
        lookahead_taken += taken.lookahead;
        check(frame == reference(experts[index]), "frame bytes of expert " + std::to_string(index));
        check(!stager.contains(keys[pick]), "a taken entry frees its slot");
        keys.erase(keys.begin() + static_cast<std::ptrdiff_t>(pick));
        order.erase(order.begin() + static_cast<std::ptrdiff_t>(pick));
    }
    check(lookahead_taken == 2, "lookahead entries report themselves");
    check(stager.stats().taken == 6 && stager.stats().failed == 0, "take counters");
    // Not staged: the caller reads the source.
    std::vector<std::byte> frame(experts[0].frame);
    check(!stager.take(100, frame).staged, "a consumed key is gone");
    check(stager.wait_any({}) == 0, "empty wait_any");
}

void test_slots_and_retire(const ExpertMissStager::PathOf& path_of) {
    std::mt19937_64 rng(23);
    constexpr std::uint64_t slot_bytes = 4ULL << 20;
    ExpertMissStager stager(path_of, options(3, slot_bytes));
    const int first = 0, second = 0;
    std::vector<Expert> experts;
    for (int i = 0; i < 4; ++i) { experts.push_back(make_expert(rng, 1ULL << 20)); }
    check(stager.issue(&first, 1, 7, experts[0].extents, experts[0].frame, false) ==
              ExpertMissStager::Issue::issued, "slot 1");
    check(stager.issue(&first, 2, 8, experts[1].extents, experts[1].frame, true) ==
              ExpertMissStager::Issue::issued, "slot 2 (lookahead)");
    check(stager.issue(&second, 3, 9, experts[2].extents, experts[2].frame, true) ==
              ExpertMissStager::Issue::issued, "slot 3 (another owner)");
    check(stager.issue(&first, 4, 7, experts[3].extents, experts[3].frame, false) ==
              ExpertMissStager::Issue::no_slot, "pool exhausted");
    check(stager.stats().no_slot == 1, "no_slot counted");
    // Retire everything of `first` except layer 7: the lookahead of layer 8 is wasted, `second`'s
    // entry and layer 7 stay.
    const auto retired = stager.retire(&first, [](std::uint32_t layer) { return layer == 7; });
    check(retired.entries == 1 && retired.lookahead_entries == 1 &&
              retired.bytes == retired.lookahead_bytes && retired.bytes > 0,
          "retired lookahead waste");
    check(!stager.contains(2) && stager.contains(1) && stager.contains(3), "retire scope");
    std::vector<std::byte> frame(experts[1].frame);
    check(!stager.take(2, frame).staged, "a retired entry is not consumed");
    // Its slot comes back (at once when landed, else when its reads complete).
    bool reissued = false;
    for (int attempt = 0; attempt < 2000 && !reissued; ++attempt) {
        reissued = stager.issue(&first, 4, 7, experts[3].extents, experts[3].frame, false) ==
                   ExpertMissStager::Issue::issued;
        if (!reissued) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    }
    check(reissued, "a retired slot is reused");
    // Wrong frame size: not staged, and the entry is left for retirement.
    std::vector<std::byte> wrong(experts[0].frame + 256);
    check(!stager.take(1, wrong).staged && stager.contains(1), "frame size mismatch");
    for (const auto key : {1, 4}) {
        const auto& expert = experts[key == 1 ? 0 : 3];
        std::vector<std::byte> output(expert.frame);
        check(stager.take(static_cast<std::uint64_t>(key), output).staged &&
                  output == reference(expert),
              "kept entries still consumed");
    }
    const auto all = stager.retire(&second);
    check(all.entries == 1 && !stager.contains(3), "retire every entry of an owner");
}

void test_failures(const ExpertMissStager::PathOf& path_of) {
    std::mt19937_64 rng(5);
    constexpr std::uint64_t slot_bytes = 2ULL << 20;
    ExpertMissStager stager(path_of, options(2, slot_bytes));
    const int owner = 0;
    auto large = make_expert(rng, 1ULL << 20);
    large.extents[2].bytes = 3ULL << 20; // frame larger than a slot
    large.frame            = large.extents[2].position + align256(large.extents[2].bytes);
    check(stager.issue(&owner, 1, 0, large.extents, large.frame, false) ==
              ExpertMissStager::Issue::unstageable, "larger than a slot");
    // A matrix whose aligned range passes the end of the shard: the reads are rejected and the
    // caller falls back to the source.
    auto tail = make_expert(rng, 256ULL << 10);
    tail.extents[1].offset = kFileBytes - tail.extents[1].bytes + 0; // ends at EOF exactly
    tail.extents[2].file   = 2;                                      // a missing shard
    check(stager.issue(&owner, 2, 0, tail.extents, tail.frame, false) ==
              ExpertMissStager::Issue::issued, "issue with a missing shard");
    std::vector<std::byte> frame(tail.frame);
    const auto taken = stager.take(2, frame);
    check(!taken.staged, "a failed stage is not consumed");
    check(!stager.contains(2) && stager.stats().failed == 1, "a failed stage frees its slot");
    // An expert ending exactly at the (aligned) end of the shard stages fine.
    auto end = make_expert(rng, 256ULL << 10);
    end.extents[0].offset = kFileBytes - end.extents[0].bytes;
    check(stager.issue(&owner, 3, 0, end.extents, end.frame, false) ==
              ExpertMissStager::Issue::issued, "issue at EOF");
    std::vector<std::byte> output(end.frame);
    check(stager.take(3, output).staged && output == reference(end), "EOF expert bytes");
}

void test_concurrent_and_teardown(const ExpertMissStager::PathOf& path_of) {
    std::mt19937_64 rng(99);
    std::vector<Expert> experts;
    for (int i = 0; i < 24; ++i) { experts.push_back(make_expert(rng, 1ULL << 20)); }
    {
        ExpertMissStager stager(path_of, options(6, 4ULL << 20));
        const int owner = 0;
        std::thread issuer([&] {
            for (std::size_t i = 0; i < experts.size(); ++i) {
                while (stager.issue(&owner, i, 1, experts[i].extents, experts[i].frame, i % 2) ==
                       ExpertMissStager::Issue::no_slot) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
            }
        });
        std::size_t consumed = 0;
        for (std::size_t i = 0; i < experts.size(); ++i) {
            std::vector<std::byte> frame(experts[i].frame);
            ExpertMissStager::Take taken;
            while (!(taken = stager.take(i, frame)).staged) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            consumed += frame == reference(experts[i]);
        }
        issuer.join();
        check(consumed == experts.size(), "concurrent issue/take bytes");
        // Leave reads in flight: the destructor cancels and waits for them.
        for (std::size_t i = 0; i < 6; ++i) {
            (void)stager.issue(&owner, 1000 + i, 2, experts[i].extents, experts[i].frame, false);
        }
    }
    check(true, "teardown with reads in flight");
}
} // namespace

int main() {
    std::filesystem::path path;
    try {
        path = make_file();
        const ExpertMissStager::PathOf path_of = [&](std::size_t file) {
            return file < 2 ? path : path.parent_path() / "infernix_missing_shard.bin";
        };
        test_batch(path_of);
        test_slots_and_retire(path_of);
        test_failures(path_of);
        test_concurrent_and_teardown(path_of);
        bool rejected = false;
        try {
            ExpertMissStager::Options bad;
            ExpertMissStager stager(path_of, bad); // slot_bytes 0
        } catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "invalid options rejected");
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        ++failures;
    }
    std::error_code ignored;
    if (!path.empty()) { std::filesystem::remove(path, ignored); }
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "expert miss stager: ok\n";
    return 0;
}
