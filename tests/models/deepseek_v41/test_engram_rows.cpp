#include "artifact/reader.h"
#include "models/deepseek_v41/engram_hash.h"
#include "models/deepseek_v41/engram_rows.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>

using namespace infernix::models::deepseek_v41;
using infernix::artifact::Json;

namespace {

// Stored Engram row format under test: GGML type and bytes of one 256-value row.
int g_type          = 20; // IQ4_NL
std::size_t g_row   = 144;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid Engram row request was accepted");
}

struct Fixture {
    std::filesystem::path path;
    std::vector<std::byte> bytes;
    TextConfig config;
    Json resource;

    explicit Fixture(unsigned seed = 0) {
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        path             = std::filesystem::temp_directory_path() /
                           ("infernix-engram-rows-" + std::to_string(nonce) + ".gguf");
        require(!std::filesystem::exists(path), "temporary fixture path already exists");
        config.num_hidden_layers = 2;
        config.num_experts       = 1;
        config.hidden_size = config.moe_intermediate_size = 256;
        config.engram.head_dim                            = 256;
        config.engram.layers                              = {0, 1};
        config.engram.layer_rows                          = {317, 53};
        constexpr std::uint64_t table_offset              = 31 * 4096 + 4064;
        const auto second_offset = table_offset + 317 * g_row;
        bytes.resize(second_offset + 53 * g_row);
        for (std::size_t index = 0; index < bytes.size(); ++index) {
            bytes[index] = std::byte((index * 131 + index / 37 + seed) % 256);
        }
        rewrite();
        std::uint64_t hash = 14695981039346656037ULL;
        for (std::size_t index = 0; index < 32; ++index) {
            hash = (hash ^ std::to_integer<unsigned char>(bytes[index])) * 1099511628211ULL;
        }
        std::ostringstream fingerprint;
        fingerprint << std::hex << std::setw(16) << std::setfill('0') << hash;
        const auto matrix = [](std::uint64_t offset, std::uint64_t size, int format, Json shape) {
            return Json{{"file", 0},
                        {"offset", offset},
                        {"bytes", size},
                        {"ggml_type", format},
                        {"shape", shape}};
        };
        auto first      = matrix(table_offset, 317 * g_row, g_type, {317, 256});
        auto second     = matrix(second_offset, 53 * g_row, g_type, {53, 256});
        first["layer"]  = 0;
        second["layer"] = 1;
        Json experts    = Json::array();
        for (int layer = 0; layer < 2; ++layer) {
            const auto offset = 32 + std::uint64_t(layer) * 38400;
            experts.push_back({{"layer", layer},
                               {"gate", matrix(offset, 12800, 19, {1, 256, 256})},
                               {"up", matrix(offset + 12800, 12800, 19, {1, 256, 256})},
                               {"down", matrix(offset + 25600, 12800, 19, {1, 256, 256})}});
        }
        resource = {{"version", 1},
                    {"files", Json::array({{{"path", path.string()},
                                            {"bytes", bytes.size()},
                                            {"header_bytes", 32},
                                            {"header_sha256", std::string(64, '0')},
                                            {"header_fnv1a64", fingerprint.str()}}})},
                    {"experts", experts},
                    {"engram", Json::array({first, second})}};
        std::cout << "Synthetic Engram fixture retained: " << path << '\n';
    }

    void rewrite() const {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output.write(reinterpret_cast<const char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
        require(bool(output), "cannot write own Engram fixture");
    }
};

void check(const EngramRows& service, const GgufStorage& storage, std::uint32_t layer,
           const std::vector<std::uint64_t>& rows, EngramRows::Workspace& workspace) {
    constexpr std::size_t guard = 17;
    std::vector<std::byte> actual(rows.size() * g_row + guard * 2, std::byte{0xa5});
    auto payload = std::span<std::byte>(actual).subspan(guard, rows.size() * g_row);
    const auto before = workspace.counters();
    service.read(layer, rows, payload, workspace);
    std::set<std::uint64_t> blocks;
    std::ifstream source(storage.file_path(storage.engram_row(layer, 0).file), std::ios::binary);
    for (std::size_t index = 0; index < rows.size(); ++index) {
        const auto extent = storage.engram_row(layer, rows[index]);
        std::vector<std::byte> expected(g_row);
        source.seekg(static_cast<std::streamoff>(extent.offset));
        source.read(reinterpret_cast<char*>(expected.data()), expected.size());
        require(source.gcount() == static_cast<std::streamsize>(expected.size()),
                "buffered oracle short read");
        require(std::memcmp(payload.data() + index * expected.size(), expected.data(),
                            expected.size()) == 0,
                "Engram mapped/hot row bytes differ from independent buffered read");
        blocks.insert(extent.offset / 4096);
        blocks.insert((extent.offset + extent.bytes - 1) / 4096);
    }
    for (std::size_t index = 0; index < guard; ++index) {
        require(actual[index] == std::byte{0xa5} &&
                    actual[actual.size() - index - 1] == std::byte{0xa5},
                "Engram row service overwrote host guards");
    }
    const auto after   = workspace.counters();
    const auto misses  = after.cache_misses - before.cache_misses;
    const auto hits    = after.cache_hits - before.cache_hits;
    const auto touched = after.blocks - before.blocks;
    require(after.rows - before.rows == rows.size() && hits + misses == rows.size() &&
                after.bytes - before.bytes == misses * g_row &&
                touched <= blocks.size() && (misses != 0 || touched == 0),
            "Engram mapped/hot accounting differs from requested rows");
    if (misses == rows.size()) {
        require(touched == blocks.size(), "Engram mapped block accounting did not deduplicate");
    }
}

void cache_policy(const EngramRows& service, const GgufStorage& storage, const Fixture& fixture) {
    {
        EngramRows::Workspace defaults(1);
        require(defaults.hot_cache_bytes() <= EngramRows::default_hot_cache_bytes &&
                    defaults.hot_rows_capacity() != 0,
                "default hot cache exceeds 64 MiB or is empty");
    }
    EngramRows::Workspace disabled(16, 0);
    check(service, storage, 0, {0, 28, 316, 0, 28}, disabled);
    require(disabled.hot_cache_bytes() == 0 && disabled.counters().cache_hits == 0 &&
                disabled.counters().cache_misses == 5,
            "zero cache budget did not leave rows mapped");
    EngramRows::Workspace subrow(1, 1);
    check(service, storage, 0, {0}, subrow);
    require(subrow.hot_rows_capacity() == 0, "sub-row budget allocated a hot row");

    EngramRows::Workspace hot(16, 1024);
    const auto capacity = hot.hot_rows_capacity();
    require(hot.hot_cache_bytes() <= 1024 && capacity >= 2 && capacity <= 4,
            "small cache is not one bounded associative set");
    std::vector<std::uint64_t> fill(capacity);
    std::iota(fill.begin(), fill.end(), 0);
    check(service, storage, 0, fill, hot);
    check(service, storage, 0, {0}, hot);
    check(service, storage, 0, {capacity}, hot);
    const auto evicted = hot.counters();
    require(evicted.cache_misses == capacity + 1 && evicted.cache_hits == 1 &&
                evicted.evictions == 1,
            "cold fills or bounded eviction accounting differs");
    check(service, storage, 0, {0, 0}, hot);
    require(hot.counters().bytes == evicted.bytes && hot.counters().blocks == evicted.blocks &&
                hot.counters().cache_hits == evicted.cache_hits + 2,
            "warm duplicate rows touched mapped bytes");
    check(service, storage, 0, {1}, hot);
    require(hot.counters().cache_misses == evicted.cache_misses + 1 &&
                hot.counters().evictions == 2,
            "recently used row was not retained over the least-recent row");

    EngramRows::Workspace layers(16, 8192);
    check(service, storage, 0, {0, 28}, layers);
    check(service, storage, 1, {0, 28}, layers);
    const auto cold = layers.counters();
    check(service, storage, 0, {28, 0}, layers);
    check(service, storage, 1, {28, 0}, layers);
    require(layers.counters().cache_hits == cold.cache_hits + 4 &&
                layers.counters().bytes == cold.bytes,
            "layer-specific warm rows were aliased or missed");

    Fixture other(17);
    const GgufStorage other_storage(other.resource, other.config);
    EngramRows::Workspace reused(16, 1024);
    std::optional<EngramRows> replaced;
    replaced.emplace(storage, fixture.config.engram);
    check(*replaced, storage, 0, {0}, reused);
    replaced.reset();
    replaced.emplace(other_storage, other.config.engram);
    check(*replaced, other_storage, 0, {0}, reused);
    check(service, storage, 0, {0}, reused);
    require(reused.counters().cache_misses == 3 && reused.counters().cache_hits == 0,
            "workspace reused stale hot rows across source owners");

    auto split = fixture.resource;
    split["files"].push_back(other.resource.at("files").at(0));
    split["engram"][1]["file"] = 1;
    const GgufStorage split_storage(split, fixture.config);
    const EngramRows split_service(split_storage, fixture.config.engram);
    check(split_service, split_storage, 0, {0, 28, 316}, layers);
    check(split_service, split_storage, 1, {0, 28, 52}, layers);
    check(split_service, split_storage, 0, {0, 28, 316}, layers);
    check(split_service, split_storage, 1, {0, 28, 52}, layers);
}

void synthetic() {
    Fixture fixture;
    const GgufStorage storage(fixture.resource, fixture.config);
    storage.validate_files();
    EngramRows service(storage, fixture.config.engram);
    EngramRows::Workspace workspace(640, 64 * 1024);
    for (std::uint32_t layer = 0; layer < 2; ++layer) {
        const auto count = fixture.config.engram.layer_rows[layer];
        std::vector<std::uint64_t> rows(count);
        std::iota(rows.begin(), rows.end(), 0);
        std::reverse(rows.begin(), rows.end());
        rows.insert(rows.end(), {0, count - 1, 0, count / 2, count / 2});
        check(service, storage, layer, rows, workspace);
    }
    check(service, storage, 0, {}, workspace);
    auto concurrent = std::async(std::launch::async, [&] {
        EngramRows::Workspace own(64, 8192);
        check(service, storage, 1, {0, 1, 28, 51, 52, 0, 52}, own);
        require(own.counters().cache_misses != 0, "independent workspace inherited hot rows");
    });
    check(service, storage, 0, {0, 28, 316, 0, 28}, workspace);
    concurrent.get();
    std::vector<std::uint64_t> invalid{0, 317};
    std::vector<std::byte> out(invalid.size() * g_row, std::byte{0xab});
    const auto unchanged = out;
    rejects([&] { service.read(0, invalid, out, workspace); });
    require(out == unchanged, "invalid late row partly changed output");
    invalid[1] = 1;
    rejects([&] { service.read(2, invalid, out, workspace); });
    rejects([&] { service.read(0, invalid, std::span<std::byte>(out).first(144), workspace); });
    EngramRows::Workspace small(1, 0);
    rejects([&] { service.read(0, invalid, out, small); });
    rejects([&] { EngramRows::Workspace empty(0); });
    rejects([&] { EngramRows::Workspace overflow(std::numeric_limits<std::size_t>::max(), 0); });
    cache_policy(service, storage, fixture);

    Fixture truncated;
    const GgufStorage truncated_storage(truncated.resource, truncated.config);
    std::filesystem::resize_file(truncated.path, truncated.bytes.size() - 1);
    rejects([&] { EngramRows invalid_extent(truncated_storage, truncated.config.engram); });
    truncated.rewrite();

    check(service, storage, 0, invalid, workspace);
    std::error_code resize_error;
    std::filesystem::resize_file(fixture.path, fixture.bytes.size() - 1, resize_error);
    if (!resize_error) {
        const auto before = workspace.counters();
        rejects([&] { service.read(0, invalid, out, workspace); });
        require(out == unchanged && workspace.counters().rows == before.rows &&
                    workspace.counters().cache_hits == before.cache_hits,
                "source truncation was not rejected before hot lookup/output");
        std::filesystem::resize_file(fixture.path, fixture.bytes.size());
        std::fstream restore(fixture.path, std::ios::binary | std::ios::in | std::ios::out);
        restore.seekp(static_cast<std::streamoff>(fixture.bytes.size() - 1));
        restore.write(reinterpret_cast<const char*>(&fixture.bytes.back()), 1);
        require(bool(restore), "cannot restore own synthetic source tail");
    } else {
        require(std::filesystem::file_size(fixture.path) == fixture.bytes.size(),
                "failed mapped-file resize changed source size");
        std::cout << "OS prevented resizing the live read-only mapping: " << resize_error.message()
                  << '\n';
    }
    check(service, storage, 1, {52, 0, 52}, workspace);
    std::vector<std::byte> unchanged_source(fixture.bytes.size());
    std::ifstream source(fixture.path, std::ios::binary);
    source.read(reinterpret_cast<char*>(unchanged_source.data()), unchanged_source.size());
    require(source.gcount() == static_cast<std::streamsize>(unchanged_source.size()) &&
                unchanged_source == fixture.bytes,
            "mapped/hot row service modified original source bytes");
    std::cout << "Engram mapped/hot rows: exact bytes, crossing 4KiB boundaries, unaligned EOF, "
                 "bounded LRU eviction, owner/layer isolation, concurrent workspaces, guards "
                 "and extent validation: PASS\n";
}

// Direct mode (unbuffered reads at queue depth): the same bytes as the mapped service, also for
// overlapping asynchronous gathers, gathers larger than the reader's queue, discarded gathers,
// the unaligned table end at EOF and switching between modes.
void direct_mode() {
    Fixture fixture(5);
    const GgufStorage storage(fixture.resource, fixture.config);
    const EngramRows mapped(storage, fixture.config.engram);
    for (const std::uint32_t depth : {1U, 3U, 64U}) {
        EngramRows service(storage, fixture.config.engram);
        service.set_direct(true, depth);
        require(service.direct(), "direct mode did not switch on");
        for (const std::size_t cache : {std::size_t{0}, std::size_t{64 * 1024}}) {
            EngramRows::Workspace workspace(640, cache);
            for (std::uint32_t layer = 0; layer < 2; ++layer) {
                const auto count = fixture.config.engram.layer_rows[layer];
                std::vector<std::uint64_t> rows(count);
                std::iota(rows.begin(), rows.end(), 0);
                std::reverse(rows.begin(), rows.end());
                rows.insert(rows.end(), {0, count - 1, 0, count / 2, count / 2});
                check(service, storage, layer, rows, workspace);
                check(service, storage, layer, {count - 1, 0, 28}, workspace);
            }
            check(service, storage, 0, {}, workspace);
            require(workspace.counters().direct_rows == workspace.counters().cache_misses,
                    "direct mode misses were not read directly");
            // Two overlapping gathers finished in reverse order, one larger than max_rows.
            std::vector<std::uint64_t> first, second;
            for (std::uint64_t index = 0; index < 2000; ++index) {
                first.push_back((index * 7919 + 13) % 317);
            }
            for (std::uint64_t index = 0; index < 40; ++index) {
                second.push_back((index * 31 + 3) % 53);
            }
            std::vector<std::byte> out_first(first.size() * g_row), out_second(second.size() * g_row);
            auto gather_first  = service.begin(0, first, out_first, workspace);
            auto gather_second = service.begin(1, second, out_second, workspace);
            auto dropped       = service.begin(1, second, out_second, workspace);
            service.discard(dropped);
            service.finish(gather_second, workspace);
            service.finish(gather_first, workspace);
            service.finish(gather_first, workspace); // finished gathers are inert
            EngramRows::Workspace reference(4096, 0);
            std::vector<std::byte> expect_first(out_first.size()), expect_second(out_second.size());
            mapped.read(0, first, expect_first, reference);
            mapped.read(1, second, expect_second, reference);
            require(out_first == expect_first && out_second == expect_second,
                    "asynchronous direct gathers differ from mapped rows");
            // Reuse a warm row across prompt chunks while the other layer is outstanding.
            if (cache) {
                EngramRows::Workspace warm(64, cache, g_row);
                check(service, storage, 0, {13}, warm);
                const auto before = warm.counters();
                std::fill(out_first.begin(), out_first.end(), std::byte{0xa5});
                std::fill(out_second.begin(), out_second.end(), std::byte{0xa5});
                auto next_chunk = service.begin(0, first, out_first, warm);
                auto later = service.begin(1, second, out_second, warm);
                service.finish(next_chunk, warm);
                service.finish(later, warm);
                require(warm.counters().cache_hits > before.cache_hits &&
                            warm.counters().direct_rows > before.direct_rows &&
                            out_first == expect_first && out_second == expect_second,
                        "mixed hot and direct prompt rows differ from mapped bytes");
            }
            std::vector<std::byte> too_many(641 * g_row);
            rejects([&] {
                service.read(0, std::vector<std::uint64_t>(641, 0), too_many, workspace);
            });
            rejects([&] {
                std::vector<std::byte> out(g_row);
                (void)service.begin(0, std::vector<std::uint64_t>{317}, out, workspace);
            });
        }
        const auto counters = service.direct_counters();
        require(counters.reads != 0 && counters.pages >= counters.reads &&
                    counters.max_in_flight >= 1 && counters.max_in_flight <= depth,
                "direct reader counters or queue-depth bound differ");
        service.set_direct(false);
        EngramRows::Workspace after(16, 0);
        check(service, storage, 1, {52, 0, 52}, after);
        require(after.counters().direct_rows == 0, "mapped mode still read directly");
        rejects([&] {
            std::vector<std::byte> out(g_row);
            (void)service.begin(0, std::vector<std::uint64_t>{0}, out, after);
        });
    }
    // Compact hot rows, speculative prefetch/harvest and the state file.
    {
        EngramRows service(storage, fixture.config.engram);
        service.set_direct(true, 8);
        EngramRows::Workspace compact(64, 64 * 1024, g_row);
        require(compact.row_stride() == g_row &&
                    compact.hot_cache_bytes() <= 64 * 1024 &&
                    compact.hot_rows_capacity() == 64 * 1024 / (g_row + 16) / 4 * 4,
                "compact hot rows do not use row_bytes + 16 per entry");
        if (g_row < EngramRows::max_row_bytes) {
            EngramRows::Workspace narrow(4, 4096, g_row - 1);
            std::vector<std::byte> out(g_row);
            rejects([&] { service.read(0, std::vector<std::uint64_t>{0}, out, narrow); });
        }
        const std::vector<std::uint64_t> wanted{5, 6, 300, 5, 316};
        auto speculative = service.prefetch(0, wanted, compact);
        require(compact.counters().prefetch_rows == 4 && compact.counters().cache_hits == 0 &&
                    compact.counters().rows == 0,
                "prefetch counted as a request or did not deduplicate");
        service.harvest(speculative, compact);
        require(service.ready(speculative) && compact.counters().prefetch_inserted == 4,
                "harvest did not insert the prefetched rows");
        check(service, storage, 0, wanted, compact);
        require(compact.counters().cache_hits == wanted.size() &&
                    compact.counters().direct_rows == 0,
                "prefetched rows were not hot");
        auto dropped = service.prefetch(1, std::vector<std::uint64_t>{1, 2, 3}, compact);
        service.discard(dropped);
        check(service, storage, 1, {7, 8, 52}, compact);

        const auto state = fixture.path.string() + ".engram-state";
        service.save_hot(state, compact);
        EngramRows::Workspace restored(64, 64 * 1024, g_row);
        const auto loaded = service.load_hot(state, restored);
        require(loaded == 7 && restored.counters().loaded_rows == 7, "state file row count differs");
        const auto before = restored.counters();
        check(service, storage, 0, wanted, restored);
        check(service, storage, 1, {7, 8, 52}, restored);
        require(restored.counters().cache_hits - before.cache_hits == wanted.size() + 3 &&
                    restored.counters().direct_rows == 0,
                "restored hot rows missed");
        EngramRows::Workspace none(64, 64 * 1024, g_row);
        require(service.load_hot(state + ".missing", none) == 0, "missing state file loaded rows");
        Fixture other(29);
        const GgufStorage other_storage(other.resource, other.config);
        const EngramRows foreign(other_storage, other.config.engram);
        rejects([&] { (void)foreign.load_hot(state, none); }); // other table bytes
        {
            std::fstream corrupt(state, std::ios::binary | std::ios::in | std::ios::out);
            corrupt.seekp(-1, std::ios::end);
            corrupt.put(char(0x5a ^ 0xff));
        }
        EngramRows::Workspace corrupted(64, 64 * 1024, g_row);
        // Up to 64 rows are compared with the table: all 7 here, so the flipped byte is found.
        rejects([&] { (void)service.load_hot(state, corrupted); });
    }
    // Speculative priority: SPEC_QD caps speculative reads (0: none until promoted), demand reads
    // never wait behind them, begin() does not re-read rows a pending prefetch reads.
    {
        EngramRows service(storage, fixture.config.engram);
        service.set_speculative_depth(0);
        service.set_direct(true, 8);
        const EngramRows mapped(storage, fixture.config.engram);
        EngramRows::Workspace ws(64, 64 * 1024, g_row), oracle(64, 0, g_row);
        auto held = service.prefetch(0, std::vector<std::uint64_t>{9, 10, 11}, ws);
        check(service, storage, 1, {3, 4}, ws); // demand read completes while the prefetch waits
        require(!service.ready(held), "speculative read issued beyond SPEC_QD 0");
        const std::vector<std::uint64_t> rows{9, 12, 10};
        std::vector<std::byte> out(rows.size() * g_row), expected(rows.size() * g_row);
        auto gather = service.begin(0, rows, out, ws, &held);
        require(gather.deferred.size() == 2 && gather.misses.size() == 1,
                "begin() re-read rows of the pending prefetch");
        service.promote(held);
        service.harvest(held, ws);
        service.finish(gather, ws);
        mapped.read(0, rows, expected, oracle);
        require(out == expected && ws.counters().prefetch_used == 2,
                "deferred rows differ from the mapped rows");
        // Deferred rows the prefetch never delivered (discarded) are read by finish().
        auto lost = service.prefetch(0, std::vector<std::uint64_t>{20, 21}, ws);
        auto fallback = service.begin(0, std::vector<std::uint64_t>{21, 20},
                                      std::span<std::byte>(out).first(2 * g_row), ws, &lost);
        service.discard(lost);
        service.finish(fallback, ws);
        std::vector<std::byte> lost_expected(2 * g_row);
        mapped.read(0, std::vector<std::uint64_t>{21, 20}, lost_expected, oracle);
        require(std::memcmp(out.data(), lost_expected.data(), lost_expected.size()) == 0,
                "discarded prefetch rows were not read by finish()");
        service.set_speculative_depth(2);
        auto flowing = service.prefetch(1, std::vector<std::uint64_t>{30, 31, 32, 40, 50}, ws);
        service.harvest(flowing, ws);
        check(service, storage, 1, {30, 31, 32, 40, 50}, ws);
        const auto direct = service.direct_counters();
        require(direct.max_speculative_in_flight <= 2 && direct.speculative_batches == 3,
                "speculative depth cap exceeded");
    }
    // Hedged reads (a duplicate for every read in flight > 1 us) and the read trace.
    {
        const auto trace_path = fixture.path.string() + ".engram-trace.csv";
        EngramDirectReader::trace_open(trace_path);
        EngramDirectReader::trace_mark(77, false);
        EngramRows service(storage, fixture.config.engram);
        service.set_hedge_us(1);
        service.set_direct(true, 16);
        EngramRows::Workspace ws(64, 0, g_row);
        for (int round = 0; round < 8; ++round) {
            check(service, storage, 0, {std::uint64_t(round), 28, 316, 100 + std::uint64_t(round)}, ws);
            check(service, storage, 1, {std::uint64_t(round), 52}, ws);
        }
        const auto direct = service.direct_counters();
        require(direct.hedge_wins <= direct.hedged_reads, "hedge counters inconsistent");
        EngramDirectReader::trace_close();
        std::ifstream input(trace_path);
        std::string line;
        std::getline(input, line);
        require(line.rfind("position,layer,kind,shard,offset", 0) == 0, "trace header missing");
        std::size_t lines = 0;
        bool tagged = false;
        while (std::getline(input, line)) {
            ++lines;
            tagged |= line.rfind("77,0,demand,", 0) == 0;
        }
        require(lines >= direct.reads && tagged, "trace lines missing or untagged");
        std::cout << "hedged reads=" << direct.hedged_reads << " wins=" << direct.hedge_wins
                  << " trace lines=" << lines << "\n";
        input.close();
        std::filesystem::remove(trace_path);
    }
    std::cout << "Engram direct rows: exact bytes at QD 1/3/64, asynchronous and oversized "
                 "gathers, discard, EOF tail, mode switch, compact rows, prefetch/harvest, state file, "
                 "speculative priority, hedged reads, trace: PASS\n";
}

void actual(const std::filesystem::path& artifact) {
    infernix::artifact::Reader reader(artifact);
    const auto& text    = reader.directory().component("text");
    const auto config   = parse_text_config(text.config);
    const auto bytes    = reader.read_object(text.resources.at("gguf_storage.json"));
    const auto resource = infernix::artifact::parse_json(
        std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()),
        "GGUF storage");
    const GgufStorage storage(resource, config);
    storage.validate_files();
    EngramRows service(storage, config.engram);
    g_row = service.row_bytes();
    const auto packed = reader.read_object(text.resources.at("engram_token_map"));
    std::vector<std::int32_t> map(config.vocab_size);
    require(packed.size() == map.size() * 4, "actual token map size differs");
    std::memcpy(map.data(), packed.data(), packed.size());
    EngramHasher hasher(config.engram, std::move(map));
    EngramHasher::History history;
    std::vector<std::int32_t> tokens(33);
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        tokens[index] = static_cast<std::int32_t>((index * 997 + 42) % config.vocab_size);
    }
    std::vector<std::uint64_t> hashed(tokens.size() * hasher.rows_per_token());
    hasher.rows(history, tokens, hashed);
    EngramRows::Workspace workspace(tokens.size() * config.engram.columns() + 8);
    for (std::size_t layer = 0; layer < config.engram.layers.size(); ++layer) {
        std::vector<std::uint64_t> rows{0, config.engram.layer_rows[layer] - 1};
        for (std::size_t token = 0; token < tokens.size(); ++token) {
            const auto start =
                (token * config.engram.layers.size() + layer) * config.engram.columns();
            rows.insert(rows.end(), hashed.begin() + start,
                        hashed.begin() + start + config.engram.columns());
        }
        rows.insert(rows.end(), {rows[2], rows[3], rows[2]});
        check(service, storage, config.engram.layers[layer], rows, workspace);
    }
    std::cout << "Actual Engram layers 1/14: " << workspace.counters().rows
              << " original rows of " << g_row << " bytes, " << workspace.counters().blocks
              << " distinct mapped 4KiB blocks per request, " << workspace.counters().bytes
              << " mapped row bytes (not physical SSD bytes), " << workspace.counters().cache_hits
              << " RAM hot hits: PASS\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        // IQ4_NL (1017 tables), Q5_K (1214 built-in table), Q6_K and Q8_0 (standalone tables).
        for (const auto [type, row] : {std::pair{20, std::size_t{144}}, std::pair{13, std::size_t{176}},
                                       std::pair{14, std::size_t{210}}, std::pair{8, std::size_t{272}}}) {
            g_type = type;
            g_row  = row;
            std::cout << "Engram row format GGML " << type << " (" << row << " bytes/row)\n";
            synthetic();
            direct_mode();
        }
        g_type = 20;
        g_row  = 144;
        if (argc == 2) { actual(argv[1]); }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
