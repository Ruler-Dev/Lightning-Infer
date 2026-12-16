// Engram row fetch microbenchmark on the real model files (no GPU).
//
//   infernix_deepseek_v41_engram_direct_bench <artifact.ninfer> [tokens=160] [prefill=256]
//       [depths=64,16,4,1] [mmap=1]
//
// Rows are produced by the real EngramHasher from pseudo-random token streams (a fresh seed per
// method, so no method reads pages another one just brought into the page cache); every token
// needs columns() rows of each Engram layer (2 x 24 rows of 144 bytes for 1214 IQ4_NL). Methods:
//   mmap      : EngramRows mapped mode (memcpy from the file mapping = page faults), per token
//   direct QDn: EngramRows direct mode, per token both layers started at once then finished
//   prefill   : one direct gather per layer for `prefill` tokens (the prompt-pass schedule)
// The hot-row cache is disabled (every row is a miss) to time the storage path alone. Each
// direct token is checked byte for byte against the mapped rows afterwards (untimed).
// Physical volume per run is small: ~200 KB per direct token, mmap faults may read clusters.

#include "artifact/reader.h"
#include "models/deepseek_v41/engram_hash.h"
#include "models/deepseek_v41/engram_rows.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix::models::deepseek_v41;
using Clock = std::chrono::steady_clock;

namespace {

struct Stats {
    double mean = 0, p50 = 0, p90 = 0, p99 = 0, max = 0;
};

Stats summarize(std::vector<double> values) {
    Stats stats;
    if (values.empty()) { return stats; }
    std::sort(values.begin(), values.end());
    for (const auto value : values) { stats.mean += value; }
    stats.mean /= double(values.size());
    const auto at = [&](double q) {
        return values[std::min(values.size() - 1, std::size_t(q * double(values.size())))];
    };
    stats.p50 = at(0.5);
    stats.p90 = at(0.9);
    stats.p99 = at(0.99);
    stats.max = values.back();
    return stats;
}

// rows[token][layer] -> columns() rows, from a pseudo-random token stream.
std::vector<std::vector<std::vector<std::uint64_t>>> token_rows(const EngramHasher& hasher,
                                                                const TextConfig& config,
                                                                std::size_t tokens,
                                                                std::uint64_t seed) {
    std::mt19937_64 random(seed);
    std::vector<std::int32_t> ids(tokens);
    for (auto& id : ids) { id = std::int32_t(random() % config.vocab_size); }
    std::vector<std::uint64_t> hashed(tokens * hasher.rows_per_token());
    EngramHasher::History history;
    hasher.rows(history, ids, hashed);
    const auto columns = config.engram.columns();
    std::vector<std::vector<std::vector<std::uint64_t>>> rows(tokens);
    for (std::size_t token = 0; token < tokens; ++token) {
        for (std::size_t layer = 0; layer < config.engram.layers.size(); ++layer) {
            const auto start = token * hasher.rows_per_token() + layer * columns;
            rows[token].emplace_back(hashed.begin() + start, hashed.begin() + start + columns);
        }
    }
    return rows;
}

void print(const char* name, const Stats& stats, std::size_t tokens, double pages_per_token) {
    std::printf("%-12s tokens=%zu us/token mean=%.0f p50=%.0f p90=%.0f p99=%.0f max=%.0f "
                "pages/token=%.1f\n",
                name, tokens, stats.mean, stats.p50, stats.p90, stats.p99, stats.max,
                pages_per_token);
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "usage: " << argv[0] << " <artifact.ninfer> [tokens] [prefill] [depths] [mmap] [extra] [raw_only]\n";
            return 77;
        }
        const std::size_t tokens  = argc > 2 ? std::stoul(argv[2]) : 160;
        const std::size_t prefill = argc > 3 ? std::stoul(argv[3]) : 256;
        std::vector<std::uint32_t> depths{64, 16, 4, 1};
        if (argc > 4) {
            depths.clear();
            std::string list = argv[4];
            for (std::size_t start = 0; start < list.size();) {
                const auto comma = list.find(',', start);
                depths.push_back(std::uint32_t(std::stoul(list.substr(start, comma - start))));
                if (comma == std::string::npos) { break; }
                start = comma + 1;
            }
        }
        const bool run_mmap = argc > 5 ? std::stoul(argv[5]) != 0 : true;
        // extra=1: per depth also unsorted issue order, layer-1 rows only, and a demand read
        // behind 3 candidates' speculative reads (FIFO vs speculative priority with SPEC_QD 4).
        const bool extra = argc > 6 && std::stoul(argv[6]) != 0;
        const bool only_raw = argc > 7 && std::stoul(argv[7]) != 0;
        infernix::artifact::Reader reader(argv[1]);
        const auto& text    = reader.directory().component("text");
        const auto config   = parse_text_config(text.config);
        const auto bytes    = reader.read_object(text.resources.at("gguf_storage.json"));
        const auto resource = infernix::artifact::parse_json(
            std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()),
            "GGUF storage");
        const GgufStorage storage(resource, config);
        const auto packed = reader.read_object(text.resources.at("engram_token_map"));
        std::vector<std::int32_t> map(config.vocab_size);
        if (packed.size() != map.size() * 4) { throw std::runtime_error("token map size"); }
        std::memcpy(map.data(), packed.data(), packed.size());
        const EngramHasher hasher(config.engram, std::move(map));
        const auto layers    = config.engram.layers;
        const auto columns   = config.engram.columns();
        const auto row_bytes = std::size_t(storage.engram_row(layers.at(0), 0).bytes);
        auto seed = std::uint64_t(Clock::now().time_since_epoch().count());

        // raw: EngramDirectReader alone, before this process maps the file (one batch per token
        // with both layers' rows), to separate the device/file-system behaviour from EngramRows.
        for (const std::uint32_t depth : depths) {
            const auto first = storage.engram_row(layers[0], 0);
            EngramDirectReader reader(storage.file_path(first.file),
                                      std::filesystem::file_size(storage.file_path(first.file)),
                                      depth);
            const auto rows = token_rows(hasher, config, tokens, seed++);
            std::vector<double> times;
            std::vector<std::byte> out(hasher.rows_per_token() * row_bytes);
            for (const auto& token : rows) {
                std::vector<std::uint64_t> offsets;
                for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                    for (const auto row : token[layer]) {
                        offsets.push_back(storage.engram_row(layers[layer], row).offset);
                    }
                }
                const auto started = Clock::now();
                reader.wait(reader.submit(offsets, row_bytes), out);
                times.push_back(std::chrono::duration<double, std::micro>(Clock::now() - started)
                                    .count());
            }
            const auto counters = reader.counters();
            const std::string name = "raw QD" + std::to_string(depth);
            print(name.c_str(), summarize(times), tokens,
                  double(counters.pages) / double(tokens));
            std::printf("             reads=%llu max_qd=%llu issue_ms=%.1f max_issue_us=%.0f "
                        "batch_ms=%.1f\n",
                        static_cast<unsigned long long>(counters.reads),
                        static_cast<unsigned long long>(counters.max_in_flight),
                        counters.issue_seconds * 1e3, counters.max_issue_seconds * 1e6,
                        counters.batch_seconds * 1e3);
            if (!extra) { continue; }
            const auto offsets_of = [&](const std::vector<std::vector<std::uint64_t>>& token,
                                        std::size_t layer_count) {
                std::vector<std::uint64_t> offsets;
                for (std::size_t layer = 0; layer < layer_count; ++layer) {
                    for (const auto row : token[layer]) {
                        offsets.push_back(storage.engram_row(layers[layer], row).offset);
                    }
                }
                return offsets;
            };
            // Unsorted: one batch per row, issued in hash order (FIFO across batches).
            {
                const auto unsorted = token_rows(hasher, config, tokens, seed++);
                std::vector<double> took;
                std::vector<std::byte> one(row_bytes);
                for (const auto& token : unsorted) {
                    const auto offsets = offsets_of(token, layers.size());
                    std::vector<std::uint64_t> tickets;
                    const auto started = Clock::now();
                    for (const auto offset : offsets) {
                        tickets.push_back(reader.submit({&offset, 1}, row_bytes));
                    }
                    for (const auto ticket : tickets) { reader.wait(ticket, one); }
                    took.push_back(
                        std::chrono::duration<double, std::micro>(Clock::now() - started).count());
                }
                const std::string label = "unsort QD" + std::to_string(depth);
                print(label.c_str(), summarize(took), tokens, 0);
            }
            // Layer-1 rows only (the rows decode waits for first).
            {
                const auto first_rows = token_rows(hasher, config, tokens, seed++);
                std::vector<double> took;
                for (const auto& token : first_rows) {
                    const auto offsets = offsets_of(token, 1);
                    const auto started = Clock::now();
                    std::vector<std::byte> first(offsets.size() * row_bytes);
                    reader.wait(reader.submit(offsets, row_bytes), first);
                    took.push_back(
                        std::chrono::duration<double, std::micro>(Clock::now() - started).count());
                }
                const std::string label = "L1only QD" + std::to_string(depth);
                print(label.c_str(), summarize(took), tokens, 0);
            }
            // Demand layer-1 read submitted right after 3 candidates' layer-1 reads.
            for (const bool priority : {false, true}) {
                reader.set_speculative_depth(4);
                const auto demand_rows = token_rows(hasher, config, tokens, seed++);
                std::vector<double> took;
                const auto before = reader.counters();
                for (const auto& token : demand_rows) {
                    std::vector<std::uint64_t> spec;
                    for (int candidate = 0; candidate < 3; ++candidate) {
                        const auto guess = token_rows(hasher, config, 1, seed++);
                        spec.push_back(
                            reader.submit(offsets_of(guess[0], 1), row_bytes, priority));
                    }
                    const auto offsets = offsets_of(token, 1);
                    const auto started = Clock::now();
                    std::vector<std::byte> first(offsets.size() * row_bytes);
                    reader.wait(reader.submit(offsets, row_bytes), first);
                    took.push_back(
                        std::chrono::duration<double, std::micro>(Clock::now() - started).count());
                    for (const auto ticket : spec) { reader.discard(ticket); }
                }
                const auto after = reader.counters();
                const std::string label =
                    (priority ? "prio4 QD" : "fifo QD") + std::to_string(depth);
                print(label.c_str(), summarize(took), tokens, 0);
                std::printf("             spec_reads=%llu cancelled=%llu max_spec_qd=%llu\n",
                            static_cast<unsigned long long>(after.speculative_reads -
                                                            before.speculative_reads),
                            static_cast<unsigned long long>(after.cancelled_reads -
                                                            before.cancelled_reads),
                            static_cast<unsigned long long>(after.max_speculative_in_flight));
            }
        }
        if (only_raw) { return 0; }

        const EngramRows mapped(storage, config.engram);
        const auto slot      = std::size_t(columns) * row_bytes;
        std::printf("engram layers=%zu columns=%u row_bytes=%zu rows/token=%zu table_rows=%llu\n",
                    layers.size(), columns, row_bytes, hasher.rows_per_token(),
                    static_cast<unsigned long long>(config.engram.layer_rows.at(0)));

        // Distinct 4 KiB pages per token (rows of one token, both layers).
        const auto pages_of = [&](const std::vector<std::vector<std::uint64_t>>& token) {
            std::set<std::uint64_t> pages;
            for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                for (const auto row : token[layer]) {
                    const auto extent = storage.engram_row(layers[layer], row);
                    pages.insert(extent.offset / 4096);
                    pages.insert((extent.offset + extent.bytes - 1) / 4096);
                }
            }
            return double(pages.size());
        };

        std::vector<std::byte> output(layers.size() * slot), check(output.size());

        // mmap touch: serial page faults on the calling thread.
        if (run_mmap) {
            const auto rows = token_rows(hasher, config, tokens, seed++);
            EngramRows::Workspace workspace(columns, 0);
            std::vector<double> times;
            double pages = 0;
            for (const auto& token : rows) {
                pages += pages_of(token);
                const auto started = Clock::now();
                for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                    mapped.read(layers[layer], token[layer],
                                std::span(output).subspan(layer * slot, slot), workspace);
                }
                times.push_back(std::chrono::duration<double, std::micro>(Clock::now() - started)
                                    .count());
            }
            print("mmap", summarize(times), tokens, pages / double(tokens));
        }

        // Direct, per token: both layers started together, then finished in layer order.
        for (const std::uint32_t depth : depths) {
            EngramRows direct(storage, config.engram);
            direct.set_direct(true, depth);
            const auto rows = token_rows(hasher, config, tokens, seed++);
            EngramRows::Workspace workspace(columns, 0), reference(columns, 0);
            std::vector<double> times, first_layer;
            double pages = 0;
            std::size_t verified = 0;
            for (const auto& token : rows) {
                pages += pages_of(token);
                std::vector<EngramRows::Gather> gathers;
                const auto started = Clock::now();
                for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                    gathers.push_back(direct.begin(layers[layer], token[layer],
                                                   std::span(output).subspan(layer * slot, slot),
                                                   workspace));
                }
                for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                    direct.finish(gathers[layer], workspace);
                    if (layer == 0) {
                        first_layer.push_back(
                            std::chrono::duration<double, std::micro>(Clock::now() - started)
                                .count());
                    }
                }
                times.push_back(std::chrono::duration<double, std::micro>(Clock::now() - started)
                                    .count());
                if (verified++ >= 32) { continue; } // bounded volume: mapped faults are cold too
                for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                    mapped.read(layers[layer], token[layer],
                                std::span(check).subspan(layer * slot, slot), reference);
                }
                if (check != output) { throw std::runtime_error("direct rows differ from mapped"); }
            }
            const auto counters = direct.direct_counters();
            const std::string name = "direct QD" + std::to_string(depth);
            print(name.c_str(), summarize(times), tokens, pages / double(tokens));
            const auto first = summarize(first_layer);
            std::printf("             first layer ready us mean=%.0f p50=%.0f; issue_ms=%.1f; "
                        "reads=%llu pages=%llu max_qd=%llu mean_qd=%.1f; first 32 tokens bytes "
                        "identical\n",
                        first.mean, first.p50, counters.issue_seconds * 1e3,
                        static_cast<unsigned long long>(counters.reads),
                        static_cast<unsigned long long>(counters.pages),
                        static_cast<unsigned long long>(counters.max_in_flight),
                        counters.reads ? double(counters.in_flight_sum) / double(counters.reads)
                                       : 0.0);
        }

        // Prefill: one gather per layer for every token of a prompt chunk.
        if (prefill) {
            EngramRows direct(storage, config.engram);
            direct.set_direct(true, 64);
            const auto rows = token_rows(hasher, config, prefill, seed++);
            EngramRows::Workspace workspace(columns, 0);
            std::vector<std::vector<std::uint64_t>> per_layer(layers.size());
            for (const auto& token : rows) {
                for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                    per_layer[layer].insert(per_layer[layer].end(), token[layer].begin(),
                                            token[layer].end());
                }
            }
            std::vector<std::vector<std::byte>> out(layers.size());
            std::vector<EngramRows::Gather> gathers;
            const auto started = Clock::now();
            for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                out[layer].resize(per_layer[layer].size() * row_bytes);
                gathers.push_back(direct.begin(layers[layer], per_layer[layer], out[layer],
                                               workspace));
            }
            for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                direct.finish(gathers[layer], workspace);
            }
            const auto seconds =
                std::chrono::duration<double>(Clock::now() - started).count();
            // Verify the first 64 tokens' rows of each layer against the mapping.
            const auto verify = std::min<std::size_t>(per_layer[0].size(), 64 * columns);
            EngramRows::Workspace reference(verify, 0);
            for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                std::vector<std::byte> expect(verify * row_bytes);
                mapped.read(layers[layer], std::span(per_layer[layer]).first(verify), expect,
                            reference);
                if (std::memcmp(expect.data(), out[layer].data(), expect.size()) != 0) {
                    throw std::runtime_error("prefill direct rows differ from mapped");
                }
            }
            const auto counters = direct.direct_counters();
            std::printf("prefill      tokens=%zu total_ms=%.1f us/token=%.0f reads=%llu pages=%llu "
                        "max_qd=%llu MB/s=%.0f; 64 tokens bytes identical\n",
                        prefill, seconds * 1e3, seconds * 1e6 / double(prefill),
                        static_cast<unsigned long long>(counters.reads),
                        static_cast<unsigned long long>(counters.pages),
                        static_cast<unsigned long long>(counters.max_in_flight),
                        double(counters.bytes_read) / seconds / 1e6);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
