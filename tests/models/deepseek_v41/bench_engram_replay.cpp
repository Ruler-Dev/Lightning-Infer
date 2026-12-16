// Offline Engram row-stream replay (no GPU, no table reads): rebuilds the row ids a benchmark
// conversation requested from its token ids and simulates row caches on that stream.
//
//   infernix_deepseek_v41_engram_replay <artifact.ninfer> <conversation.json> <ids-out.json>
//       [old_hot_bytes=46175616]
//
// conversation.json: the resident-decode fixture (turns[].prompt_ids, append_previous,
// close_previous_with); ids-out.json: the run's --ids-out (turns[].generated_ids). The token
// stream is processed as the engine does with prefix reuse: each turn prefills what is new
// (close token + prompt ids), then decodes its generated ids (every generated id but the last is
// fed back in the turn; the last one is fed by the next turn's prefill).
//
// Caches simulated (hits / rows):
//   assoc4-old : the previous hot cache (4-way sets, 288 B entries) at old_hot_bytes
//   lru-<MiB>  : exact LRU of compact 160 B entries (144 B row + key) at 64 / 256 / 1024 MiB
//   inf        : unbounded (only compulsory misses remain)
//   warm-<MiB> : the same LRU after one full pass (a restart with a saved state file)
// Reported per phase (prefill / decode), for decode layer-1 rows (the rows a step waits for
// first), and per turn. Also the next-token hit rate of two host-only candidate predictors
// (n-gram lookup in the context, top-1 / top-3), for speculative layer-1 reads.

#include "artifact/reader.h"
#include "artifact/schema.h"
#include "models/deepseek_v41/engram_hash.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <list>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace infernix::models::deepseek_v41;
using infernix::artifact::Json;

namespace {

Json load(const char* path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error(std::string("cannot open ") + path); }
    std::stringstream text;
    text << input.rdbuf();
    return infernix::artifact::parse_json(text.str(), path);
}

std::uint64_t key_of(std::uint32_t layer, std::uint64_t row) { return (std::uint64_t(layer) << 48) | row; }

struct Lru {
    std::size_t capacity;
    std::list<std::uint64_t> order;
    std::unordered_map<std::uint64_t, std::list<std::uint64_t>::iterator> where;
    bool access(std::uint64_t key) {
        if (capacity == 0) { return false; }
        const auto found = where.find(key);
        if (found != where.end()) {
            order.splice(order.begin(), order, found->second);
            return true;
        }
        order.push_front(key);
        where[key] = order.begin();
        if (order.size() > capacity) {
            where.erase(order.back());
            order.pop_back();
        }
        return false;
    }
};

// The previous EngramRows hot cache policy (4-way sets, age replacement, same set hash).
struct Assoc {
    struct Entry { std::uint64_t row = 0; std::uint32_t layer = 0; std::uint8_t age = 0; bool valid = false; };
    std::vector<Entry> entries;
    std::size_t ways;
    explicit Assoc(std::size_t bytes) : ways(std::min<std::size_t>(4, bytes / 288)) {
        if (ways) { entries.resize(bytes / 288 / ways * ways); }
    }
    bool access(std::uint32_t layer, std::uint64_t row) {
        if (entries.empty()) { return false; }
        auto hash = row ^ (std::uint64_t(layer) * 0x9e3779b97f4a7c15ULL);
        hash ^= hash >> 30;
        hash *= 0xbf58476d1ce4e5b9ULL;
        hash ^= hash >> 27;
        const auto sets = entries.size() / ways;
        auto* set       = entries.data() + (hash % sets) * ways;
        Entry* selected = set;
        bool hit        = false;
        for (std::size_t way = 0; way < ways; ++way) {
            auto& candidate = set[way];
            if (candidate.valid && candidate.row == row && candidate.layer == layer) {
                selected = &candidate;
                hit      = true;
                break;
            }
            if (!candidate.valid || (selected->valid && candidate.age > selected->age)) { selected = &candidate; }
        }
        const auto previous_age = selected->valid ? selected->age : ways;
        for (std::size_t way = 0; way < ways; ++way) {
            if (&set[way] != selected && set[way].valid && set[way].age < previous_age) { ++set[way].age; }
        }
        *selected = {row, layer, 0, true};
        return hit;
    }
};

struct Tally {
    std::uint64_t rows = 0, hits = 0;
    void add(bool hit) { ++rows; hits += hit; }
    double rate() const { return rows ? double(hits) / double(rows) : 0; }
};

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::cerr << "usage: " << argv[0] << " <artifact.ninfer> <conversation.json> <ids-out.json> [old_hot_bytes]\n";
            return 77;
        }
        const std::size_t old_bytes = argc > 4 ? std::stoull(argv[4]) : 46175616;
        infernix::artifact::Reader reader(argv[1]);
        const auto& text  = reader.directory().component("text");
        const auto config = parse_text_config(text.config);
        const auto packed = reader.read_object(text.resources.at("engram_token_map"));
        std::vector<std::int32_t> map(config.vocab_size);
        if (packed.size() != map.size() * 4) { throw std::runtime_error("token map size"); }
        std::memcpy(map.data(), packed.data(), packed.size());
        const EngramHasher hasher(config.engram, std::move(map));
        const auto conversation = load(argv[2]);
        const auto ids          = load(argv[3]);
        const auto& turns       = conversation.at("turns");
        const auto& generated   = ids.at("turns");
        if (generated.size() > turns.size()) { throw std::runtime_error("more generated turns than turns"); }

        // (token, phase, turn): phase 0 prefill, 1 decode.
        struct Token { std::int32_t id; int phase; std::size_t turn; };
        std::vector<Token> stream;
        std::int32_t last = -1;
        for (std::size_t turn = 0; turn < generated.size(); ++turn) {
            const auto& spec = turns[turn];
            if (turn) {
                // the previous turn's last generated id is fed by this turn's prefill
                stream.push_back({last, 0, turn});
                if (spec.contains("close_previous_with")) {
                    const auto close = spec.at("close_previous_with").get<std::int32_t>();
                    if (last != close) { stream.push_back({close, 0, turn}); }
                }
            }
            for (const auto& id : spec.at("prompt_ids")) { stream.push_back({id.get<std::int32_t>(), 0, turn}); }
            const auto& out = generated[turn].at("generated_ids");
            for (std::size_t index = 0; index < out.size(); ++index) {
                const auto id = out[index].get<std::int32_t>();
                if (index + 1 < out.size()) { stream.push_back({id, 1, turn}); }
                last = id;
            }
        }
        // Rows of every stream token.
        const auto stride  = hasher.rows_per_token();
        const auto columns = config.engram.columns();
        std::vector<std::int32_t> tokens;
        for (const auto& token : stream) { tokens.push_back(token.id); }
        std::vector<std::uint64_t> rows(tokens.size() * stride);
        EngramHasher::History history;
        hasher.rows(history, tokens, rows);
        std::printf("stream tokens=%zu (prefill %zu, decode %zu) rows/token=%zu\n", stream.size(),
                    std::size_t(std::count_if(stream.begin(), stream.end(), [](auto& t) { return t.phase == 0; })),
                    std::size_t(std::count_if(stream.begin(), stream.end(), [](auto& t) { return t.phase == 1; })),
                    stride);

        constexpr std::size_t compact = 160;
        std::vector<std::pair<std::string, std::size_t>> lrus{
            {"lru-64", (64ULL << 20) / compact}, {"lru-256", (256ULL << 20) / compact},
            {"lru-1024", (1024ULL << 20) / compact}, {"inf", std::size_t(-1) / 2}};
        const auto replay = [&](auto&& access, const char* name, bool per_turn) {
            Tally prefill, decode, decode_l1;
            std::map<std::size_t, Tally> turn_decode;
            for (std::size_t index = 0; index < stream.size(); ++index) {
                for (std::size_t slot = 0; slot < stride; ++slot) {
                    const auto layer_index = slot / columns;
                    const auto layer       = config.engram.layers[layer_index];
                    const bool hit         = access(layer, rows[index * stride + slot]);
                    if (stream[index].phase == 0) {
                        prefill.add(hit);
                    } else {
                        decode.add(hit);
                        turn_decode[stream[index].turn].add(hit);
                        if (layer_index == 0) { decode_l1.add(hit); }
                    }
                }
            }
            const auto decode_tokens = double(decode.rows) / double(stride);
            std::printf("%-10s prefill hit=%.3f decode hit=%.3f decode-layer1 hit=%.3f "
                        "decode misses/token=%.1f (layer1 %.1f)\n",
                        name, prefill.rate(), decode.rate(), decode_l1.rate(),
                        double(decode.rows - decode.hits) / decode_tokens,
                        double(decode_l1.rows - decode_l1.hits) / decode_tokens);
            if (per_turn) {
                std::printf("           per-turn decode misses/token:");
                for (const auto& [turn, tally] : turn_decode) {
                    std::printf(" %zu:%.1f", turn, double(tally.rows - tally.hits) / (double(tally.rows) / double(stride)));
                }
                std::printf("\n");
            }
        };
        {
            Assoc old(old_bytes);
            replay([&](std::uint32_t layer, std::uint64_t row) { return old.access(layer, row); },
                   "assoc4-old", true);
        }
        for (const auto& [name, capacity] : lrus) {
            Lru lru{capacity};
            const auto access = [&](std::uint32_t layer, std::uint64_t row) { return lru.access(key_of(layer, row)); };
            replay(access, name.c_str(), name == "inf");
            if (name != "inf") {
                const auto warm = "warm" + name.substr(3);
                replay(access, warm.c_str(), false);
            }
        }
        std::unordered_set<std::uint64_t> distinct;
        for (std::size_t index = 0; index < stream.size(); ++index) {
            for (std::size_t slot = 0; slot < stride; ++slot) {
                distinct.insert(key_of(config.engram.layers[slot / columns], rows[index * stride + slot]));
            }
        }
        std::printf("distinct rows=%zu (%.1f MiB at %zu B)\n", distinct.size(),
                    double(distinct.size()) * compact / 1048576.0, compact);

        // Next-token predictors for decode steps (candidate x_{t+1} known during step t).
        Tally lookup1, lookup3;
        std::unordered_map<std::uint64_t, std::vector<std::size_t>> seen; // n-gram hash -> positions
        const auto ngram = [&](std::size_t end, std::size_t n) {
            std::uint64_t hash = n;
            for (std::size_t k = end + 1 - n; k <= end; ++k) { hash = hash * 0x100000001b3ULL ^ std::uint64_t(tokens[k] + 1); }
            return hash;
        };
        for (std::size_t index = 0; index + 1 < stream.size(); ++index) {
            if (stream[index].phase == 1 || (index + 1 < stream.size() && stream[index + 1].phase == 1)) {
                // predict tokens[index + 1] from the context up to index
                std::vector<std::int32_t> candidates;
                for (std::size_t n = 4; n >= 1 && candidates.size() < 3; --n) {
                    if (index + 1 < n) { continue; }
                    const auto found = seen.find(ngram(index, n));
                    if (found == seen.end()) { continue; }
                    for (auto it = found->second.rbegin(); it != found->second.rend() && candidates.size() < 3; ++it) {
                        const auto next = tokens[*it + 1];
                        if (std::find(candidates.begin(), candidates.end(), next) == candidates.end()) {
                            candidates.push_back(next);
                        }
                    }
                }
                if (stream[index + 1].phase == 1) {
                    const auto actual = tokens[index + 1];
                    lookup1.add(!candidates.empty() && candidates[0] == actual);
                    lookup3.add(std::find(candidates.begin(), candidates.end(), actual) != candidates.end());
                }
            }
            // register n-grams ending at index - 1 (their follower, index, is known)
            if (index >= 1) {
                for (std::size_t n = 1; n <= 4 && n <= index; ++n) { seen[ngram(index - 1, n)].push_back(index - 1); }
            }
        }
        std::printf("lookup predictor (context n-gram, n<=4): next decode token top1=%.3f top3=%.3f over %llu steps\n",
                    lookup1.rate(), lookup3.rate(), static_cast<unsigned long long>(lookup1.rows));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
