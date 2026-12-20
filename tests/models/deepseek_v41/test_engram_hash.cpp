#include "models/deepseek_v41/engram_hash.h"
#include "models/deepseek_v41/gguf_storage.h"
#include "artifact/reader.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace infernix::models::deepseek_v41;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::logic_error&) { return; }
    throw std::runtime_error("invalid Engram hash input was accepted");
}

std::vector<std::uint64_t> oracle(const EngramHash& hash, std::span<const std::int32_t> map,
                                  std::span<const std::int32_t> tokens) {
    const auto columns = hash.columns();
    const auto stride  = hash.layers.size() * columns;
    std::vector<std::uint64_t> output(tokens.size() * stride);
    for (std::size_t token = 0; token < tokens.size(); ++token) {
        for (std::size_t layer = 0; layer < hash.layers.size(); ++layer) {
            for (std::uint32_t ngram = 2; ngram <= hash.ngram_size; ++ngram) {
                std::uint64_t folded = 0;
                for (std::uint32_t distance = 0; distance < ngram; ++distance) {
                    const auto compressed =
                        distance <= token ? map[tokens[token - distance]] : hash.pad_id;
                    folded ^=
                        static_cast<std::uint64_t>(compressed) * hash.multipliers[layer][distance];
                }
                for (std::uint32_t head = 0; head < hash.heads; ++head) {
                    const auto column = (ngram - 2) * hash.heads + head;
                    output[token * stride + layer * columns + column] =
                        hash.offsets[layer][column] + folded % hash.primes[layer][column];
                }
            }
        }
    }
    return output;
}

std::vector<std::uint64_t> check_hash(const EngramHash& hash,
                                      const std::vector<std::int32_t>& map) {
    const EngramHasher hasher(hash, map);
    std::vector<std::int32_t> tokens(257);
    for (std::size_t token = 0; token < tokens.size(); ++token) {
        tokens[token] = static_cast<std::int32_t>((token * 104729ULL + 17) % map.size());
    }
    tokens[0]           = 0;
    tokens[1]           = static_cast<std::int32_t>(map.size() - 1);
    const auto expected = oracle(hash, map, tokens);
    std::vector<std::uint64_t> actual(expected.size());
    EngramHasher::History history;
    const auto initial = history;
    hasher.rows(history, tokens, actual, false);
    require(history == initial && actual == expected, "Engram preview changed state or rows");
    hasher.rows(history, tokens, actual);
    require(actual == expected && history.count == hash.ngram_size - 1,
            "Engram whole-sequence hash differs from the direct n-gram oracle");
    const auto final  = history;
    history           = {};
    const auto stride = hasher.rows_per_token();
    for (std::size_t token = 0; token < tokens.size(); ++token) {
        hasher.rows(history, std::span(tokens).subspan(token, 1),
                    std::span(actual).subspan(token * stride, stride));
    }
    require(actual == expected && history == final, "Engram one-token decoding changed hash state");
    history           = {};
    std::size_t start = 0;
    for (const auto chunk : {1U, 2U, 5U, 13U, 41U, 195U}) {
        hasher.rows(history, std::span(tokens).subspan(start, chunk),
                    std::span(actual).subspan(start * stride, chunk * stride));
        start += chunk;
    }
    require(start == tokens.size() && actual == expected && history == final,
            "Engram chunked prefill differs from token decoding");
    history = {};
    hasher.rows(history, std::span(tokens).first(7), std::span(actual).first(7 * stride));
    const auto saved = history;
    hasher.rows(history, std::span(tokens).subspan(7), std::span(actual).subspan(7 * stride),
                false);
    require(history == saved && actual == expected, "Engram speculative peek committed history");
    hasher.rows(history, std::span(tokens).subspan(7), std::span(actual).subspan(7 * stride));
    require(history == final && actual == expected, "Engram continuation after peek changed hash");
    history             = saved;
    auto invalid_tokens = tokens;
    invalid_tokens[123] = -1;
    rejects([&] { hasher.rows(history, invalid_tokens, actual); });
    require(history == saved, "invalid Engram token partially advanced history");
    rejects([&] { hasher.rows(history, tokens, std::span(actual).first(actual.size() - 1)); });
    require(history == saved, "invalid Engram output partially advanced history");
    hasher.rows(history, {}, {});
    require(history == saved, "empty Engram call changed history");
    history.count = hash.ngram_size;
    rejects([&] { hasher.rows(history, tokens, actual); });
    history        = saved;
    history.ids[0] = -1;
    rejects([&] { hasher.rows(history, tokens, actual); });
    rejects([&] { (void)hasher.compressed(-1); });
    rejects([&] { (void)hasher.compressed(static_cast<std::int32_t>(map.size())); });
    for (std::size_t token = 0; token < tokens.size(); ++token) {
        for (std::size_t layer = 0; layer < hash.layers.size(); ++layer) {
            for (std::uint32_t column = 0; column < hash.columns(); ++column) {
                require(expected[token * stride + layer * hash.columns() + column] <
                            hash.layer_rows[layer],
                        "Engram hash escaped the selected original layer table");
            }
        }
    }
    return expected;
}

EngramHash fixture(std::uint32_t ngram) {
    EngramHash hash;
    hash.layers     = {1, 14};
    hash.layer_rows = {5000, 10000};
    hash.ngram_size = ngram;
    hash.heads      = 2;
    hash.head_dim   = 256;
    hash.pad_id     = 2;
    for (std::uint32_t layer = 0; layer < 2; ++layer) {
        std::vector<std::uint64_t> multipliers;
        for (std::uint32_t distance = 0; distance < ngram; ++distance) {
            multipliers.push_back(3 + distance * 2 + layer * 17);
        }
        hash.multipliers.push_back(multipliers);
        std::vector<std::uint64_t> primes, offsets;
        std::uint64_t offset = 0;
        for (std::uint32_t column = 0; column < hash.columns(); ++column) {
            offsets.push_back(offset);
            primes.push_back(5 + column * 2 + layer * 11);
            offset += primes.back();
        }
        hash.primes.push_back(primes);
        hash.offsets.push_back(offsets);
    }
    return hash;
}

int main(int argc, char** argv) {
    try {
        const std::vector<std::int32_t> map{4, 1, 7, 2, 6, 0, 5, 3};
        for (const auto ngram : {2U, 4U, 9U}) { (void)check_hash(fixture(ngram), map); }
        auto bad         = fixture(4);
        bad.primes[0][0] = 0;
        rejects([&] { EngramHasher rejected(bad, map); });
        bad               = fixture(4);
        bad.offsets[0][0] = std::numeric_limits<std::uint64_t>::max();
        rejects([&] { EngramHasher rejected(bad, map); });
        bad                   = fixture(4);
        bad.multipliers[0][0] = std::numeric_limits<std::uint64_t>::max();
        rejects([&] { EngramHasher rejected(bad, map); });
        bad       = fixture(4);
        bad.heads = std::numeric_limits<std::uint32_t>::max();
        rejects([&] { EngramHasher rejected(bad, map); });
        if (argc == 2) {
            infernix::artifact::Reader reader(argv[1]);
            const auto& text  = reader.directory().component("text");
            const auto config = parse_text_config(text.config);
            const auto packed = reader.read_object(text.resources.at("engram_token_map"));
            require(packed.size() == config.vocab_size * 4ULL,
                    "actual Engram token-map bytes differ");
            std::vector<std::int32_t> actual_map(config.vocab_size);
            std::memcpy(actual_map.data(), packed.data(), packed.size());
            const auto rows     = check_hash(config.engram, actual_map);
            const auto bytes    = reader.read_object(text.resources.at("gguf_storage.json"));
            const auto resource = infernix::artifact::parse_json(
                std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()),
                "GGUF storage");
            const GgufStorage storage(resource, config);
            const auto stride = config.engram.layers.size() * config.engram.columns();
            for (std::size_t token = 0; token < rows.size() / stride; ++token) {
                for (std::size_t layer = 0; layer < config.engram.layers.size(); ++layer) {
                    const auto id    = config.engram.layers[layer];
                    const auto first = storage.engram_row(id, 0);
                    for (std::uint32_t column = 0; column < config.engram.columns(); ++column) {
                        const auto row =
                            rows[token * stride + layer * config.engram.columns() + column];
                        const auto extent = storage.engram_row(id, row);
                        require(extent.offset == first.offset + row * 144 && extent.bytes == 144 &&
                                    extent.file == first.file,
                                "Engram hash selected a different external table");
                    }
                }
            }
            std::cout << "actual Engram hash: " << rows.size() << " row addresses checked\n";
        }
        std::cout << "Engram exact hash, chunking, peek, rollback and failure state: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
