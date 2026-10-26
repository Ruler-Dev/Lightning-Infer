#include "artifact/reader.h"
#include "models/deepseek_v41/engram_hash.h"
#include "models/deepseek_v41/engram_rows.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>

using namespace infernix::models::deepseek_v41;
using infernix::artifact::Json;

namespace {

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

    Fixture() {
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
        const auto second_offset = table_offset + 317 * EngramRows::row_bytes;
        bytes.resize(second_offset + 53 * EngramRows::row_bytes);
        for (std::size_t index = 0; index < bytes.size(); ++index) {
            bytes[index] = std::byte((index * 131 + index / 37) % 256);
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
        auto first      = matrix(table_offset, 317 * EngramRows::row_bytes, 20, {317, 256});
        auto second     = matrix(second_offset, 53 * EngramRows::row_bytes, 20, {53, 256});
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
    }

    void rewrite() const {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output.write(reinterpret_cast<const char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
        require(bool(output), "cannot write own Engram fixture");
    }

    ~Fixture() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

void check(const EngramRows& service, const GgufStorage& storage, std::uint32_t layer,
           const std::vector<std::uint64_t>& rows, EngramRows::Workspace& workspace) {
    constexpr std::size_t guard = 17;
    std::vector<std::byte> actual(rows.size() * EngramRows::row_bytes + guard * 2, std::byte{0xa5});
    auto payload = std::span<std::byte>(actual).subspan(guard, rows.size() * EngramRows::row_bytes);
    const auto before = workspace.counters();
    service.read(layer, rows, payload, workspace);
    std::set<std::uint64_t> blocks;
    std::ifstream source(storage.file_path(storage.engram_row(layer, 0).file), std::ios::binary);
    for (std::size_t index = 0; index < rows.size(); ++index) {
        const auto extent = storage.engram_row(layer, rows[index]);
        std::array<std::byte, EngramRows::row_bytes> expected{};
        source.seekg(static_cast<std::streamoff>(extent.offset));
        source.read(reinterpret_cast<char*>(expected.data()), expected.size());
        require(source.gcount() == static_cast<std::streamsize>(expected.size()),
                "buffered oracle short read");
        require(std::memcmp(payload.data() + index * expected.size(), expected.data(),
                            expected.size()) == 0,
                "Engram direct row bytes differ from independent buffered read");
        blocks.insert(extent.offset / 4096);
        blocks.insert((extent.offset + extent.bytes - 1) / 4096);
    }
    for (std::size_t index = 0; index < guard; ++index) {
        require(actual[index] == std::byte{0xa5} &&
                    actual[actual.size() - index - 1] == std::byte{0xa5},
                "Engram row service overwrote host guards");
    }
    require(workspace.counters().rows - before.rows == rows.size() &&
                workspace.counters().blocks - before.blocks == blocks.size(),
            "Engram reader did not coalesce repeated physical blocks");
}

void synthetic() {
    Fixture fixture;
    const GgufStorage storage(fixture.resource, fixture.config);
    storage.validate_files();
    EngramRows service(storage, fixture.config.engram);
    EngramRows::Workspace workspace(640);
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
        EngramRows::Workspace own(64);
        check(service, storage, 1, {0, 1, 28, 51, 52, 0, 52}, own);
    });
    check(service, storage, 0, {0, 28, 316, 0, 28}, workspace);
    concurrent.get();
    std::vector<std::uint64_t> invalid{0, 317};
    std::vector<std::byte> out(invalid.size() * EngramRows::row_bytes, std::byte{0xab});
    const auto unchanged = out;
    rejects([&] { service.read(0, invalid, out, workspace); });
    require(out == unchanged, "invalid late row partly changed output");
    invalid[1] = 1;
    rejects([&] { service.read(2, invalid, out, workspace); });
    rejects([&] { service.read(0, invalid, std::span<std::byte>(out).first(144), workspace); });
    EngramRows::Workspace small(1);
    rejects([&] { service.read(0, invalid, out, small); });
    rejects([&] { EngramRows::Workspace empty(0); });
    std::filesystem::resize_file(fixture.path, fixture.bytes.size() - 1);
    rejects([&] { service.read(0, invalid, out, workspace); });
    fixture.rewrite();
    check(service, storage, 1, {52, 0, 52}, workspace);
    std::cout << "Engram direct rows: crossing 4KiB boundaries, unaligned EOF, duplicates, "
                 "concurrent workspaces, guards and invalid inputs: PASS\n";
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
              << " original IQ4_NL rows, " << workspace.counters().blocks
              << " coalesced source blocks, " << workspace.counters().bytes
              << " read bytes: PASS\n";
}

}

int main(int argc, char** argv) {
    try {
        synthetic();
        if (argc == 2) { actual(argv[1]); }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
