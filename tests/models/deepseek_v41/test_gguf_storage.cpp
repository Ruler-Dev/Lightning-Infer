#include "models/deepseek_v41/gguf_storage.h"

#include "artifact/reader.h"

#include <iostream>
#include <set>
#include <stdexcept>

using infernix::artifact::Json;
using infernix::models::deepseek_v41::GgufStorage;
using infernix::models::deepseek_v41::TextConfig;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try { callback(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid DeepSeek external storage was accepted");
}

int main(int argc, char** argv) {
    try {
        TextConfig config;
        config.num_hidden_layers = 1;
        config.num_experts = 3;
        config.hidden_size = 256;
        config.moe_intermediate_size = 256;
        config.engram.head_dim = 256;
        config.engram.layers = {0};
        config.engram.layer_rows = {5};
        const auto matrix = [](std::uint64_t offset, std::uint64_t bytes, int type, Json shape) {
            return Json{{"file", 0}, {"offset", offset}, {"bytes", bytes},
                        {"ggml_type", type}, {"shape", shape}};
        };
        Json table = matrix(150560, 720, 20, {5, 256});
        table["layer"] = 0;
        const Json resource = {
            {"version", 1},
            {"files", Json::array({{{"path", std::filesystem::absolute("source.gguf").string()},
                                   {"bytes", 151280}, {"header_bytes", 32},
                                   {"header_sha256", std::string(64, '0')},
                                   {"header_fnv1a64", "0000000000000000"}}})},
            {"experts", Json::array({{{"layer", 0},
                {"gate", matrix(32, 43008, 29, {3, 256, 256})},
                {"up", matrix(43040, 50688, 16, {3, 256, 256})},
                {"down", matrix(93728, 56832, 17, {3, 256, 256})}}})},
            {"engram", Json::array({table})}};
        const GgufStorage storage(resource, config);
        const auto expert = storage.expert(0, 2);
        require(expert.gate.offset == 28704 && expert.gate.bytes == 14336 &&
                expert.up.offset == 76832 && expert.up.bytes == 16896 &&
                expert.down.offset == 131616 && expert.down.bytes == 18944 &&
                expert.bytes() == 50176, "mixed-format expert extents changed");
        require(storage.engram_row(0, 4).offset == 151136 &&
                storage.engram_row(0, 4).bytes == 144, "Engram stored row addressing changed");
        rejects([&] { (void)storage.expert(1, 0); });
        rejects([&] { (void)storage.expert(0, 3); });
        rejects([&] { (void)storage.engram_row(0, 5); });
        rejects([&] { (void)storage.engram_row(1, 0); });
        rejects([&] { (void)storage.file_path(1); });
        const auto invalid = [&](auto change) {
            auto copy = resource;
            change(copy);
            rejects([&] { GgufStorage rejected(copy, config); });
        };
        invalid([](Json& value) { value["version"] = 2; });
        invalid([](Json& value) { value["experts"][0]["gate"]["bytes"] = 43009; });
        invalid([](Json& value) { value["experts"][0]["gate"]["shape"] = {3, 256, 257}; });
        invalid([](Json& value) { value["experts"][0]["gate"]["file"] = 1; });
        invalid([](Json& value) { value["experts"][0]["up"]["offset"] = 32; });
        invalid([](Json& value) { value["experts"][0]["layer"] = 1; });
        invalid([](Json& value) { value["experts"][0]["down"]["ggml_type"] = 999; });
        invalid([](Json& value) { value["engram"][0]["offset"] = 151279; });
        invalid([](Json& value) { value["engram"][0]["layer"] = 1; });
        invalid([](Json& value) { value["files"][0]["header_fnv1a64"] = "not-a-fingerprint"; });
        if (argc == 2) {
            infernix::artifact::Reader reader(argv[1]);
            const auto& component = reader.directory().component("text");
            const auto bytes = reader.read_object(component.resources.at("gguf_storage.json"));
            const auto manifest = infernix::artifact::parse_json(
                std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()), "DeepSeek GGUF resource");
            const auto real_config = infernix::models::deepseek_v41::parse_text_config(component.config);
            const auto bad_config = [&](auto change) {
                auto copy = component.config;
                change(copy);
                rejects([&] { (void)infernix::models::deepseek_v41::parse_text_config(copy); });
            };
            bad_config([](Json& value) { value["compress_ratios"][2] = 4294967298ULL; });
            bad_config([](Json& value) { value["candidate_source_layer_id"] = 4294967316ULL; });
            bad_config([](Json& value) { value["head_dim"] = 256; });
            bad_config([](Json& value) {
                value["engram"]["offsets"][0][0] = std::numeric_limits<std::uint64_t>::max();
                value["engram"]["primes"][0][0] = 1;
            });
            const GgufStorage real(manifest, real_config);
            real.validate_files();
            std::set<std::uint64_t> record_sizes;
            const auto layers = component.config.at("num_hidden_layers").get<std::uint32_t>();
            const auto experts = component.config.at("n_routed_experts").get<std::uint32_t>();
            for (std::uint32_t layer = 0; layer < layers; ++layer) {
                for (std::uint32_t expert_id = 0; expert_id < experts; ++expert_id) {
                    record_sizes.insert(real.expert(layer, expert_id).bytes());
                }
            }
            require(record_sizes.size() == 8 && real.engram_row(1, 0).bytes == 144 &&
                    real.engram_row(14, 384016681).bytes == 144,
                    "actual DeepSeek external geometry differs from the qualified model");
            std::cout << "actual external files, 15360 experts and eight record sizes validated\n";
        }
        std::cout << "DeepSeek model-owned external storage checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
