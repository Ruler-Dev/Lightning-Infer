// Mistral 5 config and expert storage records.
//   infernix_mistral5_gguf_storage_test [config.json gguf_storage.json]
// With the two files (as the converter writes them for a real GGUF) the Flash geometry is checked.
#include "models/mistral5/gguf_storage.h"

#include "models/mistral5/router.h"

#include <fstream>
#include <iostream>
#include <stdexcept>

using infernix::QType;
using infernix::artifact::Json;
using namespace infernix::models::mistral5;

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback, const char* message) {
    try {
        callback();
    } catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

Json read_json(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error(std::string("cannot open ") + path); }
    return Json::parse(stream);
}

Json small_config() {
    return {{"architecture", "Mistral5ForCausalLM"}, {"variant", "test"}, {"vocab_size", 2000},
            {"hidden_size", 512}, {"context_length", 4096}, {"rms_norm_eps", 1e-5},
            {"blocks", Json::array({{{"mixer", "gdp"}, {"ffn", nullptr}},
                                    {{"mixer", nullptr}, {"ffn", "dense"}},
                                    {{"mixer", "attention"}, {"ffn", "moe"}},
                                    {{"mixer", "gdp"}, {"ffn", "moe"}}})},
            {"wide_residual", {{"count", 3}, {"max_forget", 0.1}}},
            {"gdp", {{"qk_heads", 4}, {"qk_head_dim", 128}, {"v_heads", 4}, {"v_head_dim", 64},
                     {"conv_kernel", 4}, {"householder", 3}, {"decay_lower_bound", -20.0}}},
            {"attention", {{"heads", 4}, {"key_length", 256}, {"value_length", 256}}},
            {"index", {{"heads", 8}, {"head_dim", 128}, {"top_k", 2048}}},
            {"moe", {{"experts", 3}, {"used", 2}, {"latent", 256}, {"width", 512},
                     {"weight_scale", 3.16}, {"clamp_scale", 16.0}}},
            {"dense_ffn_width", 1024}, {"mtp_layers", 1},
            {"tokenizer", {{"special_count", 1000}, {"bos_token_id", 1}, {"eos_token_id", 2}}}};
}

// up [3, 512, 256] IQ2_XXS: 1536 rows x 66 B; down [3, 256, 512] Q2_K: 768 rows x 2 x 84 B.
constexpr std::uint64_t kUp = 1536 * 66, kDown = 768 * 168, kHeader = 64;

Json stack(std::uint64_t offset, bool up) {
    return {{"file", 0}, {"offset", offset}, {"bytes", up ? kUp : kDown},
            {"expert_bytes", (up ? kUp : kDown) / 3}, {"ggml_type", up ? 16 : 10},
            {"shape", up ? Json{3, 512, 256} : Json{3, 256, 512}}};
}

Json small_storage() {
    const auto pair = [](std::uint64_t index) {
        const auto base = kHeader + index * (kUp + kDown);
        return Json{{"up", stack(base, true)}, {"down", stack(base + kUp, false)}};
    };
    Json first = pair(0), second = pair(1);
    first["block"]  = 2;
    second["block"] = 3;
    const auto bytes = kHeader + 3 * (kUp + kDown) + 1000;
    return {{"version", 1},
            {"files", Json::array({{{"path", std::filesystem::absolute("source.gguf").string()},
                                   {"bytes", bytes}, {"header_bytes", kHeader},
                                   {"header_sha256", std::string(64, '0')},
                                   {"header_fnv1a64", "0000000000000000"}}})},
            {"experts", Json::array({first, second})},
            {"mtp_experts", pair(2)},
            {"vision", {{"offset", bytes - 1000}, {"bytes", 1000}}}};
}

} // namespace

int main(int argc, char** argv) try {
    const TextConfig config = parse_text_config(small_config());
    require(!config.moe.score_bias, "Flash must default to logit-space bias");
    auto nano = small_config();
    nano["moe"]["router_bias_space"] = "score";
    nano["gdp"]["decay_lower_bound"] = nullptr;
    nano["mtp_layers"] = 1;
    nano["mtp_shortcut"] = true;
    const auto parsed = parse_text_config(nano);
    require(!config.mtp_shortcut && parsed.mtp_shortcut, "MTP shortcut opt-in");
    rejects([&] { auto c = nano; c["mtp_layers"] = 0; (void)parse_text_config(c); },
            "MTP shortcut without predictor");
    require(parsed.moe.score_bias && parsed.gdp.decay_lower_bound == 0, "Nano routing and unclipped GDP");
    const float logits[] = {4, 2, 2};
    const float bias[] = {0, 0.2F, 0.2F};
    std::vector<std::uint32_t> ids;
    std::vector<float> scratch;
    rejects([&] { rank_experts(ids, scratch, logits, std::span(bias).first(2), 3, 2, true, true); },
            "short router bias");
    for (bool fast : {false, true}) {
        rank_experts(ids, scratch, logits, bias, 3, 2, false, fast);
        require(ids[0] == 0 && ids[1] == 1, "Flash logit ranking");
        rank_experts(ids, scratch, logits, bias, 3, 2, true, fast);
        require(ids[0] == 1 && ids[1] == 2, "Nano probability ranking and ties");
        for (int i = 0; i < 3; ++i) {
            const double expected = 0.5 * (1 + std::tanh(0.5 * logits[i])) + bias[i];
            require(std::abs(scratch[i] - expected) < 1e-7, "selection score vs FP64");
        }
    }
    rejects([&] { auto c = nano; c["moe"]["router_bias_space"] = "invalid"; (void)parse_text_config(c); },
            "unknown router bias space");
    rejects([&] { auto c = nano; c["gdp"]["decay_lower_bound"] = 0; (void)parse_text_config(c); },
            "explicit nonnegative decay floor");
    require(config.blocks.size() == 4 && config.count(Mixer::Gdp) == 2 &&
                config.count(Mixer::Attention) == 1 && config.count(Ffn::Moe) == 2 &&
                config.count(Ffn::Dense) == 1, "block census");
    rejects([] { auto c = small_config(); c["blocks"][1]["mixer"] = "gdp"; (void)parse_text_config(c); },
            "a dense block with a mixer was accepted");
    rejects([] { auto c = small_config(); c["blocks"][0]["mixer"] = nullptr; (void)parse_text_config(c); },
            "an empty block was accepted");
    rejects([] { auto c = small_config(); c["moe"]["used"] = 4; (void)parse_text_config(c); },
            "more used experts than stored was accepted");
    rejects([] { auto c = small_config(); c["tokenizer"]["eos_token_id"] = 1000; (void)parse_text_config(c); },
            "an ordinary-token EOS was accepted");

    const GgufStorage storage(small_storage(), config);
    require(storage.expert_bytes() == (kUp + kDown) / 3 && storage.has_mtp() && storage.vision(),
            "storage summary");
    const auto expert = storage.expert(3, 2);
    const auto base   = kHeader + kUp + kDown;
    require(expert.up.offset == base + 2 * (kUp / 3) && expert.up.bytes == kUp / 3 &&
                expert.up.format == QType::GGUF_IQ2_XXS && expert.up.shape[0] == 512 &&
                expert.up.shape[1] == 256, "up slice");
    require(expert.down.offset == base + kUp + 2 * (kDown / 3) && expert.down.bytes == kDown / 3 &&
                expert.down.format == QType::GGUF_Q2_K && expert.down.shape[0] == 256 &&
                expert.down.shape[1] == 512, "down slice");
    require(storage.mtp_expert(0).up.offset == kHeader + 2 * (kUp + kDown), "MTP slice");
    rejects([&] { (void)storage.expert(0, 0); }, "experts at a block without MoE");
    rejects([&] { (void)storage.expert(2, 3); }, "an expert id past the stack");
    const auto broken = [&](auto edit, const char* message) {
        rejects([&] { auto s = small_storage(); edit(s); GgufStorage bad(s, config); }, message);
    };
    broken([](Json& s) { s["experts"][1]["up"]["offset"] = kHeader + 8; }, "overlapping stacks");
    broken([](Json& s) { s["experts"][0]["down"]["ggml_type"] = 8; }, "a Q8_0 expert stack");
    broken([](Json& s) { s["experts"][0]["up"]["bytes"] = kUp - 66; }, "a short stack");
    rejects([&] { auto c = small_config(); c["moe"]["latent"] = 200; GgufStorage bad(small_storage(), parse_text_config(c)); },
            "a block-format stack with partial blocks");
    broken([](Json& s) { s["experts"][0]["block"] = 1; }, "experts at a dense block");
    broken([](Json& s) { s["experts"].erase(1); }, "a missing MoE block");
    broken([](Json& s) { s["mtp_experts"] = nullptr; }, "missing MTP experts");
    broken([](Json& s) { s["experts"][0]["up"]["offset"] = 8; }, "a stack inside the header");
    broken([](Json& s) { s["vision"]["bytes"] = 2000; }, "vision past the file");

    if (argc == 3) {
        const TextConfig flash = parse_text_config(read_json(argv[1]));
        const GgufStorage real(read_json(argv[2]), flash);
        require(flash.blocks.size() == 56 && flash.count(Mixer::Gdp) == 40 &&
                    flash.count(Mixer::Attention) == 12 && flash.count(Ffn::Moe) == 36 &&
                    flash.count(Ffn::Dense) == 4, "Flash block census");
        require(flash.hidden_size == 5632 && flash.vocab_size == 262144 && flash.streams == 3 &&
                    flash.moe.experts == 512 && flash.moe.used == 10 && flash.moe.latent == 1536 &&
                    flash.moe.width == 7168 && flash.gdp.householder == 3, "Flash geometry");
        require(real.expert_bytes() == 6451200 && real.has_mtp(), "Flash expert size");
        const auto first = real.expert(5, 0), last = real.expert(5, 511);
        require(first.up.format == QType::GGUF_IQ2_XXS && first.down.format == QType::GGUF_Q2_K &&
                    first.up.bytes == 2838528 && first.down.bytes == 3612672 &&
                    last.up.offset - first.up.offset == 511ULL * 2838528, "Flash expert slices");
        rejects([&] { (void)real.expert(4, 0); }, "Flash block 4 has no experts");
        std::cout << "PASS: Flash config and storage records\n";
    }
    std::cout << "PASS: Mistral 5 config and expert storage\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
