#include "models/deepseek_v41/frontend/tokenizer.h"
#include "models/deepseek_v41/frontend/dsml.h"
#include "text/unicode.h"

#include <array>
#include <iostream>
#include <stdexcept>

namespace {
using namespace infernix;
namespace frontend = models::deepseek_v41::frontend;
using Json         = nlohmann::ordered_json;

void require(bool value, const char* message) {
    if (!value) { throw std::runtime_error(message); }
}

Json fixture() {
    Json vocab = Json::object();
    std::array<int, 256> mapping{};
    int next = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        mapping[byte]                                                   = direct ? byte : next++;
        vocab[text::unicode_internal::codepoint_to_utf8(mapping[byte])] = byte;
    }
    Json splits      = Json::array();
    const auto split = [&](std::string pattern) {
        splits.push_back({{"type", "Split"},
                          {"pattern", {{"Regex", std::move(pattern)}}},
                          {"behavior", "Isolated"},
                          {"invert", false}});
    };
    split(R"(\p{N}{1,3})");
    split("[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+");
    split("[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_\x60{|}~][A-Za-z]+"
          "|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+"
          "| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+");
    splits.push_back({{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}});
    Json tokens = Json::array();
    tokens.push_back(
        {{"id", 256}, {"content", std::string(frontend::kCallsOpen)}, {"special", true}});
    tokens.push_back({{"id", 257}, {"content", "<think>"}, {"special", true}});
    tokens.push_back({{"id", 258}, {"content", "</think>"}, {"special", true}});
    tokens.push_back({{"id", 259}, {"content", "<eos>"}, {"special", true}});
    for (auto& token : tokens) {
        for (const auto field : {"single_word", "lstrip", "rstrip", "normalized"}) {
            token[field] = false;
        }
    }
    return {{"normalizer", {{"type", "NFC"}}},
            {"pre_tokenizer", {{"type", "Sequence"}, {"pretokenizers", splits}}},
            {"decoder", {{"type", "ByteLevel"}}},
            {"added_tokens", tokens},
            {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}}};
}
} // namespace

int main() {
    try {
        const std::string json = fixture().dump();
        frontend::Tokenizer tokenizer(
            {json, "{\"added_tokens_decoder\":{}}", "{\"eos_token_id\":259}"});
        require(tokenizer.deepseek_pipeline() && tokenizer.has_exact_token_domain(260),
                "exact DeepSeek token domain");
        const std::string words = "Hello, ciao! 1234 cafe\xCC\x81\n";
        const auto ids          = tokenizer.encode(words);
        require(tokenizer.decode(ids) == text::unicode_internal::normalize_nfc(words),
                "NFC and byte-level round trip");
        const auto marker  = std::string(frontend::kCallsOpen);
        const auto special = tokenizer.encode(marker);
        require(special == std::vector<int>{256} && tokenizer.decoded_token(256).special,
                "qualified DSML added token");
        const std::array<text::ByteSpan, 1> literal{{{0, marker.size()}}};
        const auto ordinary = tokenizer.encode_with_boundaries(marker, {}, {}, literal).input_ids;
        require(ordinary.size() > 1 && tokenizer.decode(ordinary) == marker,
                "literal DSML origin is preserved");
        for (const auto token : ordinary) {
            require(!tokenizer.is_special_token(token),
                    "literal text cannot acquire control provenance");
        }
        require(tokenizer.default_stop_token_ids() == std::vector<int>{259},
                "model stop token resource");
        auto invalid                                                     = fixture();
        invalid["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = "different";
        bool rejected                                                    = false;
        try {
            frontend::Tokenizer unsupported({invalid.dump(), "{}", "{\"eos_token_id\":259}"});
        } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "unimplemented tokenizer transformations must be refused");
        std::cout << "DeepSeek tokenizer CPU fixture passed; no model or CUDA initialization\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
