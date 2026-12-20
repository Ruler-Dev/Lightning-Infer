// Tekken tokenizer against the independent Python reference (tekken_reference.py).
//   infernix_mistral5_tekken_test <tekken_vocabulary.bin> <tekken_vectors.json>
// Exits 77 without the two files: they are derived from a model GGUF and are not in the repo.
#include "models/mistral5/frontend/tekken.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using infernix::models::mistral5::frontend::Tekken;

namespace {

std::string read_file(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error(std::string("cannot open ") + path); }
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

std::string unhex(const std::string& hex) {
    std::string out(hex.size() / 2, '\0');
    for (std::size_t index = 0; index < out.size(); ++index) {
        out[index] = static_cast<char>(std::stoi(hex.substr(2 * index, 2), nullptr, 16));
    }
    return out;
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 3) {
        std::cout << "SKIP: pass the vocabulary resource and the reference vectors\n";
        return 77;
    }
    const std::string vocabulary = read_file(argv[1]);
    const auto root              = nlohmann::json::parse(read_file(argv[2]));
    const Tekken tekken(vocabulary, root.at("special_count").get<int>());
    require(tekken.vocab_size() == root.at("vocab_size").get<std::size_t>(), "vocabulary size");

    require(tekken.special_id("<s>") == 1 && tekken.special_id("</s>") == 2, "BOS/EOS ids");
    require(tekken.special_id("[INST]") == 3 && tekken.special_id("[/INST]") == 4, "INST ids");
    require(tekken.special_id("[THINK]") == 34 && tekken.special_id("[/THINK]") == 35, "THINK ids");
    require(tekken.special_id("[TOOL_CALLS]") == 9 && tekken.special_id("[ARGS]") == 32, "tool ids");
    require(tekken.special_id("hello") == -1, "ordinary text is not a control token");

    std::size_t failures = 0, tokens = 0, cases = 0;
    for (const auto& vector : root.at("vectors")) {
        const std::string text = unhex(vector.at("text").get<std::string>());
        const auto want_cuts   = vector.at("cuts").get<std::vector<std::size_t>>();
        const auto want_ids    = vector.at("ids").get<std::vector<int>>();
        const auto cuts        = Tekken::split(text);
        const auto ids         = tekken.encode(text);
        bool special           = false;
        for (const int id : ids) { special = special || tekken.is_special(id); }
        const bool round_trip = tekken.decode(ids) == text;
        if (cuts != want_cuts || ids != want_ids || special || !round_trip) {
            if (++failures <= 12) {
                std::cerr << "MISMATCH text(hex)=" << vector.at("text").get<std::string>()
                          << (cuts != want_cuts ? " cuts" : "") << (ids != want_ids ? " ids" : "")
                          << (special ? " special" : "") << (round_trip ? "" : " round-trip")
                          << "\n  cuts:";
                for (const auto cut : cuts) { std::cerr << ' ' << cut; }
                std::cerr << "\n  want:";
                for (const auto cut : want_cuts) { std::cerr << ' ' << cut; }
                std::cerr << '\n';
            }
        }
        tokens += ids.size();
        ++cases;
    }
    if (failures != 0) {
        std::cerr << "FAIL: " << failures << " of " << cases << " texts differ\n";
        return 1;
    }
    std::cout << "PASS: Tekken split, ids and round trip on " << cases << " texts, " << tokens
              << " tokens\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
