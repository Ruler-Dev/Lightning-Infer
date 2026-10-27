#pragma once

#include "models/deepseek_v41/program.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::runtime {

inline void check_deepseek_archived_logits(models::deepseek_v41::Program& program,
                                           const std::filesystem::path& reference,
                                           std::span<const std::int32_t> tokens,
                                           std::uint32_t vocabulary) {
    const auto expected_bytes = tokens.size() * (8ULL + std::uint64_t(vocabulary) * 4);
    if (tokens.empty() || std::filesystem::file_size(reference) != expected_bytes) {
        throw std::invalid_argument("archived DeepSeek logit extent mismatch");
    }
    std::ifstream input(reference, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot open archived DeepSeek logits"); }
    std::vector<float> expected(vocabulary);
    for (std::size_t position = 0; position < tokens.size(); ++position) {
        std::array<std::uint32_t, 2> header{};
        input.read(reinterpret_cast<char*>(header.data()), sizeof(header));
        input.read(reinterpret_cast<char*>(expected.data()), expected.size() * sizeof(float));
        if (!input || header[0] != position || header[1] != vocabulary) {
            throw std::runtime_error("invalid archived DeepSeek logit record");
        }
        const auto actual = program.step(tokens[position]);
        if (actual.size() != expected.size() ||
            std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) != 0) {
            throw std::runtime_error("archived DeepSeek logits differ at position " +
                                     std::to_string(position));
        }
        std::fprintf(stderr, "deepseek_archived_gate position=%zu bitwise=PASS width=%u\n",
                     position, vocabulary);
        std::fflush(stderr);
    }
    program.reset();
}

}
