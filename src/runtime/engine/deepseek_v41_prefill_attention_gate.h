#pragma once

#include "models/deepseek_v41/program.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <bit>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace infernix::runtime {

inline void qualify_deepseek_prefill_attention(models::deepseek_v41::Program& program,
                                               const std::filesystem::path& fixture,
                                               std::uint32_t capacity, std::uint32_t vocabulary,
                                               bool original_fp32, bool original_batch) {
    if (std::filesystem::file_size(fixture) > (4ULL << 20)) {
        throw std::invalid_argument("DeepSeek prefill gate fixture exceeds 4 MiB");
    }
    std::ifstream file(fixture);
    const auto input = nlohmann::json::parse(file);
    const auto ids = (input.is_array() ? input : input.at("ids"))
                         .get<std::vector<std::int32_t>>();
    if (ids.size() < 129 || ids.size() + 6 > capacity) {
        throw std::invalid_argument("DeepSeek prefill gate requires ring wrap and decode capacity");
    }
    for (const auto id : ids) {
        if (id < 0 || id >= static_cast<std::int32_t>(vocabulary)) {
            throw std::invalid_argument("DeepSeek prefill gate token outside vocabulary");
        }
    }
    const auto report = [](const nlohmann::json& record) {
        std::fprintf(stderr, "deepseek_prefill_attention_gate %s\n", record.dump().c_str());
        std::fflush(stderr);
    };
    const auto compare = [&](const std::vector<float>& expected, const std::vector<float>& actual,
                             bool fp32, std::uint32_t variant, std::size_t position) {
        if (expected.size() != actual.size() || actual.size() != vocabulary) {
            throw std::runtime_error("DeepSeek prefill gate vocabulary shape differs");
        }
        for (std::size_t index = 0; index < expected.size(); ++index) {
            if (std::bit_cast<std::uint32_t>(expected[index]) !=
                std::bit_cast<std::uint32_t>(actual[index])) {
                report({{"phase", "mismatch"}, {"fp32", fp32}, {"variant", variant},
                        {"position", position}, {"logit", index},
                        {"expected", expected[index]}, {"actual", actual[index]}});
                throw std::runtime_error("DeepSeek batch prefill is not bit-identical to step");
            }
        }
    };
    for (const bool fp32 : {false, true}) {
        program.reset();
        program.set_attention_fp32(fp32);
        program.set_attention_prefill_batch(false);
        std::vector<float> logits;
        for (const auto id : ids) { logits = program.step(id); }
        std::array<std::vector<float>, 7> expected;
        expected[0] = logits;
        for (std::size_t index = 0; index < 6; ++index) {
            expected[index + 1] = program.step(ids[index]);
        }
        report({{"phase", "step_reference"}, {"fp32", fp32}, {"tokens", ids.size()}});
        for (std::uint32_t variant = 0; variant < 2; ++variant) {
            program.reset();
            program.set_attention_prefill_batch(true);
            const auto started = std::chrono::steady_clock::now();
            std::size_t begin = 0;
            while (begin < ids.size()) {
                const auto remaining = ids.size() - begin;
                const auto count = variant ? std::min<std::size_t>(
                    remaining, begin ? (begin % 2 ? 3 : 129) : 127) : remaining;
                logits = program.prefill(std::span<const std::int32_t>(ids).subspan(begin, count));
                begin += count;
            }
            const auto seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
            compare(expected[0], logits, fp32, variant, ids.size() - 1);
            for (std::size_t index = 0; index < 6; ++index) {
                compare(expected[index + 1], program.step(ids[index]), fp32, variant,
                        ids.size() + index);
            }
            report({{"phase", "pass"}, {"fp32", fp32}, {"variant", variant},
                    {"tokens", ids.size()}, {"prefill_seconds", seconds},
                    {"full_vocab_records", expected.size()}, {"bit_identical", true}});
        }
    }
    program.reset();
    program.set_attention_fp32(original_fp32);
    program.set_attention_prefill_batch(original_batch);
    report({{"phase", "complete"}, {"bit_identical", true}});
}

}
