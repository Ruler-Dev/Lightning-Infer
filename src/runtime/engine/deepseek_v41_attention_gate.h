#pragma once

#include "artifact/reader.h"
#include "models/deepseek_v41/program.h"
#include "runtime/engine/deepseek_v41_attention_metrics.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::runtime {

inline void qualify_deepseek_attention(models::deepseek_v41::Program& program,
                                       const std::filesystem::path& path,
                                       std::uint32_t capacity, std::uint32_t vocabulary,
                                       bool original_fp32, bool diagnostic_continue = false) {
    using Json = artifact::Json;
    using State = models::deepseek_v41::ProgramState;
    bool all_passed = true;
    if (std::filesystem::file_size(path) > (4ULL << 20)) {
        throw std::invalid_argument("attention gate fixture exceeds 4 MiB");
    }
    std::ifstream input(path, std::ios::binary);
    const auto fixture = Json::parse(input);
    if (fixture.at("kind") != "deepseek-attention-relative-v1") {
        throw std::invalid_argument("attention gate fixture kind mismatch");
    }
    const auto& teachers = fixture.at("teacher_forced");
    const auto& prompts = fixture.at("greedy_prompts");
    if (!teachers.is_array() || !prompts.is_array() || (teachers.empty() && prompts.empty())) {
        throw std::invalid_argument("attention gate requires nonempty case coverage");
    }
    const auto tokens_for = [&](const Json& item, std::uint32_t extra) {
        const auto& values = item.at("ids");
        if (!values.is_array() || values.empty() || values.size() + extra > capacity) {
            throw std::invalid_argument("attention gate token extent exceeds context");
        }
        std::vector<std::int32_t> result;
        for (const auto& value : values) {
            if (!value.is_number_integer() || value < 0 || value >= vocabulary) {
                throw std::invalid_argument("attention gate token outside vocabulary");
            }
            result.push_back(value.get<std::int32_t>());
        }
        return result;
    };
    for (const auto& item : teachers) { (void)tokens_for(item, 0); }
    for (const auto& item : prompts) {
        if (item.at("generate") != 256) {
            throw std::invalid_argument("attention greedy gate requires 256 tokens");
        }
        (void)tokens_for(item, 256);
    }
    const auto emit = [](const Json& event) {
        const auto text = event.dump();
        std::fprintf(stderr, "deepseek_attention_gate %s\n", text.c_str());
        std::fflush(stderr);
    };
    emit({{"event", "begin"}, {"teacher_cases", teachers.size()},
          {"greedy_cases", prompts.size()}, {"max_abs_limit", 0.05}, {"kl_limit", 1e-5},
          {"ppl_relative_limit", 0.001}, {"reference", "native_fp64"}});
    std::uint64_t evaluated_steps = 0;
    const auto step = [&](std::int32_t token) {
        const auto before = program.expert_read_bytes();
        auto logits = program.step(token);
        const auto bytes = program.expert_read_bytes() - before;
        ++evaluated_steps;
        if (bytes || evaluated_steps % 32 == 0) {
            emit({{"event", "io"}, {"steps", evaluated_steps}, {"source_bytes", bytes}});
        }
        if (bytes > (64ULL << 20)) {
            throw std::runtime_error("attention gate spill exceeds 64 MiB/computed position");
        }
        return logits;
    };
    const auto restore = [&](bool fp32, const State& state) {
        program.reset();
        program.set_attention_fp32(fp32);
        if (state) { program.restore_state(state); }
    };
    for (const auto& item : teachers) {
        const auto ids = tokens_for(item, 0);
        const auto name = item.at("name").get<std::string>();
        const bool perplexity = item.value("perplexity", false);
        if (perplexity && ids.size() < 2) {
            throw std::invalid_argument("perplexity gate requires at least two tokens");
        }
        AttentionLogitMetrics metrics;
        State reference_state, candidate_state;
        double reference_nll = 0, candidate_nll = 0;
        double reference_seconds = 0, candidate_seconds = 0;
        for (std::size_t begin = 0; begin < ids.size(); begin += 8) {
            const auto end = std::min(begin + 8, ids.size());
            std::vector<std::vector<float>> expected;
            restore(false, reference_state);
            auto started = std::chrono::steady_clock::now();
            for (auto position = begin; position < end; ++position) {
                expected.push_back(step(ids[position]));
                if (perplexity && position + 1 < ids.size()) {
                    reference_nll += attention_negative_log_likelihood(expected.back(),
                                                                        ids[position + 1]);
                }
            }
            reference_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
            reference_state = {};
            if (end < ids.size()) { reference_state = program.save_state(); }
            restore(true, candidate_state);
            started = std::chrono::steady_clock::now();
            for (auto position = begin; position < end; ++position) {
                const auto actual = step(ids[position]);
                observe_attention_logits(metrics, expected[position - begin], actual);
                if (perplexity && position + 1 < ids.size()) {
                    candidate_nll += attention_negative_log_likelihood(actual, ids[position + 1]);
                }
            }
            candidate_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
            candidate_state = {};
            if (end < ids.size()) { candidate_state = program.save_state(); }
            if (end % 64 == 0) {
                Json event{{"event", "teacher_progress"}, {"name", name}, {"positions", end},
                           {"max_abs", metrics.max_abs}, {"max_kl", metrics.max_kl},
                           {"greedy_mismatches", metrics.greedy_mismatches}};
                if (perplexity) {
                    const auto scored = std::min(end, ids.size() - 1);
                    event["partial"] = true;
                    event["scored_tokens"] = scored;
                    event["fp64_ppl_so_far"] = std::exp(reference_nll / scored);
                    event["fp32_ppl_so_far"] = std::exp(candidate_nll / scored);
                }
                emit(event);
            }
        }
        const auto scored = ids.size() - 1;
        const auto relative_ppl = perplexity && scored
            ? std::expm1((candidate_nll - reference_nll) / scored) : 0;
        const bool passed = attention_logits_pass(metrics) &&
                            (!perplexity || (scored && std::abs(relative_ppl) <= 0.001));
        all_passed = all_passed && passed;
        Json event{{"event", "teacher_result"}, {"name", name}, {"positions", ids.size()},
                   {"diagnostic_only", diagnostic_continue},
                   {"pass", passed}, {"max_abs", metrics.max_abs}, {"max_kl", metrics.max_kl},
                   {"min_rank1_margin", metrics.min_margin},
                   {"greedy_mismatches", metrics.greedy_mismatches},
                   {"fp64_seconds", reference_seconds}, {"fp32_seconds", candidate_seconds}};
        if (perplexity) {
            event["scored_tokens"] = scored;
            event["fp64_ppl"] = std::exp(reference_nll / scored);
            event["fp32_ppl"] = std::exp(candidate_nll / scored);
            event["ppl_relative_delta"] = relative_ppl;
        }
        emit(event);
        if (!passed && !diagnostic_continue) {
            throw std::runtime_error("relative attention teacher gate failed: " + name);
        }
    }
    for (const auto& item : prompts) {
        const auto ids = tokens_for(item, 256);
        const auto name = item.at("name").get<std::string>();
        std::vector<std::int32_t> expected, actual;
        double prefill_seconds[2]{}, decode_seconds[2]{};
        double attention_ms[2]{};
        State prefix[2];
        std::vector<float> next_logits[2];
        AttentionLogitMetrics metrics;
        for (int profile = 0; profile < 2; ++profile) {
            restore(profile != 0, {});
            const auto started = std::chrono::steady_clock::now();
            const auto read_before = program.expert_read_bytes();
            next_logits[profile] = program.prefill(ids);
            const auto source_bytes = program.expert_read_bytes() - read_before;
            prefill_seconds[profile] = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
            prefix[profile] = program.save_state();
            emit({{"event", "greedy_prefill"}, {"name", name}, {"fp32", profile != 0},
                  {"positions", ids.size()}, {"source_bytes", source_bytes},
                  {"seconds", prefill_seconds[profile]}});
        }
        for (int begin = 0; begin < 256; begin += 8) {
            std::vector<std::vector<float>> reference_logits;
            for (int profile = 0; profile < 2; ++profile) {
                restore(profile != 0, prefix[profile]);
                auto logits = std::move(next_logits[profile]);
                auto& generated = profile ? actual : expected;
                const auto before = program.stats();
                const auto started = std::chrono::steady_clock::now();
                for (int position = begin; position < begin + 8; ++position) {
                    if (logits.size() != vocabulary ||
                        !std::all_of(logits.begin(), logits.end(), [](float value) {
                            return std::isfinite(value);
                        })) {
                        throw std::runtime_error("attention greedy gate received invalid logits");
                    }
                    if (profile == 0) {
                        reference_logits.push_back(logits);
                    } else {
                        observe_attention_logits(metrics, reference_logits[position - begin], logits);
                    }
                    const auto selected = static_cast<std::int32_t>(
                        std::max_element(logits.begin(), logits.end()) - logits.begin());
                    generated.push_back(selected);
                    if (position != 255) { logits = step(selected); }
                }
                decode_seconds[profile] += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - started).count();
                attention_ms[profile] +=
                    (program.stats().attention_seconds - before.attention_seconds) * 1000 / 255;
                next_logits[profile] = std::move(logits);
                prefix[profile] = {};
                if (begin < 248) { prefix[profile] = program.save_state(); }
            }
            if ((begin + 8) % 64 == 0) {
                emit({{"event", "greedy_progress"}, {"name", name}, {"tokens", begin + 8},
                      {"max_abs", metrics.max_abs}, {"max_kl", metrics.max_kl},
                      {"greedy_mismatches", metrics.greedy_mismatches}});
            }
        }
        const bool passed = expected == actual && attention_logits_pass(metrics);
        all_passed = all_passed && passed;
        emit({{"event", "greedy_result"}, {"name", name}, {"prompt_tokens", ids.size()},
              {"generated_tokens", 256}, {"pass", passed}, {"max_abs", metrics.max_abs},
              {"max_kl", metrics.max_kl}, {"min_rank1_margin", metrics.min_margin},
              {"greedy_mismatches", metrics.greedy_mismatches}, {"fp64_ids", expected},
              {"fp32_ids", actual}, {"fp64_prefill_seconds", prefill_seconds[0]},
              {"fp32_prefill_seconds", prefill_seconds[1]},
              {"fp64_decode_seconds", decode_seconds[0]},
              {"fp32_decode_seconds", decode_seconds[1]},
              {"fp64_attention_ms_per_token", attention_ms[0]},
              {"fp32_attention_ms_per_token", attention_ms[1]}});
        if (!passed && !diagnostic_continue) {
            throw std::runtime_error("relative attention greedy gate failed: " + name);
        }
    }
    program.reset();
    program.set_attention_fp32(original_fp32);
    emit({{"event", all_passed ? "stage_pass" : "stage_failed"}, {"pass", all_passed},
          {"diagnostic_only", diagnostic_continue}, {"teacher_cases", teachers.size()},
          {"greedy_cases", prompts.size()}, {"evaluated_steps", evaluated_steps},
          {"full_coverage_not_implied", true}});
}

}
