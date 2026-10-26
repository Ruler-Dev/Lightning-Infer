#include "models/deepseek_v41/program.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <sstream>
#include <type_traits>

using namespace infernix;
using namespace infernix::models::deepseek_v41;

static_assert(!std::is_copy_constructible_v<Model>);
static_assert(!std::is_move_constructible_v<Model>);

int main(int argc, char** argv) {
    if (argc < 3) { return 77; }
    try {
        const auto* ordinal = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        DeviceContext device(ordinal ? std::stoi(ordinal) : 0);
        std::array<DeviceContext*, 1> devices{&device};
        const std::array<std::uint32_t, 1> ends{40};
        const auto started = std::chrono::steady_clock::now();
        Model model(argv[1], devices, ends);
        std::printf(
            "model_loaded device=%d bytes=%llu seconds=%.3f\n", device.device,
            static_cast<unsigned long long>(model.stats().device_capacity_bytes),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        std::fflush(stdout);
        std::vector<std::int32_t> prompt;
        std::stringstream input(argv[2]);
        std::string word;
        while (std::getline(input, word, ',')) { prompt.push_back(std::stoi(word)); }
        const int generated = argc >= 4 ? std::stoi(argv[3]) : 1;
        if (generated < 1 || generated > 64 || prompt.empty()) {
            throw std::invalid_argument("invalid prompt/generation extent");
        }
        std::vector<std::uint64_t> hashes;
        bool replaying           = false;
        std::size_t replay_index = 0;
        Program program(
            model, device, static_cast<std::uint32_t>(prompt.size() + generated),
            [&](const LayerTrace& trace) {
                std::uint64_t hash = 14695981039346656037ULL;
                double squares     = 0;
                for (const auto value : trace.residual) {
                    hash ^= std::bit_cast<std::uint32_t>(value);
                    hash *= 1099511628211ULL;
                    squares += double(value) * value;
                }
                if (replaying) {
                    if (replay_index >= hashes.size() || hashes[replay_index++] != hash) {
                        throw std::runtime_error("layer trace differs after reset/chunk replay");
                    }
                } else {
                    hashes.push_back(hash);
                }
                std::printf("position=%u segment=%u layer=%u hash=%016llx rms=%.9g\n",
                            trace.position, trace.segment, trace.layer,
                            static_cast<unsigned long long>(hash),
                            std::sqrt(squares / trace.residual.size()));
                std::fflush(stdout);
            });
        std::vector<float> logits;
        double negative_log_likelihood = 0;
        for (std::size_t index = 0; index < prompt.size(); ++index) {
            if (index > 0) {
                const double maximum = *std::max_element(logits.begin(), logits.end());
                double denominator   = 0;
                for (const auto logit : logits) {
                    denominator += std::exp(double(logit) - maximum);
                }
                const double loss = maximum + std::log(denominator) - logits.at(prompt[index]);
                negative_log_likelihood += loss;
                std::printf("prompt_target position=%zu id=%d nll=%.9g probability=%.9g\n", index,
                            prompt[index], loss, std::exp(-loss));
            }
            logits = program.step(prompt[index]);
        }
        if (prompt.size() > 1) {
            std::printf("prompt_perplexity=%.9g scored_tokens=%zu nll=%.9g\n",
                        std::exp(negative_log_likelihood / (prompt.size() - 1)), prompt.size() - 1,
                        negative_log_likelihood);
        }
        const auto prompt_logits = logits;
        const auto tokenizer     = artifact::Json::parse(model.tokenizer());
        std::map<int, std::string> spellings;
        for (const auto& [spelling, id] : tokenizer.at("model").at("vocab").items()) {
            spellings.emplace(id.get<int>(), spelling);
        }
        for (const auto& added : tokenizer.at("added_tokens")) {
            spellings[added.at("id").get<int>()] = added.at("content").get<std::string>();
        }
        std::vector<int> greedy_ids;
        for (int index = 0; index < generated; ++index) {
            std::vector<int> order(logits.size());
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(
                order.begin(), order.begin() + 10, order.end(), [&](int left, int right) {
                    return logits[left] == logits[right] ? left < right
                                                         : logits[left] > logits[right];
                });
            for (int rank = 0; rank < 10; ++rank) {
                const int id = order[rank];
                std::printf("generation=%d rank=%d id=%d logit=%.9g spelling=%s\n", index, rank, id,
                            logits[id],
                            artifact::Json(spellings.at(id)).dump(-1, ' ', true).c_str());
            }
            greedy_ids.push_back(order[0]);
            std::fflush(stdout);
            if (order[0] == 1 || index + 1 == generated) { break; }
            logits = program.step(order[0]);
        }
        std::printf("greedy_ids=%s\n", artifact::Json(greedy_ids).dump().c_str());
        if (argc >= 5 && std::string_view(argv[4]) == "--replay") {
            program.reset();
            replaying = true;
            std::vector<float> repeated;
            for (std::size_t first = 0; first < prompt.size();) {
                const auto chunk = std::min<std::size_t>(first % 3 + 1, prompt.size() - first);
                repeated =
                    program.prefill(std::span<const std::int32_t>(prompt).subspan(first, chunk));
                first += chunk;
            }
            if (std::memcmp(repeated.data(), prompt_logits.data(), repeated.size() * 4) != 0 ||
                replay_index != prompt.size() * model.config().num_hidden_layers) {
                throw std::runtime_error(
                    "vocabulary logits or layer traces differ across chunk replay");
            }
            std::puts("reset_and_irregular_chunks=BIT_IDENTICAL");
        }
        std::printf(
            "full_forward=PASS vocab=%zu position=%u expert_read_bytes=%llu elapsed=%.3f\n",
            logits.size(), program.position(),
            static_cast<unsigned long long>(program.expert_read_bytes()),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "full_forward=FAIL %s\n", error.what());
        return 1;
    }
}
