#include "runtime/engine/deepseek_v41_options.h"
#include "runtime/engine/deepseek_v41_score.h"
#include "runtime/engine/deepseek_v41_sampling.h"
#include "runtime/engine/deepseek_v41_native_options.h"
#include "runtime/engine/deepseek_v41_runtime_types.h"
#include <map>
#include <type_traits>
#include "models/registry.h"
#include "models/deepseek_v41/attention_op_profile.h"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

using namespace infernix;
namespace runtime = infernix::runtime;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Action>
void rejects(Action action) {
    try {
        action();
    } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid adapter request accepted");
}

struct NativeOracle {
    std::vector<TokenId> consumed;
    std::uint32_t resets = 0;

    void reset() {
        consumed.clear();
        ++resets;
    }

    std::vector<float> step(TokenId token) {
        consumed.push_back(token);
        const float center = static_cast<float>(consumed.size());
        return {center, 0, -center, 0};
    }

    std::vector<float> prefill(std::span<const TokenId> tokens) {
        std::vector<float> result;
        for (const auto token : tokens) { result = step(token); }
        return result;
    }
};

void score_alignment() {
    const std::vector<TokenId> tokens{3, 2, 1, 0};
    ScoreOptions options;
    options.top_k                   = 3;
    options.candidates_per_position = 2;
    options.candidates              = {0, 3, 2, 2};
    NativeOracle native;
    const auto result = runtime::score_deepseek_v41_sequence(native, tokens, 4, 4, 2, options);
    require(native.consumed == std::vector<TokenId>({3, 2, 1}),
            "target leaked into its predictors");
    require(native.resets == 1 && result.logprobs.size() == 2, "score reset/count");
    require(result.top_ids == std::vector<TokenId>({0, 1, 3, 0, 1, 3}),
            "top-k ties must use token ID");
    for (std::size_t row = 0; row < 2; ++row) {
        const double center = static_cast<double>(row + 2);
        const std::array<double, 4> probabilities{std::exp(center), 1, std::exp(-center), 1};
        const double partition =
            probabilities[0] + probabilities[1] + probabilities[2] + probabilities[3];
        const auto expected = std::log(probabilities[tokens[row + 2]] / partition);
        require(std::abs(result.logprobs[row] - expected) < 1e-6, "independent causal probability");
        for (std::size_t column = 0; column < 2; ++column) {
            const auto candidate            = options.candidates[row * 2 + column];
            const double candidate_expected = std::log(probabilities[candidate] / partition);
            require(std::abs(result.candidate_logprobs[row * 2 + column] - candidate_expected) <
                        1e-6,
                    "position-major candidates");
        }
    }
    const auto repeated = runtime::score_deepseek_v41_sequence(native, tokens, 4, 4, 2, options);
    require(native.resets == 2 && result.logprobs == repeated.logprobs,
            "score windows must reset state");
    options.candidates[0] = 4;
    rejects([&] { (void)runtime::score_deepseek_v41_sequence(native, tokens, 4, 4, 2, options); });
    require(native.resets == 2, "invalid request must not advance or reset Program");
    rejects([&] {
        (void)runtime::score_deepseek_v41_sequence(native, tokens, 4, 4, 0, ScoreOptions{});
    });
    rejects([&] {
        (void)runtime::score_deepseek_v41_sequence(native, tokens, 3, 4, 1, ScoreOptions{});
    });
    const auto all = runtime::score_deepseek_v41_sequence(native, tokens, 4, 4, 1, ScoreOptions{});
    require(all.logprobs.size() == 3 && native.consumed.size() == 3, "first target one alignment");
    const auto last = runtime::score_deepseek_v41_sequence(native, tokens, 4, 4, 3, ScoreOptions{});
    require(last.logprobs.size() == 1 && native.consumed.size() == 3, "last target alignment");
}

void score_boundaries() {
    ScoreResult result;
    const std::array<float, 4> logits{10000, -10000, 10000, 0};
    runtime::append_deepseek_v41_scores(logits, 0, 4, {}, result);
    require(result.top_ids == std::vector<TokenId>({0, 2, 3, 1}), "large logits order");
    require(std::abs(result.logprobs.front() + std::log(2.0)) < 1e-6, "stable logsumexp");
    const auto count = result.logprobs.size();
    rejects([&] { runtime::append_deepseek_v41_scores(logits, -1, 1, {}, result); });
    rejects([&] { runtime::append_deepseek_v41_scores(logits, 0, 5, {}, result); });
    const std::array<float, 2> nan{0, std::numeric_limits<float>::quiet_NaN()};
    rejects([&] { runtime::append_deepseek_v41_scores(nan, 0, 0, {}, result); });
    const std::array<float, 2> infinity{0, std::numeric_limits<float>::infinity()};
    rejects([&] { runtime::append_deepseek_v41_scores(infinity, 0, 0, {}, result); });
    require(result.logprobs.size() == count, "invalid score rows must not publish");
}

void options_and_dispatch() {
    namespace models = infernix::models;
    require(models::resolve_architecture("DeepseekV41ForCausalLM", "deepseek_v41") ==
                models::Architecture::DeepSeekV41,
            "DeepSeek pair");
    require(models::resolve_architecture("Qwen4ExpForCausalLM", "qwen4_exp_text") ==
                models::Architecture::Qwen4Exp,
            "Qwen pair");
    rejects([] { (void)models::resolve_architecture("DeepseekV41ForCausalLM", "qwen4_exp_text"); });
    EngineOptions options;
    options.artifact_path = "synthetic.infernix";
    runtime::validate_deepseek_v41_options(options);
    const auto generation = runtime::normalize_deepseek_v41_options(options);
    require(generation.max_pending_requests == options.max_pending_requests &&
                generation.context_cache.enabled,
            "generation uses common bounded FIFO and Host prefix cache");
    options.purpose       = EnginePurpose::CausalScoring;
    const auto normalized = runtime::normalize_deepseek_v41_options(options);
    require(normalized.devices == std::vector<int>{0} && !normalized.context_cache.enabled &&
                !normalized.use_cuda_graph && normalized.max_concurrency == 1,
            "scoring must not advertise generation resources");
    options.devices = {0, 1};
    rejects([&] { runtime::validate_deepseek_v41_options(options); });
    options.layer_split = 20;
    runtime::validate_deepseek_v41_options(options);
    options.devices = {0, 0};
    rejects([&] { runtime::validate_deepseek_v41_options(options); });
    options.devices          = {0, 1};
    options.layer_split_auto = true;
    rejects([&] { runtime::validate_deepseek_v41_options(options); });
    options.layer_split_auto = false;
    options.max_concurrency  = 2;
    rejects([&] { runtime::validate_deepseek_v41_options(options); });
    options.max_concurrency = 1;
    options.kv_cache        = KvCacheStorage::Int8Group64;
    rejects([&] { runtime::validate_deepseek_v41_options(options); });
}

void sampling_and_contract() {
    const std::array<float, 4> logits{2, 2, 1, -1};
    std::array<std::uint32_t, 4> frequencies{};
    ResolvedSamplingParameters sampling;
    std::mt19937_64 random(42);
    require(runtime::sample_deepseek_logits(logits, sampling, frequencies, random) == 0,
            "greedy ties use ascending IDs");
    frequencies[0]             = 3;
    sampling.frequency_penalty = 1;
    require(runtime::sample_deepseek_logits(logits, sampling, frequencies, random) == 1,
            "history penalties applied before greedy");
    sampling.temperature = 1;
    sampling.top_k       = 1;
    for (int draw = 0; draw < 10; ++draw) {
        require(runtime::sample_deepseek_logits(logits, sampling, frequencies, random) == 1,
                "top-k singleton support");
    }
    sampling.top_k = 0;
    sampling.min_p = 1;
    require(runtime::sample_deepseek_logits(logits, sampling, frequencies, random) == 1,
            "min-p maximum support");
    sampling.min_p = 0;
    sampling.top_p = 0.01F;
    require(runtime::sample_deepseek_logits(logits, sampling, frequencies, random) == 1,
            "top-p retains one token");
    sampling.top_p = 0;
    rejects([&] { runtime::validate_deepseek_sampling(sampling); });
    sampling.top_p = 1;
    const std::array<float, 4> invalid{0, 1, std::numeric_limits<float>::quiet_NaN(), 2};
    rejects([&] { (void)runtime::sample_deepseek_logits(invalid, sampling, frequencies, random); });
    // Reference the pre-publication histogram rebuilt from the accepted prefix.
    const std::array<TokenId, 5> prefix{1, 1, 0, 3, 1};
    const std::vector<std::uint32_t> committed{50000, 0, 2, 0};
    auto live = committed;
    auto reference_random = random;
    sampling.presence_penalty = 0.25F;
    sampling.frequency_penalty = 0.5F;
    for (const auto temperature : {0.0F, 0.8F}) {
        sampling.temperature = temperature;
        for (std::size_t n = 0; n <= prefix.size(); ++n) {
            const auto accepted = std::span(prefix).first(n);
            auto expected = committed;
            for (const auto id : accepted) { ++expected.at(id); }
            const auto token = runtime::sample_deepseek_logits(
                logits, sampling, expected, reference_random);
            require(runtime::sample_deepseek_prefix(logits, sampling, live, accepted, random) ==
                        token && random == reference_random && live == committed,
                    "prefix must preserve selection, RNG and committed frequencies");
        }
    }
    const std::array<TokenId, 3> bad_prefix{1, 1, -1};
    rejects([&] { (void)runtime::sample_deepseek_prefix(logits, sampling, live, bad_prefix, random); });
    require(live == committed, "partial prefix rollback");
    rejects([&] { (void)runtime::sample_deepseek_prefix(invalid, sampling, live, prefix, random); });
    require(live == committed && random == reference_random, "failed selection rollback");

    namespace contract = runtime::deepseek_v41_contract;
    static_assert(!std::is_copy_constructible_v<contract::PendingBatch>);
    contract::PendingBatch source;
    source.owner_       = &random;
    source.row_count_   = 1;
    source.transaction_ = 4;
    contract::PendingBatch moved(std::move(source));
    require(moved.row_count() == 1 && source.row_count() == 0 && !source.owner_,
            "pending ownership moves exactly once");
    contract::RequestBasePlan plan;
    plan.tokens = {1, 2, 3};
    require(plan.prefix_shortlist_key(2) == plan.prefix_shortlist_key(2) &&
                !plan.prefix_shortlist_key(4),
            "bounded prefix key");
    EngineOptions engine;
    engine.devices          = {0, 1};
    engine.expert_ram_bytes = 1024;
    std::map<std::string, std::string> environment{{"INFERNIX_DEEPSEEK_EXPERT_VRAM_BYTES", "4096"},
                                                   {"INFERNIX_DEEPSEEK_CPU_WORKERS", "6"},
                                                   {"INFERNIX_DEEPSEEK_CPU_FAST_BLOCKS", "1"},
                                                   {"INFERNIX_DEEPSEEK_CPU_FAST_BLOCKS_0", "0"},
                                                   {"INFERNIX_DEEPSEEK_FAST_EXPERTS", "1"},
                                                   {"INFERNIX_DEEPSEEK_FAST_DENSE", "1"},
                                                   {"INFERNIX_DEEPSEEK_PROFILE_ATTENTION_OPS", "1"},
                                                   {"INFERNIX_DEEPSEEK_CPU_MISS_1", "upload"},
                                                   {"INFERNIX_DEEPSEEK_PROMOTION_BYTES", "64"}};
    const auto read = [&](std::string_view name) -> std::optional<std::string> {
        const auto found = environment.find(std::string(name));
        return found == environment.end() ? std::nullopt : std::optional(found->second);
    };
    const auto native = runtime::deepseek_v41_native_options(engine, read);
    require(native.experts.host_bytes == 1024 && !native.experts.host_auto &&
                native.experts.device_bytes == 4096 && !native.experts.device_auto,
            "native receives total Host budget and per-device VRAM cap");
    require(native.experts.host_reserve_bytes == (4ULL << 30),
            "DeepSeek defaults to its separate 4 GiB RAM reserve");
    require(!native.attention_fp32, "FP32 attention remains experimental");
    require(!native.attention_fp64_partitioned && native.gemv_v2_mode == 0,
            "partitioned FP64 and GEMV v2 remain disabled by default");
    environment["INFERNIX_DEEPSEEK_ATTENTION_FP64_PARTITIONED"] = "1";
    environment["INFERNIX_DEEPSEEK_GEMV_V2"]                    = "1";
    const auto kernels = runtime::deepseek_v41_native_options(engine, read);
    require(kernels.attention_fp64_partitioned && kernels.gemv_v2_mode == 1,
            "qualified kernel candidates can be selected independently of fast flags");
    require(
        runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_ATTENTION_FP64_PARTITIONED") &&
            runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_GEMV_V2") &&
            !runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_GEMV_V2_0"),
        "kernel candidates are process-request options without segment suffixes");
    environment["INFERNIX_DEEPSEEK_GEMV_V2"] = "2";
    require(runtime::deepseek_v41_native_options(engine, read).gemv_v2_mode == 2,
            "plain GEMV v2 mode is preserved");
    environment["INFERNIX_DEEPSEEK_GEMV_V2"] = "3";
    rejects([&] { (void)runtime::deepseek_v41_native_options(engine, read); });
    environment.erase("INFERNIX_DEEPSEEK_GEMV_V2");
    environment["INFERNIX_DEEPSEEK_ATTENTION_FP32"] = "1";
    rejects([&] { (void)runtime::deepseek_v41_native_options(engine, read); });
    environment.erase("INFERNIX_DEEPSEEK_ATTENTION_FP32");
    environment["INFERNIX_DEEPSEEK_ATTENTION_FP64_PARTITIONED"] = "2";
    rejects([&] { (void)runtime::deepseek_v41_native_options(engine, read); });
    environment.erase("INFERNIX_DEEPSEEK_ATTENTION_FP64_PARTITIONED");
    require(!native.attention_prefill_batch, "batched attention remains experimental");
    environment["INFERNIX_DEEPSEEK_ATTENTION_PREFILL_BATCH"] = "1";
    require(runtime::deepseek_v41_native_options(engine, read).attention_prefill_batch,
            "batched attention can be selected explicitly");
    environment["INFERNIX_DEEPSEEK_ATTENTION_PREFILL_BATCH"] = "2";
    rejects([&] { (void)runtime::deepseek_v41_native_options(engine, read); });
    environment.erase("INFERNIX_DEEPSEEK_ATTENTION_PREFILL_BATCH");
    environment["INFERNIX_DEEPSEEK_ATTENTION_FP32"] = "1";
    require(runtime::deepseek_v41_native_options(engine, read).attention_fp32,
            "explicit FP32 attention profile is configurable");
    environment.erase("INFERNIX_DEEPSEEK_ATTENTION_FP32");
    require(!native.experts.exclusive_tiers && !native.batch_borrowed_decode,
            "unqualified tier exchange and batching stay opt-in");
    environment["INFERNIX_DEEPSEEK_EXCLUSIVE_TIERS"] = "1";
    environment["INFERNIX_DEEPSEEK_BATCH_BORROWED_DECODE"] = "1";
    const auto experimental = runtime::deepseek_v41_native_options(engine, read);
    require(experimental.experts.exclusive_tiers && experimental.batch_borrowed_decode,
            "experimental exact tier exchange and batching are configurable");
    environment.erase("INFERNIX_DEEPSEEK_EXCLUSIVE_TIERS");
    environment.erase("INFERNIX_DEEPSEEK_BATCH_BORROWED_DECODE");
    require(native.host_runtime_bytes == (3ULL << 30),
            "working-set allowance is separate from the 4 GiB OS reserve");
    environment["INFERNIX_DEEPSEEK_HOST_RUNTIME_BYTES"] = "1024";
    require(runtime::deepseek_v41_native_options(engine, read).host_runtime_bytes == 1024,
            "runtime working-set allowance is configurable");
    environment.erase("INFERNIX_DEEPSEEK_HOST_RUNTIME_BYTES");
    environment["INFERNIX_DEEPSEEK_RAM_RESERVE_BYTES"] = std::to_string(8ULL << 30);
    require(runtime::deepseek_v41_native_options(engine, read).experts.host_reserve_bytes ==
                (8ULL << 30), "DeepSeek reserve is configurable without changing Qwen");
    environment["INFERNIX_DEEPSEEK_RAM_RESERVE_BYTES"] = std::to_string(3ULL << 30);
    rejects([&] { (void)runtime::deepseek_v41_native_options(engine, read); });
    environment.erase("INFERNIX_DEEPSEEK_RAM_RESERVE_BYTES");
    require(native.cpu_miss.workers == 6 && native.segment_cpu_miss.size() == 2 &&
                native.segment_cpu_miss[1].mode == models::deepseek_v41::CpuMissMode::upload,
            "global and segment CPU options");
    {
        // CPU_MISS=host per segment with the ggml bandwidth prior and the upload advantage.
        environment["INFERNIX_DEEPSEEK_CPU_MISS_1"]                  = "host";
        environment["INFERNIX_DEEPSEEK_CPU_GGML"]                    = "1";
        environment["INFERNIX_DEEPSEEK_CPU_WORKERS_1"]               = "11";
        environment["INFERNIX_DEEPSEEK_CPU_HOST_UPLOAD_ADVANTAGE_1"] = "3";
        const auto host = runtime::deepseek_v41_native_options(engine, read);
        const auto& segment = host.segment_cpu_miss.at(1);
        require(segment.mode == models::deepseek_v41::CpuMissMode::host && segment.ggml_kernel &&
                    segment.workers == 11 && segment.host_upload_advantage == 3 &&
                    segment.cpu_bytes_per_second ==
                        models::deepseek_v41::ggml_cpu_bytes_per_second_prior(11) &&
                    host.segment_cpu_miss.at(0).mode ==
                        models::deepseek_v41::CpuMissMode::automatic &&
                    host.segment_cpu_miss.at(0).host_upload_advantage == 2,
                "CPU_MISS=host takes the ggml prior and its own upload advantage");
        require(runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_CPU_HOST_UPLOAD_ADVANTAGE") &&
                    runtime::deepseek_v41_runtime_switchable(
                        "INFERNIX_DEEPSEEK_CPU_HOST_UPLOAD_ADVANTAGE_1"),
                "host upload advantage is a runtime CPU option");
        environment["INFERNIX_DEEPSEEK_CPU_HOST_UPLOAD_ADVANTAGE_1"] = "-1";
        rejects([&] { (void)runtime::deepseek_v41_native_options(engine, read); });
        environment.erase("INFERNIX_DEEPSEEK_CPU_HOST_UPLOAD_ADVANTAGE_1");
        // Host split upload per segment: a count 0..6 or auto (-1); default off.
        require(runtime::deepseek_v41_native_options(engine, read)
                        .segment_cpu_miss.at(1).host_split_upload == 0,
                "HOST_SPLIT_UPLOAD defaults to 0");
        environment["INFERNIX_DEEPSEEK_HOST_SPLIT_UPLOAD_1"] = "2";
        {
            const auto split = runtime::deepseek_v41_native_options(engine, read);
            require(split.segment_cpu_miss.at(1).host_split_upload == 2 &&
                        split.segment_cpu_miss.at(0).host_split_upload == 0,
                    "HOST_SPLIT_UPLOAD_1=2 parsed for segment 1 only");
        }
        environment["INFERNIX_DEEPSEEK_HOST_SPLIT_UPLOAD_1"] = "auto";
        require(runtime::deepseek_v41_native_options(engine, read)
                        .segment_cpu_miss.at(1).host_split_upload == -1,
                "HOST_SPLIT_UPLOAD_1=auto parsed");
        require(runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_HOST_SPLIT_UPLOAD_1"),
                "host split upload is a runtime CPU option");
        environment["INFERNIX_DEEPSEEK_HOST_SPLIT_UPLOAD_1"] = "7";
        rejects([&] { (void)runtime::deepseek_v41_native_options(engine, read); });
        environment["INFERNIX_DEEPSEEK_HOST_SPLIT_UPLOAD_1"] = "x";
        rejects([&] { (void)runtime::deepseek_v41_native_options(engine, read); });
        environment.erase("INFERNIX_DEEPSEEK_HOST_SPLIT_UPLOAD_1");
        environment["INFERNIX_DEEPSEEK_CPU_MISS_1"] = "upload";
        environment.erase("INFERNIX_DEEPSEEK_CPU_GGML");
        environment.erase("INFERNIX_DEEPSEEK_CPU_WORKERS_1");
        environment.erase("INFERNIX_DEEPSEEK_CPU_HOST_UPLOAD_ADVANTAGE_1");
    }
    require(native.profile && native.profile_attention_ops,
            "per-op GPU profiling enables the existing synchronization boundary");
    require(native.fast_experts && native.fast_dense && native.cpu_miss.fast_blocks &&
                !native.segment_cpu_miss[0].fast_blocks && native.segment_cpu_miss[1].fast_blocks,
            "measured exact fast paths are explicit and preserve segment overrides");
    environment["INFERNIX_DEEPSEEK_FAST_DENSE"] = "2";
    rejects([&] { (void)runtime::deepseek_v41_native_options(engine, read); });
    environment.erase("INFERNIX_DEEPSEEK_FAST_DENSE");
    require(!runtime::deepseek_v41_native_options(engine, read).fast_dense,
            "dense candidate remains disabled by default");
    environment["INFERNIX_DEEPSEEK_CPU_FAST_BLOCKS"] = "2";
    rejects([&] { (void)runtime::deepseek_v41_native_options(engine, read); });
    environment["INFERNIX_DEEPSEEK_CPU_FAST_BLOCKS"] = "1";
    require(!runtime::deepseek_v41_native_options(engine, read).experts.kv_tail_experts,
            "KV lending must be opt-in");
    environment["INFERNIX_DEEPSEEK_KV_TAIL_EXPERTS"]     = "1";
    environment["INFERNIX_DEEPSEEK_KV_TAIL_EXPERTS_0"]   = "0";
    environment["INFERNIX_DEEPSEEK_KV_TAIL_MAX_SLOTS_1"] = "23";
    environment["INFERNIX_DEEPSEEK_EXPERT_PIN_LIMIT_BYTES_0"] = "0";
    const auto lending = runtime::deepseek_v41_native_options(engine, read);
    require(lending.segment_experts.at(0).pin_limit_bytes == 0 &&
                lending.segment_experts.at(1).pin_limit_bytes == UINT64_MAX,
            "expert pin budget overrides must be local to the segment");
    environment.erase("INFERNIX_DEEPSEEK_EXPERT_PIN_LIMIT_BYTES_0");
    require(lending.segment_experts.size() == 2 && !lending.segment_experts[0].kv_tail_experts &&
                lending.segment_experts[1].kv_tail_experts &&
                lending.segment_experts[1].kv_tail_max_slots == 23,
            "KV lending must honor per-segment overrides");
    environment["INFERNIX_DEEPSEEK_KV_TAIL_MAX_SLOTS_1"] = "4294967296";
    rejects([&] { (void)runtime::deepseek_v41_native_options(engine, read); });
    environment.erase("INFERNIX_DEEPSEEK_KV_TAIL_EXPERTS");
    environment.erase("INFERNIX_DEEPSEEK_KV_TAIL_EXPERTS_0");
    environment.erase("INFERNIX_DEEPSEEK_KV_TAIL_MAX_SLOTS_1");
    environment["INFERNIX_DEEPSEEK_EXPERT_VRAM_BYTES_0"] = "512";
    const auto split = runtime::deepseek_v41_native_options(engine, read);
    require(split.segment_experts.size() == 2 && split.segment_experts[0].device_bytes == 512 &&
                split.segment_experts[0].host_bytes + split.segment_experts[1].host_bytes == 1024,
            "per-device VRAM overrides preserve a single total Host budget");
    engine.expert_ram_bytes.reset();
    const auto automatic = runtime::deepseek_v41_native_options(engine, read);
    require(automatic.segment_experts[0].host_auto && automatic.segment_experts[1].host_auto,
            "per-device VRAM overrides preserve global automatic Host budgeting");
    environment.erase("INFERNIX_DEEPSEEK_EXPERT_VRAM_BYTES");
    const auto automatic_vram = runtime::deepseek_v41_native_options(engine, read);
    require(!automatic_vram.segment_experts[0].device_auto &&
                automatic_vram.segment_experts[1].device_auto,
            "only unspecified GPU pools use automatic free-VRAM budgets");
    environment["INFERNIX_DEEPSEEK_EXPERT_RAM_BYTES_0"] = "128";
    const auto mixed = runtime::deepseek_v41_native_options(engine, read);
    require(!mixed.segment_experts[0].host_auto && mixed.segment_experts[0].host_bytes == 128 &&
                mixed.segment_experts[1].host_auto,
            "explicit segment Host budget overrides only that segment");
    environment["INFERNIX_DEEPSEEK_CPU_WORKERS"] = "12"; // cpu_miss_max_workers + 1
    rejects([&] { (void)runtime::deepseek_v41_native_options(engine, read); });
    environment.erase("INFERNIX_DEEPSEEK_CPU_WORKERS");
    environment["INFERNIX_DEEPSEEK_CPU_GFLOPS"] = "nan";
    rejects([&] { (void)runtime::deepseek_v41_native_options(engine, read); });
}

void dspark_verify_cpu_expert_options() {
    namespace native = models::deepseek_v41;
    require(native::ProgramToggles{}.verify_cpu_experts,
            "qualified verification CPU experts default on in ProgramToggles");
    EngineOptions engine;
    engine.devices = {0, 1};
    std::map<std::string, std::string> environment;
    const auto read = [&](std::string_view name) -> std::optional<std::string> {
        const auto found = environment.find(std::string(name));
        return found == environment.end() ? std::nullopt : std::optional(found->second);
    };
    const auto parse = [&] { return runtime::deepseek_v41_native_options(engine, read); };
    constexpr auto key = "INFERNIX_DEEPSEEK_DSPARK_VERIFY_CPU_EXPERTS";
    require(parse().toggles.verify_cpu_experts, "qualified verification CPU experts default on");
    environment["INFERNIX_DEEPSEEK_DECODE_PIPELINE"] = "1";
    require(parse().toggles.verify_cpu_experts,
            "decode pipeline preserves qualified verification CPU experts");
    for (const auto value : {"1", "0", "1", "0"}) {
        environment[key] = value;
        const auto options = parse();
        require(options.toggles.verify_cpu_experts == (std::string_view(value) == "1") &&
                    options.toggles.async_routing && options.toggles.cpu_lane_io &&
                    options.toggles.cpu_lane_overlap,
                "verification CPU experts toggle independently without disabling the pipeline");
    }
    for (const auto value : {"", "2", "-1", "+1", "00", "01", "true", "false", "1.0", " 1",
                             "1 ", "1x"}) {
        environment[key] = value;
        rejects([&] { (void)parse(); });
    }
    environment.erase(key);
    require(parse().toggles.verify_cpu_experts, "unsetting verification CPU experts restores on");
    require(runtime::deepseek_v41_runtime_switchable(key),
            "verification CPU experts can be reloaded between requests");
    require(!runtime::deepseek_v41_runtime_switchable(
                "INFERNIX_DEEPSEEK_DSPARK_VERIFY_CPU_EXPERTS_0"),
            "verification CPU experts is a global runtime switch");
    constexpr auto reuse_key = "INFERNIX_DEEPSEEK_CPU_BATCH_REUSE";
    require(!parse().toggles.cpu_batch_reuse, "CPU batch reuse defaults off");
    for (const auto value : {"1", "0", "1", "0"}) {
        environment[reuse_key] = value;
        require(parse().toggles.cpu_batch_reuse == (std::string_view(value) == "1") &&
                    parse().toggles.verify_cpu_experts,
                "CPU batch reuse does not disable canonical CPU verification");
    }
    for (const auto value : {"", "2", "-1", "+1", "00", "01", "true", "1.0", " 1", "1 "}) {
        environment[reuse_key] = value;
        rejects([&] { (void)parse(); });
    }
    environment.erase(reuse_key);
    require(!parse().toggles.cpu_batch_reuse &&
                runtime::deepseek_v41_runtime_switchable(reuse_key) &&
                !runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_CPU_BATCH_REUSE_0"),
            "CPU batch reuse is an off-by-default global runtime switch");
}

void attention_batch_fp64_options() {
    namespace native = models::deepseek_v41;
    require(!native::ProgramToggles{}.attention_batch_fp64,
            "batched partitioned FP64 defaults off in ProgramToggles");
    EngineOptions engine;
    engine.devices = {0, 1};
    std::map<std::string, std::string> environment;
    const auto read = [&](std::string_view name) -> std::optional<std::string> {
        const auto found = environment.find(std::string(name));
        return found == environment.end() ? std::nullopt : std::optional(found->second);
    };
    const auto parse = [&] { return runtime::deepseek_v41_native_options(engine, read); };
    const auto rejects_option = [&](std::string_view message) {
        try {
            (void)parse();
        } catch (const std::invalid_argument& error) {
            require(std::string_view(error.what()).find(message) != std::string_view::npos,
                    "attention batch rejection explains the invalid option");
            return;
        }
        throw std::runtime_error("invalid attention batch option accepted");
    };
    constexpr auto key = "INFERNIX_DEEPSEEK_ATTENTION_BATCH_FP64";
    require(!parse().toggles.attention_batch_fp64,
            "batched partitioned FP64 is disabled without an explicit flag");
    environment["INFERNIX_DEEPSEEK_DECODE_PIPELINE"] = "1";
    require(!parse().toggles.attention_batch_fp64,
            "decode pipeline does not implicitly enable batched attention");
    for (const bool enabled : {false, true}) {
        environment[key] = enabled ? "1" : "0";
        for (const bool prefill_batch : {false, true}) {
            environment["INFERNIX_DEEPSEEK_ATTENTION_PREFILL_BATCH"] = prefill_batch ? "1" : "0";
            for (const bool fp64_partitioned : {false, true}) {
                environment["INFERNIX_DEEPSEEK_ATTENTION_FP64_PARTITIONED"] =
                    fp64_partitioned ? "1" : "0";
                for (const bool fp32 : {false, true}) {
                    environment["INFERNIX_DEEPSEEK_ATTENTION_FP32"] = fp32 ? "1" : "0";
                    if (fp32 && fp64_partitioned) {
                        rejects_option("FP32 and partitioned FP64 attention are exclusive");
                    } else if (enabled && (!prefill_batch || !fp64_partitioned || fp32)) {
                        rejects_option("ATTENTION_BATCH_FP64 requires ATTENTION_PREFILL_BATCH=1, "
                                       "ATTENTION_FP64_PARTITIONED=1 and ATTENTION_FP32=0");
                    } else {
                        const auto options = parse();
                        require(options.toggles.attention_batch_fp64 == enabled &&
                                    options.attention_prefill_batch == prefill_batch &&
                                    options.attention_fp64_partitioned == fp64_partitioned &&
                                    options.attention_fp32 == fp32,
                                "attention batch flag preserves the selected precision options");
                    }
                }
            }
        }
    }
    environment["INFERNIX_DEEPSEEK_ATTENTION_PREFILL_BATCH"] = "1";
    environment["INFERNIX_DEEPSEEK_ATTENTION_FP64_PARTITIONED"] = "1";
    environment["INFERNIX_DEEPSEEK_ATTENTION_FP32"] = "0";
    for (const auto value : {"", "2", "-1", "+1", "00", "01", "true", "false", "1.0", " 1",
                             "1 ", "1x"}) {
        environment[key] = value;
        rejects_option("INFERNIX_DEEPSEEK_ATTENTION_BATCH_FP64 must be 0 or 1");
    }
    for (const auto value : {"1", "0", "1", "0"}) {
        environment[key] = value;
        const auto options = parse();
        require(options.toggles.attention_batch_fp64 == (std::string_view(value) == "1") &&
                    options.toggles.async_routing && options.toggles.cpu_lane_io &&
                    options.toggles.cpu_lane_overlap && options.toggles.verify_cpu_experts &&
                    !options.toggles.cpu_batch_reuse,
                "attention batching reparses independently of the CPU schedule switches");
    }
    environment.erase(key);
    require(!parse().toggles.attention_batch_fp64 && runtime::deepseek_v41_runtime_switchable(key),
            "unsetting the global runtime flag restores the off default");
    for (const auto suffix : {"_0", "_1"}) {
        const auto segment_key = std::string(key) + suffix;
        require(!runtime::deepseek_v41_runtime_switchable(segment_key),
                "attention batching cannot be reloaded per segment");
        for (const auto value : {"0", "1", ""}) {
            environment[segment_key] = value;
            rejects_option("ATTENTION_BATCH_FP64 is global");
        }
        environment.erase(segment_key);
    }
    require(!runtime::deepseek_v41_runtime_switchable(std::string(key) + "_17"),
            "unconfigured segment suffixes are not runtime attention switches");
}

void dspark_runtime_options() {
    EngineOptions engine;
    engine.artifact_path = "synthetic.infernix";
    std::map<std::string, std::string> environment;
    const auto read = [&](std::string_view name) -> std::optional<std::string> {
        const auto found = environment.find(std::string(name));
        return found == environment.end() ? std::nullopt : std::optional(found->second);
    };
    const auto parse = [&] { return runtime::deepseek_v41_dspark_options(read, &engine); };
    require(!parse().enabled, "DSpark remains disabled without an explicit backend");
    require(!parse().fixed_draft_window, "fixed draft window defaults off");
    require(!parse().expert_upload_pipeline, "upload pipeline is off without a loaded drafter");
    environment["INFERNIX_DEEPSEEK_DSPARK_UPLOAD_PIPELINE"] = "1";
    rejects([&] { (void)parse(); });
    environment["INFERNIX_DEEPSEEK_DSPARK_UPLOAD_PIPELINE"] = "0";
    require(!parse().enabled && !parse().expert_upload_pipeline,
            "disabled upload pipeline does not load a drafter");
    environment.erase("INFERNIX_DEEPSEEK_DSPARK_UPLOAD_PIPELINE");
    environment["INFERNIX_DEEPSEEK_DSPARK_FIXED_WINDOW"] = "1";
    rejects([&] { (void)parse(); });
    environment["INFERNIX_DEEPSEEK_DSPARK_FIXED_WINDOW"] = "0";
    require(!parse().enabled && !parse().fixed_draft_window,
            "disabled fixed window does not load a drafter");
    environment.erase("INFERNIX_DEEPSEEK_DSPARK_FIXED_WINDOW");
    environment["INFERNIX_DEEPSEEK_DSPARK_ACTIVE"] = "1";
    rejects([&] { (void)parse(); });
    environment["INFERNIX_DEEPSEEK_DSPARK_ACTIVE"] = "0";
    require(!parse().enabled && !parse().active, "inactive does not load a drafter");
    environment["INFERNIX_DEEPSEEK_DSPARK_ACTIVE"] = "2";
    rejects([&] { (void)parse(); });
    environment.erase("INFERNIX_DEEPSEEK_DSPARK_ACTIVE");
    environment["INFERNIX_DEEPSEEK_DSPARK"] = "1";
    rejects([&] { (void)parse(); });
    environment["INFERNIX_DEEPSEEK_DSPARK_PATH"] = "draft.gguf";
    require(parse().enabled && parse().active && parse().path == "draft.gguf",
            "explicit environment enables a drafter with its path");
    environment["INFERNIX_DEEPSEEK_DSPARK"] = "2";
    rejects([&] { (void)parse(); });
    environment.clear();
    engine.speculative.backend = SpeculativeBackend::DSpark;
    engine.speculative.draft_model = "draft.gguf";
    const auto normalized = runtime::normalize_deepseek_v41_options(engine);
    require(normalized.speculative.backend == SpeculativeBackend::DSpark &&
                normalized.speculative.draft_tokens == 5,
            "explicit public DSpark selects the bounded default window");
    require(parse().enabled && parse().active && parse().path == "draft.gguf",
            "public backend loads the requested drafter");
    require(parse().expert_upload_pipeline,
            "loaded DSpark defaults to the qualified expert upload pipeline");
    for (const auto value : {"1", "0", "1", "0"}) {
        environment["INFERNIX_DEEPSEEK_DSPARK_UPLOAD_PIPELINE"] = value;
        require(parse().expert_upload_pipeline == (std::string_view(value) == "1") && parse().enabled,
                "upload pipeline reload keeps the selected drafter");
    }
    for (const auto value : {"2", "-1", "", "true", "01"}) {
        environment["INFERNIX_DEEPSEEK_DSPARK_UPLOAD_PIPELINE"] = value;
        rejects([&] { (void)parse(); });
    }
    environment.erase("INFERNIX_DEEPSEEK_DSPARK_UPLOAD_PIPELINE");
    require(parse().expert_upload_pipeline &&
                runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DSPARK_UPLOAD_PIPELINE") &&
                !runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DSPARK_UPLOAD_PIPELINE_0"),
            "upload pipeline is a global runtime toggle with a loaded-drafter on default");
    for (const auto value : {"1", "0", "1", "0"}) {
        environment["INFERNIX_DEEPSEEK_DSPARK_FIXED_WINDOW"] = value;
        require(parse().fixed_draft_window == (std::string_view(value) == "1") && parse().enabled,
                "fixed draft window reloads without changing drafter admission");
    }
    for (const auto value : {"2", "-1", "", "true", "01"}) {
        environment["INFERNIX_DEEPSEEK_DSPARK_FIXED_WINDOW"] = value;
        rejects([&] { (void)parse(); });
    }
    environment.erase("INFERNIX_DEEPSEEK_DSPARK_FIXED_WINDOW");
    require(!parse().fixed_draft_window &&
                runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DSPARK_FIXED_WINDOW") &&
                !runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DSPARK_FIXED_WINDOW_0"),
            "fixed draft window is a global runtime toggle with an off default");
    environment["INFERNIX_DEEPSEEK_DSPARK_ACTIVE"] = "0";
    require(parse().enabled && !parse().active,
            "runtime off retains the loaded drafter for same-fill comparison");
    require(runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DSPARK_ACTIVE") &&
                !runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DSPARK_PATH"),
            "only activation can change without a new fill");
    environment["INFERNIX_DEEPSEEK_DSPARK"] = "0";
    rejects([&] { (void)parse(); });
    environment.erase("INFERNIX_DEEPSEEK_DSPARK");
    environment["INFERNIX_DEEPSEEK_DSPARK_PATH"] = "another.gguf";
    rejects([&] { (void)parse(); });
    environment.clear();
    engine.purpose = EnginePurpose::CausalScoring;
    rejects([&] { (void)parse(); });
    rejects([&] { runtime::validate_deepseek_v41_options(engine); });
}

// INFERNIX_DEEPSEEK_DSPARK_MIN_CONFIDENCE / _EXPERTS_DEVICE / LOOKUP_DRAFT(_NGRAM/_MAX).
void speculative_extension_options() {
    EngineOptions engine;
    engine.artifact_path = "synthetic.infernix";
    std::map<std::string, std::string> environment;
    const auto read = [&](std::string_view name) -> std::optional<std::string> {
        const auto found = environment.find(std::string(name));
        return found == environment.end() ? std::nullopt : std::optional(found->second);
    };
    const auto parse = [&] { return runtime::deepseek_v41_dspark_options(read, &engine); };
    const auto defaults = parse();
    require(defaults.min_confidence == 0 && defaults.experts_device == -1 && !defaults.lookup &&
                defaults.lookup_ngram == 4 && defaults.lookup_max == 5,
            "speculative extensions default off");
    environment["INFERNIX_DEEPSEEK_LOOKUP_DRAFT"] = "1";
    rejects([&] { (void)parse(); }); // requires batched rounds
    environment["INFERNIX_DEEPSEEK_DSPARK_BATCHED"] = "1";
    require(parse().lookup && parse().batched && !parse().enabled,
            "prompt lookup alone runs batched rounds without a drafter");
    environment["INFERNIX_DEEPSEEK_LOOKUP_NGRAM"] = "3";
    environment["INFERNIX_DEEPSEEK_LOOKUP_MAX"] = "2";
    require(parse().lookup_ngram == 3 && parse().lookup_max == 2, "lookup geometry parsed");
    for (const auto value : {"0", "6", "x", "-1"}) {
        environment["INFERNIX_DEEPSEEK_LOOKUP_MAX"] = value;
        rejects([&] { (void)parse(); });
    }
    environment.erase("INFERNIX_DEEPSEEK_LOOKUP_MAX");
    environment["INFERNIX_DEEPSEEK_LOOKUP_DRAFT"] = "2";
    rejects([&] { (void)parse(); });
    environment.clear();
    environment["INFERNIX_DEEPSEEK_DSPARK_BATCHED"] = "1";
    rejects([&] { (void)parse(); }); // batched without drafter or lookup
    environment.clear();
    environment["INFERNIX_DEEPSEEK_DSPARK_EXPERTS_DEVICE"] = "0";
    rejects([&] { (void)parse(); }); // requires a loaded drafter
    environment["INFERNIX_DEEPSEEK_DSPARK"] = "1";
    environment["INFERNIX_DEEPSEEK_DSPARK_PATH"] = "draft.gguf";
    require(parse().experts_device == 0, "experts device parsed");
    environment["INFERNIX_DEEPSEEK_DSPARK_MIN_CONFIDENCE"] = "0.4";
    require(std::abs(parse().min_confidence - 0.4F) < 1e-6F, "confidence threshold parsed");
    for (const auto value : {"1", "-0.1", "abc", "0.4x"}) {
        environment["INFERNIX_DEEPSEEK_DSPARK_MIN_CONFIDENCE"] = value;
        rejects([&] { (void)parse(); });
    }
    require(runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DSPARK_MIN_CONFIDENCE") &&
                runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_LOOKUP_DRAFT") &&
                runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_LOOKUP_NGRAM") &&
                runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_LOOKUP_MAX") &&
                !runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DSPARK_EXPERTS_DEVICE"),
            "confidence and lookup reload at runtime; expert placement is construction-only");
}

void fused_bandwidth_options() {
    namespace native = models::deepseek_v41;
    EngineOptions engine;
    engine.devices = {0, 1};
    std::map<std::string, std::string> environment;
    const auto read = [&](std::string_view name) -> std::optional<std::string> {
        const auto found = environment.find(std::string(name));
        return found == environment.end() ? std::nullopt : std::optional(found->second);
    };
    const auto parse = [&] { return runtime::deepseek_v41_native_options(engine, read); };
    const auto defaults = parse();
    require(!defaults.cpu_miss.fused_kernel && defaults.cpu_miss.cpu_bytes_per_second == 0 &&
                defaults.segment_cpu_miss.size() == 2,
            "fused bandwidth remains opt-in");
    for (const auto& segment : defaults.segment_cpu_miss) {
        require(!segment.fused_kernel && segment.cpu_bytes_per_second == 0,
                "default segments retain the FLOP model");
    }

    environment["INFERNIX_DEEPSEEK_CPU_FUSED"] = "1";
    environment["INFERNIX_DEEPSEEK_CPU_WORKERS"] = "6";
    environment["INFERNIX_DEEPSEEK_CPU_WORKERS_1"] = "10";
    const auto measured = parse();
    require(measured.cpu_miss.cpu_bytes_per_second == native::fused_cpu_bytes_per_second_prior(6) &&
                measured.segment_cpu_miss[0].cpu_bytes_per_second ==
                    native::fused_cpu_bytes_per_second_prior(6) &&
                measured.segment_cpu_miss[1].cpu_bytes_per_second ==
                    native::fused_cpu_bytes_per_second_prior(10),
            "absent overrides retain worker-specific fused priors");

    environment["INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND"] = "13250000000";
    const auto global = parse();
    require(global.cpu_miss.fused_kernel && global.cpu_miss.cpu_bytes_per_second == 13.25e9,
            "explicit global fused bandwidth is retained");
    for (const auto& segment : global.segment_cpu_miss) {
        require(segment.fused_kernel && segment.cpu_bytes_per_second == 13.25e9,
                "global bandwidth reaches every segment despite different worker counts");
    }

    environment["INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND_1"] = "7000000000";
    const auto segment_override = parse();
    require(segment_override.cpu_miss.cpu_bytes_per_second == 13.25e9 &&
                segment_override.segment_cpu_miss[0].cpu_bytes_per_second == 13.25e9 &&
                segment_override.segment_cpu_miss[1].cpu_bytes_per_second == 7e9,
            "segment bandwidth overrides take precedence only on that segment");
    environment["INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND"] = "11750000000";
    const auto reloaded = parse();
    require(reloaded.segment_cpu_miss[0].cpu_bytes_per_second == 11.75e9 &&
                reloaded.segment_cpu_miss[1].cpu_bytes_per_second == 7e9,
            "reparsed global bandwidth changes propagate without replacing segment overrides");

    environment["INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND"] = "0";
    environment.erase("INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND_1");
    const auto zero = parse();
    require(zero.cpu_miss.cpu_bytes_per_second == 0 &&
                zero.segment_cpu_miss[0].cpu_bytes_per_second == 0 &&
                zero.segment_cpu_miss[1].cpu_bytes_per_second == 0,
            "explicit zero preserves the FLOP model even with fused execution enabled");
    environment.erase("INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND");
    environment["INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND_0"] = "0";
    const auto segment_zero = parse();
    require(segment_zero.segment_cpu_miss[0].cpu_bytes_per_second == 0 &&
                segment_zero.segment_cpu_miss[1].cpu_bytes_per_second ==
                    native::fused_cpu_bytes_per_second_prior(10),
            "explicit segment zero does not disable the other segment's prior");
    environment.erase("INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND_0");
    environment["INFERNIX_DEEPSEEK_CPU_FUSED"] = "0";
    environment["INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND"] = "13250000000";
    const auto unfused = parse();
    require(!unfused.cpu_miss.fused_kernel &&
                unfused.segment_cpu_miss[0].cpu_bytes_per_second == 13.25e9 &&
                unfused.segment_cpu_miss[1].cpu_bytes_per_second == 13.25e9,
            "unfused explicit bandwidth behaviour is unchanged");
    environment["INFERNIX_DEEPSEEK_CPU_FUSED"] = "1";
    for (const auto* invalid : {"-1", "nan", "inf"}) {
        environment["INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND"] = invalid;
        rejects([&] { (void)parse(); });
        environment["INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND"] = "13250000000";
        environment["INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND_1"] = invalid;
        rejects([&] { (void)parse(); });
        environment.erase("INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND_1");
    }
}

} // namespace

int main() {
    try {
        models::deepseek_v41::AttentionOpProfile inactive(false, -123);
        int calls = 0;
        inactive.measure("outer", nullptr, [&] {
            ++calls;
            inactive.measure("inner", nullptr, [&] { ++calls; });
        });
        rejects([&] {
            inactive.measure("throwing", nullptr, [] { throw std::runtime_error("expected"); });
        });
        inactive.collect_after_sync();
        require(calls == 2 && inactive.totals().empty(),
                "disabled per-op profiling preserves execution without CUDA calls");
        score_alignment();
        score_boundaries();
        options_and_dispatch();
        sampling_and_contract();
        dspark_verify_cpu_expert_options();
        attention_batch_fp64_options();
        dspark_runtime_options();
        speculative_extension_options();
        fused_bandwidth_options();
        std::cout << "DeepSeek Engine adapter CPU checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
