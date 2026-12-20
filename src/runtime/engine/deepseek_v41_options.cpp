#include "runtime/engine/deepseek_v41_options.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernix::runtime {

void validate_deepseek_v41_options(const EngineOptions& options) {
    if (options.purpose != EnginePurpose::Generation &&
        options.purpose != EnginePurpose::CausalScoring) {
        throw std::invalid_argument("DeepSeek Engine purpose is invalid");
    }
    const auto extension = options.artifact_path.extension();
    if (options.artifact_path.empty() || (extension != ".infernix" && extension != ".ninfer")) {
        throw std::invalid_argument("DeepSeek Engine requires a .infernix or .ninfer artifact");
    }
    if (options.max_context < 2 || options.max_concurrency != 1 ||
        options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("DeepSeek Engine requires one resident lane and context >= 2");
    }
    if (options.device < 0 || options.devices.size() > 2 ||
        std::ranges::any_of(options.devices, [](int device) { return device < 0; }) ||
        (!options.devices.empty() && options.devices.front() != options.device)) {
        throw std::invalid_argument(
            "DeepSeek devices must start with the nonnegative primary device");
    }
    if (options.layer_split_auto || !options.layer_split_plan.empty() ||
        options.layer_split_report || options.split_handoff != SplitHandoff::Auto ||
        options.handoff_timeout_ms != kDefaultHandoffTimeoutMs) {
        throw std::invalid_argument(
            "DeepSeek supports explicit layer-split K and native handoff only");
    }
    if (options.devices.size() == 2) {
        if (options.devices[0] == options.devices[1] || !options.layer_split ||
            *options.layer_split == 0) {
            throw std::invalid_argument(
                "DeepSeek split needs two distinct devices and --layer-split K");
        }
    } else if (options.layer_split) {
        throw std::invalid_argument("DeepSeek layer-split K requires two devices");
    }
    if (options.kv_cache != KvCacheStorage::BFloat16 || options.rope_yarn_factor != 1.0F ||
        options.original_int8_prefill_kernel || options.original_nvfp4_prefill_kernel ||
        options.prefill_8bit_pv != PrefillPv8::Auto || options.vram_past_budget ||
        !options.ngram_volume_path.empty() || options.enable_vision ||
        !options.thinking_budget_message.empty() || !options.context_cost.preset_path.empty()) {
        throw std::invalid_argument(
            "DeepSeek Engine does not support the selected Qwen-only option");
    }
    if (options.prefill_chunk == 0) {
        throw std::invalid_argument("DeepSeek prefill_chunk must be nonzero");
    }
    const bool dspark = options.speculative.backend == SpeculativeBackend::DSpark;
    if ((!dspark && (options.speculative.backend != SpeculativeBackend::None ||
                     options.speculative.draft_tokens || !options.speculative.draft_model.empty() ||
                     options.speculative.draft_tokens_auto)) ||
        (dspark && (options.purpose != EnginePurpose::Generation ||
                    options.speculative.draft_tokens_auto ||
                    options.speculative.draft_tokens > 5 ||
                    options.speculative.draft_model.empty() ||
                    options.speculative.proposal_head != ProposalHead::Full)) ||
        options.speculative.ngram_draft_tokens || options.speculative.ngram_archive_bytes ||
        options.speculative.draft_min_p ||
        options.speculative.draft_tree_auto ||
        std::ranges::any_of(options.speculative.draft_tree_nodes,
                            [](auto nodes) { return nodes != 0; })) {
        throw std::invalid_argument("DeepSeek supports only DSpark with a drafter path and 1..5 drafts");
    }
    if (options.context_cache.mode != ContextCacheMode::Original ||
        !options.context_cache.hybrid.persistent_file.empty()) {
        throw std::invalid_argument(
            "DeepSeek prefix states use bounded ordinary Host RAM, not hybrid/persistent cache");
    }
}

EngineOptions normalize_deepseek_v41_options(EngineOptions options) {
    validate_deepseek_v41_options(options);
    if (options.devices.empty()) { options.devices.push_back(options.device); }
    if (options.purpose == EnginePurpose::CausalScoring) { options.max_pending_requests = 1; }
    options.kv_capacity    = KvCapacityPolicy::explicit_capacity(options.max_context);
    if (options.speculative.backend == SpeculativeBackend::DSpark) {
        if (!options.speculative.draft_tokens) { options.speculative.draft_tokens = 5; }
    } else {
        options.speculative = {};
    }
    options.use_cuda_graph = false;
    options.context_cache.device_state_slots = 0;
    if (options.purpose == EnginePurpose::CausalScoring) { options.context_cache.enabled = false; }
    if (!options.context_cache.enabled) {
        options.context_cache.host_capacity_bytes = 0;
    } else if (!options.context_cache.host_capacity_bytes) {
        options.context_cache.host_capacity_bytes = 512ULL << 20;
    }
    return options;
}

} // namespace infernix::runtime
