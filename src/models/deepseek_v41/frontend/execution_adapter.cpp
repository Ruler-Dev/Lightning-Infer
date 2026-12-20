#include "models/deepseek_v41/frontend/execution_adapter.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infernix::models::deepseek_v41 {
namespace {

void checkpoint(const PreparationControl& control) {
    if (control.cancellation.requested() ||
        (control.deadline != std::chrono::steady_clock::time_point{} &&
         std::chrono::steady_clock::now() >= control.deadline)) {
        throw RequestError(RequestErrorKind::Cancelled, "DeepSeek preparation cancelled");
    }
}

} // namespace

struct Frontend::Impl {
    explicit Impl(FrontendOptions source) : options(std::move(source)) {
        if (options.vocab_size == 0 || options.max_context == 0 ||
            options.vocab_size > static_cast<std::uint64_t>(std::numeric_limits<TokenId>::max())) {
            throw std::invalid_argument(
                "DeepSeek frontend requires a bounded token domain and context");
        }
        if (!options.chat_template_jinja.empty()) {
            chat.emplace(options.chat_template_jinja, "DeepSeek chat template");
        }
        for (const TokenId token : options.default_stop.token_ids) { validate_token(token); }
    }

    void validate_token(TokenId token) const {
        if (token < 0 || static_cast<std::uint64_t>(token) >= options.vocab_size) {
            throw std::invalid_argument("DeepSeek token is outside the model vocabulary");
        }
    }

    void require_encoder() const {
        if (!options.tokens.encode) {
            throw std::invalid_argument(
                "DeepSeek text encoding is not wired: supply an exact DeepSeek tokenizer; "
                "the public causal-scoring route accepts token IDs only");
        }
    }

    FrontendOptions options;
    std::optional<text::JinjaTemplate> chat;
};

PromptSummary PreparedPrompt::summary() const noexcept { return summary_; }

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept { return preparation_; }

PreparedPrompt::operator bool() const noexcept { return !tokens_.empty(); }

std::span<const TokenId> PreparedPrompt::token_ids() const noexcept { return tokens_; }

std::unique_ptr<qwen3_5::NgramArchive::Request>
PreparedPrompt::bind_ngram(qwen3_5::NgramArchive&, const NgramSessionHints&) {
    throw std::invalid_argument("DeepSeek n-gram speculation is not supported");
}

Frontend::Frontend(FrontendOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> tokens,
                                        bool allow_prefix_identity) const {

    if (tokens.empty()) { throw std::invalid_argument("DeepSeek prompt must not be empty"); }
    if (tokens.size() > impl_->options.max_context) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "DeepSeek prompt exceeds Engine max_context");
    }
    for (const TokenId token : tokens) { impl_->validate_token(token); }
    PreparedPrompt result;
    result.allow_prefix_identity_ = allow_prefix_identity;
    result.summary_.prompt_tokens = static_cast<std::uint32_t>(tokens.size());
    result.tokens_                = std::move(tokens);
    return result;
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    const auto started = std::chrono::steady_clock::now();
    checkpoint(control);
    impl_->require_encoder();
    if (!impl_->chat) {
        throw std::invalid_argument(
            "DeepSeek chat requires --chat-template with chat_template-ista-20261025.jinja; "
            "the old embedded shard template is not used");
    }
    if (input.options.continuation != PromptContinuationMode::NewAssistantTurn ||
        input.options.add_vision_id) {
        throw std::invalid_argument("DeepSeek continuation/vision are not qualified");
    }
    frontend::ChatRenderOptions render_options;
    render_options.enable_thinking  = input.options.enable_thinking;
    render_options.reasoning_effort = input.options.reasoning_effort;
    if (!input.options.chat_template_kwargs_json.empty()) {
        const auto kwargs = nlohmann::ordered_json::parse(input.options.chat_template_kwargs_json);
        if (!kwargs.is_object() || kwargs.size() > 1 ||
            (!kwargs.empty() && !kwargs.contains("reasoning_effort"))) {
            throw std::invalid_argument(
                "DeepSeek template kwargs support only numeric reasoning_effort");
        }
        if (!kwargs.empty()) {
            const auto& effort = kwargs.at("reasoning_effort");
            int budget         = 0;
            if (effort.is_number_integer()) {
                if (effort < 1 || effort > 100) {
                    throw std::invalid_argument("DeepSeek reasoning_effort must be in range 1-100");
                }
                budget = effort.get<int>();
            } else if (effort.is_string()) {
                const auto& value = effort.get_ref<const std::string&>();
                const auto parsed =
                    std::from_chars(value.data(), value.data() + value.size(), budget);
                if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
                    value != std::to_string(budget) || budget < 1 || budget > 100) {
                    throw std::invalid_argument(
                        "DeepSeek reasoning_effort must be a canonical integer in range 1-100");
                }
            } else {
                throw std::invalid_argument(
                    "DeepSeek reasoning_effort must be an integer or numeric string");
            }
            render_options.reasoning_effort_budget = budget;
        }
    }
    render_options.preserve_thinking = input.options.preserve_thinking.value_or(false);
    render_options.tool_jsons        = std::move(input.options.tool_jsons);
    for (const auto& schema : render_options.tool_jsons) {
        const auto tool      = nlohmann::ordered_json::parse(schema);
        const auto& function = tool.contains("function") ? tool.at("function") : tool;
        if (tool.value("strict", false) || function.value("strict", false)) {
            throw std::invalid_argument("DeepSeek strict tool-schema enforcement is not supported");
        }
    }
    auto rendered = frontend::render_chat(*impl_->chat, input.messages,
                                          impl_->options.tokenizer_config_json, render_options);
    checkpoint(control);
    auto tokens = impl_->options.tokens.encode(rendered.output.text, rendered.output.literal_spans,
                                               impl_->options.max_context, control);
    checkpoint(control);
    auto result                         = prepare_tokens(std::move(tokens), true);
    result.summary_.starts_in_reasoning = rendered.starts_in_reasoning;
    result.has_tools_                   = !render_options.tool_jsons.empty();
    result.preparation_.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    impl_->require_encoder();
    auto tokens = impl_->options.tokens.encode(text, {}, impl_->options.max_context, {});
    if (tokens.size() > impl_->options.max_context) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "DeepSeek text exceeds Engine max_context");
    }
    for (const TokenId token : tokens) { impl_->validate_token(token); }
    return tokens;
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    return prepare(std::move(input), control).summary().prompt_tokens;
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    if (!prompt) { throw std::invalid_argument("DeepSeek prepared prompt is empty"); }
    if (!impl_->options.tokens.decode) {
        throw std::invalid_argument("DeepSeek output requires a qualified token decoder");
    }
    if (constraint || tool_choice.mode != ToolChoiceMode::Auto || tool_choice.allowed_names ||
        !tool_choice.parallel) {
        throw std::invalid_argument("DeepSeek constrained output/tool selection is not qualified");
    }
    StopPolicy stop = caller_stop;
    if (caller_stop.include_model_defaults) {
        for (const auto token : impl_->options.default_stop.token_ids) {
            if (std::ranges::find(stop.token_ids, token) == stop.token_ids.end()) {
                stop.token_ids.push_back(token);
            }
        }
        stop.strings.insert(stop.strings.end(), impl_->options.default_stop.strings.begin(),
                            impl_->options.default_stop.strings.end());
    }
    for (const auto token : stop.token_ids) { impl_->validate_token(token); }
    const auto owner = impl_;
    return OutputSession(
        [owner](TokenId token) {
            owner->validate_token(token);
            return owner->options.tokens.decode(token);
        },
        std::move(stop), output, prompt.summary().starts_in_reasoning, thinking);
}

MediaCacheSummary Frontend::media_cache_summary() const noexcept { return {}; }

const StopPolicy& Frontend::default_stop_policy() const noexcept {
    return impl_->options.default_stop;
}

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept {
    return impl_->options.sampling;
}

} // namespace infernix::models::deepseek_v41
