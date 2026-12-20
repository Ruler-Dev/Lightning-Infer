#include "models/deepseek_v41/frontend/output_session.h"

#include "models/deepseek_v41/frontend/dsml.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::deepseek_v41 {
namespace {

constexpr std::string_view kThinkClose = "</think>";

std::size_t held_prefix(std::string_view text, std::string_view marker) {
    for (auto length = std::min(text.size(), marker.size() - 1); length != 0; --length) {
        if (text.substr(text.size() - length) == marker.substr(0, length)) { return length; }
    }
    return 0;
}

std::size_t complete_utf8_prefix(std::string_view text) {
    if (text.empty()) { return 0; }
    auto begin = text.size() - 1;
    while (begin != 0 && (static_cast<unsigned char>(text[begin]) & 0xc0U) == 0x80U) { --begin; }
    const auto lead    = static_cast<unsigned char>(text[begin]);
    std::size_t length = 1;
    if (lead >= 0xc2 && lead <= 0xdf) { length = 2; }
    if (lead >= 0xe0 && lead <= 0xef) { length = 3; }
    if (lead >= 0xf0 && lead <= 0xf4) { length = 4; }
    return text.size() - begin < length ? begin : text.size();
}

void append_output(PublishedOutput& output, OutputChannel channel, std::string_view bytes) {
    if (bytes.empty()) { return; }
    if (!output.empty() && output.back().channel == channel) {
        output.back().text.append(bytes);
    } else {
        output.push_back(OutputDelta{.channel = channel, .text = std::string(bytes)});
    }
}

ToolCallParseFallbackReason fallback_reason(frontend::DsmlError error) {
    switch (error) {
    case frontend::DsmlError::DuplicateParameter:
        return ToolCallParseFallbackReason::DuplicateParameter;
    case frontend::DsmlError::InvalidName:
        return ToolCallParseFallbackReason::InvalidToolName;
    case frontend::DsmlError::TrailingContent:
        return ToolCallParseFallbackReason::TrailingContent;
    default:
        return ToolCallParseFallbackReason::MalformedStructure;
    }
}

struct DecoderState {
    bool terminal                  = false;
    bool in_reasoning              = false;
    bool collecting_calls          = false;
    std::uint32_t reasoning_tokens = 0;
    std::string reasoning_marker;
    std::string reasoning_stop;
    std::string content_stop;
    std::optional<std::size_t> calls_begin;
    std::optional<std::size_t> matched_stop;
    std::string utf8;
    OutputChannel utf8_channel = OutputChannel::Content;
    ToolCallParseDiagnostics diagnostics;
};

} // namespace

class OutputSession::Impl {
public:
    Impl(OutputTokenDecoder decode, StopPolicy stop_policy, OutputOptions output_options,
         bool starts_in_reasoning)
        : decoder(std::move(decode)), policy(std::move(stop_policy)), output(output_options) {
        state.in_reasoning = starts_in_reasoning;
    }

    void require_idle() const {
        if (ready) { throw std::logic_error("DeepSeek output session already has a preview"); }
        if (state.terminal) { throw std::logic_error("DeepSeek output session is terminal"); }
    }

    void begin_preview() {
        preview = state;
        published.clear();
        calls_append.clear();
        preview_calls.clear();
        execution_split.reset();
    }

    void publish(OutputChannel channel, std::string_view bytes, bool final = false) {
        if (preview.utf8_channel != channel) {
            append_output(published, preview.utf8_channel, preview.utf8);
            preview.utf8.clear();
            preview.utf8_channel = channel;
        }
        preview.utf8.append(bytes);
        const auto length = final ? preview.utf8.size() : complete_utf8_prefix(preview.utf8);
        append_output(published, channel, std::string_view(preview.utf8).substr(0, length));
        preview.utf8.erase(0, length);
    }

    void route_content(std::string_view bytes) {
        if (preview.calls_begin && *preview.calls_begin < bytes.size()) {
            const auto offset = *preview.calls_begin;
            publish(OutputChannel::Content, bytes.substr(0, offset), true);
            preview.calls_begin.reset();
            preview.collecting_calls        = true;
            preview.diagnostics.marker_seen = true;
            calls_append.append(bytes.substr(offset));
        } else if (preview.collecting_calls) {
            calls_append.append(bytes);
        } else {
            publish(OutputChannel::Content, bytes);
            if (preview.calls_begin) { *preview.calls_begin -= bytes.size(); }
        }
    }

    bool drain(OutputChannel channel, bool final) {
        auto& pending =
            channel == OutputChannel::Reasoning ? preview.reasoning_stop : preview.content_stop;
        auto match = std::string::npos;
        std::optional<std::size_t> order;
        std::size_t hold = 0;
        for (std::size_t index = 0; index < policy.strings.size(); ++index) {
            const auto& stop = policy.strings[index];
            if (stop.channel != channel) { continue; }
            const auto position = pending.find(stop.text);
            if (position != std::string::npos && position < match) {
                match = position;
                order = index;
            }
            hold = std::max(hold, held_prefix(pending, stop.text));
        }
        const auto length = order ? match + (policy.strings[*order].include_in_output
                                                 ? policy.strings[*order].text.size()
                                                 : 0)
                                  : pending.size() - (final ? 0 : hold);
        const auto bytes  = std::string_view(pending).substr(0, length);
        if (channel == OutputChannel::Content) {
            route_content(bytes);
        } else {
            publish(channel, bytes);
        }
        pending.erase(0, length);
        if (!order) { return false; }
        pending.clear();
        if (channel == OutputChannel::Content) { preview.calls_begin.reset(); }
        preview.matched_stop = order;
        return true;
    }

    bool feed_content(std::string_view bytes, std::optional<std::size_t> calls_begin = {}) {
        if (!output.raw && !preview.collecting_calls && !preview.calls_begin && calls_begin) {
            preview.calls_begin = preview.content_stop.size() + *calls_begin;
        }
        preview.content_stop.append(bytes);
        return drain(OutputChannel::Content, false);
    }

    bool feed(const DecodedOutputToken& decoded, std::uint32_t count) {
        const bool framing =
            decoded.bytes == kThinkClose || decoded.qualified_calls_begin.has_value();
        if (decoded.special && !framing && !preview.collecting_calls && !preview.calls_begin &&
            !output.raw && !output.preserve_special_tokens) {
            return false;
        }
        if (output.raw) {
            if (preview.in_reasoning) {
                preview.reasoning_marker.append(decoded.bytes);
                const auto close = preview.reasoning_marker.find(kThinkClose);
                if (close != std::string::npos) {
                    preview.in_reasoning = false;
                    if (close + kThinkClose.size() == preview.reasoning_marker.size()) {
                        execution_split = count;
                    }
                    preview.reasoning_marker.clear();
                } else {
                    const auto hold = held_prefix(preview.reasoning_marker, kThinkClose);
                    preview.reasoning_marker.erase(0, preview.reasoning_marker.size() - hold);
                }
            }
            return feed_content(decoded.bytes);
        }
        if (!preview.in_reasoning) {
            return feed_content(decoded.bytes, decoded.qualified_calls_begin);
        }
        preview.reasoning_marker.append(decoded.bytes);
        const auto close = preview.reasoning_marker.find(kThinkClose);
        if (close == std::string::npos) {
            const auto length = preview.reasoning_marker.size() -
                                held_prefix(preview.reasoning_marker, kThinkClose);
            preview.reasoning_stop.append(preview.reasoning_marker, 0, length);
            preview.reasoning_marker.erase(0, length);
            return drain(OutputChannel::Reasoning, false);
        }
        preview.reasoning_stop.append(preview.reasoning_marker, 0, close);
        if (drain(OutputChannel::Reasoning, true)) { return true; }
        publish(OutputChannel::Reasoning, {}, true);
        const auto tail =
            std::string_view(preview.reasoning_marker).substr(close + kThinkClose.size());
        const auto tail_begin = decoded.bytes.size() - tail.size();
        std::optional<std::size_t> calls_begin;
        if (decoded.qualified_calls_begin && *decoded.qualified_calls_begin >= tail_begin) {
            calls_begin = *decoded.qualified_calls_begin - tail_begin;
        }
        preview.in_reasoning = false;
        if (tail.empty()) { execution_split = count; }
        const auto stopped = feed_content(tail, calls_begin);
        preview.reasoning_marker.clear();
        return stopped;
    }

    void terminalize() {
        if (!output.raw) { preview.reasoning_stop.append(preview.reasoning_marker); }
        preview.reasoning_marker.clear();
        if (!preview.matched_stop) {
            if (preview.in_reasoning && !output.raw) {
                static_cast<void>(drain(OutputChannel::Reasoning, true));
            } else {
                static_cast<void>(drain(OutputChannel::Content, true));
            }
        }
        if (preview.collecting_calls) {
            std::string block = calls_text;
            block.append(calls_append);
            auto parsed = frontend::parse_dsml_calls(block);
            if (parsed.status == frontend::DsmlStatus::Complete) {
                preview.diagnostics.structured_call_count =
                    static_cast<std::uint32_t>(parsed.tool_calls.size());
                preview_calls = std::move(parsed.tool_calls);
            } else {
                preview.diagnostics.fallback_reason = fallback_reason(parsed.error);
                publish(OutputChannel::Content, block);
            }
        }
        publish(preview.utf8_channel, {}, true);
        preview.terminal = true;
    }

    OutputTokenDecoder decoder;
    StopPolicy policy;
    OutputOptions output;
    DecoderState state;
    DecoderState preview;
    PublishedOutput published;
    std::string calls_text;
    std::string calls_append;
    std::vector<GeneratedToolCall> calls;
    std::vector<GeneratedToolCall> preview_calls;
    std::optional<std::uint32_t> execution_split;
    bool ready = false;
};

OutputSession::OutputSession() noexcept                           = default;
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

OutputSession::OutputSession(OutputTokenDecoder decoder, StopPolicy stop, OutputOptions output,
                             bool starts_in_reasoning, ThinkingControlOptions thinking) {
    if (!decoder) { throw std::invalid_argument("DeepSeek output requires a token decoder"); }
    if (thinking.budget || thinking.loop != ReasoningLoopAction::Off) {
        throw std::invalid_argument("DeepSeek forced thinking control is not qualified");
    }
    if (output.tolerant_tool_calls) {
        throw std::invalid_argument("DeepSeek DSML recovery is not authorized");
    }
    for (const auto& entry : stop.strings) {
        if (entry.text.empty()) { throw std::invalid_argument("empty DeepSeek stop string"); }
    }
    impl_ =
        std::make_unique<Impl>(std::move(decoder), std::move(stop), output, starts_in_reasoning);
}

runtime::OutputDecision OutputSession::preview_model(std::span<const TokenId> tokens,
                                                     std::uint32_t total_budget_remaining,
                                                     FinishReason limit_reason) {
    if (!impl_) { throw std::logic_error("DeepSeek output session is empty"); }
    impl_->require_idle();
    if (tokens.empty() || tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("invalid DeepSeek generated-token round size");
    }
    if (limit_reason != FinishReason::OutputLimit &&
        limit_reason != FinishReason::ContextCapacity) {
        throw std::invalid_argument("invalid DeepSeek output limit reason");
    }
    impl_->begin_preview();
    runtime::OutputDecision decision;
    for (const auto token : tokens) {
        ++decision.accepted_tokens;
        const auto decoded = impl_->decoder(token);
        if (decoded.qualified_calls_begin) {
            const auto offset = *decoded.qualified_calls_begin;
            if (offset >= decoded.bytes.size()) {
                throw std::invalid_argument("DeepSeek qualified calls offset is outside token");
            }
            const auto suffix = decoded.bytes.substr(offset);
            if (!suffix.starts_with(frontend::kCallsOpen) &&
                !frontend::kCallsOpen.starts_with(suffix)) {
                throw std::invalid_argument("DeepSeek qualified calls offset is not an opener");
            }
        }
        const auto& policy = impl_->policy;
        if (impl_->preview.in_reasoning) { ++impl_->preview.reasoning_tokens; }
        const bool stop_token = (decoded.model_eos && policy.include_model_defaults) ||
                                std::find(policy.token_ids.begin(), policy.token_ids.end(),
                                          token) != policy.token_ids.end();
        if (stop_token && !policy.publish_stop_token) {
            decision.finish_reason = FinishReason::StopToken;
        } else if (impl_->feed(decoded, decision.accepted_tokens)) {
            decision.finish_reason = FinishReason::StopString;
        } else if (stop_token) {
            decision.finish_reason = FinishReason::StopToken;
        }
        if (decision.finished()) { break; }
    }
    if (!decision.finished() && decision.accepted_tokens == total_budget_remaining) {
        decision.finish_reason = limit_reason;
    }
    if (decision.finished()) {
        impl_->terminalize();
        if (impl_->preview.matched_stop) { decision.finish_reason = FinishReason::StopString; }
    }
    decision.prefix_execution_split_after = impl_->execution_split;
    impl_->ready                          = true;
    return decision;
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (!impl_) { throw std::logic_error("DeepSeek output session is empty"); }
    impl_->require_idle();
    if (reason != FinishReason::Cancelled && reason != FinishReason::OutputLimit &&
        reason != FinishReason::ContextCapacity) {
        throw std::invalid_argument("invalid DeepSeek between-round terminal reason");
    }
    impl_->begin_preview();
    impl_->terminalize();
    impl_->ready      = true;
    const auto finish = impl_->preview.matched_stop && reason != FinishReason::Cancelled
                            ? FinishReason::StopString
                            : reason;
    return runtime::OutputDecision{.finish_reason = finish};
}

PublishedOutput OutputSession::commit_preview() {
    if (!impl_ || !impl_->ready) { throw std::logic_error("DeepSeek output has no preview"); }
    impl_->calls_text.append(impl_->calls_append);
    std::swap(impl_->state, impl_->preview);
    impl_->calls.swap(impl_->preview_calls);
    impl_->ready = false;
    return std::move(impl_->published);
}

void OutputSession::discard_preview() {
    if (impl_) {
        impl_->ready = false;
        impl_->published.clear();
        impl_->calls_append.clear();
        impl_->preview_calls.clear();
    }
}

std::uint32_t
OutputSession::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    return total_budget_remaining;
}

std::span<const TokenId> OutputSession::pending_control_tokens() const noexcept { return {}; }

runtime::OutputDecision OutputSession::preview_control(std::span<const TokenId>, std::uint32_t) {
    throw std::logic_error("DeepSeek has no qualified target-control suffix");
}

void OutputSession::validate_generation_capacity(std::uint32_t) const {
    if (!impl_) { throw std::logic_error("DeepSeek output session is empty"); }
}

bool OutputSession::constrained() const noexcept { return false; }

void OutputSession::observe_constraint(bool, double) noexcept {}

void OutputSession::constraint_uploaded(std::size_t) noexcept {}

std::optional<ConstraintObservation> OutputSession::constraint_observation() const { return {}; }

std::uint64_t OutputSession::grammar_masks(std::span<const TokenId>, std::span<std::uint32_t>) {
    throw std::logic_error("DeepSeek constrained output is not qualified");
}

std::vector<GeneratedToolCall> OutputSession::take_tool_calls() noexcept {
    if (!impl_) { return {}; }
    return std::exchange(impl_->calls, {});
}

ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const noexcept {
    return impl_ ? impl_->state.diagnostics : ToolCallParseDiagnostics{};
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ ? impl_->state.reasoning_tokens : 0;
}

ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    return ThinkingBudgetStats{.model_thinking_tokens = reasoning_tokens()};
}

std::optional<std::string> OutputSession::matched_stop_string() const {
    if (!impl_ || !impl_->state.matched_stop) { return {}; }
    return impl_->policy.strings[*impl_->state.matched_stop].text;
}

} // namespace infernix::models::deepseek_v41
