#include "models/deepseek_v41/frontend/output_session.h"
#include "models/deepseek_v41/frontend/dsml.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix;
namespace model = infernix::models::deepseek_v41;
namespace dsml  = model::frontend;

void require(bool condition, std::string_view message) {
    if (!condition) { throw std::runtime_error(std::string(message)); }
}

template <typename Exception, typename Action>
void require_throws(Action&& action, std::string_view message) {
    try {
        action();
    } catch (const Exception&) { return; }
    throw std::runtime_error(std::string(message));
}

struct Piece {
    std::string bytes;
    bool special = false;
    bool eos     = false;
    std::optional<std::size_t> calls_begin;
};

model::OutputTokenDecoder decoder(std::vector<Piece> pieces) {
    auto owned = std::make_shared<const std::vector<Piece>>(std::move(pieces));
    return [owned](TokenId token) {
        const auto& piece = owned->at(static_cast<std::size_t>(token));
        return model::DecodedOutputToken{.bytes                 = piece.bytes,
                                         .special               = piece.special,
                                         .model_eos             = piece.eos,
                                         .qualified_calls_begin = piece.calls_begin};
    };
}

std::vector<Piece> split(std::string_view bytes, std::size_t offset,
                         std::optional<std::size_t> calls_begin = {}) {
    std::vector<Piece> pieces{{std::string(bytes.substr(0, offset))},
                              {std::string(bytes.substr(offset))}};
    if (calls_begin) {
        if (*calls_begin < offset) {
            pieces[0].calls_begin = *calls_begin;
        } else {
            pieces[1].calls_begin = *calls_begin - offset;
        }
    }
    return pieces;
}

struct Observed {
    std::string reasoning;
    std::string content;
    std::vector<OutputDelta> deltas;
    std::vector<GeneratedToolCall> calls;
    ToolCallParseDiagnostics diagnostics;
    std::uint32_t reasoning_tokens = 0;
};

void append(Observed& observed, model::PublishedOutput output, bool validate_utf8 = true) {
    for (auto& delta : output) {
        require(!delta.text.empty(), "empty published delta");
        if (validate_utf8) { static_cast<void>(nlohmann::ordered_json(delta.text).dump()); }
        auto& text =
            delta.channel == OutputChannel::Reasoning ? observed.reasoning : observed.content;
        text += delta.text;
        observed.deltas.push_back(std::move(delta));
    }
}

Observed run(std::vector<Piece> pieces, bool thinking = false, std::size_t batch_size = 1,
             StopPolicy stop = {}, OutputOptions output = {}) {
    pieces.push_back(Piece{.bytes = "<eos>", .special = true, .eos = true});
    model::OutputSession session(decoder(pieces), std::move(stop), output, thinking);
    Observed observed;
    for (std::size_t begin = 0; begin < pieces.size();) {
        std::vector<TokenId> tokens;
        const auto count = std::min(batch_size, pieces.size() - begin);
        for (std::size_t index = 0; index < count; ++index) {
            tokens.push_back(static_cast<TokenId>(begin + index));
        }
        const auto decision = session.preview_model(tokens, 4096, FinishReason::OutputLimit);
        require(session.take_tool_calls().empty(), "calls escaped before terminal commit");
        append(observed, session.commit_preview(), !decision.finished());
        begin += decision.accepted_tokens;
        if (decision.finished()) { break; }
    }
    observed.reasoning_tokens = session.reasoning_tokens();
    observed.diagnostics      = session.tool_call_parse_diagnostics();
    observed.calls            = session.take_tool_calls();
    require(session.take_tool_calls().empty(), "tool calls were returned twice");
    return observed;
}

const std::string kValue = "Roma &amp; Ω\n<think>quoted</think> " + std::string(dsml::kCallsClose);
const std::string kCalls =
    std::string(dsml::kCallsOpen) + "\n" + std::string(dsml::kInvokeOpen) + "lookup\">\n" +
    std::string(dsml::kParameterOpen) + "city\" string=\"true\">" + kValue +
    std::string(dsml::kParameterClose) + "\n" + std::string(dsml::kParameterOpen) +
    "data\" string=\"false\">[1,true,null]" + std::string(dsml::kParameterClose) +
    std::string(dsml::kInvokeClose) + std::string(dsml::kInvokeOpen) + "finish\">" +
    std::string(dsml::kInvokeClose) + std::string(dsml::kCallsClose);

void check_calls(const Observed& result) {
    require(result.calls.size() == 2, "DSML call count or atomicity");
    require(result.calls[0].name == "lookup" && result.calls[1].name == "finish", "call order");
    const auto arguments = nlohmann::ordered_json::parse(result.calls[0].arguments_json);
    require(arguments.at("city").get<std::string>() == kValue, "raw tool text changed");
    require(arguments.at("data") == nlohmann::ordered_json::parse("[1,true,null]"), "JSON type");
    require(result.calls[1].arguments_json == "{}", "empty invoke arguments");
    require(result.diagnostics.marker_seen && result.diagnostics.structured_call_count == 2,
            "missing committed parse diagnostics");
    require(result.diagnostics.fallback_reason == ToolCallParseFallbackReason::None &&
                !result.diagnostics.tolerant_recovered &&
                !result.diagnostics.recovered_from_reasoning &&
                result.diagnostics.duplicate_parameters_repaired == 0,
            "unauthorized DSML recovery");
}

void test_thinking_boundaries() {
    const std::string reasoning = "  λόγος\n ";
    const std::string content   = "\n\nrisposta</think>tail";
    const auto generated        = reasoning + "</think>" + content;
    for (std::size_t offset = 0; offset <= generated.size(); ++offset) {
        for (const auto batch : {std::size_t{1}, std::size_t{8}}) {
            const auto result = run(split(generated, offset), true, batch);
            require(result.reasoning == reasoning && result.content == content,
                    "thinking split changed bytes or framing");
            bool saw_content = false;
            for (const auto& delta : result.deltas) {
                if (delta.channel == OutputChannel::Content) { saw_content = true; }
                require(!saw_content || delta.channel == OutputChannel::Content,
                        "reasoning published after content");
            }
        }
        const auto plain = run(split(generated, offset));
        require(plain.reasoning.empty() && plain.content == generated, "thinking-off lost text");
    }
    const auto quoted = run({{"first </think> inline answer"}}, true);
    require(quoted.reasoning == "first " && quoted.content == " inline answer",
            "DeepSeek literal close incorrectly uses Qwen newline qualification");
}

void test_qualified_dsml_boundaries() {
    const std::string prefix = "  risultato\n";
    const auto generated     = prefix + kCalls;
    for (std::size_t offset = 0; offset <= generated.size(); ++offset) {
        for (const auto batch : {std::size_t{1}, std::size_t{8}}) {
            const auto result = run(split(generated, offset, prefix.size()), false, batch);
            require(result.reasoning.empty() && result.content == prefix,
                    "DSML leaked or ate prose");
            check_calls(result);
        }
    }
    std::vector<Piece> bytes;
    for (const auto byte : kCalls) { bytes.push_back(Piece{.bytes = std::string(1, byte)}); }
    bytes.front().calls_begin = 0;
    check_calls(run(bytes));
    check_calls(run(bytes, false, 17));
    const auto value_begin          = kCalls.find(kValue);
    const auto preserved_tool_bytes = run({{kCalls.substr(0, value_begin), false, false, 0},
                                           {kValue, true},
                                           {kCalls.substr(value_begin + kValue.size())}});
    check_calls(preserved_tool_bytes);

    const std::string prose = "example:\n" + kCalls + "\nend example\n";
    auto literal            = run({{prose}});
    require(literal.content == prose && literal.calls.empty() && !literal.diagnostics.marker_seen,
            "unqualified tool example executed");
    const auto mixed = run({{prose}, {kCalls, false, false, 0}});
    require(mixed.content == prose, "literal example before control region changed");
    check_calls(mixed);

    const auto thinking = std::string("r</think>") + kCalls;
    const auto combined = run({{thinking, false, false, std::string("r</think>").size()}}, true);
    require(combined.reasoning == "r" && combined.content.empty(),
            "same-token channel/tool boundary");
    check_calls(combined);
    const auto reasoning_tools = std::string(dsml::kCallsOpen) + std::string(dsml::kInvokeOpen) +
                                 "wait\">" + std::string(dsml::kInvokeClose) +
                                 std::string(dsml::kCallsClose);
    const auto open            = run({{reasoning_tools, false, false, 0}}, true);
    require(open.reasoning == reasoning_tools && open.content.empty() && open.calls.empty() &&
                !open.diagnostics.marker_seen,
            "calls recovered from open thinking");
}

void test_incomplete_eof() {
    for (const auto reason :
         {FinishReason::OutputLimit, FinishReason::ContextCapacity, FinishReason::Cancelled}) {
        const std::string marker = "</think>";
        for (std::size_t length = 0; length < marker.size(); ++length) {
            const auto text = "ragiono" + marker.substr(0, length);
            model::OutputSession session(decoder({{text}}), {}, {}, true);
            const std::array<TokenId, 1> tokens{0};
            static_cast<void>(session.preview_model(tokens, 2, FinishReason::OutputLimit));
            Observed observed;
            append(observed, session.commit_preview());
            const auto decision = session.preview_terminal(reason);
            require(decision.accepted_tokens == 0 && decision.finish_reason == reason,
                    "EOF fabricated accepted tokens");
            append(observed, session.commit_preview());
            require(observed.reasoning == text && observed.content.empty(),
                    "thinking EOF repaired");
        }
        for (std::size_t length = 1; length < kCalls.size(); ++length) {
            const auto text = kCalls.substr(0, length);
            model::OutputSession session(decoder({{text, false, false, 0}}));
            const std::array<TokenId, 1> tokens{0};
            static_cast<void>(session.preview_model(tokens, 2, FinishReason::OutputLimit));
            require(session.commit_preview().empty(), "incomplete DSML leaked before EOF");
            static_cast<void>(session.preview_terminal(reason));
            require(session.take_tool_calls().empty(), "incomplete DSML produced preview calls");
            Observed observed;
            append(observed, session.commit_preview(), false);
            const auto diagnostics = session.tool_call_parse_diagnostics();
            require(observed.content == text && session.take_tool_calls().empty(),
                    "incomplete DSML repaired or discarded");
            require(diagnostics.marker_seen && diagnostics.structured_call_count == 0 &&
                        diagnostics.fallback_reason != ToolCallParseFallbackReason::None &&
                        diagnostics.fallback_reason != ToolCallParseFallbackReason::TruncatedTail &&
                        !diagnostics.tolerant_recovered,
                    "incomplete EOF reported as recovery");
        }
    }
    for (std::size_t length = 1; length < kCalls.size(); ++length) {
        const auto result = run({{kCalls.substr(0, length), false, false, 0}});
        require(result.content == kCalls.substr(0, length) && result.calls.empty(),
                "EOS DSML repair");
    }
}

void test_malformed_atomicity() {
    const auto duplicate = std::string(dsml::kCallsOpen) + std::string(dsml::kInvokeOpen) +
                           "first\">" + std::string(dsml::kInvokeClose) +
                           std::string(dsml::kInvokeOpen) + "second\">" +
                           std::string(dsml::kParameterOpen) + "x\" string=\"false\">1" +
                           std::string(dsml::kParameterClose) + std::string(dsml::kParameterOpen) +
                           "x\" string=\"false\">2" + std::string(dsml::kParameterClose) +
                           std::string(dsml::kInvokeClose) + std::string(dsml::kCallsClose);
    const auto result    = run({{duplicate, false, false, 0}});
    require(result.calls.empty() && result.content == duplicate &&
                result.diagnostics.fallback_reason ==
                    ToolCallParseFallbackReason::DuplicateParameter,
            "malformed suffix published valid prefix or repaired duplicate");
    const auto trailing = run({{kCalls, false, false, 0}, {"unexpected"}});
    require(trailing.calls.empty() && trailing.content == kCalls + "unexpected" &&
                trailing.diagnostics.fallback_reason ==
                    ToolCallParseFallbackReason::TrailingContent,
            "calls published before validating trailing content");
    const auto invalid   = std::string(dsml::kCallsOpen) + std::string(dsml::kInvokeOpen) +
                           "lookup\">" + std::string(dsml::kParameterOpen) +
                           "x\" string=\"false\">not-json" + std::string(dsml::kParameterClose) +
                           std::string(dsml::kInvokeClose) + std::string(dsml::kCallsClose);
    const auto malformed = run({{invalid, false, false, 0}});
    require(malformed.calls.empty() && malformed.content == invalid,
            "invalid JSON turned into string");
}

void test_transactions() {
    model::OutputSession session(
        decoder({{"R</thi"}, {"nk>wrong"}, {"nk>"}, {kCalls, false, false, 0}}), {}, {}, true);
    const std::array<TokenId, 1> first{0};
    static_cast<void>(session.preview_model(first, 10, FinishReason::OutputLimit));
    require(session.reasoning_tokens() == 0, "preview changed committed reasoning accounting");
    Observed observed;
    append(observed, session.commit_preview());
    const std::array<TokenId, 1> rejected{1};
    static_cast<void>(session.preview_model(rejected, 9, FinishReason::OutputLimit));
    session.discard_preview();
    require(session.reasoning_tokens() == 1, "discard changed accounting");
    const std::array<TokenId, 1> close{2};
    const auto decision = session.preview_model(close, 9, FinishReason::OutputLimit);
    require(decision.prefix_execution_split_after == 1, "token-aligned close frontier missing");
    append(observed, session.commit_preview());
    require(observed.reasoning == "R" && observed.content.empty(), "discard leaked content");
    const std::array<TokenId, 1> tools{3};
    static_cast<void>(session.preview_model(tools, 8, FinishReason::OutputLimit));
    session.discard_preview();
    require(!session.tool_call_parse_diagnostics().marker_seen,
            "discard leaked marker diagnostics");
    static_cast<void>(session.preview_model(tools, 8, FinishReason::OutputLimit));
    require(session.commit_preview().empty(), "calls published before turn terminal");
    for (int retry = 0; retry != 2; ++retry) {
        static_cast<void>(session.preview_terminal(FinishReason::OutputLimit));
        require(session.take_tool_calls().empty() &&
                    session.tool_call_parse_diagnostics().structured_call_count == 0,
                "terminal preview exposed calls");
        session.discard_preview();
    }
    model::OutputSession moved(std::move(session));
    static_cast<void>(moved.preview_terminal(FinishReason::OutputLimit));
    append(observed, moved.commit_preview());
    observed.calls       = moved.take_tool_calls();
    observed.diagnostics = moved.tool_call_parse_diagnostics();
    check_calls(observed);
    require(moved.reasoning_tokens() == 2, "discard duplicated reasoning tokens");
    require_throws<std::logic_error>([&] { static_cast<void>(moved.commit_preview()); },
                                     "commit without preview accepted");
    require_throws<std::logic_error>(
        [&] { static_cast<void>(moved.preview_terminal(FinishReason::Cancelled)); },
        "terminal session advanced");

    model::OutputSession mid(decoder({{"r</think>answer"}}), {}, {}, true);
    const auto middle = mid.preview_model(first, 1, FinishReason::ContextCapacity);
    require(!middle.prefix_execution_split_after &&
                middle.finish_reason == FinishReason::ContextCapacity,
            "non-token-aligned execution frontier advertised");
    static_cast<void>(mid.commit_preview());
}

void test_stops_and_utf8() {
    StopPolicy stops;
    stops.strings.push_back(StopString{.text = "STOP"});
    const std::string generated = "answerSTOPdiscard";
    for (std::size_t offset = 0; offset <= generated.size(); ++offset) {
        const auto result = run(split(generated, offset), false, 1, stops);
        require(result.content == "answer", "chunk-split stop string leaked");
    }
    model::OutputSession stopped(decoder({{"xST"}, {"OPignored"}, {"never"}}), stops);
    const std::array<TokenId, 3> ids{0, 1, 2};
    const auto decision = stopped.preview_model(ids, 8, FinishReason::OutputLimit);
    require(decision.accepted_tokens == 2 && decision.finish_reason == FinishReason::StopString &&
                !stopped.matched_stop_string(),
            "stop accepted suffix tokens or exposed preview state");
    static_cast<void>(stopped.commit_preview());
    require(stopped.matched_stop_string() == "STOP", "missing committed stop string");
    stops.strings[0].include_in_output = true;
    require(run({{"xST"}, {"OPignored"}}, false, 1, stops).content == "xSTOP",
            "included stop lost");
    stops.strings[0].include_in_output = false;
    require(run({{"xST"}}, false, 1, stops).content == "xST", "EOF stop prefix lost");
    stops.strings[0].channel = OutputChannel::Reasoning;
    require(run({{"rST"}, {"OP</think>answer"}}, true, 1, stops).reasoning == "r",
            "reasoning stop leaked close or answer");
    require(run({{"rST</think>OPanswer"}}, true, 1, stops).content == "OPanswer",
            "stop matched across channels");
    stops.strings[0] = StopString{.text = "</thi", .channel = OutputChannel::Reasoning};
    model::OutputSession eof_stop(decoder({{"r</thi"}}), stops, {}, true);
    const std::array<TokenId, 1> first{0};
    static_cast<void>(eof_stop.preview_model(first, 2, FinishReason::OutputLimit));
    Observed eof_observed;
    append(eof_observed, eof_stop.commit_preview());
    const auto eof_decision = eof_stop.preview_terminal(FinishReason::OutputLimit);
    require(eof_decision.finish_reason == FinishReason::StopString, "EOF-delayed stop reason lost");
    append(eof_observed, eof_stop.commit_preview());
    require(eof_observed.reasoning == "r" && eof_stop.matched_stop_string() == "</thi",
            "EOF-delayed stop leaked framing prefix");
    stops.strings[0]     = StopString{.text = "Ω"};
    const auto truncated = run({{kCalls, false, false, 0}}, false, 1, stops);
    require(truncated.calls.empty() && truncated.content == kCalls.substr(0, kCalls.find("Ω")),
            "stop inside tool text synthesized a call");

    const std::string text = "Ω🙂café";
    std::vector<Piece> bytes;
    for (const auto byte : text) { bytes.push_back(Piece{.bytes = std::string(1, byte)}); }
    require(run(bytes).content == text, "UTF-8 byte token splits changed content");
    require(run(bytes, true).reasoning == text, "UTF-8 byte token splits changed reasoning");
    model::OutputSession partial(decoder({{std::string("\xf0\x9f", 2)}}));
    const std::array<TokenId, 1> token{0};
    static_cast<void>(partial.preview_model(token, 1, FinishReason::OutputLimit));
    Observed raw;
    append(raw, partial.commit_preview(), false);
    require(raw.content == std::string("\xf0\x9f", 2), "EOF UTF-8 bytes silently repaired");
    const auto open_reasoning = run({{"r"}}, true);
    require(open_reasoning.reasoning_tokens == 2,
            "accepted EOS missing from open-reasoning accounting");

    auto reads = std::make_shared<std::size_t>(0);
    model::OutputSession eos([reads](TokenId token_id) {
        ++*reads;
        if (token_id == 2) { throw std::runtime_error("decoder read past EOS"); }
        return model::DecodedOutputToken{.bytes     = token_id == 0 ? "ok" : "<eos>",
                                         .special   = token_id == 1,
                                         .model_eos = token_id == 1};
    });
    const auto eos_decision = eos.preview_model(ids, 3, FinishReason::OutputLimit);
    require(eos_decision.accepted_tokens == 2 &&
                eos_decision.finish_reason == FinishReason::StopToken && *reads == 2,
            "EOS accepted or decoded excess tokens");
    Observed eos_result;
    append(eos_result, eos.commit_preview());
    require(eos_result.content == "ok", "suppressed EOS leaked");
}

void test_options_and_validation() {
    const std::vector<Piece> pieces{
        {"r"}, {"</think>", true}, {"<hidden>", true}, {kCalls, false, false, 0}};
    const auto normal = run(pieces, true);
    require(normal.reasoning == "r" && normal.content.empty(), "special close was suppressed");
    check_calls(normal);
    OutputOptions preserved;
    preserved.preserve_special_tokens = true;
    const auto special                = run(pieces, true, 1, {}, preserved);
    require(special.content == "<hidden>", "preserve-special option ignored");
    check_calls(special);
    OutputOptions raw;
    raw.raw           = true;
    const auto result = run(pieces, true, 1, {}, raw);
    require(result.reasoning.empty() && result.content == "r</think><hidden>" + kCalls &&
                result.calls.empty() && !result.diagnostics.marker_seen,
            "raw mode interpreted tool/thinking framing");
    StopPolicy explicit_stop;
    explicit_stop.token_ids          = {1};
    explicit_stop.publish_stop_token = true;
    require(run({{"x"}, {"!"}, {"ignored"}}, false, 8, explicit_stop).content == "x!",
            "explicit published stop token ignored");
    StopPolicy no_default;
    no_default.include_model_defaults = false;
    model::OutputSession disabled(decoder({{"<eos>", true, true}}), no_default, preserved);
    const std::array<TokenId, 1> token{0};
    const auto no_eos = disabled.preview_model(token, 1, FinishReason::OutputLimit);
    require(no_eos.finish_reason == FinishReason::OutputLimit, "disabled model stop still active");
    static_cast<void>(disabled.commit_preview());

    const auto decode = decoder({{"text"}, {"bad", false, false, 0}});
    require_throws<std::invalid_argument>(
        [] { model::OutputSession session(model::OutputTokenDecoder{}); }, "empty decoder");
    for (const auto budget : {0U, 1U}) {
        require_throws<std::invalid_argument>(
            [&] {
                model::OutputSession session(decode, {}, {}, true,
                                             ThinkingControlOptions{.budget = budget});
            },
            "unqualified forced thinking budget accepted");
    }
    require_throws<std::invalid_argument>(
        [&] {
            model::OutputSession session(
                decode, {}, {}, true,
                ThinkingControlOptions{.loop = ReasoningLoopAction::Conclude});
        },
        "unqualified loop control accepted");
    require_throws<std::invalid_argument>(
        [&] {
            model::OutputSession session(decode, {}, OutputOptions{.tolerant_tool_calls = true});
        },
        "unauthorized tolerant DSML enabled");
    require_throws<std::invalid_argument>(
        [&] {
            StopPolicy stop;
            stop.strings.push_back(StopString{});
            model::OutputSession session(decode, stop);
        },
        "empty stop string accepted");
    model::OutputSession session(decode);
    require(!session.constrained() && !session.constraint_observation() &&
                session.pending_control_tokens().empty() &&
                session.model_token_budget_remaining(7) == 7,
            "unsupported output capabilities advertised");
    session.validate_generation_capacity(1);
    require_throws<std::logic_error>([&] { static_cast<void>(session.preview_control(token, 1)); },
                                     "invented forced-control suffix");
    require_throws<std::logic_error>([&] { static_cast<void>(session.grammar_masks({}, {})); },
                                     "unsupported grammar masking succeeded");
    require_throws<std::invalid_argument>(
        [&] { static_cast<void>(session.preview_model({}, 1, FinishReason::OutputLimit)); },
        "empty round accepted");
    require_throws<std::invalid_argument>(
        [&] { static_cast<void>(session.preview_model(token, 0, FinishReason::OutputLimit)); },
        "budget overflow accepted");
    require_throws<std::invalid_argument>(
        [&] { static_cast<void>(session.preview_model(token, 1, FinishReason::StopToken)); },
        "invalid limit reason accepted");
    const std::array<TokenId, 1> bad{1};
    require_throws<std::invalid_argument>(
        [&] { static_cast<void>(session.preview_model(bad, 1, FinishReason::OutputLimit)); },
        "bad qualified opener accepted");
    const std::array<TokenId, 2> failing{0, 99};
    require_throws<std::out_of_range>(
        [&] { static_cast<void>(session.preview_model(failing, 4, FinishReason::OutputLimit)); },
        "decoder exception not propagated");
    static_cast<void>(session.preview_model(token, 1, FinishReason::OutputLimit));
    require_throws<std::logic_error>(
        [&] { static_cast<void>(session.preview_model(token, 1, FinishReason::OutputLimit)); },
        "second preview accepted");
    Observed after_failure;
    append(after_failure, session.commit_preview());
    require(after_failure.content == "text", "failed preview leaked bytes");
}

} // namespace

int main() {
    try {
        test_thinking_boundaries();
        test_qualified_dsml_boundaries();
        test_incomplete_eof();
        test_malformed_atomicity();
        test_transactions();
        test_stops_and_utf8();
        test_options_and_validation();
        std::cout << "DeepSeek OutputSession checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "DeepSeek OutputSession failure: " << error.what() << '\n';
        return 1;
    }
}
