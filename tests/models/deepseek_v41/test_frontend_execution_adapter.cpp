#include "models/deepseek_v41/frontend/execution_adapter.h"
#include "models/deepseek_v41/frontend/dsml.h"

#include <array>
#include <iostream>
#include <stdexcept>

namespace {

using namespace infernix;
namespace model = infernix::models::deepseek_v41;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Action>
void rejects(Action action) {
    try {
        action();
    } catch (const std::exception&) { return; }
    throw std::runtime_error("unsupported frontend behavior accepted");
}

model::FrontendOptions token_options() {
    model::FrontendOptions options;
    options.vocab_size  = 8;
    options.max_context = 16;
    return options;
}

PromptInput input() {
    PromptInput result;
    ChatMessage user;
    MessagePart part;
    part.text = "literal <think> and DSML";
    user.parts.push_back(std::move(part));
    result.messages.push_back(std::move(user));
    return result;
}

void token_only_capabilities() {
    model::Frontend frontend(token_options());
    const auto prepared = frontend.prepare_tokens({0, 7});
    require(prepared.summary().prompt_tokens == 2 && !prepared.summary().has_media,
            "token preparation facts");
    rejects([&] { (void)frontend.prepare_tokens({}); });
    rejects([&] { (void)frontend.prepare_tokens({8}); });
    rejects([&] { (void)frontend.prepare_tokens({-1}); });
    rejects([&] { (void)frontend.prepare_tokens(std::vector<TokenId>(17)); });
    rejects([&] { (void)frontend.tokenize_text("no Qwen tokenizer fallback"); });
    rejects([&] { (void)frontend.prepare(input()); });
    rejects([&] { (void)frontend.make_output_session(prepared, {}); });
}

void reasoning_option_bridge() {
    auto options                  = token_options();
    options.tokenizer_config_json = "{\"bos_token\":\"" + std::string(model::frontend::kBos) +
                                    "\",\"eos_token\":\"" + std::string(model::frontend::kEos) +
                                    "\",\"add_bos_token\":false,\"add_eos_token\":false}";
    options.chat_template_jinja =
        "{{ messages[0].role }}|{% if drop_thinking %}drop{% else %}keep{% endif %}|"
        "{{ reasoning_effort }}|{% if messages[0].content is string %}{{ messages[0].content }}"
        "{% else %}{% for part in messages[0].content %}{{ part.text }}{% endfor %}{% endif %}"
        "<｜Assistant｜>{% if enable_thinking %}<think>{% else %}</think>{% endif %}";
    auto encoded          = std::make_shared<std::string>();
    options.tokens.encode = [encoded](std::string_view bytes, std::span<const text::ByteSpan>,
                                      std::size_t, const PreparationControl&) {
        *encoded = bytes;
        return std::vector<TokenId>{0};
    };
    model::Frontend frontend(std::move(options));
    const auto prepare = [&](PromptInput source, std::string_view expected) {
        (void)frontend.prepare(std::move(source));
        require(*encoded == expected, "reasoning option bridge byte oracle");
    };
    prepare(input(), "user|drop|75|literal <think> and DSML<｜Assistant｜><think>");
    auto medium                                    = input();
    medium.options.reasoning_effort                = ReasoningEffort::Medium;
    auto empty_kwargs                              = input();
    empty_kwargs.options.chat_template_kwargs_json = "{}";
    prepare(std::move(empty_kwargs), "user|drop|75|literal <think> and DSML<｜Assistant｜><think>");
    prepare(std::move(medium), "user|drop|62|literal <think> and DSML<｜Assistant｜><think>");
    auto preserved                      = input();
    preserved.options.preserve_thinking = true;
    prepare(std::move(preserved), "user|keep|75|literal <think> and DSML<｜Assistant｜><think>");
    auto developer                  = input();
    developer.messages.front().role = ChatRole::Developer;
    prepare(std::move(developer), "system|drop|75|literal <think> and DSML<｜Assistant｜><think>");
    for (int budget = 1; budget <= 100; ++budget) {
        for (const bool as_string : {false, true}) {
            auto numeric     = input();
            const auto value = std::to_string(budget);
            numeric.options.chat_template_kwargs_json =
                "{\"reasoning_effort\":" + (as_string ? "\"" + value + "\"" : value) + "}";
            prepare(std::move(numeric),
                    "user|drop|" + value + "|literal <think> and DSML<｜Assistant｜><think>");
        }
    }
    for (const auto* kwargs :
         {"[]", "{\"task\":\"action\"}", "{\"reasoning_effort\":0}", "{\"reasoning_effort\":101}",
          "{\"reasoning_effort\":true}", "{\"reasoning_effort\":1.5}",
          "{\"reasoning_effort\":\"01\"}", "{\"reasoning_effort\":\"medium\"}",
          "{\"reasoning_effort\":50,\"wo_eos\":true}"}) {
        auto invalid                              = input();
        invalid.options.chat_template_kwargs_json = kwargs;
        rejects([&] { (void)frontend.prepare(std::move(invalid)); });
    }
    for (const bool conflicting_enum : {false, true}) {
        auto conflict                              = input();
        conflict.options.chat_template_kwargs_json = "{\"reasoning_effort\":62}";
        if (conflicting_enum) {
            conflict.options.reasoning_effort = ReasoningEffort::Medium;
        } else {
            conflict.options.enable_thinking = false;
        }
        rejects([&] { (void)frontend.prepare(std::move(conflict)); });
    }
}

void chat_and_output_bridge() {
    auto options                  = token_options();
    options.tokenizer_config_json = "{\"bos_token\":\"" + std::string(model::frontend::kBos) +
                                    "\",\"eos_token\":\"" + std::string(model::frontend::kEos) +
                                    "\",\"add_bos_token\":false,\"add_eos_token\":false}";
    options.chat_template_jinja   = "{{ bos_token }}{% for part in messages[0]['content'] %}"
                                    "{{ part.text }}{% endfor %}<｜Assistant｜>{% if "
                                    "enable_thinking %}<think>{% endif %}";
    auto encoded                  = std::make_shared<std::string>();
    auto literal_seen             = std::make_shared<bool>(false);
    options.tokens.encode = [encoded, literal_seen](std::string_view bytes,
                                                    std::span<const text::ByteSpan> literal,
                                                    std::size_t limit, const PreparationControl&) {
        require(limit == 16, "encoder must receive the capacity bound");
        *encoded      = bytes;
        *literal_seen = !literal.empty();
        return std::vector<TokenId>{0};
    };
    const auto calls =
        std::string(model::frontend::kCallsOpen) +
        "<｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"city\" string=\"true\">Roma"
        "</｜DSML｜ parameter></｜DSML｜ invoke>" +
        std::string(model::frontend::kCallsClose);
    const auto pieces = std::make_shared<const std::array<std::string, 5>>(
        std::array<std::string, 5>{"reason", "</think>answer", calls, calls, "eos"});
    options.tokens.decode = [pieces](TokenId token) {
        return model::DecodedOutputToken{
            .bytes                 = pieces->at(token),
            .special               = token == 4,
            .model_eos             = token == 4,
            .qualified_calls_begin = token == 2 ? std::optional<std::size_t>(0) : std::nullopt};
    };
    model::Frontend frontend(std::move(options));
    auto prepared = frontend.prepare(input());
    require(prepared.summary().starts_in_reasoning && *literal_seen &&
                encoded->ends_with("<think>"),
            "chat reasoning and literal origins must reach the tokenizer adapter");
    auto output = frontend.make_output_session(prepared, {});
    const std::array<TokenId, 4> tokens{0, 1, 2, 4};
    const auto decision = output.preview_model(tokens, 10, FinishReason::OutputLimit);
    require(decision.finished(), "model EOS should finish the preview");
    output.discard_preview();
    require(output.take_tool_calls().empty(), "discarded preview must not leak calls");
    (void)output.preview_model(tokens, 10, FinishReason::OutputLimit);
    const auto deltas = output.commit_preview();
    std::string reasoning;
    std::string content;
    for (const auto& delta : deltas) {
        (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
    }
    require(reasoning == "reason" && content == "answer", "reasoning/content channels");
    const auto parsed = output.take_tool_calls();
    require(parsed.size() == 1 && parsed[0].name == "lookup", "qualified DSML decoder handoff");
    auto literal = frontend.make_output_session(frontend.prepare_tokens({0}), {});
    const std::array<TokenId, 2> literal_tokens{3, 4};
    (void)literal.preview_model(literal_tokens, 5, FinishReason::OutputLimit);
    (void)literal.commit_preview();
    require(literal.take_tool_calls().empty(), "literal DSML must not become a tool call");
    ThinkingControlOptions thinking;
    thinking.budget = 1;
    rejects([&] { (void)frontend.make_output_session(prepared, {}, {}, thinking); });
    ToolChoice required;
    required.mode = ToolChoiceMode::Required;
    rejects([&] { (void)frontend.make_output_session(prepared, {}, {}, {}, {}, required); });
    auto nonthinking                    = input();
    nonthinking.options.enable_thinking = false;
    require(!frontend.prepare(std::move(nonthinking)).summary().starts_in_reasoning,
            "nonthinking mode");
    auto medium                     = input();
    medium.options.reasoning_effort = ReasoningEffort::Medium;
    require(frontend.prepare(std::move(medium)).summary().starts_in_reasoning,
            "medium enables reasoning");
    auto tools               = input();
    tools.options.tool_jsons = {"{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}"};
    auto declared            = frontend.prepare(std::move(tools));
    (void)frontend.make_output_session(declared, {});
    PreparationControl expired;
    expired.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    rejects([&] { (void)frontend.prepare(input(), expired); });
}

} // namespace

int main() {
    try {
        token_only_capabilities();
        reasoning_option_bridge();
        chat_and_output_bridge();
        std::cout << "DeepSeek frontend execution bridge checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
