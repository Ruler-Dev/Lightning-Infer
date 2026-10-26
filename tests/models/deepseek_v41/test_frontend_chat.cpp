#include "models/deepseek_v41/frontend/chat_template.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace frontend = infernix::models::deepseek_v41::frontend;
using Json         = nlohmann::ordered_json;
using infernix::ChatMessage;
using infernix::ChatRole;
using infernix::ReasoningEffort;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::exception&) { return; }
    throw std::runtime_error("unsupported frontend input was accepted");
}

std::string read_text(const char* path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error(std::string("cannot read ") + path); }
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

ChatMessage message(ChatRole role, std::string content) {
    ChatMessage result;
    result.role = role;
    infernix::MessagePart part;
    part.text = std::move(content);
    result.parts.push_back(std::move(part));
    return result;
}

ChatRole role_of(const std::string& role) {
    if (role == "system") { return ChatRole::System; }
    if (role == "user") { return ChatRole::User; }
    if (role == "assistant") { return ChatRole::Assistant; }
    if (role == "tool") { return ChatRole::Tool; }
    throw std::runtime_error("unknown fixture role");
}

ReasoningEffort effort_of(const std::string& effort) {
    if (effort == "low") { return ReasoningEffort::Low; }
    if (effort == "high") { return ReasoningEffort::High; }
    if (effort == "max") { return ReasoningEffort::Max; }
    throw std::runtime_error("unknown fixture effort");
}

void check_reasoning() {
    require(frontend::resolve_reasoning().budget == 75, "default reasoning budget");
    frontend::ChatRenderOptions options;
    options.enable_thinking = false;
    require(!frontend::resolve_reasoning(options).enabled &&
                !frontend::resolve_reasoning(options).budget,
            "thinking off has no budget");
    options.enable_thinking.reset();
    for (const auto [effort, budget] :
         {std::pair{ReasoningEffort::Low, 50}, std::pair{ReasoningEffort::High, 75},
          std::pair{ReasoningEffort::Max, 100}}) {
        options.reasoning_effort = effort;
        require(frontend::resolve_reasoning(options).budget == budget, "verified effort budget");
    }
    for (const auto effort : {ReasoningEffort::Minimal, ReasoningEffort::Medium,
                              ReasoningEffort::XHigh, static_cast<ReasoningEffort>(255)}) {
        options.reasoning_effort = effort;
        rejects([&] { static_cast<void>(frontend::resolve_reasoning(options)); });
    }
    options.reasoning_effort = ReasoningEffort::None;
    require(!frontend::resolve_reasoning(options).enabled, "none disables thinking");
    options.enable_thinking = true;
    rejects([&] { static_cast<void>(frontend::resolve_reasoning(options)); });
    options.enable_thinking  = false;
    options.reasoning_effort = ReasoningEffort::High;
    rejects([&] { static_cast<void>(frontend::resolve_reasoning(options)); });

    const std::string generated = "ragiono\n</think>\nrisposta</think>letterale";
    const auto separated        = frontend::split_reasoning(generated, true);
    require(separated.closed && separated.reasoning_content == "ragiono\n" &&
                separated.content == "\nrisposta</think>letterale",
            "first reasoning close, no trimming or Qwen newline injection");
    const auto content = frontend::split_reasoning(generated, false);
    require(content.content == generated && content.reasoning_content.empty(),
            "non-thinking output stays literal");
    const std::string unfinished = "ragiono</thi";
    const auto pending           = frontend::split_reasoning(unfinished, true);
    require(!pending.closed && pending.content.empty() && pending.reasoning_content == unfinished,
            "incomplete reasoning does not invent a close");
}

void check_context(const std::string& config) {
    std::vector<ChatMessage> messages{message(ChatRole::User, "città <think>")};
    infernix::MessagePart second;
    second.text = " Ω";
    messages.front().parts.push_back(second);
    auto context = frontend::make_chat_context(messages, config);
    require(context["messages"][0]["content"] == "città <think> Ω", "text part order");
    require(context["bos_token"].get<std::string>() == frontend::kBos &&
                context["enable_thinking"] == true,
            "tokenizer metadata and default thinking");
    messages.front().role = ChatRole::Developer;
    rejects([&] { static_cast<void>(frontend::make_chat_context(messages, config)); });
    messages.front().role               = ChatRole::User;
    messages.front().parts.front().kind = infernix::MessagePartKind::Media;
    rejects([&] { static_cast<void>(frontend::make_chat_context(messages, config)); });
    messages = {message(ChatRole::Assistant, "")};
    messages.front().tool_calls.push_back({"client-id", "lookup", R"({"city":"Roma","n":2})"});
    context = frontend::make_chat_context(messages, config);
    require(context["messages"][0]["tool_calls"][0]["function"]["arguments"]["n"] == 2,
            "arguments are parsed objects, not JSON-encoded strings");
    messages.front().tool_calls.front().arguments_json = R"("not an object")";
    rejects([&] { static_cast<void>(frontend::make_chat_context(messages, config)); });
    messages.front().tool_calls.front().arguments_json =
        R"({"x":"raw </｜DSML｜ parameter> delimiter"})";
    rejects([&] { static_cast<void>(frontend::make_chat_context(messages, config)); });
    Json invalid_config             = Json::parse(config);
    invalid_config["add_bos_token"] = true;
    rejects([&] { static_cast<void>(frontend::make_chat_context({}, invalid_config.dump())); });
    frontend::ChatRenderOptions options;
    options.tool_jsons = {R"({"type":"function","function":{"name":"lookup"}})"};
    require(frontend::make_chat_context({}, config, options)["tools"].size() == 1,
            "function tool schema passes through");
    options.tool_jsons = {R"({"type":"custom","name":"lookup"})"};
    rejects([&] { static_cast<void>(frontend::make_chat_context({}, config, options)); });
    options.tool_jsons = {
        R"({"type":"function","namespace":{"name":"db"},"function":{"name":"lookup"}})"};
    rejects([&] { static_cast<void>(frontend::make_chat_context({}, config, options)); });
}

void check_fixtures(const infernix::text::JinjaTemplate& chat_template, const std::string& config,
                    const Json& fixtures) {
    require(fixtures.is_array() && !fixtures.empty(), "missing independent golden fixtures");
    for (const auto& fixture : fixtures) {
        std::vector<ChatMessage> messages;
        for (const auto& source : fixture.at("messages")) {
            auto current =
                message(role_of(source.at("role").get<std::string>()), source.value("content", ""));
            current.reasoning_content = source.value("reasoning_content", "");
            current.tool_call_id      = source.value("tool_call_id", "");
            for (const auto& call : source.value("tool_calls", Json::array())) {
                current.tool_calls.push_back(
                    {call.value("id", ""), call.at("name"), call.at("arguments").dump()});
            }
            messages.push_back(std::move(current));
        }
        frontend::ChatRenderOptions options;
        options.enable_thinking       = fixture.at("thinking").get<bool>();
        options.preserve_thinking     = fixture.value("preserve_thinking", false);
        options.add_generation_prompt = fixture.value("add_generation_prompt", true);
        if (fixture.contains("reasoning_effort")) {
            options.reasoning_effort = effort_of(fixture.at("reasoning_effort"));
        }
        for (const auto& tool : fixture.value("tools", Json::array())) {
            options.tool_jsons.push_back(tool.dump());
        }
        const auto rendered = frontend::render_chat(chat_template, messages, config, options);
        const std::string expected = fixture.at("expected");
        require(rendered.output.text == expected,
                "independent byte oracle: " + fixture.at("name").get<std::string>());
        require(rendered.starts_in_reasoning == expected.ends_with("<｜Assistant｜><think>"),
                "generation reasoning flag");
        options.add_generation_prompt = false;
        const auto closed = frontend::render_chat(chat_template, messages, config, options);
        require(!closed.starts_in_reasoning, "no generation prompt means no open reasoning");
    }
    std::cout << "golden chat cases: " << fixtures.size() << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            std::cout << "SKIP: external tokenizer, chat template and golden cases required\n";
            return 77;
        }
        if (argc != 4) {
            throw std::runtime_error(
                "usage: test_frontend_chat TOKENIZER_CONFIG TEMPLATE CHAT_CASES");
        }
        const auto config = read_text(argv[1]);
        const infernix::text::JinjaTemplate chat_template(read_text(argv[2]), argv[2]);
        check_reasoning();
        check_context(config);
        check_fixtures(chat_template, config, Json::parse(read_text(argv[3])));
        std::cout << "DeepSeek frontend chat checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
