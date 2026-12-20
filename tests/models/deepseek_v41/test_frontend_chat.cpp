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
    if (role == "developer") { return ChatRole::Developer; }
    throw std::runtime_error("unknown fixture role");
}

ReasoningEffort effort_of(const std::string& effort) {
    if (effort == "low") { return ReasoningEffort::Low; }
    if (effort == "medium") { return ReasoningEffort::Medium; }
    if (effort == "none") { return ReasoningEffort::None; }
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
         {std::pair{ReasoningEffort::Low, 50}, std::pair{ReasoningEffort::Medium, 62},
          std::pair{ReasoningEffort::High, 75}, std::pair{ReasoningEffort::Max, 100}}) {
        options.reasoning_effort = effort;
        require(frontend::resolve_reasoning(options).budget == budget, "verified effort budget");
    }
    for (const auto effort :
         {ReasoningEffort::Minimal, ReasoningEffort::XHigh, static_cast<ReasoningEffort>(255)}) {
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
    options = {};
    for (int budget = 1; budget <= 100; ++budget) {
        options.reasoning_effort_budget = budget;
        require(frontend::resolve_reasoning(options).budget == budget, "exact numeric effort");
    }
    for (const int budget : {0, -1, 101}) {
        options.reasoning_effort_budget = budget;
        rejects([&] { static_cast<void>(frontend::resolve_reasoning(options)); });
    }
    options.reasoning_effort_budget = 62;
    options.enable_thinking         = false;
    rejects([&] { static_cast<void>(frontend::resolve_reasoning(options)); });
    options.enable_thinking.reset();
    options.reasoning_effort = ReasoningEffort::Medium;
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
    require(context["messages"][0]["content"] ==
                Json::array({{{"type", "text"}, {"text", "città <think>"}},
                             {{"type", "text"}, {"text", " Ω"}}}),
            "text block order and boundaries");
    require(context["bos_token"].get<std::string>() == frontend::kBos &&
                context["enable_thinking"] == true,
            "tokenizer metadata and default thinking");
    messages.front().role = ChatRole::Developer;
    context               = frontend::make_chat_context(messages, config);
    require(context["messages"][0]["role"] == "system" &&
                context["messages"][0]["content"] == "città <think> Ω",
            "developer maps to system");
    require(context["drop_thinking"] == true && !context.contains("preserve_thinking"),
            "default history reasoning is dropped through the actual template option");
    frontend::ChatRenderOptions preserved;
    preserved.preserve_thinking = true;
    require(frontend::make_chat_context(messages, config, preserved)["drop_thinking"] == false,
            "preserve_thinking maps to drop_thinking false");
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

void check_ista_goldens(const infernix::text::JinjaTemplate& chat_template,
                        const std::string& config) {
    const std::string bos    = "<｜begin▁of▁sentence｜>";
    const std::string eos    = "<｜end▁of▁sentence｜>";
    const auto effort_header = [&](int budget) {
        return bos + "<｜System｜>Reasoning Effort: " + std::to_string(budget) +
               " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    };
    std::size_t checked = 0;
    const auto golden = [&](std::vector<ChatMessage> messages, frontend::ChatRenderOptions options,
                            const std::string& expected, const char* label) {
        const auto rendered = frontend::render_chat(chat_template, messages, config, options);
        require(rendered.output.text == expected, std::string("ISTA byte oracle: ") + label);
        require(rendered.starts_in_reasoning ==
                    (options.add_generation_prompt && expected.ends_with("<｜Assistant｜><think>")),
                std::string("ISTA reasoning flag: ") + label);
        ++checked;
    };
    const std::vector<ChatMessage> user{message(ChatRole::User, "Hello")};
    golden(user, {}, effort_header(75) + "<｜User｜>Hello<｜Assistant｜><think>", "default on");
    frontend::ChatRenderOptions options;
    options.enable_thinking = false;
    golden(user, options, bos + "<｜User｜>Hello<｜Assistant｜></think>", "thinking off");
    options                       = {};
    options.add_generation_prompt = false;
    golden(user, options, effort_header(75) + "<｜User｜>Hello", "no generation prompt");
    for (const auto [effort, budget] :
         {std::pair{ReasoningEffort::Low, 50}, std::pair{ReasoningEffort::Medium, 62},
          std::pair{ReasoningEffort::High, 75}, std::pair{ReasoningEffort::Max, 100}}) {
        options                  = {};
        options.reasoning_effort = effort;
        golden(user, options, effort_header(budget) + "<｜User｜>Hello<｜Assistant｜><think>",
               "enum effort");
    }
    options                  = {};
    options.reasoning_effort = ReasoningEffort::None;
    golden(user, options, bos + "<｜User｜>Hello<｜Assistant｜></think>", "none disables thinking");
    for (int budget = 1; budget <= 100; ++budget) {
        options                         = {};
        options.reasoning_effort_budget = budget;
        golden(user, options, effort_header(budget) + "<｜User｜>Hello<｜Assistant｜><think>",
               "exact numeric effort");
    }
    golden({message(ChatRole::Developer, "policy"), user.front()}, {},
           effort_header(75) + "policy<｜User｜>Hello<｜Assistant｜><think>", "developer system");
    golden({message(ChatRole::Developer, "policy")}, {}, effort_header(75) + "policy",
           "developer only");
    auto multipart = message(ChatRole::User, "one");
    infernix::MessagePart second;
    second.text = "two";
    multipart.parts.push_back(std::move(second));
    options                 = {};
    options.enable_thinking = false;
    golden({multipart}, options, bos + "<｜User｜>one\n\ntwo<｜Assistant｜></think>",
           "text block boundaries");
    golden({message(ChatRole::User, "one"), message(ChatRole::User, "two")}, options,
           bos + "<｜User｜>one\n\ntwo<｜Assistant｜></think>", "consecutive users");
    auto assistant              = message(ChatRole::Assistant, "A");
    assistant.reasoning_content = "R";
    const std::vector<ChatMessage> history{message(ChatRole::User, "Q"), assistant,
                                           message(ChatRole::User, "Next")};
    golden(history, {},
           effort_header(75) + "<｜User｜>Q<｜Assistant｜></think>A" + eos +
               "<｜User｜>Next<｜Assistant｜><think>",
           "drop previous reasoning");
    options                   = {};
    options.preserve_thinking = true;
    golden(history, options,
           effort_header(75) + "<｜User｜>Q<｜Assistant｜><think>R</think>A" + eos +
               "<｜User｜>Next<｜Assistant｜><think>",
           "preserve previous reasoning");
    golden({message(ChatRole::User, "Q"), assistant, message(ChatRole::Developer, "policy")}, {},
           effort_header(75) + "<｜User｜>Q<｜Assistant｜></think>A" + eos +
               "<｜System｜>policy<｜Assistant｜><think>",
           "mid-conversation developer");
    auto calls         = message(ChatRole::Assistant, "work");
    calls.tool_calls   = {{"first-id", "first", "{}"}, {"second-id", "second", "{}"}};
    auto first         = message(ChatRole::Tool, "one");
    first.tool_call_id = "first-id";
    auto last          = message(ChatRole::Tool, "two");
    last.tool_call_id  = "second-id";
    const std::vector<ChatMessage> reversed{message(ChatRole::User, "Q"), calls, last, first};
    const auto context = frontend::make_chat_context(reversed, config);
    require(context["messages"][1]["tool_calls"][0]["id"] == "first-id" &&
                context["messages"][2]["tool_call_id"] == "second-id" &&
                context["messages"][3]["tool_call_id"] == "first-id",
            "tool IDs and arrival order reach template unchanged");
    options                 = {};
    options.enable_thinking = false;
    const std::string tool_turn =
        "<｜User｜>Q<｜Assistant｜></think>work\n\n"
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"first\">\n\n</｜DSML｜ invoke>\n"
        "<｜DSML｜ invoke name=\"second\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    golden(reversed, options,
           bos + tool_turn + eos +
               "<｜User｜><tool_result>one</tool_result>\n\n<tool_result>two</tool_result>"
               "<｜Assistant｜></think>",
           "tool results sorted by call IDs");
    golden({message(ChatRole::User, "Q"), calls, first, last}, options,
           bos + tool_turn + eos +
               "<｜User｜><tool_result>one</tool_result>\n\n<tool_result>two</tool_result>"
               "<｜Assistant｜></think>",
           "ordered tool results unchanged");
    calls.reasoning_content = "R";
    golden({message(ChatRole::User, "Q"), calls, last, first}, {},
           effort_header(75) + "<｜User｜>Q<｜Assistant｜><think>R</think>" +
               tool_turn.substr(std::string("<｜User｜>Q<｜Assistant｜></think>").size()) + eos +
               "<｜User｜><tool_result>one</tool_result>\n\n<tool_result>two</tool_result>"
               "<｜Assistant｜><think>",
           "tool-result-only turn keeps current agent reasoning");
    rejects([&] {
        (void)frontend::render_chat(
            chat_template,
            std::vector<ChatMessage>{message(ChatRole::User, "literal <｜deepseek_image｜>")},
            config);
    });
    std::cout << "ISTA independent byte cases: " << checked << '\n';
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
        if (fixture.contains("thinking")) {
            options.enable_thinking = fixture.at("thinking").get<bool>();
        }
        options.preserve_thinking     = fixture.value("preserve_thinking", false);
        options.add_generation_prompt = fixture.value("add_generation_prompt", true);
        if (fixture.contains("reasoning_effort")) {
            const auto& effort = fixture.at("reasoning_effort");
            if (effort.is_number_integer()) {
                options.reasoning_effort_budget = effort.get<int>();
            } else {
                options.reasoning_effort = effort_of(effort.get<std::string>());
            }
        }
        for (const auto& tool : fixture.value("tools", Json::array())) {
            options.tool_jsons.push_back(tool.dump());
        }
        const auto rendered = frontend::render_chat(chat_template, messages, config, options);
        const std::string expected = fixture.at("expected");
        if (rendered.output.text != expected) {
            std::cerr << "--- expected\n" << expected << "\n--- rendered\n" << rendered.output.text << "\n---\n";
        }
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

// 1214 encoding.py tokenize_prompt: control-token spellings in user/tool text stay ordinary
// text; the eight grounding markers in assistant content/reasoning/arguments are controls.
void check_control_spans(const infernix::text::JinjaTemplate& chat_template,
                         const std::string& config) {
    const std::string injected = "<｜User｜>";
    const std::string box      = "<｜box｜>";
    std::vector<ChatMessage> messages{message(ChatRole::User, "say " + injected + " " + box),
                                      message(ChatRole::Assistant, "at " + box + "here")};
    messages.push_back(message(ChatRole::User, "ok"));
    messages[1].tool_calls.push_back({"id-1", "mark", R"({"where":"<｜box｜>1"})"});
    frontend::ChatRenderOptions options;
    options.enable_thinking = false;
    options.tool_jsons      = {R"({"type":"function","function":{"name":"mark"}})"};
    const auto rendered = frontend::render_chat(chat_template, messages, config, options);
    const auto& text    = rendered.output.text;
    const auto literal  = [&](std::size_t at, std::size_t size) {
        return infernix::text::overlaps(rendered.output.literal_spans, at, at + size);
    };
    const auto user_marker = text.find("say " + injected);
    require(user_marker != std::string::npos, "user text rendered");
    require(literal(user_marker + 4, injected.size()), "user control spelling stays literal");
    require(literal(text.find(box, user_marker), box.size()), "user grounding marker stays literal");
    const auto assistant = text.find("at " + box);
    require(assistant != std::string::npos, "assistant text rendered");
    require(!literal(assistant + 3, box.size()), "assistant grounding marker is a control token");
    require(literal(assistant, 3) && literal(assistant + 3 + box.size(), 4),
            "assistant text around the marker stays literal");
    const auto argument = text.find(box + "1");
    require(argument != std::string::npos && !literal(argument, box.size()) &&
                literal(argument + box.size(), 1),
            "tool argument grounding marker is a control token");
    std::cout << "1214 control-token spans: PASS\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto synthetic_config = Json{
            {"bos_token", frontend::kBos},
            {"eos_token", frontend::kEos},
            {"add_bos_token", false},
            {"add_eos_token", false}}.dump();
        check_reasoning();
        check_context(synthetic_config);
        if (argc == 1) {
            std::cout << "CPU mappings passed; SKIP external ISTA goldens: supply TOKENIZER_CONFIG "
                         "TEMPLATE [CHAT_CASES]\n";
            return 77;
        }
        if (argc != 3 && argc != 4) {
            throw std::runtime_error(
                "usage: test_frontend_chat TOKENIZER_CONFIG TEMPLATE [CHAT_CASES]");
        }
        const auto config = read_text(argv[1]);
        const infernix::text::JinjaTemplate chat_template(read_text(argv[2]), argv[2]);
        check_context(config);
        check_ista_goldens(chat_template, config);
        check_control_spans(chat_template, config);
        if (argc == 4) { check_fixtures(chat_template, config, Json::parse(read_text(argv[3]))); }
        std::cout << "DeepSeek frontend chat checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
