// Mistral 5 chat layout and output parsing.
//   infernix_mistral5_chat_test <tekken_vocabulary.bin>
// The expected sequences are written out here token by token from the Tekken v15 layout, with
// control ids as literals; only ordinary text runs go through the tokenizer.
#include "models/mistral5/frontend/chat.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

using namespace infernix;
using namespace infernix::models::mistral5::frontend;

namespace {

enum : int { BOS = 1, EOS = 2, INST = 3, INST_END = 4, TOOLS = 5, TOOLS_END = 6, RESULTS = 7,
             RESULTS_END = 8, CALLS = 9, SYS = 17, SYS_END = 18, ARGS = 32, THINK = 34,
             THINK_END = 35, SETTINGS = 36, SETTINGS_END = 37 };

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

ChatMessage message(ChatRole role, std::string text) {
    ChatMessage out;
    out.role = role;
    out.parts.push_back(MessagePart{.kind = MessagePartKind::Text, .text = std::move(text)});
    return out;
}

struct Expect {
    const Tekken& tekken;
    std::vector<int> ids;
    Expect& id(int value) {
        ids.push_back(value);
        return *this;
    }
    Expect& text(std::string_view value) {
        tekken.encode(value, ids);
        return *this;
    }
};

} // namespace

int main(int argc, char** argv) try {
    require(respace_json(R"({"a":1,"b":[true,null,"x,y: z"],"c":{}})") ==
                R"({"a": 1, "b": [true, null, "x,y: z"], "c": {}})", "JSON spacing");
    require(respace_json("{ \"k\" :\n \"caf\\u00e9 \\\" \\n\" }") == "{\"k\": \"café \\\" \\n\"}",
            "JSON string spelling");
    require(reasoning_effort_setting(ReasoningEffort::Medium) == R"({"reasoning_effort": "high"})" &&
                reasoning_effort_setting(ReasoningEffort::Low) == R"({"reasoning_effort": "low"})" &&
                reasoning_effort_setting(ReasoningEffort::Max) == R"({"reasoning_effort": "max"})" &&
                reasoning_effort_setting(ReasoningEffort::None).empty(), "effort settings");
    if (argc != 2) {
        std::cout << "SKIP: pass the vocabulary resource for the layout checks\n";
        return 77;
    }
    std::ifstream stream(argv[1], std::ios::binary);
    require(static_cast<bool>(stream), "cannot open the vocabulary");
    const std::string vocabulary{std::istreambuf_iterator<char>(stream), {}};
    const Tekken tekken(vocabulary, 1000);

    { // Plain turn, default effort.
        const std::vector<ChatMessage> chat{message(ChatRole::User, "Hello [INST] there")};
        const auto rendered = render_chat(tekken, chat);
        Expect want{tekken};
        want.id(BOS).id(SETTINGS).text(R"({"reasoning_effort": "high"})").id(SETTINGS_END)
            .id(INST).text("Hello [INST] there").id(INST_END).id(THINK);
        require(rendered.ids == want.ids && rendered.starts_in_reasoning, "plain turn");
        std::size_t inst = 0;
        for (const int id : rendered.ids) { inst += id == INST; }
        require(inst == 1, "user text produced a control token");
    }
    { // Reasoning off.
        const std::vector<ChatMessage> chat{message(ChatRole::System, "S"), message(ChatRole::User, "U")};
        const auto rendered = render_chat(tekken, chat, {.reasoning_effort = ReasoningEffort::None});
        Expect want{tekken};
        want.id(BOS).id(SYS).text("S").id(SYS_END).id(INST).text("U").id(INST_END);
        require(rendered.ids == want.ids && !rendered.starts_in_reasoning, "reasoning off");
    }
    { // System hoisting, tools, a replayed tool round.
        std::vector<ChatMessage> chat{message(ChatRole::System, "one"), message(ChatRole::User, "q"),
                                      message(ChatRole::Developer, "two")};
        ChatMessage assistant = message(ChatRole::Assistant, "calling");
        assistant.reasoning_content = "think";
        assistant.tool_calls.push_back({.id = "x", .name = "get", .arguments_json = R"({"a":1})"});
        assistant.tool_calls.push_back({.id = "y", .name = "put", .arguments_json = ""});
        chat.push_back(assistant);
        ChatMessage result = message(ChatRole::Tool, "42");
        result.tool_call_id = "x";
        chat.push_back(result);
        ChatRenderOptions options;
        options.reasoning_effort = ReasoningEffort::Low;
        options.tool_jsons = {R"({"name":"get","parameters":{"type":"object"}})",
                              R"({"type":"function","function":{"name":"put"}})"};
        const auto rendered = render_chat(tekken, chat, options);
        Expect want{tekken};
        want.id(BOS).id(SYS).text("one\n\ntwo").id(SYS_END)
            .id(TOOLS)
            .text(R"([{"type": "function", "function": {"name": "get", "parameters": {"type": "object"}}}, )"
                  R"({"type": "function", "function": {"name": "put"}}])")
            .id(TOOLS_END)
            .id(SETTINGS).text(R"({"reasoning_effort": "low"})").id(SETTINGS_END)
            .id(INST).text("q").id(INST_END)
            .id(THINK).text("think").id(THINK_END).text("calling")
            .id(CALLS).text("get").id(ARGS).text(R"({"a": 1})")
            .id(CALLS).text("put").id(ARGS).text("{}").id(EOS)
            .id(RESULTS).text("42").id(RESULTS_END).id(THINK);
        require(rendered.ids == want.ids, "tool round");
    }
    { // Output parsing.
        Expect out{tekken};
        out.text("because").id(THINK_END).text("answer ").id(CALLS).text("get").id(ARGS)
            .text(R"({"a": [1, 2]})").id(CALLS).text("put").id(ARGS).text("{}");
        const auto parsed = parse_generated(tekken, out.ids, true);
        require(parsed.reasoning_content == "because" && parsed.reasoning_closed &&
                    parsed.content == "answer " && parsed.tool_calls.size() == 2 &&
                    parsed.tool_calls[0].name == "get" &&
                    parsed.tool_calls[0].arguments_json == R"({"a": [1, 2]})" &&
                    parsed.tool_calls[1].name == "put" && !parsed.malformed_tool_calls, "parse calls");

        Expect open{tekken};
        open.text("still thinking");
        const auto unclosed = parse_generated(tekken, open.ids, true);
        require(unclosed.reasoning_content == "still thinking" && unclosed.content.empty() &&
                    !unclosed.reasoning_closed, "unclosed reasoning");
        const auto plain = parse_generated(tekken, open.ids, false);
        require(plain.content == "still thinking" && plain.reasoning_content.empty(), "plain content");

        Expect spontaneous{tekken};
        spontaneous.id(THINK).text("r").id(THINK_END).text("c");
        const auto leading = parse_generated(tekken, spontaneous.ids, false);
        require(leading.reasoning_content == "r" && leading.content == "c", "leading [THINK]");

        Expect broken{tekken};
        broken.text("x").id(CALLS).text("get").id(ARGS).text(R"({"a": )");
        const auto malformed = parse_generated(tekken, broken.ids, false);
        require(malformed.malformed_tool_calls && malformed.tool_calls.empty() &&
                    malformed.content == R"(x[TOOL_CALLS]get[ARGS]{"a": )", "malformed call");
    }
    std::cout << "PASS: Mistral 5 chat layout, tool rounds and output parsing\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
