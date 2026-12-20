#include "models/mistral5/frontend/chat.h"

#include <nlohmann/json.hpp>

#include <stdexcept>

namespace infernix::models::mistral5::frontend {
namespace {

using Json = nlohmann::json;

int control(const Tekken& tekken, std::string_view name) {
    const int id = tekken.special_id(name);
    if (id < 0) {
        throw std::runtime_error("Tekken vocabulary lacks the control token " + std::string(name));
    }
    return id;
}

std::string message_text(const ChatMessage& message) {
    std::string out;
    for (const MessagePart& part : message.parts) {
        if (part.kind != MessagePartKind::Text) {
            throw std::invalid_argument("Mistral 5 media input is not available in this build");
        }
        out += part.text;
    }
    return out;
}

bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

std::string trimmed(std::string_view text) {
    while (!text.empty() && is_space(text.front())) { text.remove_prefix(1); }
    while (!text.empty() && is_space(text.back())) { text.remove_suffix(1); }
    return std::string(text);
}

} // namespace

std::string_view reasoning_effort_setting(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::None:
        return {};
    case ReasoningEffort::Minimal:
    case ReasoningEffort::Low:
        return R"({"reasoning_effort": "low"})";
    case ReasoningEffort::Max:
        return R"({"reasoning_effort": "max"})";
    default:
        return R"({"reasoning_effort": "high"})";
    }
}

std::string respace_json(std::string_view json) {
    if (!Json::accept(json)) { throw std::invalid_argument("tool JSON is not valid JSON"); }
    std::string out;
    out.reserve(json.size() + json.size() / 8);
    for (std::size_t at = 0; at < json.size();) {
        const char c = json[at];
        if (c == '"') {
            std::size_t end = at + 1;
            while (json[end] != '"') { end += json[end] == '\\' ? 2 : 1; }
            ++end;
            out += Json(Json::parse(json.substr(at, end - at)).get<std::string>())
                       .dump(-1, ' ', false);
            at = end;
            continue;
        }
        ++at;
        if (is_space(c)) { continue; }
        out.push_back(c);
        if (c == ':' || c == ',') { out.push_back(' '); }
    }
    return out;
}

RenderedChat render_chat(const Tekken& tekken, std::span<const ChatMessage> messages,
                         const ChatRenderOptions& options) {
    RenderedChat out;
    auto& ids = out.ids;
    ids.push_back(control(tekken, "<s>"));

    std::string system;
    bool has_system = false;
    for (const ChatMessage& message : messages) {
        if (message.role != ChatRole::System && message.role != ChatRole::Developer) { continue; }
        if (has_system) { system += "\n\n"; }
        system += message_text(message);
        has_system = true;
    }
    if (has_system) {
        ids.push_back(control(tekken, "[SYSTEM_PROMPT]"));
        tekken.encode(system, ids);
        ids.push_back(control(tekken, "[/SYSTEM_PROMPT]"));
    }

    if (!options.tool_jsons.empty()) {
        std::string tools = "[";
        for (std::size_t index = 0; index < options.tool_jsons.size(); ++index) {
            const std::string& tool = options.tool_jsons[index];
            const Json parsed       = Json::parse(tool);
            if (!parsed.is_object()) { throw std::invalid_argument("a tool must be a JSON object"); }
            if (index != 0) { tools += ", "; }
            if (parsed.contains("function") && parsed.value("type", "") == "function") {
                tools += respace_json(tool);
            } else {
                tools += R"({"type": "function", "function": )" + respace_json(tool) + "}";
            }
        }
        tools += "]";
        ids.push_back(control(tekken, "[AVAILABLE_TOOLS]"));
        tekken.encode(tools, ids);
        ids.push_back(control(tekken, "[/AVAILABLE_TOOLS]"));
    }

    const std::string_view settings = reasoning_effort_setting(options.reasoning_effort);
    if (!settings.empty()) {
        ids.push_back(control(tekken, "[MODEL_SETTINGS]"));
        tekken.encode(settings, ids);
        ids.push_back(control(tekken, "[/MODEL_SETTINGS]"));
    }

    for (const ChatMessage& message : messages) {
        switch (message.role) {
        case ChatRole::System:
        case ChatRole::Developer:
            break;
        case ChatRole::User:
            ids.push_back(control(tekken, "[INST]"));
            tekken.encode(message_text(message), ids);
            ids.push_back(control(tekken, "[/INST]"));
            break;
        case ChatRole::Tool:
            ids.push_back(control(tekken, "[TOOL_RESULTS]"));
            tekken.encode(message_text(message), ids);
            ids.push_back(control(tekken, "[/TOOL_RESULTS]"));
            break;
        case ChatRole::Assistant:
            if (!message.reasoning_content.empty()) {
                ids.push_back(control(tekken, "[THINK]"));
                tekken.encode(message.reasoning_content, ids);
                ids.push_back(control(tekken, "[/THINK]"));
            }
            tekken.encode(message_text(message), ids);
            for (const ToolCall& call : message.tool_calls) {
                ids.push_back(control(tekken, "[TOOL_CALLS]"));
                tekken.encode(call.name, ids);
                ids.push_back(control(tekken, "[ARGS]"));
                tekken.encode(
                    respace_json(call.arguments_json.empty() ? "{}" : call.arguments_json), ids);
            }
            ids.push_back(control(tekken, "</s>"));
            break;
        }
    }
    if (options.add_generation_prompt && !settings.empty()) {
        ids.push_back(control(tekken, "[THINK]"));
        out.starts_in_reasoning = true;
    }
    return out;
}

GeneratedMessage parse_generated(const Tekken& tekken, std::span<const int> ids,
                                 bool starts_in_reasoning) {
    const int think = control(tekken, "[THINK]"), think_end = control(tekken, "[/THINK]");
    const int calls = control(tekken, "[TOOL_CALLS]"), args = control(tekken, "[ARGS]");
    GeneratedMessage out;
    std::size_t at = 0;
    const auto text_until = [&](auto stop) {
        std::string text;
        while (at < ids.size() && !stop(ids[at])) {
            // A stray control token inside text is kept by name so nothing is lost silently.
            text += tekken.token_bytes(ids[at]);
            ++at;
        }
        return text;
    };

    bool reasoning = starts_in_reasoning;
    if (at < ids.size() && ids[at] == think) {
        reasoning = true;
        ++at;
    }
    if (reasoning) {
        out.reasoning_content = text_until([&](int id) { return id == think_end; });
        if (at == ids.size()) { return out; } // never closed: everything is reasoning
        out.reasoning_closed = true;
        ++at;
    }
    out.content = text_until([&](int id) { return id == calls; });

    const std::size_t section = at;
    while (at < ids.size()) {
        ++at; // [TOOL_CALLS]
        GeneratedToolCall call;
        call.name = trimmed(text_until([&](int id) { return id == args || id == calls; }));
        const bool has_args = at < ids.size() && ids[at] == args;
        if (has_args) {
            ++at;
            call.arguments_json = trimmed(text_until([&](int id) { return id == calls; }));
        }
        const bool object = has_args && !call.arguments_json.empty() &&
                            call.arguments_json.front() == '{' && Json::accept(call.arguments_json);
        if (call.name.empty() || !object) {
            out.tool_calls.clear();
            out.malformed_tool_calls = true;
            for (std::size_t index = section; index < ids.size(); ++index) {
                out.content += tekken.token_bytes(ids[index]);
            }
            return out;
        }
        out.tool_calls.push_back(std::move(call));
    }
    return out;
}

} // namespace infernix::models::mistral5::frontend
