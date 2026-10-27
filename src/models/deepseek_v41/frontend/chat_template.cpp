#include "models/deepseek_v41/frontend/chat_template.h"

#include <array>
#include <stdexcept>
#include <utility>

namespace infernix::models::deepseek_v41::frontend {
namespace {

using Json = nlohmann::ordered_json;

std::string token_content(const Json& config, const char* key) {
    const auto& token = config.at(key);
    return token.is_string() ? token.get<std::string>() : token.at("content").get<std::string>();
}

void require_name(std::string_view name) {
    if (name.empty()) { throw std::invalid_argument("empty DSML name"); }
    for (const unsigned char byte : name) {
        if (byte < 0x20 || byte == 0x7f || byte == '"' || byte == '<' || byte == '>') {
            throw std::invalid_argument("name cannot be represented in supported DSML");
        }
    }
}

std::string role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System:
    case ChatRole::Developer:
        return "system";
    case ChatRole::User:
        return "user";
    case ChatRole::Assistant:
        return "assistant";
    case ChatRole::Tool:
        return "tool";
    }
    throw std::invalid_argument("unknown DeepSeek chat role");
}

} // namespace

ReasoningMode resolve_reasoning(const ChatRenderOptions& options) {
    if (options.reasoning_effort_budget) {
        if (options.reasoning_effort || *options.reasoning_effort_budget < 1 ||
            *options.reasoning_effort_budget > 100 ||
            (options.enable_thinking && !*options.enable_thinking)) {
            throw std::invalid_argument("DeepSeek numeric reasoning effort requires thinking, "
                                        "range 1-100, and no enum effort");
        }
        return {true, *options.reasoning_effort_budget};
    }
    if (!options.reasoning_effort) {
        return options.enable_thinking.value_or(true) ? ReasoningMode{}
                                                      : ReasoningMode{false, std::nullopt};
    }
    const bool enabled = *options.reasoning_effort != ReasoningEffort::None;
    if (options.enable_thinking && *options.enable_thinking != enabled) {
        throw std::invalid_argument("reasoning_effort conflicts with enable_thinking");
    }
    switch (*options.reasoning_effort) {
    case ReasoningEffort::None:
        return {false, std::nullopt};
    case ReasoningEffort::Low:
        return {true, 50};
    case ReasoningEffort::Medium:
        return {true, 62};
    case ReasoningEffort::High:
        return {true, 75};
    case ReasoningEffort::Max:
        return {true, 100};
    default:
        throw std::invalid_argument(
            "DeepSeek supports none/low/medium/high/max or numeric effort 1-100");
    }
}

Json make_chat_context(std::span<const ChatMessage> messages,
                       std::string_view tokenizer_config_json, const ChatRenderOptions& options) {
    const Json config = Json::parse(tokenizer_config_json);
    if (!config.is_object() || token_content(config, "bos_token") != kBos ||
        token_content(config, "eos_token") != kEos || config.value("add_bos_token", true) ||
        config.value("add_eos_token", true)) {
        throw std::invalid_argument("unsupported DeepSeek tokenizer framing");
    }
    const auto mode = resolve_reasoning(options);
    Json context{{"bos_token", std::string(kBos)},
                 {"eos_token", std::string(kEos)},
                 {"messages", Json::array()},
                 {"enable_thinking", mode.enabled},
                 {"drop_thinking", !options.preserve_thinking},
                 {"add_generation_prompt", options.add_generation_prompt},
                 {"tools", Json::array()}};
    if (mode.budget) { context["reasoning_effort"] = *mode.budget; }
    for (const auto& message : messages) {
        std::string content;
        Json content_blocks = Json::array();
        for (const auto& part : message.parts) {
            if (part.kind != MessagePartKind::Text) {
                throw std::invalid_argument("DeepSeek media serialization is not verified");
            }
            content += part.text;
            content_blocks.push_back({{"type", "text"}, {"text", part.text}});
        }
        Json encoded{{"role", role_name(message.role)},
                     {"content", message.role == ChatRole::User || message.role == ChatRole::Tool
                                     ? std::move(content_blocks)
                                     : Json(std::move(content))},
                     {"reasoning_content", message.reasoning_content},
                     {"tool_call_id", message.tool_call_id},
                     {"tool_calls", Json::array()}};
        if (!message.tool_calls.empty() && message.role != ChatRole::Assistant) {
            throw std::invalid_argument("tool calls require an assistant message");
        }
        for (const auto& call : message.tool_calls) {
            require_name(call.name);
            Json arguments = Json::parse(call.arguments_json);
            if (!arguments.is_object()) {
                throw std::invalid_argument("DSML history arguments must be a JSON object");
            }
            for (const auto& item : arguments.items()) {
                require_name(item.key());
                if (item.value().is_string() && item.value().get_ref<const std::string&>().find(
                                                    "</｜DSML｜ parameter>") != std::string::npos) {
                    throw std::invalid_argument(
                        "DSML parameter delimiter escaping is not verified");
                }
            }
            encoded["tool_calls"].push_back(
                {{"id", call.id},
                 {"function", {{"name", call.name}, {"arguments", std::move(arguments)}}}});
        }
        context["messages"].push_back(std::move(encoded));
    }
    for (const auto& source : options.tool_jsons) {
        Json tool = Json::parse(source);
        if (!tool.is_object() || (tool.contains("type") && tool.at("type") != "function")) {
            throw std::invalid_argument("DeepSeek requires function tool schemas");
        }
        const auto& function = tool.contains("function") ? tool.at("function") : tool;
        if (tool.contains("namespace") || function.contains("namespace")) {
            throw std::invalid_argument("explicit tool namespaces need official normalization");
        }
        require_name(function.at("name").get<std::string>());
        context["tools"].push_back(std::move(tool));
    }
    return context;
}

RenderedChat render_chat(const text::JinjaTemplate& chat_template,
                         std::span<const ChatMessage> messages,
                         std::string_view tokenizer_config_json, const ChatRenderOptions& options) {
    const Json context = make_chat_context(messages, tokenizer_config_json, options);
    const std::array<std::string, 2> controls{"bos_token", "eos_token"};
    text::TemplateRenderOptions render_options;
    render_options.timestamp               = 0;
    render_options.control_variables       = controls;
    render_options.enable_dict_constructor = true;
    RenderedChat rendered;
    rendered.output = chat_template.render(context, render_options);
    if (options.add_generation_prompt && !messages.empty()) {
        const auto role = messages.back().role;
        const bool opens =
            role == ChatRole::User || role == ChatRole::Tool ||
            ((role == ChatRole::System || role == ChatRole::Developer) && messages.size() > 1);
        rendered.starts_in_reasoning = opens && context.at("enable_thinking").get<bool>() &&
                                       rendered.output.text.ends_with("<｜Assistant｜><think>");
    }
    return rendered;
}

ReasoningText split_reasoning(std::string_view generated, bool starts_in_reasoning) {
    if (!starts_in_reasoning) { return {{}, std::string(generated), false}; }
    const auto close = generated.find(kThinkClose);
    if (close == std::string_view::npos) { return {std::string(generated), {}, false}; }
    return {std::string(generated.substr(0, close)),
            std::string(generated.substr(close + kThinkClose.size())), true};
}

} // namespace infernix::models::deepseek_v41::frontend
