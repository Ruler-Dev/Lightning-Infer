#pragma once

#include "text/jinja.h"

#include <infernix/types.h>

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::deepseek_v41::frontend {

inline constexpr std::string_view kBos        = "<｜begin▁of▁sentence｜>";
inline constexpr std::string_view kEos        = "<｜end▁of▁sentence｜>";
inline constexpr std::string_view kThinkOpen  = "<think>";
inline constexpr std::string_view kThinkClose = "</think>";

struct ChatRenderOptions {
    bool add_generation_prompt = true;
    std::optional<bool> enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<int> reasoning_effort_budget;
    bool preserve_thinking = false;
    std::vector<std::string> tool_jsons;
};

struct ReasoningMode {
    bool enabled              = true;
    std::optional<int> budget = 75;
};

struct RenderedChat {
    text::TemplateOutput output;
    bool starts_in_reasoning = false;
};

struct ReasoningText {
    std::string reasoning_content;
    std::string content;
    bool closed = false;
};

[[nodiscard]] ReasoningMode resolve_reasoning(const ChatRenderOptions& options = {});
[[nodiscard]] nlohmann::ordered_json make_chat_context(std::span<const ChatMessage> messages,
                                                       std::string_view tokenizer_config_json,
                                                       const ChatRenderOptions& options = {});
[[nodiscard]] RenderedChat render_chat(const text::JinjaTemplate& chat_template,
                                       std::span<const ChatMessage> messages,
                                       std::string_view tokenizer_config_json,
                                       const ChatRenderOptions& options = {});
[[nodiscard]] ReasoningText split_reasoning(std::string_view generated, bool starts_in_reasoning);

} // namespace infernix::models::deepseek_v41::frontend
