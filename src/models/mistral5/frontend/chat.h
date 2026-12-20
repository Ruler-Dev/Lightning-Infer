// Mistral 5 chat prompt (Tekken v15 layout) rendered straight to token ids, and the reverse
// split of generated ids into reasoning, content and tool calls.
//
// Control tokens are placed by id and message text is encoded as ordinary text, so nothing a
// user, a tool result or a replayed assistant turn contains can become a control token.
// Layout, after DwarfStar's render_mistral5_chat_prompt_text (ds4_server.c):
//   <s>[SYSTEM_PROMPT]sys1\n\nsys2[/SYSTEM_PROMPT]
//   [AVAILABLE_TOOLS][{"type": "function", "function": {...}}, ...][/AVAILABLE_TOOLS]
//   [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
//   [INST]user[/INST]
//   [THINK]reasoning[/THINK]content[TOOL_CALLS]name[ARGS]{json}</s>
//   [TOOL_RESULTS]result[/TOOL_RESULTS]
//   [THINK]                                  <- generation prefix when reasoning is on
#pragma once

#include "models/mistral5/frontend/tekken.h"

#include <infernix/types.h>

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::mistral5::frontend {

struct ChatRenderOptions {
    // None omits [MODEL_SETTINGS] and the [THINK] prefix. Minimal and Low render "low", Max
    // renders "max", every other level renders "high" (the model has three levels).
    ReasoningEffort reasoning_effort = ReasoningEffort::High;
    // One JSON object per tool: the function schema, or the {"type":"function",...} wrapper.
    std::vector<std::string> tool_jsons;
    bool add_generation_prompt = true;
};

struct RenderedChat {
    std::vector<int> ids;
    bool starts_in_reasoning = false;
};

struct GeneratedMessage {
    std::string reasoning_content;
    std::string content;
    std::vector<GeneratedToolCall> tool_calls;
    bool reasoning_closed = false;
    // A [TOOL_CALLS] section that is not name[ARGS]{object}: no call is published and the raw
    // text of the section stays in `content`.
    bool malformed_tool_calls = false;
};

[[nodiscard]] std::string_view reasoning_effort_setting(ReasoningEffort effort) noexcept;
// Python json.dumps(ensure_ascii=False) spacing of an already valid JSON value.
[[nodiscard]] std::string respace_json(std::string_view json);
[[nodiscard]] RenderedChat render_chat(const Tekken& tekken, std::span<const ChatMessage> messages,
                                       const ChatRenderOptions& options = {});
// `ids` are the generated tokens, without the prompt and without the final </s>.
[[nodiscard]] GeneratedMessage parse_generated(const Tekken& tekken, std::span<const int> ids,
                                               bool starts_in_reasoning);

} // namespace infernix::models::mistral5::frontend
