#pragma once

#include <infernix/types.h>

#include <cstddef>
#include <string_view>
#include <vector>

namespace infernix::models::deepseek_v41::frontend {

inline constexpr std::string_view kCallsOpen      = "<｜DSML｜ calls>";
inline constexpr std::string_view kCallsClose     = "</｜DSML｜ calls>";
inline constexpr std::string_view kInvokeOpen     = "<｜DSML｜ invoke name=\"";
inline constexpr std::string_view kInvokeClose    = "</｜DSML｜ invoke>";
inline constexpr std::string_view kParameterOpen  = "<｜DSML｜ parameter name=\"";
inline constexpr std::string_view kParameterClose = "</｜DSML｜ parameter>";

enum class DsmlStatus { Complete, Incomplete, Malformed };

enum class DsmlError {
    None,
    Structure,
    InvalidName,
    InvalidStringFlag,
    InvalidJson,
    DuplicateParameter,
    EmptyCalls,
    TrailingContent,
};

struct DsmlParseResult {
    DsmlStatus status        = DsmlStatus::Incomplete;
    DsmlError error          = DsmlError::None;
    std::size_t error_offset = 0;
    std::vector<GeneratedToolCall> tool_calls;
};

[[nodiscard]] DsmlParseResult parse_dsml_calls(std::string_view block);

} // namespace infernix::models::deepseek_v41::frontend
