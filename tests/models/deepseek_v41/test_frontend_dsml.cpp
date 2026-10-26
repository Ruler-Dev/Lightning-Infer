#include "models/deepseek_v41/frontend/dsml.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

namespace frontend = infernix::models::deepseek_v41::frontend;
using Json         = nlohmann::ordered_json;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

const std::string kTypedCalls = R"(<｜DSML｜ calls>
<｜DSML｜ invoke name="lookup">
<｜DSML｜ parameter name="city" string="true">Roma &amp; "Ω"
linea</｜DSML｜ parameter>
<｜DSML｜ parameter name="number" string="false">-12.5</｜DSML｜ parameter>
<｜DSML｜ parameter name="boolean" string="false">true</｜DSML｜ parameter>
<｜DSML｜ parameter name="nil" string="false">null</｜DSML｜ parameter>
<｜DSML｜ parameter name="array" string="false">[1,"x",false]</｜DSML｜ parameter>
<｜DSML｜ parameter name="object" string="false">{"x":{"y":2}}</｜DSML｜ parameter>
<｜DSML｜ parameter name="empty" string="true"></｜DSML｜ parameter>
</｜DSML｜ invoke>
<｜DSML｜ invoke name="finish">
</｜DSML｜ invoke>
</｜DSML｜ calls>)";

void check_typed_calls() {
    const auto parsed = frontend::parse_dsml_calls(kTypedCalls);
    require(parsed.status == frontend::DsmlStatus::Complete &&
                parsed.error == frontend::DsmlError::None && parsed.tool_calls.size() == 2,
            "two complete calls");
    require(parsed.tool_calls[0].name == "lookup" && parsed.tool_calls[1].name == "finish",
            "call order and names");
    const Json expected{{"city", "Roma &amp; \"Ω\"\nlinea"},
                        {"number", -12.5},
                        {"boolean", true},
                        {"nil", nullptr},
                        {"array", Json::array({1, "x", false})},
                        {"object", {{"x", {{"y", 2}}}}},
                        {"empty", ""}};
    require(Json::parse(parsed.tool_calls[0].arguments_json) == expected,
            "typed arguments; raw strings are neither XML-unescaped nor trimmed");
    require(parsed.tool_calls[1].arguments_json == "{}", "zero parameters");
    require(frontend::parse_dsml_calls(" \r\n\t" + kTypedCalls + "\r\n ").status ==
                frontend::DsmlStatus::Complete,
            "ASCII structural whitespace");
}

void check_prefixes() {
    for (std::size_t length = 0; length < kTypedCalls.size(); ++length) {
        const auto result =
            frontend::parse_dsml_calls(std::string_view(kTypedCalls).substr(0, length));
        require(result.status == frontend::DsmlStatus::Incomplete && result.tool_calls.empty(),
                "proper prefix must withhold every call at byte " + std::to_string(length));
        require(result.error_offset <= length, "error offset stays in byte buffer");
    }
}

void malformed(const std::string& text, frontend::DsmlError error) {
    const auto result = frontend::parse_dsml_calls(text);
    require(result.status == frontend::DsmlStatus::Malformed && result.error == error &&
                result.tool_calls.empty() && result.error_offset <= text.size(),
            "strict malformed input must not expose partial calls");
}

void check_failures() {
    malformed("<｜DSML｜ calls></｜DSML｜ calls>", frontend::DsmlError::EmptyCalls);
    malformed(kTypedCalls + "tail", frontend::DsmlError::TrailingContent);
    malformed("plain answer " + kTypedCalls, frontend::DsmlError::Structure);
    malformed(R"(<｜DSML｜ calls><｜DSML｜ invoke name="">
</｜DSML｜ invoke></｜DSML｜ calls>)",
              frontend::DsmlError::InvalidName);
    malformed(R"(<｜DSML｜ calls><｜DSML｜ invoke name="f">
<｜DSML｜ parameter name="x" string="false">not JSON</｜DSML｜ parameter>
</｜DSML｜ invoke></｜DSML｜ calls>)",
              frontend::DsmlError::InvalidJson);
    malformed(R"(<｜DSML｜ calls><｜DSML｜ invoke name="f">
<｜DSML｜ parameter name="x" string="True">x</｜DSML｜ parameter>
</｜DSML｜ invoke></｜DSML｜ calls>)",
              frontend::DsmlError::InvalidStringFlag);
    malformed(R"(<｜DSML｜ calls><｜DSML｜ invoke name="f">
<｜DSML｜ parameter name="x" string="true">first</｜DSML｜ parameter>
<｜DSML｜ parameter name="x" string="true">second</｜DSML｜ parameter>
</｜DSML｜ invoke></｜DSML｜ calls>)",
              frontend::DsmlError::DuplicateParameter);
    malformed(R"(<｜DSML｜ calls><｜DSML｜ invoke name="f">
<｜DSML｜ parameter string="true" name="x">x</｜DSML｜ parameter>
</｜DSML｜ invoke></｜DSML｜ calls>)",
              frontend::DsmlError::Structure);
    malformed(R"(<｜DSML｜ calls><｜DSML｜ invoke name='f'>
</｜DSML｜ invoke></｜DSML｜ calls>)",
              frontend::DsmlError::Structure);
    malformed(R"(<｜DSML｜ calls><｜DSML｜ invoke name="f"></｜DSML｜ invoke>
<｜DSML｜ invoke name="bad<name"></｜DSML｜ invoke></｜DSML｜ calls>)",
              frontend::DsmlError::InvalidName);
    const std::string invalid_utf8 = std::string(R"(<｜DSML｜ calls><｜DSML｜ invoke name="f">
<｜DSML｜ parameter name="x" string="true">)") +
                                     static_cast<char>(0xff) +
                                     "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
    malformed(invalid_utf8, frontend::DsmlError::InvalidJson);
    require(frontend::parse_dsml_calls(
                R"(<｜DSML｜ calls><｜DSML｜ invoke name="f"></｜DSML｜ invoke>)")
                    .status == frontend::DsmlStatus::Incomplete,
            "missing calls close is not repaired");
}

} // namespace

int main() {
    try {
        check_typed_calls();
        check_prefixes();
        check_failures();
        std::cout << "DeepSeek DSML checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
