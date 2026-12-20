#include "models/deepseek_v41/frontend/dsml.h"

#include <nlohmann/json.hpp>

#include <string>
#include <utility>

namespace infernix::models::deepseek_v41::frontend {
namespace {

using Json = nlohmann::ordered_json;

struct Reader {
    std::string_view input;
    std::size_t offset = 0;
    DsmlStatus status  = DsmlStatus::Complete;
    DsmlError error    = DsmlError::None;

    void whitespace() {
        while (offset < input.size()) {
            const char byte = input[offset];
            if (byte != ' ' && byte != '\n' && byte != '\r' && byte != '\t') { break; }
            ++offset;
        }
    }

    bool fail(DsmlStatus state, DsmlError reason) {
        status = state;
        error  = reason;
        return false;
    }

    bool expect(std::string_view marker, DsmlError reason = DsmlError::Structure) {
        const auto remaining = input.substr(offset);
        if (remaining.starts_with(marker)) {
            offset += marker.size();
            return true;
        }
        return fail(marker.starts_with(remaining) ? DsmlStatus::Incomplete : DsmlStatus::Malformed,
                    reason);
    }

    bool name(std::string& output) {
        const auto begin = offset;
        while (offset < input.size() && input[offset] != '"') {
            const auto byte = static_cast<unsigned char>(input[offset]);
            if (byte < 0x20 || byte == 0x7f || byte == '<' || byte == '>') {
                return fail(DsmlStatus::Malformed, DsmlError::InvalidName);
            }
            ++offset;
        }
        if (offset == input.size()) { return fail(DsmlStatus::Incomplete, DsmlError::InvalidName); }
        if (begin == offset) { return fail(DsmlStatus::Malformed, DsmlError::InvalidName); }
        output = input.substr(begin, offset - begin);
        ++offset;
        return true;
    }

    bool parameter(Json& arguments) {
        std::string key;
        if (!expect(kParameterOpen) || !name(key) || !expect(" string=\"")) { return false; }
        bool string_value = false;
        if (input.substr(offset).starts_with("true\">")) {
            string_value = true;
            offset += 6;
        } else if (!expect("false\">", DsmlError::InvalidStringFlag)) {
            if (status == DsmlStatus::Malformed &&
                std::string_view("true\">").starts_with(input.substr(offset))) {
                status = DsmlStatus::Incomplete;
            }
            return false;
        }
        const auto end = input.find(kParameterClose, offset);
        if (end == std::string_view::npos) {
            return fail(DsmlStatus::Incomplete, DsmlError::Structure);
        }
        const auto value = input.substr(offset, end - offset);
        Json parsed = string_value ? Json(std::string(value)) : Json::parse(value, nullptr, false);
        if (parsed.is_discarded()) { return fail(DsmlStatus::Malformed, DsmlError::InvalidJson); }
        if (arguments.contains(key)) {
            return fail(DsmlStatus::Malformed, DsmlError::DuplicateParameter);
        }
        arguments[std::move(key)] = std::move(parsed);
        offset                    = end + kParameterClose.size();
        return true;
    }

    bool invoke(GeneratedToolCall& call) {
        if (!expect(kInvokeOpen) || !name(call.name) || !expect(">")) { return false; }
        Json arguments = Json::object();
        for (;;) {
            whitespace();
            if (input.substr(offset).starts_with(kInvokeClose)) {
                offset += kInvokeClose.size();
                try {
                    call.arguments_json = arguments.dump();
                    static_cast<void>(Json(call.name).dump());
                } catch (const Json::exception&) {
                    return fail(DsmlStatus::Malformed, DsmlError::InvalidJson);
                }
                return true;
            }
            if (kInvokeClose.starts_with(input.substr(offset))) {
                return fail(DsmlStatus::Incomplete, DsmlError::Structure);
            }
            if (!parameter(arguments)) { return false; }
        }
    }
};

} // namespace

DsmlParseResult parse_dsml_calls(std::string_view block) {
    Reader reader{block};
    std::vector<GeneratedToolCall> calls;
    const auto failed = [&reader]() {
        return DsmlParseResult{reader.status, reader.error, reader.offset, {}};
    };
    reader.whitespace();
    if (!reader.expect(kCallsOpen)) { return failed(); }
    for (;;) {
        reader.whitespace();
        if (block.substr(reader.offset).starts_with(kCallsClose)) {
            if (calls.empty()) {
                reader.fail(DsmlStatus::Malformed, DsmlError::EmptyCalls);
                return failed();
            }
            reader.offset += kCallsClose.size();
            reader.whitespace();
            if (reader.offset != block.size()) {
                reader.fail(DsmlStatus::Malformed, DsmlError::TrailingContent);
                return failed();
            }
            return {DsmlStatus::Complete, DsmlError::None, 0, std::move(calls)};
        }
        if (kCallsClose.starts_with(block.substr(reader.offset))) {
            reader.fail(DsmlStatus::Incomplete, DsmlError::Structure);
            return failed();
        }
        GeneratedToolCall call;
        if (!reader.invoke(call)) { return failed(); }
        calls.push_back(std::move(call));
    }
}

} // namespace infernix::models::deepseek_v41::frontend
