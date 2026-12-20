// Runs Mistral 5 on the CPU reference forward: greedy generation from a chat prompt.
//   infernix_mistral5_reference_run <model.infernix> --user TEXT [--system TEXT]
//       [--effort none|low|high|max] [--max-tokens N] [--raw] [--dump FILE]
// --raw encodes TEXT as plain text after <s> instead of a chat turn. --dump writes, per
// position, the token id, the final hidden state and (for generated positions) the logits as
// FP32, for the GPU program to be compared against.
// Slow by design (seconds per token on the full model); it is the numerical oracle.
#include "models/mistral5/frontend/chat.h"
#include "models/mistral5/reference/forward.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace infernix;
using namespace infernix::models::mistral5;

int main(int argc, char** argv) try {
    if (argc < 2) { throw std::runtime_error("usage: <model.infernix> --user TEXT [options]"); }
    std::string user, system, dump;
    ReasoningEffort effort = ReasoningEffort::None;
    int max_tokens = 32;
    bool raw       = false;
    for (int index = 2; index < argc; ++index) {
        const std::string flag = argv[index];
        const auto value = [&] {
            if (index + 1 >= argc) { throw std::runtime_error(flag + " needs a value"); }
            return std::string(argv[++index]);
        };
        if (flag == "--user") { user = value(); }
        else if (flag == "--system") { system = value(); }
        else if (flag == "--dump") { dump = value(); }
        else if (flag == "--max-tokens") { max_tokens = std::stoi(value()); }
        else if (flag == "--raw") { raw = true; }
        else if (flag == "--effort") {
            const std::string name = value();
            effort = name == "none" ? ReasoningEffort::None : name == "low" ? ReasoningEffort::Low
                   : name == "max" ? ReasoningEffort::Max : ReasoningEffort::High;
        } else { throw std::runtime_error("unknown option " + flag); }
    }

    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::time_point since) {
        return std::chrono::duration<double>(Clock::now() - since).count();
    };
    auto start = Clock::now();
    reference::Forward forward(argv[1]);
    const auto& component = forward.reader().directory().component("text");
    const auto vocabulary = forward.reader().read_object(component.resources.at("tekken_vocabulary"));
    const frontend::Tekken tekken({reinterpret_cast<const char*>(vocabulary.data()), vocabulary.size()},
                                  static_cast<int>(forward.config().special_count));

    std::vector<int> prompt;
    if (raw) {
        prompt.push_back(forward.config().bos_token_id);
        tekken.encode(user, prompt);
    } else {
        std::vector<ChatMessage> chat;
        const auto add = [&](ChatRole role, const std::string& text) {
            ChatMessage message;
            message.role = role;
            message.parts.push_back(MessagePart{.kind = MessagePartKind::Text, .text = text});
            chat.push_back(std::move(message));
        };
        if (!system.empty()) { add(ChatRole::System, system); }
        add(ChatRole::User, user);
        prompt = frontend::render_chat(tekken, chat, {.reasoning_effort = effort}).ids;
    }
    std::cerr << "loaded in " << seconds(start) << " s; prompt " << prompt.size() << " tokens:";
    for (const int id : prompt) { std::cerr << ' ' << id; }
    std::cerr << '\n';

    std::ofstream out;
    if (!dump.empty()) { out.open(dump, std::ios::binary); }
    const auto record = [&](int token, const reference::Vector& hidden, const reference::Vector* logits) {
        if (!out.is_open()) { return; }
        const std::int32_t header[2] = {token, logits ? 1 : 0};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        const auto floats = [&](const reference::Vector& values) {
            const std::vector<float> narrow(values.begin(), values.end());
            out.write(reinterpret_cast<const char*>(narrow.data()), static_cast<std::streamsize>(narrow.size() * 4));
        };
        floats(hidden);
        if (logits) { floats(*logits); }
    };

    start = Clock::now();
    for (std::size_t index = 0; index + 1 < prompt.size(); ++index) {
        const auto at = Clock::now();
        record(prompt[index], forward.step(prompt[index]), nullptr);
        std::cerr << "prefill " << index + 1 << '/' << prompt.size() << "  " << seconds(at) << " s\n";
    }
    int token = prompt.back();
    std::vector<int> generated;
    for (int step = 0; step < max_tokens; ++step) {
        const auto at      = Clock::now();
        const auto& hidden = forward.step(token);
        const auto logits  = forward.logits();
        record(token, hidden, &logits);
        token = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        std::cerr << "token " << token << "  " << seconds(at) << " s  ["
                  << std::string(tekken.token_bytes(token)) << "]\n";
        if (token == forward.config().eos_token_id) { break; }
        generated.push_back(token);
    }
    std::cerr << "total " << seconds(start) << " s\n";
    std::cout << tekken.decode(generated, false) << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
