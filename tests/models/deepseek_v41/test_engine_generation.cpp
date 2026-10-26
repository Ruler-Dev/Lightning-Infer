#include "infernix/engine.h"

#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace infernix;

void check_result(const GenerationResult& result, std::string_view label) {
    if (result.generated_token_ids.empty() || result.generated_token_ids.size() > 1 ||
        result.finish_reason == FinishReason::None) {
        throw std::runtime_error("public Engine did not commit one bounded output token");
    }
    std::cout << label << " prompt=" << result.prompt.prompt_tokens
              << " reused=" << result.reused_prompt_tokens
              << " token=" << result.generated_token_ids.front()
              << " finish=" << static_cast<unsigned>(result.finish_reason) << '\n';
}

std::vector<TokenId> parse_ids(std::string_view text) {
    std::vector<TokenId> ids;
    while (!text.empty()) {
        const auto comma  = text.find(',');
        const auto field  = text.substr(0, comma);
        TokenId token     = -1;
        const auto parsed = std::from_chars(field.data(), field.data() + field.size(), token);
        if (parsed.ec != std::errc{} || parsed.ptr != field.data() + field.size() || token < 0) {
            throw std::invalid_argument("invalid --ids token list");
        }
        ids.push_back(token);
        if (comma == std::string_view::npos) { break; }
        text.remove_prefix(comma + 1);
    }
    if (ids.empty() || ids.size() > 6) {
        throw std::invalid_argument("--ids requires one to six IDs");
    }
    return ids;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cout << "skip: supply ARTIFACT [--ids[=0,1,2,3,4,5]] [--prefix] [--raw] [--chat] "
                         "[--italian]\n";
            return 77;
        }
        EngineOptions options;
        options.artifact_path = argv[1];
        options.max_context   = 256;
        options.expert_ram_bytes.reset();
        options.prefill_chunk         = 128;
        options.context_cache.enabled = false;
        bool raw = false, chat = false, italian = false, prefix = false;
        std::vector<TokenId> ids{0, 1, 2, 3, 4, 5};
        for (int argument = 2; argument < argc; ++argument) {
            const std::string_view flag(argv[argument]);
            if (flag == "--ids") { continue; }
            if (flag.starts_with("--ids=")) {
                ids = parse_ids(flag.substr(6));
            } else if (flag.starts_with("--devices=")) {
                const auto ordinals = parse_ids(flag.substr(10));
                options.devices.assign(ordinals.begin(), ordinals.end());
                options.device = options.devices.front();
            } else if (flag.starts_with("--layer-split=")) {
                const auto values = parse_ids(flag.substr(14));
                if (values.size() != 1 || !values[0]) {
                    throw std::invalid_argument("invalid layer split");
                }
                options.layer_split = static_cast<std::uint32_t>(values[0]);
            } else if (flag.starts_with("--chat-template=")) {
                options.chat_template_path = std::string(flag.substr(16));
            } else if (flag == "--prefix") {
                prefix = true;
            } else if (flag == "--raw") {
                raw = true;
            } else if (flag == "--chat") {
                chat = true;
            } else if (flag == "--italian") {
                italian = true;
            } else {
                throw std::invalid_argument("unknown Engine smoke option");
            }
        }
        if (prefix && ids.size() < 2) {
            throw std::invalid_argument("--prefix requires at least two IDs");
        }
        options.context_cache.enabled = prefix;
        Engine engine(options);
        RequestOptions request;
        request.execution.requested_output_tokens = 1;
        request.execution.sampling.temperature    = 0;
        request.execution.allow_prefix_reuse      = prefix;
        const auto baseline = engine.generate(engine.prepare_tokens(ids), request);
        check_result(baseline, "ids");
        const auto repeated = engine.generate(engine.prepare_tokens(ids), request);
        check_result(repeated, "ids-repeat");
        if (baseline.generated_token_ids != repeated.generated_token_ids) {
            throw std::runtime_error("greedy public Engine request reset is not deterministic");
        }
        if (prefix && repeated.reused_prompt_tokens != ids.size() - 1) {
            throw std::runtime_error("public Engine prefix smoke did not restore the P-1 frontier");
        }
        if (raw) {
            auto tokens = engine.tokenize_text("The capital of Italy is");
            check_result(engine.generate(engine.prepare_tokens(std::move(tokens)), request), "raw");
        }
        const auto run_chat = [&](std::string text, std::string_view label) {
            PromptInput input;
            ChatMessage message;
            MessagePart part;
            part.text = std::move(text);
            message.parts.push_back(std::move(part));
            input.messages.push_back(std::move(message));
            input.options.enable_thinking = false;
            check_result(engine.generate(engine.prepare(std::move(input)), request), label);
        };
        if (chat) { run_chat("Reply briefly in English. What is two plus two?", "chat-en"); }
        if (italian) {
            run_chat("Rispondi brevemente in italiano: quanto fa due piu due?", "chat-it");
        }
        (void)engine.memory_summary();
        engine.stop();
        std::cout << "DeepSeek public Engine generation smoke passed; DSML parsing is covered by "
                     "CPU fixtures\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
