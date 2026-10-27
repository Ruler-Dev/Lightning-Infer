#include "models/deepseek_v41/frontend/artifact_adapter.h"
#include "serve/translate.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            std::cout
                << "SKIP: provide ARTIFACT ISTA_TEMPLATE (metadata/resources only, no CUDA)\n";
            return 77;
        }
        using namespace infernix;
        auto frontend =
            models::deepseek_v41::make_artifact_frontend(argv[1], 129280, 4096, argv[2], true);
        const auto plain = frontend.tokenize_text("The capital of France is");
        if (plain.empty() || frontend.default_stop_policy().token_ids != std::vector<TokenId>{1}) {
            throw std::runtime_error("real artifact tokenizer or exact EOS metadata mismatch");
        }
        PromptInput input;
        ChatMessage message;
        message.role = ChatRole::User;
        MessagePart part;
        part.text = "Say hello in Italian.";
        message.parts.push_back(std::move(part));
        input.messages.push_back(std::move(message));
        auto prompt = frontend.prepare(std::move(input));
        if (prompt.token_ids().empty() || prompt.token_ids().front() != 0) {
            throw std::runtime_error("real ISTA chat framing lost exact BOS");
        }
        serve::GenerationRequest wire;
        serve::ChatTurn turn;
        turn.content.push_back({.text = "Say hello in Italian."});
        wire.messages.push_back(std::move(turn));
        const auto default_semantics = serve::resolve_prompt_semantics(wire, {}, true);
        auto served = frontend.prepare(serve::to_prompt_input(wire, default_semantics, {}));
        if (!std::ranges::equal(served.token_ids(), prompt.token_ids())) {
            throw std::runtime_error("default serving kwargs changed ISTA tokenization");
        }
        wire.chat_template_kwargs_json = R"({"reasoning_effort":62})";
        const auto numeric             = serve::resolve_prompt_semantics(wire, {}, true);
        auto served_numeric = frontend.prepare(serve::to_prompt_input(wire, numeric, {}));
        if (served_numeric.token_ids().empty() || served_numeric.token_ids().front() != 0 ||
            std::ranges::equal(served_numeric.token_ids(), prompt.token_ids())) {
            throw std::runtime_error("numeric serving effort did not reach the ISTA frontend");
        }
        std::cout << "artifact_frontend_cpu=PASS chat_tokens=" << prompt.token_ids().size()
                  << " raw_tokens=" << plain.size() << " EOS=1 CUDA=none\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "artifact_frontend_cpu=FAIL " << error.what() << '\n';
        return 1;
    }
}
