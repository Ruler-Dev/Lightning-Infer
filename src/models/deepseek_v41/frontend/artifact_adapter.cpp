#include "models/deepseek_v41/frontend/artifact_adapter.h"

#include "artifact/reader.h"
#include "models/deepseek_v41/frontend/dsml.h"
#include "models/deepseek_v41/frontend/tokenizer.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {

Frontend make_artifact_frontend(const std::filesystem::path& path, std::uint32_t vocab_size,
                                std::uint32_t max_context,
                                const std::filesystem::path& override_template,
                                bool require_tokenizer) {
    artifact::Reader reader(path);
    const auto& resources = reader.directory().component("text").resources;
    FrontendOptions options{.vocab_size = vocab_size, .max_context = max_context};
    if (!require_tokenizer && !resources.contains("tokenizer.json")) {
        return Frontend(std::move(options));
    }
    const auto resource = [&](std::string_view role, bool required = true) {
        const auto found = resources.find(role);
        if (found == resources.end()) {
            if (required) {
                throw std::invalid_argument("DeepSeek artifact lacks " + std::string(role));
            }
            return std::string{};
        }
        const auto bytes = reader.read_object(found->second);
        return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    const auto tokenizer_json     = resource("tokenizer.json");
    options.tokenizer_config_json = resource("tokenizer_config.json");
    auto generation_json          = resource("generation_config.json", false);
    if (generation_json.empty()) {
        const auto& config = reader.directory().component("text").config;
        if (!config.contains("eos_token_id")) {
            throw std::invalid_argument(
                "DeepSeek artifact has no generation config or EOS metadata");
        }
        generation_json =
            nlohmann::ordered_json{{"eos_token_id", config.at("eos_token_id")}}.dump();
    }
    auto tokenizer = std::make_shared<const frontend::Tokenizer>(frontend::TokenizerResources{
        tokenizer_json, options.tokenizer_config_json, generation_json});
    if (!tokenizer->deepseek_pipeline() || !tokenizer->has_exact_token_domain(vocab_size)) {
        throw std::invalid_argument("DeepSeek requires its exact byte-level tokenizer pipeline and "
                                    "contiguous model token domain");
    }
    const auto generation = nlohmann::ordered_json::parse(generation_json);
    SamplingPreset preset;
    const auto real = [&](const char* name, float fallback) {
        if (!generation.contains(name) || generation.at(name).is_null()) { return fallback; }
        if (!generation.at(name).is_number()) {
            throw std::invalid_argument("DeepSeek generation sampling field must be numeric");
        }
        return generation.at(name).get<float>();
    };
    preset.temperature       = real("temperature", preset.temperature);
    preset.top_p             = real("top_p", preset.top_p);
    preset.min_p             = real("min_p", preset.min_p);
    preset.presence_penalty  = real("presence_penalty", preset.presence_penalty);
    preset.frequency_penalty = real("frequency_penalty", preset.frequency_penalty);
    if (generation.contains("top_k") && !generation.at("top_k").is_null()) {
        if (!generation.at("top_k").is_number_integer()) {
            throw std::invalid_argument("DeepSeek top_k must be integer");
        }
        preset.top_k = generation.at("top_k").get<std::int32_t>();
    }
    options.sampling.thinking = options.sampling.non_thinking = preset;
    options.chat_template_jinja.clear();
    if (!override_template.empty()) {
        std::ifstream source(override_template, std::ios::binary);
        if (!source) { throw std::invalid_argument("cannot read DeepSeek chat template override"); }
        options.chat_template_jinja.assign(std::istreambuf_iterator<char>(source), {});
        if (!source.eof() && source.fail()) {
            throw std::runtime_error("DeepSeek chat template read failed");
        }
    }
    options.default_stop.token_ids.assign(tokenizer->default_stop_token_ids().begin(),
                                          tokenizer->default_stop_token_ids().end());
    options.tokens.encode = [tokenizer](std::string_view text,
                                        std::span<const text::ByteSpan> literal,
                                        std::size_t maximum, const PreparationControl&) {
        return tokenizer
            ->encode_with_boundaries(text, {}, frontend::EncodeOptions{.max_tokens = maximum + 1},
                                     literal)
            .input_ids;
    };
    options.tokens.decode = [tokenizer](TokenId token) {
        const auto decoded        = tokenizer->decoded_token(token);
        const auto& stops         = tokenizer->default_stop_token_ids();
        const bool eos            = std::ranges::find(stops, token) != stops.end();
        const auto control_marker = frontend::kCallsOpen.substr(0, frontend::kCallsOpen.find(' '));
        const bool qualified      = decoded.special && decoded.bytes.starts_with(control_marker) &&
                                    (frontend::kCallsOpen.starts_with(decoded.bytes) ||
                                     decoded.bytes.starts_with(frontend::kCallsOpen));
        return DecodedOutputToken{.bytes     = decoded.bytes,
                                  .special   = decoded.special,
                                  .model_eos = eos,
                                  .qualified_calls_begin =
                                      qualified ? std::optional<std::size_t>(0) : std::nullopt};
    };
    return Frontend(std::move(options));
}

} // namespace infernix::models::deepseek_v41
