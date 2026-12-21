#include "models/mistral5/config.h"

#include <cmath>
#include <limits>
#include <string>

namespace infernix::models::mistral5 {
namespace {

using artifact::ArtifactError;
using artifact::Json;

const Json& member(const Json& object, const char* name) {
    if (!object.is_object() || !object.contains(name)) {
        throw ArtifactError(std::string("Mistral 5 config: missing ") + name);
    }
    return object.at(name);
}

std::uint32_t integer(const Json& object, const char* name, bool positive = true) {
    const auto number = artifact::require_u64(member(object, name), name, positive);
    if (number > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(name) + ": exceeds u32");
    }
    return static_cast<std::uint32_t>(number);
}

float real(const Json& object, const char* name) {
    const Json& value = member(object, name);
    if (!value.is_number() || !std::isfinite(value.get<float>())) {
        throw ArtifactError(std::string("Mistral 5 config: ") + name + " must be a finite real");
    }
    return value.get<float>();
}

void require(bool condition, const char* message) {
    if (!condition) { throw ArtifactError(std::string("Mistral 5 config: ") + message); }
}

} // namespace

std::uint32_t TextConfig::count(Mixer mixer) const noexcept {
    std::uint32_t out = 0;
    for (const Block& block : blocks) { out += block.mixer == mixer; }
    return out;
}

std::uint32_t TextConfig::count(Ffn ffn) const noexcept {
    std::uint32_t out = 0;
    for (const Block& block : blocks) { out += block.ffn == ffn; }
    return out;
}

TextConfig parse_text_config(const Json& config) {
    require(member(config, "architecture") == "Mistral5ForCausalLM", "unexpected architecture");
    TextConfig out;
    out.vocab_size     = integer(config, "vocab_size");
    out.hidden_size    = integer(config, "hidden_size");
    out.context_length = artifact::require_u64(member(config, "context_length"), "context_length", true);
    out.rms_norm_eps   = real(config, "rms_norm_eps");

    const Json& blocks = member(config, "blocks");
    require(blocks.is_array() && !blocks.empty() && blocks.size() <= 4096, "blocks must be a list");
    for (const Json& record : blocks) {
        const Json& mixer = member(record, "mixer");
        const Json& ffn   = member(record, "ffn");
        Block block;
        if (mixer == "gdp") {
            block.mixer = Mixer::Gdp;
        } else if (mixer == "attention") {
            block.mixer = Mixer::Attention;
        } else {
            require(mixer.is_null(), "unknown mixer");
        }
        if (ffn == "dense") {
            block.ffn = Ffn::Dense;
        } else if (ffn == "moe") {
            block.ffn = Ffn::Moe;
        } else {
            require(ffn.is_null(), "unknown feed-forward");
        }
        require(block.mixer != Mixer::None || block.ffn == Ffn::Dense,
                "a block without a mixer must be a dense feed-forward");
        require(block.ffn != Ffn::Dense || block.mixer == Mixer::None,
                "a dense feed-forward block has no mixer");
        out.blocks.push_back(block);
    }

    const Json& wide = member(config, "wide_residual");
    out.streams      = integer(wide, "count");
    out.max_forget   = real(wide, "max_forget");
    require(out.streams <= 4 && out.max_forget >= 0 && out.max_forget < 1, "wide residual range");

    const Json& gdp           = member(config, "gdp");
    out.gdp.qk_heads          = integer(gdp, "qk_heads");
    out.gdp.qk_head_dim       = integer(gdp, "qk_head_dim");
    out.gdp.v_heads           = integer(gdp, "v_heads");
    out.gdp.v_head_dim        = integer(gdp, "v_head_dim");
    out.gdp.conv_kernel       = integer(gdp, "conv_kernel");
    out.gdp.householder       = integer(gdp, "householder");
    // A JSON null disables clipping. Both GDP kernel paths use zero as the no-floor sentinel.
    if (!member(gdp, "decay_lower_bound").is_null()) {
        out.gdp.decay_lower_bound = real(gdp, "decay_lower_bound");
        require(out.gdp.decay_lower_bound < 0, "mixer decay bound must be negative");
    }
    require(out.gdp.qk_heads == out.gdp.v_heads, "mixer key and value head counts differ");

    const Json& attention      = member(config, "attention");
    out.attention.heads        = integer(attention, "heads");
    out.attention.key_length   = integer(attention, "key_length");
    out.attention.value_length = integer(attention, "value_length");

    const Json& index  = member(config, "index");
    out.index.heads    = integer(index, "heads");
    out.index.head_dim = integer(index, "head_dim");
    out.index.top_k    = integer(index, "top_k");

    const Json& moe      = member(config, "moe");
    if (moe.contains("router_bias_space")) {
        const auto& space = moe.at("router_bias_space");
        require(space == "score" || space == "logit", "unknown router bias space");
        out.moe.score_bias = space == "score";
    }
    out.moe.experts      = integer(moe, "experts");
    out.moe.used         = integer(moe, "used");
    out.moe.latent       = integer(moe, "latent");
    out.moe.width        = integer(moe, "width");
    out.moe.weight_scale = real(moe, "weight_scale");
    out.moe.clamp_scale  = real(moe, "clamp_scale");
    require(out.moe.used <= out.moe.experts, "more experts used than stored");
    require(out.moe.weight_scale > 0 && out.moe.clamp_scale > 0, "MoE scales must be positive");

    out.dense_ffn_width = integer(config, "dense_ffn_width");
    out.mtp_layers      = integer(config, "mtp_layers", false);
    if (config.contains("mtp_shortcut")) {
        const auto& shortcut = config.at("mtp_shortcut");
        require(shortcut.is_boolean(), "invalid MTP shortcut");
        out.mtp_shortcut = shortcut.get<bool>();
        require(!out.mtp_shortcut || out.mtp_layers == 1, "MTP shortcut without predictor");
    }
    require(out.mtp_layers <= 1, "at most one MTP layer");
    require(out.rms_norm_eps > 0, "RMS epsilon must be positive");

    const Json& tokenizer = member(config, "tokenizer");
    out.special_count     = integer(tokenizer, "special_count");
    out.bos_token_id      = static_cast<std::int32_t>(integer(tokenizer, "bos_token_id", false));
    out.eos_token_id      = static_cast<std::int32_t>(integer(tokenizer, "eos_token_id", false));
    require(out.special_count < out.vocab_size &&
                static_cast<std::uint32_t>(out.bos_token_id) < out.special_count &&
                static_cast<std::uint32_t>(out.eos_token_id) < out.special_count,
            "BOS and EOS must be control tokens");
    return out;
}

} // namespace infernix::models::mistral5
