// Mistral 5 text configuration, as tools/convert/mistral5_gguf.py derives it from the GGUF keys.
#pragma once

#include "artifact/schema.h"

#include <cstdint>
#include <vector>

namespace infernix::models::mistral5 {

enum class Mixer : std::uint8_t { None, Gdp, Attention };
enum class Ffn : std::uint8_t { None, Dense, Moe };

// One block of the residual stack: an optional mixer, then an optional feed-forward.
struct Block {
    Mixer mixer = Mixer::None;
    Ffn ffn     = Ffn::None;
};

struct TextConfig {
    std::uint32_t vocab_size     = 0;
    std::uint32_t hidden_size    = 0;
    std::uint64_t context_length = 0;
    float rms_norm_eps           = 0;
    std::vector<Block> blocks;

    // Wide residual: `streams` parallel copies with per-site read, write and retain scalars.
    std::uint32_t streams = 0;
    float max_forget      = 0;

    struct Gdp {
        std::uint32_t qk_heads = 0, qk_head_dim = 0, v_heads = 0, v_head_dim = 0;
        std::uint32_t conv_kernel = 0, householder = 0;
        float decay_lower_bound = 0;
    } gdp;
    struct Attention {
        std::uint32_t heads = 0, key_length = 0, value_length = 0;
    } attention;
    struct Index {
        std::uint32_t heads = 0, head_dim = 0, top_k = 0;
    } index;
    struct Moe {
        std::uint32_t experts = 0, used = 0, latent = 0, width = 0;
        float weight_scale = 0, clamp_scale = 0;
        bool score_bias = false;  // Nano biases sigmoid probabilities, Flash biases logits.
    } moe;
    std::uint32_t dense_ffn_width = 0;
    std::uint32_t mtp_layers      = 0;
    bool mtp_shortcut            = false;

    std::uint32_t special_count = 0;
    std::int32_t bos_token_id   = -1;
    std::int32_t eos_token_id   = -1;

    [[nodiscard]] std::uint32_t count(Mixer mixer) const noexcept;
    [[nodiscard]] std::uint32_t count(Ffn ffn) const noexcept;
};

[[nodiscard]] TextConfig parse_text_config(const artifact::Json& config);

} // namespace infernix::models::mistral5
