// Tekken tokenizer of Mistral 5: a tiktoken-style rank BPE with no merge list.
//
// The vocabulary comes from the GGUF (`tokenizer.ggml.tokens`, GPT-2 byte-to-unicode strings),
// carried by the artifact as the `tekken_vocabulary` resource. Ids below `special_count` are
// control tokens: ordinary text can never encode to one, whatever it contains. A prompt renderer
// places them by id (`special_id`) between encoded text runs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infernix::models::mistral5::frontend {

class Tekken {
public:
    // `vocabulary`: u32 count, then per token u32 byte length and the GGUF token string.
    Tekken(std::string_view vocabulary, int special_count);

    // Ordinary text (valid UTF-8) appended to `out`.
    void encode(std::string_view text, std::vector<int>& out) const;
    [[nodiscard]] std::vector<int> encode(std::string_view text) const {
        std::vector<int> out;
        encode(text, out);
        return out;
    }

    // Raw bytes of an ordinary token; the literal name of a control token.
    [[nodiscard]] std::string_view token_bytes(int id) const;
    [[nodiscard]] std::string decode(const std::vector<int>& ids, bool skip_special = true) const;

    // Id of a control token by its literal name ("[INST]"), or -1.
    [[nodiscard]] int special_id(std::string_view name) const;
    [[nodiscard]] bool is_special(int id) const noexcept { return id >= 0 && id < special_count_; }
    [[nodiscard]] int special_count() const noexcept { return special_count_; }
    [[nodiscard]] std::size_t vocab_size() const noexcept { return bytes_.size(); }

    // Byte offsets where the pre-tokenizer cuts `text` (ascending, last == text.size()).
    [[nodiscard]] static std::vector<std::size_t> split(std::string_view text);

private:
    struct Hash {
        using is_transparent = void;
        std::size_t operator()(std::string_view value) const noexcept {
            return std::hash<std::string_view>{}(value);
        }
    };
    struct Equal {
        using is_transparent = void;
        bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
    };

    [[nodiscard]] int rank(std::string_view bytes) const;
    void encode_piece(std::string_view piece, std::vector<int>& out) const;

    int special_count_ = 0;
    std::vector<std::string> bytes_;
    std::unordered_map<std::string, int, Hash, Equal> ranks_;    // ordinary tokens, lowest id wins
    std::unordered_map<std::string, int, Hash, Equal> specials_; // control tokens by name
};

} // namespace infernix::models::mistral5::frontend
