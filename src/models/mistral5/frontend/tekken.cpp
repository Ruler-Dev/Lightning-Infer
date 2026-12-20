#include "models/mistral5/frontend/tekken.h"

#include "text/unicode.h"

#include <utf8proc/utf8proc.h>

#include <cstring>
#include <limits>
#include <stdexcept>

namespace infernix::models::mistral5::frontend {
namespace {

namespace uni = infernix::text::unicode_internal;

constexpr std::string_view kContext = "Tekken text";

// GPT-2 byte-to-unicode: printable bytes stand for themselves, the rest are U+0100 onwards.
std::unordered_map<std::int32_t, unsigned char> byte_decoder() {
    std::unordered_map<std::int32_t, unsigned char> out;
    std::int32_t next = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool printable =
            (byte >= 0x21 && byte <= 0x7e) || (byte >= 0xa1 && byte <= 0xac) || byte >= 0xae;
        out.emplace(printable ? byte : next++, static_cast<unsigned char>(byte));
    }
    return out;
}

std::uint32_t read_u32(std::string_view data, std::size_t& offset) {
    if (data.size() - offset < 4 || offset > data.size()) {
        throw std::runtime_error("Tekken vocabulary resource is truncated");
    }
    std::uint32_t value;
    std::memcpy(&value, data.data() + offset, 4);
    offset += 4;
    return value;
}

struct Char {
    std::int32_t cp  = 0;
    std::size_t next = 0;
    bool letter = false, mark = false, number = false, space = false, upper = false, lower = false;
};

Char char_at(std::string_view text, std::size_t offset) {
    const auto span = uni::utf8_codepoint_at(text, offset, kContext);
    const auto category = utf8proc_category(span.value);
    Char c;
    c.cp     = span.value;
    c.next   = offset + span.length;
    c.letter = uni::is_letter(span.value);
    c.mark   = uni::is_mark(span.value);
    c.number = uni::is_number(span.value);
    // \s of the reference pattern is Unicode White_Space: the Z categories plus NEL (U+0085).
    c.space  = uni::is_whitespace(span.value) || span.value == 0x85;
    c.upper  = category == UTF8PROC_CATEGORY_LU || category == UTF8PROC_CATEGORY_LT;
    c.lower  = category == UTF8PROC_CATEGORY_LL;
    return c;
}

// One of the two ordered word alternatives, U*L+ (require_lower) then U+L*. U is upper and
// title case, L is lower case; uncased letters and marks belong to both. A greedy U* that finds
// no lower-case suffix gives back to the last character that could also serve as L.
std::size_t word_end(std::string_view text, std::size_t begin, bool require_lower) {
    std::size_t last_both = begin, at = begin;
    while (at < text.size()) {
        const Char c = char_at(text, at);
        if (!(c.letter || c.mark) || c.lower) { break; }
        at = c.next;
        if (!c.upper) { last_both = at; }
    }
    if (!require_lower && at == begin) { return begin; }
    const std::size_t split = at;
    while (at < text.size()) {
        const Char c = char_at(text, at);
        if (!(c.letter || c.mark) || c.upper) { break; }
        at = c.next;
    }
    return require_lower && at == split ? last_both : at;
}

std::size_t word(std::string_view text, std::size_t begin, const Char& c) {
    const bool prefix = !c.letter && !c.number && c.cp != '\r' && c.cp != '\n';
    for (int alternative = 0; alternative < 2; ++alternative) {
        if (prefix) {
            const std::size_t end = word_end(text, c.next, alternative == 0);
            if (end > c.next) { return end; }
        }
        if (c.letter || c.mark) {
            const std::size_t end = word_end(text, begin, alternative == 0);
            if (end > begin) { return end; }
        }
    }
    return begin;
}

} // namespace

Tekken::Tekken(std::string_view vocabulary, int special_count) : special_count_(special_count) {
    std::size_t offset = 0;
    const std::uint32_t count = read_u32(vocabulary, offset);
    if (special_count < 0 || static_cast<std::uint32_t>(special_count) > count ||
        count > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("Tekken special count exceeds the vocabulary");
    }
    const auto decoder = byte_decoder();
    bytes_.reserve(count);
    ranks_.reserve(count);
    for (std::uint32_t id = 0; id < count; ++id) {
        const std::uint32_t length = read_u32(vocabulary, offset);
        if (vocabulary.size() - offset < length) {
            throw std::runtime_error("Tekken vocabulary resource is truncated");
        }
        const std::string_view stored = vocabulary.substr(offset, length);
        offset += length;
        if (id < static_cast<std::uint32_t>(special_count)) {
            bytes_.emplace_back(stored);
            specials_.emplace(std::string(stored), static_cast<int>(id));
            continue;
        }
        std::string raw;
        raw.reserve(stored.size());
        for (std::size_t at = 0; at < stored.size();) {
            const auto span = uni::utf8_codepoint_at(stored, at, "Tekken vocabulary");
            const auto found = decoder.find(span.value);
            if (found == decoder.end()) {
                throw std::runtime_error("Tekken vocabulary holds a token outside the byte map");
            }
            raw.push_back(static_cast<char>(found->second));
            at += span.length;
        }
        ranks_.emplace(raw, static_cast<int>(id));
        bytes_.push_back(std::move(raw));
    }
    if (offset != vocabulary.size()) {
        throw std::runtime_error("Tekken vocabulary resource has trailing bytes");
    }
}

int Tekken::rank(std::string_view bytes) const {
    const auto found = ranks_.find(bytes);
    return found == ranks_.end() ? -1 : found->second;
}

void Tekken::encode_piece(std::string_view piece, std::vector<int>& out) const {
    if (const int whole = rank(piece); whole >= 0) {
        out.push_back(whole);
        return;
    }
    // Symbols are adjacent byte ranges of the piece: ends[i] closes symbol i.
    std::vector<std::size_t> ends(piece.size());
    for (std::size_t index = 0; index < piece.size(); ++index) { ends[index] = index + 1; }
    while (ends.size() > 1) {
        int best = std::numeric_limits<int>::max();
        std::size_t best_index = ends.size();
        std::size_t begin = 0;
        for (std::size_t index = 0; index + 1 < ends.size(); ++index) {
            const int value = rank(piece.substr(begin, ends[index + 1] - begin));
            if (value >= 0 && value < best) {
                best       = value;
                best_index = index;
            }
            begin = ends[index];
        }
        if (best_index == ends.size()) { break; }
        ends.erase(ends.begin() + static_cast<std::ptrdiff_t>(best_index));
    }
    std::size_t begin = 0;
    for (const std::size_t end : ends) {
        const int id = rank(piece.substr(begin, end - begin));
        if (id < 0) { throw std::runtime_error("Tekken vocabulary lacks a single-byte token"); }
        out.push_back(id);
        begin = end;
    }
}

std::vector<std::size_t> Tekken::split(std::string_view text) {
    std::vector<std::size_t> cuts;
    std::size_t at = 0;
    while (at < text.size()) {
        const std::size_t start = at;
        const Char current      = char_at(text, at);

        // Digit runs in groups of three counted from the right.
        if (current.number) {
            std::size_t end = at, digits = 0;
            while (end < text.size()) {
                const Char c = char_at(text, end);
                if (!c.number) { break; }
                end = c.next;
                ++digits;
            }
            while (at < end) {
                const std::size_t group = (digits - 1) % 3 + 1;
                for (std::size_t index = 0; index < group; ++index) { at = char_at(text, at).next; }
                cuts.push_back(at);
                digits -= group;
            }
            continue;
        }

        at = word(text, start, current);
        if (at > start) {
            cuts.push_back(at);
            continue;
        }

        // An optional single space, a run that is not space, letter or number, then [\r\n/]*.
        {
            Char first        = current;
            std::size_t begin = start;
            bool valid        = true;
            if (current.cp == ' ') {
                begin = current.next;
                valid = begin < text.size();
                if (valid) { first = char_at(text, begin); }
            }
            if (valid && !first.space && !first.letter && !first.number) {
                at = begin;
                while (at < text.size()) {
                    const Char c = char_at(text, at);
                    if (c.space || c.letter || c.number) { break; }
                    at = c.next;
                }
                while (at < text.size()) {
                    const Char c = char_at(text, at);
                    if (c.cp != '\r' && c.cp != '\n' && c.cp != '/') { break; }
                    at = c.next;
                }
                cuts.push_back(at);
                continue;
            }
        }

        // \s*[\r\n]+ | \s+(?!\S) | \s+
        if (current.space) {
            std::size_t scan = start, last_newline_end = 0, last_begin = start, count = 0;
            while (scan < text.size()) {
                const Char c = char_at(text, scan);
                if (!c.space) { break; }
                last_begin = scan;
                if (c.cp == '\r' || c.cp == '\n') { last_newline_end = c.next; }
                scan = c.next;
                ++count;
            }
            if (last_newline_end != 0) {
                at = last_newline_end;
            } else if (count > 1 && scan < text.size()) {
                at = last_begin;
            } else {
                at = scan;
            }
            cuts.push_back(at);
            continue;
        }

        at = current.next;
        cuts.push_back(at);
    }
    return cuts;
}

void Tekken::encode(std::string_view text, std::vector<int>& out) const {
    std::size_t begin = 0;
    for (const std::size_t end : split(text)) {
        encode_piece(text.substr(begin, end - begin), out);
        begin = end;
    }
}

std::string_view Tekken::token_bytes(int id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= bytes_.size()) {
        throw std::out_of_range("Tekken token id is outside the vocabulary");
    }
    return bytes_[static_cast<std::size_t>(id)];
}

std::string Tekken::decode(const std::vector<int>& ids, bool skip_special) const {
    std::string out;
    for (const int id : ids) {
        if (skip_special && is_special(id)) { continue; }
        out += token_bytes(id);
    }
    return out;
}

int Tekken::special_id(std::string_view name) const {
    const auto found = specials_.find(name);
    return found == specials_.end() ? -1 : found->second;
}

} // namespace infernix::models::mistral5::frontend
