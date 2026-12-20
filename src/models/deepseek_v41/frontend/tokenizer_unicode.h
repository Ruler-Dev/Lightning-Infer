// Adapted from ninfer-all 7c80f1553e41c207eff762073f74822accdc832b.
// Changes: isolated DeepSeek namespace and local Unicode category adapter.
#pragma once

#include "text/unicode.h"
#include <utf8proc/utf8proc.h>

namespace infernix::models::deepseek_v41::frontend::tokenizer_unicode {

using namespace infernix::text::unicode_internal;

inline bool is_upper_or_title_letter(std::int32_t codepoint) noexcept {
    const auto category = utf8proc_category(codepoint);
    return category == UTF8PROC_CATEGORY_LU || category == UTF8PROC_CATEGORY_LT;
}

inline bool is_lower_letter(std::int32_t codepoint) noexcept {
    return utf8proc_category(codepoint) == UTF8PROC_CATEGORY_LL;
}

inline bool is_modifier_or_other_letter(std::int32_t codepoint) noexcept {
    const auto category = utf8proc_category(codepoint);
    return category == UTF8PROC_CATEGORY_LM || category == UTF8PROC_CATEGORY_LO;
}

inline bool is_punctuation(std::int32_t codepoint) noexcept {
    switch (utf8proc_category(codepoint)) {
    case UTF8PROC_CATEGORY_PC:
    case UTF8PROC_CATEGORY_PD:
    case UTF8PROC_CATEGORY_PS:
    case UTF8PROC_CATEGORY_PE:
    case UTF8PROC_CATEGORY_PI:
    case UTF8PROC_CATEGORY_PF:
    case UTF8PROC_CATEGORY_PO:
        return true;
    default:
        return false;
    }
}

inline bool is_symbol(std::int32_t codepoint) noexcept {
    switch (utf8proc_category(codepoint)) {
    case UTF8PROC_CATEGORY_SM:
    case UTF8PROC_CATEGORY_SC:
    case UTF8PROC_CATEGORY_SK:
    case UTF8PROC_CATEGORY_SO:
        return true;
    default:
        return false;
    }
}


} // namespace infernix::models::deepseek_v41::frontend::tokenizer_unicode
