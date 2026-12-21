#pragma once

#include "models/mistral5/mtp.h"
#include "models/mistral5/program.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace infernix::models::mistral5 {

inline std::vector<int> read_draft_ids(const std::string& path) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("cannot open draft vocabulary"); }
    std::vector<int> ids;
    for (std::string line; std::getline(in, line);) {
        std::istringstream fields(line.substr(0, line.find('#')));
        while (fields >> std::ws && !fields.eof()) {
            int id;
            if (!(fields >> id)) { throw std::invalid_argument("invalid draft vocabulary"); }
            ids.push_back(id);
        }
    }
    if (in.bad()) { throw std::runtime_error("cannot read draft vocabulary"); }
    return ids;
}

// The anchor is already in result.ids. Append accepted proposals only.
// Return the bonus token picked from all target logits on device.
template<class Trial>
int verify_drafts(Program& program, MtpHead& head, Trial& result, std::size_t limit, int eos,
                   std::vector<float>& hidden, std::vector<float>& first_hidden,
                   std::vector<float>& logits, DecodeOptions decode,
                   std::span<const int> continuation = {}) {
    using Clock = std::chrono::steady_clock;
    const auto ms_since = [](Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    };
    const int known = result.ids.back();
    const auto draft_start = Clock::now();
    const auto count = std::min<std::size_t>(program.window_limit() - 1, limit - result.ids.size() - 1);
    std::vector<int> proposals;
    if (continuation.size() >= count) {
        // Preserve the draft KV for the anchor. Only the target may commit
        // a retrieved token, using exactly the same rollback as MTP.
        head.advance(hidden, known);
        proposals.assign(continuation.begin(), continuation.begin() + count);
    } else {
        proposals = head.predict_chain(hidden, known, count);
    }
    const auto stop = std::find(proposals.begin(), proposals.end(), eos);
    if (stop != proposals.end()) { proposals.erase(stop + 1, proposals.end()); }
    result.offered += static_cast<int>(proposals.size());
    proposals.insert(proposals.begin(), known);
    result.predict_ms += ms_since(draft_start);
    const auto verify_start = Clock::now();
    int bonus = 0;
    const auto kept = program.verify_window(proposals, first_hidden, logits, decode, nullptr, &bonus);
    result.verify_ms += ms_since(verify_start);
    ++result.pairs;
    result.accepted += static_cast<int>(kept - 1);
    const auto advance_start = Clock::now();
    const auto width = hidden.size();
    for (std::size_t i = 1; i < kept; ++i) {
        result.ids.push_back(proposals[i]);
        if (proposals[i] == eos) { break; }
        head.advance(std::span(first_hidden).subspan((i - 1) * width, width), proposals[i]);
    }
    if (result.ids.back() == eos) { return eos; }
    std::copy_n(first_hidden.end() - width, width, hidden.begin());
    result.advance_ms += ms_since(advance_start);
    return bonus;
}

} // namespace infernix::models::mistral5
