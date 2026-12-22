// MTP head qualification, teacher-forced acceptance and paired greedy decode.
// Without --paired, release the target cache before loading the predictor.
// With --paired, compare serial and speculative decode at identical placement.
// --min-margin M adds a third variant that skips verification below logit gap M.
// --policies compares ten exact-greedy proposal policies with one serial baseline.
// --edit-lead N advances N target tokens once before timing the editing interval.
// --edit-prompt PATH compares serial, paired and history-assisted decode on an edit.
// --spin-us U adds a paired trial with a different CPU helper spin budget.
// --chains N adds N-token acceptance traces after all paired timing trials.
//   infernix_mistral5_mtp_test MINI.infernix --oracle
//   infernix_mistral5_mtp_test FLASH.infernix --placement flash.routes --tokens 64 e1.txt e2.txt
//   infernix_mistral5_mtp_test FLASH.infernix --paired --repeat 5 --placement flash.routes --tokens 24 e1.txt e2.txt
#include "core/device.h"
#include "decode_policy.h"
#include "models/deepseek_v41/cpu/canonical_team.h"
#include "models/mistral5/frontend/chat.h"
#include "models/mistral5/mtp.h"
#include "models/mistral5/prompt_lookup.h"
#include "models/mistral5/program.h"
#include "models/mistral5/reference/forward.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <stdexcept>

using namespace infernix;
using namespace infernix::models::mistral5;

namespace {

using Clock = std::chrono::steady_clock;
std::ofstream trace_rows, route_rows;

struct Trace {
    std::vector<std::vector<float>> hidden;
    std::vector<int> committed, prompt;
};

void check(const Model& model, DeviceContext& device, const char* path) {
    PromptLookup probe;
    for (int id : {1, 2, 3, 4, 5, 6, 8, 2, 3, 4, 9, 1, 2, 3, 4}) { probe.append(id); }
    const auto match = probe.lookup();
    if (match.length != 4 || match.continuation.front() != 5) { throw std::runtime_error("history match"); }
    const std::vector<int> example_prompt{1, 2, 3, 4, 5, 6, 8, 2, 3, 4, 9};
    const std::vector<int> ids{1, 2, 3, 4};
    for (auto mode : {bench::Prompt, bench::Suffix, bench::Hybrid, bench::HybridGate}) {
        bench::Selector selector(mode, example_prompt);
        if (selector.propose(ids) != 5) { throw std::runtime_error("history policy mismatch"); }
    }
    bench::Selector recycle(bench::Recycle, example_prompt);
    recycle.observe(4, 7, 42, true, 110);
    if (recycle.propose(ids) != 42 || recycle.propose(ids) >= 0) { throw std::runtime_error("recycle mismatch"); }
    for (auto mode : {bench::Savings, bench::Ucb}) {
        bench::Selector selector(mode, example_prompt);
        for (int i = 0; i < 8; ++i) {
            (void)selector.propose(ids);
            selector.observe(4, 7, -1, true, 110);
        }
        if (selector.should_draft()) { throw std::runtime_error("adaptive policy failed to back off"); }
    }
    bench::Selector calibrated(bench::Calibrated, example_prompt);
    for (int i = 0; i < 2; ++i) {
        (void)calibrated.confident(0.1F, 1);
        calibrated.observe(4, 7, -1, true, 110);
    }
    if (calibrated.confident(0.1F, 1) || !calibrated.confident(4.0F, 1)) {
        throw std::runtime_error("confidence bin mismatch");
    }
    constexpr int steps = 16;
    MtpHead head(model, device, steps);
    MtpHead streamed(model, device, steps, model.config().moe.used);
    reference::Forward oracle(path);
    std::vector<float> h(model.config().hidden_size), got;
    std::vector<int> first;
    double worst = 0;
    for (int pass = 0; pass < 3; ++pass) {
        head.reset();
        streamed.reset();
        oracle.reset();
        for (int t = 0; t < steps; ++t) {
            for (std::size_t j = 0; j < h.size(); ++j) {
                h[j] = static_cast<float>(std::sin((j + 1) * (t + 1) * 0.123));
            }
            const int token = (65 + t * 7) % model.config().vocab_size;
            const auto want = oracle.mtp(h, token);
            // The final pass alternates cache-only rows with full predictions.
            // Compare subsequent logits to the unabridged oracle through sparse selection.
            if (pass == 2 && t % 2 == 0) {
                head.advance(h, token);
                streamed.advance(h, token);
                continue;
            }
            const int id = head.predict(h, token, &got);
            std::vector<float> streamed_logits;
            if (streamed.predict(h, token, &streamed_logits)!=id || streamed.routed()!=head.routed() ||
                std::memcmp(streamed_logits.data(),got.data(),got.size()*sizeof(float))) {
                throw std::runtime_error("MTP expert eviction changed prediction");
            }
            if (id != std::max_element(want.begin(), want.end()) - want.begin() ||
                head.routed() != oracle.trace().experts.at(0) || got.size() != want.size()) {
                throw std::runtime_error("MTP argmax, routing or shape mismatch at " + std::to_string(t));
            }
            double err = 0, norm = 0;
            for (std::size_t j = 0; j < got.size(); ++j) {
                const double delta = got[j] - want[j];
                err += delta * delta;
                norm += want[j] * want[j];
            }
            const double relative = std::sqrt(err / norm);
            if (!(relative < 2e-4)) { throw std::runtime_error("MTP relative logits error " + std::to_string(relative)); }
            worst = std::max(worst, relative);
            if (!pass) { first.push_back(id); }
            else if (first[t] != id) { throw std::runtime_error("MTP reset mismatch"); }
        }
    }
    head.reset();
    oracle.reset();
    if (model.config().moe.used<model.config().moe.experts && streamed.uploads()<=model.config().moe.used) {
        throw std::runtime_error("MTP cache eviction untested");
    }
    const auto drafts = head.predict_chain(h, 65, 4);
    int input = 65;
    auto recurrent = h;
    for (const int draft : drafts) {
        reference::Vector next_hidden;
        const auto scores = oracle.mtp(recurrent, input, &next_hidden);
        input = static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
        if (draft != input) { throw std::runtime_error("MTP recursive draft mismatch"); }
        recurrent.assign(next_hidden.begin(), next_hidden.end());
    }
    oracle.reset();
    (void)oracle.mtp(h, 65);
    const auto replay = oracle.mtp(h, 66);
    if (head.predict(h, 66) != std::max_element(replay.begin(), replay.end()) - replay.begin()) {
        throw std::runtime_error("MTP speculative rows leaked");
    }
    std::cout << "PASS MTP FP64, four drafts and rollback, 16 steps twice plus mixed cache-only rows, routes and argmax equal, worst relative L2 " << worst << '\n';
}

std::vector<std::uint64_t> placement(const std::string& path, const TextConfig& c) {
    std::ifstream in(path, std::ios::binary);
    std::uint32_t header[3]{};
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    const auto experts = c.moe.experts;
    std::vector<std::uint32_t> counts(c.blocks.size() * experts);
    in.read(reinterpret_cast<char*>(counts.data()), static_cast<std::streamsize>(counts.size() * sizeof(counts[0])));
    if (!in || header[0] != 0x4352354DU || header[1] != c.blocks.size() || header[2] != experts) {
        throw std::runtime_error("invalid expert placement");
    }
    std::vector<std::uint64_t> keys;
    for (std::size_t j = 0; j < counts.size(); ++j) {
        if (counts[j]) { keys.push_back(j); }
    }
    std::stable_sort(keys.begin(), keys.end(), [&](auto l, auto r) { return counts[l] > counts[r]; });
    for (auto& key : keys) { key = ((key / experts) << 32) | (key % experts); }
    return keys;
}

std::vector<int> read_prompt(const frontend::Tekken& tekken, const std::string& path, int tokens,
                             std::uint32_t context) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path); }
    ChatMessage user;
    user.role = ChatRole::User;
    user.parts.push_back(MessagePart{.kind = MessagePartKind::Text,
                                     .text = std::string(std::istreambuf_iterator<char>(in), {})});
    const auto prompt = frontend::render_chat(tekken, std::span(&user, 1),
                                              {.reasoning_effort = ReasoningEffort::None}).ids;
    if (prompt.empty() || prompt.size() + tokens > context) { throw std::runtime_error("prompt outside teacher context"); }
    return prompt;
}

Trace teach(Program& program, const Model& model, const frontend::Tekken& tekken,
            const std::string& path, int tokens, std::uint32_t context) {
    const auto prompt = read_prompt(tekken, path, tokens, context);
    program.reset();
    if (prompt.size() > 1) { program.prefill(std::span(prompt).first(prompt.size() - 1)); }
    Trace trace;
    trace.prompt.assign(prompt.begin(), prompt.end());
    std::vector<float> logits;
    int token = prompt.back();
    for (int t = 0; t < tokens; ++t) {
        program.step(token, &trace.hidden.emplace_back(), &logits, {true, true, false, true, true});
        if (route_rows.is_open()) {
            std::size_t row = 0;
            for (std::size_t block = 0; block < model.config().blocks.size(); ++block) {
                if (model.config().blocks[block].ffn != Ffn::Moe) { continue; }
                route_rows << artifact::Json{{"prompt",path},{"step",t},{"block",block},{"ids",program.routed().at(row++)}}.dump() << '\n';
            }
        }
        token = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        trace.committed.push_back(token);
        if (token == model.config().eos_token_id) { break; }
    }
    std::cout << "teacher " << path << " tokens " << trace.committed.size() << " ids";
    for (int id : trace.committed) { std::cout << ' ' << id; }
    std::cout << '\n' << tekken.decode(trace.committed, false) << std::endl;
    return trace;
}

void evaluate(MtpHead& head, const Trace& trace, const std::string& name) {
    head.reset();
    const auto n = trace.committed.size();
    if (n < 2) { throw std::runtime_error("need at least two generated tokens"); }
    std::size_t hits = 0, cycles = 0, accepted = 0, next = 0;
    double elapsed = 0;
    for (std::size_t t = 0; t + 1 < n; ++t) {
        const auto start = Clock::now();
        const int draft = head.predict(trace.hidden[t], trace.committed[t]);
        elapsed += std::chrono::duration<double>(Clock::now() - start).count();
        const bool hit = draft == trace.committed[t + 1];
        hits += hit;
        // A successful cycle consumes both the known token and the draft.
        // Evaluate intermediate rows too so the private KV history stays causal.
        if (t == next) {
            ++cycles;
            accepted += hit;
            next += hit ? 2 : 1;
        }
    }
    std::cout << "MTP " << name << " adjacent hits " << hits << '/' << n - 1
              << ", greedy cycle accepts " << accepted << '/' << cycles
              << ", tokens per paired verification " << 1.0 + double(accepted) / cycles
              << ", trailing singles " << n - next
              << ", isolated head ms/row " << 1000.0 * elapsed / (n - 1) << std::endl;
    // Keep only the known row in the predictor. Every subsequent position
    // receives the teacher state even when a speculative chain matched.
    head.reset();
    PromptLookup lookup;
    for (const int id : trace.prompt) { lookup.append(id); }
    std::size_t proposals = 0, correct_lookup = 0, correct_chain = 0;
    std::vector<std::vector<int>> proposals_by_step(n);
    std::vector<float> margins(n);
    std::vector<std::size_t> lengths(n);
    for (std::size_t t = 0; t + 1 < n; ++t) {
        lookup.append(trace.committed[t]);
        const auto match = lookup.lookup();
        if (match.length >= 4) {
            ++proposals;
            for (std::size_t j = 0; j < std::min<std::size_t>({match.continuation.size(), 8, n - 1 - t}); ++j) {
                if (match.continuation[j] != trace.committed[t + 1 + j]) { break; }
                correct_lookup += j == 0;
                ++correct_chain;
            }
        }
        const auto drafts = head.predict_chain(trace.hidden[t], trace.committed[t], std::min<std::size_t>(4, n - 1 - t));
        proposals_by_step[t] = drafts;
        for (const auto id : drafts) {
            if (trace.committed[t + 1 + lengths[t]] != id) { break; }
            ++lengths[t];
        }
    }
    if (trace_rows.is_open()) {
        head.reset();
        for (std::size_t t = 0; t + 1 < n; ++t) {
            if (head.predict(trace.hidden[t], trace.committed[t], nullptr, &margins[t]) != proposals_by_step[t].front()) {
                throw std::runtime_error("MTP chain changed the following prediction");
            }
        }
        trace_rows << artifact::Json{{"prompt",name},{"input",trace.prompt},{"output",trace.committed},
                                     {"drafts",proposals_by_step},{"margins",margins}}.dump() << std::endl;
        route_rows.flush();
        if (!trace_rows || !route_rows) { throw std::runtime_error("failed to save trace"); }
    }
    std::cout << "lookup " << name << " eligible " << proposals << "/" << n - 1
              << " hits " << correct_lookup << " matched rows incl overlap " << correct_chain << std::endl;
    for (std::size_t k = 1; k <= 4; ++k) {
        std::size_t windows = 0, emitted = 0, correct = 0;
        while (emitted < n) {
            const auto used = std::min(k, lengths[emitted]);
            correct += used;
            emitted += 1 + used;
            ++windows;
        }
        std::cout << "chain " << name << " depth " << k << " windows " << windows << " accepted " << correct
                  << " tokens/window " << double(n) / windows << std::endl;
    }
}

// Outside the timed runs, force a rejection followed by acceptance.
// Compare the next row too so leaked recurrent state cannot go unnoticed.
void audit_pairs(Program& program, std::span<const int> prompt) {
    const DecodeOptions decode{true, true, false, false, true, false, false, true, false, true};
    const auto prepare = [&] {
        program.reset();
        if (prompt.size() > 1) { program.prefill(prompt.first(prompt.size() - 1)); }
    };
    prepare();
    std::vector<std::vector<float>> states(4), scores(4);
    int input[5] = {prompt.back()};
    for (int i = 0; i < 4; ++i) {
        program.step(input[i], &states[i], &scores[i], decode);
        input[i + 1] = static_cast<int>(std::max_element(scores[i].begin(), scores[i].end()) - scores[i].begin());
    }
    const auto equal = [](const auto& a, const auto& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    prepare();
    std::vector<float> h, logits, first;
    const bool miss = program.verify_pair(input[0], (input[1] + 1) % scores[0].size(), h, logits, first, decode);
    const bool rejected_equal = !miss && equal(first, states[0]) && equal(h, states[0]) && equal(logits, scores[0]);
    const bool hit = program.verify_pair(input[1], input[2], h, logits, first, decode);
    const bool accepted_equal = hit && equal(first, states[1]) && equal(h, states[2]) && equal(logits, scores[2]);
    program.step(input[3], &h, &logits, decode);
    const bool continuation_equal = equal(h, states[3]) && equal(logits, scores[3]);
    std::cout << "bitwise audit rejected " << rejected_equal << " accepted " << accepted_equal
              << " continuation " << continuation_equal << std::endl;
    if (!rejected_equal || !accepted_equal || !continuation_equal) {
        throw std::runtime_error("MTP pair state/logit audit failed");
    }
}

struct Trial {
    std::vector<int> ids;
    std::vector<std::uint32_t> draft_routes;
    int pairs = 0, accepted = 0, skipped = 0, looked_up = 0, lookup_hits = 0;
    std::vector<int> replay_predictions;
    double seconds = 0, predict_ms = 0, verify_ms = 0, advance_ms = 0;
    double cpu_ms = 0, join_ms = 0, router_ms = 0;
};

Trial generate(Program& program, MtpHead* head, std::span<const int> prompt, int eos, std::size_t limit, float min_margin, bench::Policy mode, bool reuse, unsigned live_turn = 0, unsigned live_budget = 0, unsigned fence = 0,
               std::span<const int> replay = {}) {
    // All variants share the same frozen placement and target arithmetic.
    DecodeOptions decode{true, true, false, false, true, false, false, true, false, true};
    const auto schedule = [&](unsigned window) {
        // Rotate both starting point and traversal step across live turns.
        return fence==7 ? ((live_turn-1) + window*(1+(live_turn-1)%6))%7 : fence;
    };
    decode.lane_fence = schedule(0);
    if (head) { head->reset(); }
    if (reuse) { program.restore_prefix(); }
    else if (!live_turn) {
        program.reset();
        if (prompt.size() > 1) { program.prefill(prompt.first(prompt.size() - 1)); }
    }
    std::vector<float> logits, hidden, first_hidden;
    Trial result;
    if (!replay.empty()) {
        if (head || !live_turn || replay.size() > limit) { throw std::invalid_argument("invalid serial replay"); }
        limit = replay.size();
        result.replay_predictions.reserve(limit);
    }
    result.ids.reserve(limit);
    const auto argmax = [&]() {
        const int chosen = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        if (replay.empty()) { return chosen; }
        result.replay_predictions.push_back(chosen);
        return replay[result.ids.size()];
    };
    const auto ms_since = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    const auto start = Clock::now();
    bench::Selector selector(mode, prompt);
    const auto initial = program.counters();
    // Include the prompt's last token in both timings, as in the main runner.
    program.step(prompt.back(), selector.use_head() ? &hidden : nullptr, &logits, decode);
    result.ids.push_back(argmax());
    auto window = start;
    auto previous = initial;
    while (result.ids.size() < limit && result.ids.back() != eos) {
        if (live_turn && result.ids.size() % 128 == 0) {
            const auto elapsed = ms_since(window);
            const auto current = program.counters();
            const auto warm = Clock::now();
            const auto swaps = program.warm_turn(live_budget);
            std::cerr << "turn " << live_turn << " at " << result.ids.size() << " tps " << 128000/elapsed
                      << " fence " << decode.lane_fence
                      << " fence_ms " << (current.lane_fence_seconds-previous.lane_fence_seconds)*1000/128
                      << " router_ms " << (current.route_wait_seconds-previous.route_wait_seconds)*1000/128
                      << " cpu_ms " << (current.cpu_seconds-previous.cpu_seconds)*1000/128
                      << " cpu/token " << (current.cpu_experts-previous.cpu_experts)/128.0
                      << " join_ms " << (current.cpu_join_seconds-previous.cpu_join_seconds)*1000/128
                      << " accepted " << result.accepted << "/" << result.pairs
                      << " swaps " << swaps << " warm_ms " << ms_since(warm) << std::endl;
            decode.lane_fence = schedule(static_cast<unsigned>(result.ids.size()/128));
            window = Clock::now();
            previous = current;
        }
        const int known = result.ids.back();
        if (!head || result.ids.size() + 1 == limit || (live_turn && result.ids.size()%128==127)) {
            const bool more = head && selector.use_head() && result.ids.size()+1 < limit;
            if (more) { head->advance(hidden, known); }
            program.step(known, more ? &hidden : nullptr, &logits, decode);
        } else {
            const auto draft_start = Clock::now();
            float margin = 0;
            int draft = selector.propose(result.ids);
            const bool from_history = draft >= 0;
            if (from_history) { ++result.looked_up; }
            if (selector.use_head()) {
                if (from_history || !selector.should_draft()) { head->advance(hidden, known); }
                else {
                    draft = head->predict(hidden, known, nullptr, selector.need_margin() ? &margin : nullptr);
                    if (live_turn) {
                        const auto& route = head->routed();
                        result.draft_routes.insert(result.draft_routes.end(),route.begin(),route.end());
                    }
                }
            }
            result.predict_ms += ms_since(draft_start);
            if (draft < 0 || (live_turn && draft == eos) || (!from_history && !selector.confident(margin, min_margin))) {
                ++result.skipped;
                program.step(known, selector.use_head() ? &hidden : nullptr, &logits, decode);
                result.ids.push_back(argmax());
                selector.observe(draft, result.ids.back(), -1, false, 0);
                continue;
            }
            const auto before = program.position();
            const auto verify_start = Clock::now();
            int successor = -1;
            const bool hit = program.verify_pair(known, draft, hidden, logits, first_hidden, decode,
                                                 mode == bench::Recycle ? &successor : nullptr);
            result.verify_ms += ms_since(verify_start);
            ++result.pairs;
            if (program.position() != before + 1U + static_cast<unsigned>(hit)) {
                throw std::runtime_error("MTP verification committed the wrong row count");
            }
            if (hit) {
                ++result.accepted;
                result.lookup_hits += from_history;
                result.ids.push_back(draft);
                if (draft == eos) { break; }
                const auto advance_start = Clock::now();
                if (selector.use_head()) { head->advance(first_hidden, draft); }
                result.advance_ms += ms_since(advance_start);
            }
            const auto bonus = argmax();
            if (!hit && bonus == draft) { throw std::runtime_error("MTP rejected a matching draft"); }
            selector.observe(draft, hit ? draft : bonus, successor, true, ms_since(draft_start));
            result.ids.push_back(bonus);
            continue;
        }
        result.ids.push_back(argmax());
    }
    result.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    const auto& counters = program.counters();
    const double scale = 1000.0 / result.ids.size();
    result.cpu_ms = scale * (counters.cpu_seconds - initial.cpu_seconds);
    result.join_ms = scale * (counters.cpu_join_seconds - initial.cpu_join_seconds);
    result.router_ms = scale * (counters.route_wait_seconds - initial.route_wait_seconds);
    return result;
}


// One persistent target, one incremental prompt per turn. Trial replays do
// not contribute any extra heat. Only the assistant draft cache is per reply.
void conversation(Program& program, MtpHead& head, const frontend::Tekken& tekken,
                  const std::string& path, int eos, unsigned context, unsigned budget, bool all, int live, unsigned fence, int vocab) {
    std::ifstream input(path);
    const auto task = artifact::Json::parse(input);
    const int limit = task.at("max_new").get<int>();
    if (limit < 1 || limit > 8192 || task.value("thinking", false)) { throw std::invalid_argument("unsupported conversation"); }
    // A forced serial replay isolates routing cost from generation length. Keep
    // predictions separate so fed IDs cannot be mistaken for greedy parity.
    std::vector<std::vector<int>> replay;
    if (task.contains("replay_ids")) {
        replay = task.at("replay_ids").get<std::vector<std::vector<int>>>();
        if (all || live != bench::Serial || replay.size() != task.at("turns").size()) {
            throw std::invalid_argument("replay_ids needs one trace per turn and --live serial");
        }
        for (const auto& ids : replay) {
            if (ids.empty() || ids.size() > static_cast<std::size_t>(limit) ||
                std::find(ids.begin(), ids.end()-1, eos) != ids.end()-1 ||
                std::any_of(ids.begin(), ids.end(), [=](int id) { return id < 0 || id >= vocab; })) {
                throw std::invalid_argument("invalid replay token sequence");
            }
        }
    }
    std::vector<int> history;
    unsigned turn = 0;
    for (const auto& text : task.at("turns")) {
        std::vector<ChatMessage> messages;
        auto add = [&](ChatRole role, std::string content) {
            auto& msg = messages.emplace_back();
            msg.role = role;
            msg.parts.push_back(MessagePart{.kind=MessagePartKind::Text, .text=std::move(content)});
        };
        if (!turn) { add(ChatRole::System, task.at("system").get<std::string>()); }
        add(ChatRole::User, text.get<std::string>());
        const bool low = task.value("low_effort", false);
        const auto delta = frontend::render_chat(tekken, messages,
            {.reasoning_effort=low && !turn ? ReasoningEffort::Low : ReasoningEffort::None}).ids;
        if (delta.size() < 2 || (turn && delta.front() != history.front())) { throw std::runtime_error("invalid chat boundary"); }
        history.insert(history.end(), delta.begin() + (turn ? 1 : 0), delta.end());
        if (low && turn) { history.push_back(tekken.special_id("[THINK]")); }
        if (history.size() + limit > context || program.position() >= history.size()) { throw std::runtime_error("invalid session position"); }
        ++turn;
        const auto suffix = std::span(history).first(history.size()-1).subspan(program.position());
        const auto start = Clock::now();
        if (!suffix.empty()) { program.prefill(suffix); }
        const double prefill = std::chrono::duration<double>(Clock::now()-start).count();
        // Audit the first hot window against serial for all policies. The
        // live reply below still runs to natural EOS or the task limit.
        // Rotate trial order across turns to avoid a fixed thermal advantage.
        std::vector<int> audit_ids;
        if (live < 0 || all) { program.save_prefix(); }
        if (live >= 0 && all) {
            std::vector<int> modes;
            for (int j=0; j<=bench::HybridGate; ++j) {
                if (j != bench::Spin) { modes.push_back(j); }
            }
            std::rotate(modes.begin(), modes.begin() + (turn-1)%modes.size(), modes.end());
            for (const int j : modes) {
                const auto probe = generate(program, j ? &head : nullptr, history, eos, std::min(limit,128),
                                            1, static_cast<bench::Policy>(j), true);
                if (audit_ids.empty()) { audit_ids = probe.ids; }
                const bool equal = probe.ids==audit_ids;
                std::cout << artifact::Json{{"turn",turn},{"probe",bench::names[j]},{"n",probe.ids.size()},
                    {"seconds",probe.seconds},{"accepted",probe.accepted},{"pairs",probe.pairs},
                    {"join_ms",probe.join_ms},{"match",equal},{"ids",probe.ids}}.dump() << std::endl;
                if (!equal) { throw std::runtime_error("warm policy probe mismatch"); }
            }
            program.restore_prefix();
        }
        std::vector<int> expected;
        std::vector<std::uint32_t> routes;
        for (int i = 0; i <= bench::HybridGate; ++i) {
            if (live >= 0 ? i != live : (i == bench::Spin || (!all && i != bench::Serial && i != bench::HybridGate))) { continue; }
            const auto before = program.counters();
            const auto uploads = head.uploads();
            auto trial = generate(program, i ? &head : nullptr, history, eos, limit, 1, static_cast<bench::Policy>(i), live < 0, live < 0 ? 0 : turn, budget, fence,
                                  replay.empty() ? std::span<const int>{} : std::span<const int>(replay.at(turn-1)));
            const auto& c = program.counters();
            const auto counts = program.route_counts();
            if (!i || live >= 0) { expected = trial.ids; routes.assign(counts.begin(),counts.end()); }
            const bool match = expected == trial.ids && trial.ids.size() >= audit_ids.size() &&
                std::equal(audit_ids.begin(), audit_ids.end(), trial.ids.begin());
            // Accepted EOS may already be in the speculative KV. It is
            // otherwise consumed as part of the next incremental prefill.
            const auto last = history.size() + trial.ids.size();
            if (program.position() != last-1 && !(program.position()==last && trial.ids.back()==eos)) {
                throw std::runtime_error("conversation cursor mismatch");
            }
            const auto closed = std::find(trial.ids.begin(), trial.ids.end(), tekken.special_id("[/THINK]"));
            const bool thinking = low || trial.ids.front() == tekken.special_id("[THINK]");
            const auto answer = !thinking ? trial.ids.begin() : closed == trial.ids.end() ? closed : closed+1;
            const auto answer_tokens = std::count_if(answer, trial.ids.end(), [&](int id) { return id != eos; });
            artifact::Json row{{"turn",turn},{"borrowed_slots",c.borrowed_slots},{"parallel_route_rows",c.parallel_route_rows},{"audit_tokens",audit_ids.size()},{"answer_tokens",answer_tokens},{"reasoning_closed",!thinking || closed!=trial.ids.end()},{"mode",bench::names[i]},{"prompt",history.size()},
                {"delta",suffix.size()},{"prefill_s",prefill},{"tokens",trial.ids.size()},{"seconds",trial.seconds},
                {"tps",trial.ids.size()/trial.seconds},{"match",live >= 0 || !i ? artifact::Json(nullptr) : artifact::Json(match)},{"accepted",trial.accepted},{"pairs",trial.pairs},
                {"mtp_routes",trial.draft_routes},{"mtp_uploads",head.uploads()-uploads},{"draft_ms",trial.predict_ms},{"lookup_hits",trial.lookup_hits},{"cpu_ms",trial.cpu_ms},{"join_ms",trial.join_ms},{"router_ms",trial.router_ms},
                {"hits",c.expert_hits-before.expert_hits},{"cpu",c.cpu_experts-before.cpu_experts},
                {"ids",trial.ids},{"text",tekken.decode(std::vector<int>(answer,trial.ids.end()))},{"eos",trial.ids.back()==eos}};
            if (!replay.empty()) {
                row["mode"] = "serial_forced";
                row["predicted_ids"] = trial.replay_predictions;
                row["fed_ids"] = trial.ids;
                row.erase("ids");
                row.erase("text");
            }
            std::cout << row.dump(-1,' ',false,artifact::Json::error_handler_t::replace) << std::endl;
            if (!match) { throw std::runtime_error("conversation greedy mismatch"); }
            if (program.position()==last-1 && !std::equal(counts.begin(),counts.end(),routes.begin(),routes.end())) {
                throw std::runtime_error("conversation committed routes mismatch");
            }
        }
        history.insert(history.end(),expected.begin(),expected.end());
        if (history.back()!=eos) {
            if ((low || expected.front()==tekken.special_id("[THINK]")) &&
                std::find(expected.begin(),expected.end(),tekken.special_id("[/THINK]"))==expected.end()) {
                history.push_back(tekken.special_id("[/THINK]"));
            }
            history.push_back(eos);
        }
        const auto warm = Clock::now();
        const auto swaps = turn < task.at("turns").size() ? program.warm_turn(budget) : 0;
        std::cout << artifact::Json{{"turn",turn},{"swaps",swaps},
            {"warm_s",std::chrono::duration<double>(Clock::now()-warm).count()}}.dump() << std::endl;
    }
}

void benchmark(Program& program, MtpHead& head, const frontend::Tekken& tekken, const std::string& path,
               int tokens, int repeats, std::uint32_t context, int eos, float min_margin, int spin_us, bool hybrid = false, bool policies = false,
               int lead = 0) {
    auto prompt = read_prompt(tekken, path, tokens + lead, context);
    std::vector<int> expected;
    namespace team = infernix::models::deepseek_v41::cpu;
    const auto normal = team::canonical_team_options();
    auto tuned = normal;
    if (spin_us >= 0) { tuned.spin_us = static_cast<std::uint32_t>(spin_us); }
    std::vector<double> rates[12];
    std::vector<int> modes{0, 1};
    if (hybrid) { modes.push_back(4); }
    if (min_margin > 0) { modes.push_back(2); }
    if (spin_us >= 0) { modes.push_back(3); }
    if (policies) {
        modes = {bench::Serial, bench::Mtp, bench::Margin, bench::Hybrid, bench::Prompt, bench::Suffix,
                 bench::Ucb, bench::Savings, bench::Recycle, bench::Calibrated, bench::HybridGate};
    }
    if (policies) {
        program.reset();
        if (prompt.size() > 1) { program.prefill(std::span(prompt).first(prompt.size() - 1)); }
        // Exclude the common lead-in from all variants. The prefix contains
        // only target-generated IDs up to the start of the timed interval.
        if (lead) {
            std::vector<float> logits;
            for (int i = 0; i < lead; ++i) {
                program.step(prompt.back(), nullptr, &logits, {true,true,false,false,true,false,false,true,false,true});
                const int next = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
                if (next == eos) { throw std::runtime_error("EOS in policy lead-in"); }
                prompt.push_back(next);
            }
            std::cout << "untimed target lead-in " << lead << " tokens" << std::endl;
        }
        program.save_prefix();
    }
    const int variants = static_cast<int>(modes.size());
    for (int round = 0; round < repeats; ++round) {
        for (int slot = 0; slot < variants; ++slot) {
            const int paired = modes[((policies ? 3 : 1) * round + slot) % variants];
            team::set_canonical_team_options(paired == 3 ? tuned : normal);
            const auto trial = generate(program, paired ? &head : nullptr, prompt, eos, tokens, min_margin, static_cast<bench::Policy>(paired), policies);
            team::set_canonical_team_options(normal);
            if (expected.empty()) {
                expected = trial.ids;
                std::cout << "serial " << path << " ids";
                for (int token : expected) { std::cout << ' ' << token; }
                std::cout << '\n' << tekken.decode(expected, false) << std::endl;
            } else if (expected != trial.ids) {
                const auto diff = std::mismatch(expected.begin(), expected.end(), trial.ids.begin(), trial.ids.end());
                const auto pos = diff.first - expected.begin();
                const auto want = diff.first == expected.end() ? -1 : *diff.first;
                const auto got = diff.second == trial.ids.end() ? -1 : *diff.second;
                throw std::runtime_error("MTP parity at " + path + " token " + std::to_string(pos) +
                                         " expected " + std::to_string(want) + " got " + std::to_string(got));
            }
            rates[paired].push_back(static_cast<double>(trial.ids.size()) / trial.seconds);
            std::cout << bench::names[paired] << " run " << round + 1 << " steps " << trial.ids.size()
                      << " tok/s " << rates[paired].back() << " elapsed s " << trial.seconds;
            if (paired == 1 && !trial.pairs) { throw std::runtime_error("prompt ended before any pair could be verified"); }
            if (paired >= 4) { std::cout << " lookup " << trial.lookup_hits << "/" << trial.looked_up; }
            if (paired == 2 || paired >= 4) { std::cout << " skipped " << trial.skipped; }
            if (trial.pairs) {
                std::cout << " accepted " << trial.accepted << '/' << trial.pairs
                          << " ms/cycle draft " << trial.predict_ms / (trial.pairs + trial.skipped)
                          << " verify " << trial.verify_ms / trial.pairs
                          << " cache advance " << trial.advance_ms / trial.pairs;
            }
            std::cout << " ms/emitted cpu " << trial.cpu_ms << " join " << trial.join_ms
                      << " router " << trial.router_ms << std::endl;
        }
    }
    const auto median = [](std::vector<double>& values) {
        std::sort(values.begin(), values.end());
        return (values[(values.size() - 1) / 2] + values[values.size() / 2]) * 0.5;
    };
    const double serial = median(rates[0]), paired = median(rates[1]);
    std::cout << "PASS greedy IDs equal " << path << " median tok/s serial " << serial << " paired " << paired
              << " ratio " << paired / serial;
    if (policies) {
        for (int i = 4; i < 12; ++i) { std::cout << " " << bench::names[i] << " " << median(rates[i]); }
    } else if (hybrid) { std::cout << " hybrid " << median(rates[4]); }
    if (min_margin > 0) { std::cout << " gated " << median(rates[2]) << " margin " << min_margin; }
    if (spin_us >= 0) { std::cout << " spin " << median(rates[3]) << " spin_us " << spin_us << " default_us " << normal.spin_us; }
    std::cout << std::endl;
    if (tokens >= 4) { audit_pairs(program, prompt); }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc < 3) { return 77; }
    const bool oracle = std::string(argv[2]) == "--oracle";
    std::vector<std::string> paths;
    std::string routes, edit_prompt, trace_prefix, session;
    unsigned context_rows = 0, kv_slots = 0;
    bool int8_caches = false;
    unsigned turn_budget = 48, mtp_slots = 0, workers = 11, chunk = 512, fence = 0;
    std::vector<std::size_t> fixed_slots;
    int live = -1;
    int tokens = 64, repeats = 5, chain_tokens = 0;
    bool paired = false, policies = false;
    float min_margin = 0;
    int spin_us = -1, edit_lead = 0;
    std::uint32_t split = oracle ? 0 : 36;
    for (int i = 2; !oracle && i < argc; ++i) {
        const std::string flag = argv[i];
        const auto arg = [&]() {
            if (++i == argc) { throw std::invalid_argument("missing value for " + flag); }
            return std::string(argv[i]);
        };
        if (flag == "--paired") { paired = true; }
        else if (flag == "--context" || flag == "--kv-experts") {
            const auto raw = arg();
            if (raw.empty() || raw.find_first_not_of("0123456789") != std::string::npos) {
                throw std::invalid_argument("expected unsigned decimal integer for " + flag);
            }
            const auto value = std::stoull(raw);
            if (value > UINT32_MAX || (!value && flag == "--context")) {
                throw std::invalid_argument("invalid context or KV expert count");
            }
            (flag == "--context" ? context_rows : kv_slots) = static_cast<unsigned>(value);
        }
        else if (flag == "--int8-caches") { int8_caches = true; }
        else if (flag == "--conversation") { session = arg(); paired = true; }
        else if (flag == "--live") {
            const auto name = arg();
            for (int j=0; j<=bench::HybridGate; ++j) { if (name==bench::names[j] && j!=bench::Spin) { live=j; } }
            if (live<0) { throw std::invalid_argument("unknown live policy"); }
        }
        else if (flag == "--lane-fence") { fence = std::stoul(arg()); }
        else if (flag == "--fixed-slots") {
            fixed_slots = {std::stoul(arg()),std::stoul(arg())};
        }
        else if (flag == "--cpu-workers") { workers = std::stoul(arg()); }
        else if (flag == "--session-chunk") { chunk = std::stoul(arg()); }
        else if (flag == "--mtp-slots") { mtp_slots = std::stoul(arg()); }
        else if (flag == "--turn-warm") { turn_budget = std::stoul(arg()); }
        else if (flag == "--policies") { policies = paired = true; }
        else if (flag == "--trace-prefix") { trace_prefix = arg(); }
        else if (flag == "--edit-lead") { edit_lead = std::stoi(arg()); }
        else if (flag == "--edit-prompt") { edit_prompt = arg(); }
        else if (flag == "--spin-us") { spin_us = std::stoi(arg()); }
        else if (flag == "--min-margin") { min_margin = std::stof(arg()); }
        else if (flag == "--chains") { chain_tokens = std::stoi(arg()); }
        else if (flag == "--repeat") { repeats = std::stoi(arg()); }
        else if (flag == "--placement") { routes = arg(); }
        else if (flag == "--tokens") { tokens = std::stoi(arg()); }
        else if (flag == "--split") { split = std::stoul(arg()); }
        else if (flag.starts_with("--")) { throw std::invalid_argument("unknown option " + flag); }
        else { paths.push_back(flag); }
    }
    if (kv_slots && (session.empty() || live < 0 || policies)) {
        throw std::invalid_argument("--kv-experts requires one live conversation without policy probes");
    }
    if (fence>7 || (fence && (session.empty() || live<0))) { throw std::invalid_argument("lane fence needs live conversation and mode 0..7"); }
    if (!oracle && ((paths.empty() && session.empty()) || tokens < 2 || tokens > 4096 || !split)) {
        throw std::invalid_argument("need prompt files, two segments and 2..4096 tokens");
    }
    if (policies) {
        if (min_margin == 0) { min_margin = 1; }
        if (spin_us >= 0) { throw std::invalid_argument("spin trial is separate from policy trials"); }
    }
    if (edit_lead && (!policies || edit_prompt.empty() || edit_lead < 0 || edit_lead > 2048)) {
        throw std::invalid_argument("--edit-lead requires --policies, --edit-prompt and 0..2048 tokens");
    }
    if (!trace_prefix.empty()) {
        if (paired && !chain_tokens) { throw std::invalid_argument("paired trace requires --chains"); }
        trace_rows.open(trace_prefix + ".jsonl");
        route_rows.open(trace_prefix + "-routes.jsonl");
        if (!trace_rows || !route_rows) { throw std::runtime_error("cannot open trace outputs"); }
    }
    if (!edit_prompt.empty() && !paired) { throw std::invalid_argument("--edit-prompt requires --paired"); }
    if (spin_us < -1 || spin_us > 10000 || (spin_us >= 0 && !paired)) {
        throw std::invalid_argument("--spin-us requires --paired and a wait budget of up to 10000 us");
    }
    if (!std::isfinite(min_margin) || min_margin < 0 || (min_margin > 0 && !paired)) {
        throw std::invalid_argument("--min-margin requires --paired and a nonnegative finite value");
    }
    if (chain_tokens && (!paired || chain_tokens < 5 || chain_tokens > 4096)) {
        throw std::invalid_argument("--chains needs --paired and 5..4096 teacher tokens");
    }
    if (paired && (tokens < 3 || repeats < 1)) { throw std::invalid_argument("paired needs >=3 tokens and >=1 runs"); }
    const artifact::Reader reader(argv[1]);
    const auto config = parse_text_config(reader.directory().component("text").config);
    if (oracle && config.hidden_size > 512) { throw std::invalid_argument("--oracle is for tiny models only"); }
    if (!config.mtp_layers) { throw std::invalid_argument("no MTP layer"); }
    std::vector<std::unique_ptr<DeviceContext>> contexts;
    std::vector<DeviceContext*> devices;
    std::vector<std::uint32_t> ends;
    if (split) { ends.push_back(split); }
    ends.push_back(static_cast<std::uint32_t>(config.blocks.size()));
    for (std::size_t i = 0; i < ends.size(); ++i) {
        contexts.push_back(std::make_unique<DeviceContext>(static_cast<int>(i)));
        devices.push_back(contexts.back().get());
    }
    const Model model(argv[1], devices, ends, true);
    if (oracle) {
        check(model, *devices.back(), argv[1]);
        return 0;
    }
    std::vector<Trace> traces;
    {
        const frontend::Tekken tekken(model.vocabulary(), static_cast<int>(config.special_count));
        ProgramOptions options;
        options.max_context = static_cast<std::uint32_t>(std::min<std::uint64_t>(session.empty() ? 8192 : 69632, config.context_length));
        if (context_rows > config.context_length) { throw std::invalid_argument("context exceeds model limit"); }
        if (context_rows) { options.max_context = context_rows; }
        options.host_experts = options.tensor_prefill = true;
        options.half_caches = !int8_caches;
        options.int8_caches = int8_caches;
        options.kv_expert_slots = kv_slots;
        if (!workers || workers>24 || chunk<16 || chunk>1024) { throw std::invalid_argument("worker or chunk size"); }
        options.cpu_workers = workers;
        options.fixed_slots = fixed_slots;
        options.prefill_tokens = options.span_tokens = session.empty() ? 128 : chunk;
        if (!session.empty()) { options.span_tokens = 2048; }
        options.segment_cache_bytes = {ProgramOptions::kAllFree, ProgramOptions::kAllFree};
        options.segment_reserve_bytes = {1ULL << 30, 2ULL << 30};
        options.paired_verification = paired;
        options.expert_swaps_per_token = paired ? 0 : 2;
        if (!routes.empty()) { options.expert_priority = placement(routes, config); }
        // Allocate the predictor before sizing the target cache so the full
        // 2 GiB desktop reserve remains available throughout both variants.
        std::unique_ptr<MtpHead> predictor;
        if (paired) { predictor = std::make_unique<MtpHead>(model, *devices.back(), session.empty() ? std::max(tokens, chain_tokens) : 8192, mtp_slots); }
        Program program(model, devices, options);
        std::cerr << "target resident slots " << artifact::Json(program.resident_slots()).dump() << std::endl;
        std::cerr << "teacher host experts GiB " << program.counters().host_bytes / double(1ULL << 30) << std::endl;
        if (paired) {
            std::cerr << "MTP pinned bytes " << predictor->pinned_bytes() << std::endl;
            if (program.counters().host_bytes + predictor->pinned_bytes() >= (100ULL << 30)) {
                throw std::runtime_error("paired test exceeds the 100 GiB host expert budget");
            }
            if (!session.empty()) {
                conversation(program, *predictor, tekken, session, config.eos_token_id, options.max_context, turn_budget, policies, live, fence, config.vocab_size);
                return 0;
            }
            for (const auto& path : paths) {
                benchmark(program, *predictor, tekken, path, tokens, repeats, options.max_context, config.eos_token_id, min_margin, spin_us, false, policies);
            }
            if (!edit_prompt.empty()) {
                benchmark(program, *predictor, tekken, edit_prompt, std::max(tokens, chain_tokens), repeats,
                          options.max_context, config.eos_token_id, policies ? min_margin : 0, -1, true, policies, edit_lead);
            }
            if (chain_tokens) {
                if (!edit_prompt.empty()) { paths.push_back(edit_prompt); }
                for (const auto& path : paths) {
                    const auto trace = teach(program, model, tekken, path, chain_tokens, options.max_context);
                    evaluate(*predictor, trace, path);
                }
            }
            return 0;
        }
        for (const auto& path : paths) { traces.push_back(teach(program, model, tekken, path, tokens, options.max_context)); }
    }
    MtpHead head(model, *devices.back(), static_cast<std::uint32_t>(tokens));
    for (std::size_t i = 0; i < paths.size(); ++i) { evaluate(head, traces[i], paths[i]); }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
