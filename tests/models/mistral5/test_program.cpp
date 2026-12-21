// Mistral 5 GPU program against the CPU reference forward, token by token.
//   infernix_mistral5_program_test <model.infernix> <tokens> [split] [max_context] [cache_bytes]
//   infernix_mistral5_program_test <mini.infernix> kv
// `split` > 0 puts blocks [0, split) on device 0 and the rest on device 1.
// Compares the final hidden state and the logits of every position, and the routed experts.
// "kv" checks experts borrowed from unused attention cache rows on the mini model (check_kv).
#include "core/device.h"
#include "models/mistral5/program.h"
#include "models/mistral5/reference/forward.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::models::mistral5;

namespace {

// ---- "kv": experts borrowed from unused attention cache rows (ProgramOptions::kv_expert_slots).
// Every step is compared with the FP64 reference, and the slots with a model kept by this test: the
// slot limits below are worked out by hand for the mini, not asked of core/kv_expert_slots.h.

constexpr std::size_t kSlotBytes = 65536; // one mini expert: two FP32 matrices of 128 x 64
constexpr std::size_t kPermanent = 3;     // pool slots per device
constexpr std::uint32_t kShort = 16, kLong = 272, kTrace = 280; // positions a scenario runs to

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

template <class Error, class Call>
bool throws(Call call) {
    try {
        call();
    } catch (const Error&) { return true; }
    return false;
}

// Rows each borrowed slot survives, longest first. A slot takes 64 KiB from the end of one buffer
// and lives while rows * stride <= its start. FP32 strides: 256 (keys, values) and 128 (index keys).
//   264 rows FP32: keys and values start at 2048 -> 8. The index keys (33,792 bytes) hold none.
//   520 rows FP32: keys and values start at 67584 -> 264 and 2048 -> 8, index keys at 1024 -> 8.
//   520 rows FP16: keys and values start at 1024, stride 128 -> 8.
std::vector<std::uint32_t> slot_limits(std::uint32_t context, bool half) {
    if (context == 264 && !half) { return {8, 8}; }
    if (context == 520) { return half ? std::vector<std::uint32_t>{8, 8} : std::vector<std::uint32_t>{264, 264, 8, 8, 8}; }
    throw std::logic_error("no slot limits worked out for this context");
}

struct Trace {
    std::vector<int> tokens;
    std::vector<reference::Vector> hidden, logits;
    std::vector<std::vector<std::vector<std::uint32_t>>> routes; // [position][MoE block]
    [[nodiscard]] int best(std::size_t p) const {
        return static_cast<int>(std::max_element(logits[p].begin(), logits[p].end()) - logits[p].begin());
    }
};

Trace make_trace(const char* artifact) {
    reference::Forward oracle(artifact);
    const auto& c = oracle.config();
    require(c.blocks.size() == 7 && c.blocks[3].mixer == Mixer::Attention && c.count(Mixer::Attention) == 1 &&
                c.blocks[3].ffn == Ffn::Moe && c.blocks[4].ffn == Ffn::Moe && c.count(Ffn::Moe) == 2 &&
                c.attention.key_length == 64 && c.attention.value_length == 64 && c.index.head_dim == 32 &&
                c.moe.experts == 16 && c.moe.latent == 64 && c.moe.width == 128,
            "kv mode needs mini.infernix or mini-q8.infernix");
    Trace trace;
    std::uint32_t random = 20261221;
    for (std::uint32_t p = 0; p < kTrace; ++p) {
        random = random * 1664525U + 1013904223U;
        // Position 8 is the greedy successor, so a pair at position 7 can be accepted.
        trace.tokens.push_back(p == 8 ? trace.best(7) : static_cast<int>((random >> 8) % c.vocab_size));
        trace.hidden.push_back(oracle.step(trace.tokens.back()));
        trace.logits.push_back(oracle.logits());
        trace.routes.push_back(oracle.trace().experts);
    }
    return trace;
}

struct Placed {
    std::vector<DeviceContext*> devices;
    std::unique_ptr<Model> model;
};

class KvRun {
public:
    KvRun(const Placed& placed, const Trace& trace, ProgramOptions options, std::uint32_t horizon)
        : model_(*placed.model), trace_(trace), limits_(slot_limits(options.max_context, options.half_caches)),
          tolerance_(options.half_caches ? 5e-3 : 2e-4) {
        limits_.resize(std::min<std::size_t>(limits_.size(), options.kv_expert_slots));
        options.expert_priority    = place(horizon);
        options.host_experts       = true;
        options.expert_cache_bytes = kPermanent * kSlotBytes;
        program_ = std::make_unique<Program>(model_, placed.devices, options);
        check_slots();
    }

    Program& program() { return *program_; }
    [[nodiscard]] std::size_t borrowed() const {
        return static_cast<std::size_t>(
            std::count_if(limits_.begin(), limits_.end(), [&](std::uint32_t limit) { return reserved_ <= limit; }));
    }
    // After warm_turn only the borrowed experts are known.
    void permanent_moved() { fixed_ = false; }

    void reserve(std::size_t rows) {
        const auto position = program_->position();
        program_->reserve_rows(rows);
        reserved_ = std::max(reserved_, rows);
        require(program_->position() == position, "reserve_rows moved the cursor");
        check_slots();
    }

    void step_to(std::uint32_t end) {
        while (program_->position() < end) { step(); }
    }

    void step() {
        const std::uint32_t p = program_->position();
        const auto hits = program_->counters().expert_hits, cpu = program_->counters().cpu_experts;
        std::vector<float> hidden, logits;
        program_->step(trace_.tokens.at(p), &hidden, &logits);
        advanced(p + 1, p + 1);
        compare(hidden, logits, p);
        // Where the routed experts ran: exactly the ones the slot model puts on a device.
        std::uint64_t on_device = 0, lent = 0, routed = 0;
        for (std::size_t m = 0; m < moe_.size(); ++m) {
            for (const auto id : trace_.routes[p][m]) {
                const auto key = moe_[m] << 32 | id;
                ++routed;
                for (std::size_t s = 0; s < order_.size(); ++s) {
                    const auto rank = static_cast<std::size_t>(std::find(order_[s].begin(), order_[s].end(), key) - order_[s].begin());
                    if (rank < order_[s].size() && rank < slots(s)) { ++on_device, lent += rank >= kPermanent; }
                }
            }
        }
        const auto got = program_->counters().expert_hits - hits;
        require(got + program_->counters().cpu_experts - cpu == routed, at(p) + "routed experts miscounted");
        require(fixed_ ? got == on_device : got >= lent,
                at(p) + std::to_string(got) + " experts ran on a device, expected " + std::to_string(fixed_ ? on_device : lent));
    }

    void prefill(std::uint32_t count) {
        const std::uint32_t p = program_->position();
        program_->prefill(std::span(trace_.tokens).subspan(p, count));
        advanced(p + count, p + count);
    }

    // Both rows of a pair are written, so both are reserved even when the draft is rejected.
    void pair(bool accept) {
        const std::uint32_t p = program_->position();
        const int vocab = static_cast<int>(model_.config().vocab_size), best = trace_.best(p);
        if (accept) { require(best == trace_.tokens.at(p + 1), "the trace does not continue greedily here"); }
        std::vector<float> hidden, logits, first;
        const bool hit = program_->verify_pair(trace_.tokens[p], accept ? best : (best + 1) % vocab, hidden, logits, first, {});
        require(hit == accept, at(p) + "wrong pair decision");
        const std::uint32_t last = p + (accept ? 1 : 0);
        advanced(last + 1, p + 2);
        near(first, trace_.hidden[p], at(p) + "pair, first hidden state");
        compare(hidden, logits, last);
    }

    // `call` must fail with Error and leave the cursor and every slot alone.
    template <class Error, class Call>
    void refused(const std::string& what, Call call) {
        const auto position = program_->position();
        require(throws<Error>(call), what + " was accepted");
        require(program_->position() == position, what + " moved the cursor");
        check_slots(what + ": ");
    }

    void check_slots(const std::string& where = "") const {
        const auto& counters = program_->counters();
        const auto resident  = program_->resident_slots();
        require(counters.borrowed_slots == borrowed(), where + "borrowed slots " + std::to_string(counters.borrowed_slots) +
                                                           ", expected " + std::to_string(borrowed()) + " with " +
                                                           std::to_string(reserved_) + " rows reserved");
        require(resident.size() == order_.size(), where + "one slot count per device");
        std::size_t usable = 0, filled = 0, in_ram = 0;
        for (std::size_t s = 0; s < order_.size(); ++s) {
            require(resident[s] == slots(s), where + "device " + std::to_string(s) + " has " + std::to_string(resident[s]) +
                                                 " expert slots, expected " + std::to_string(slots(s)));
            usable += slots(s);
            if (!order_[s].empty()) { filled += slots(s), in_ram += order_[s].size() - kPermanent; }
        }
        require(counters.device_cache_bytes == usable * kSlotBytes, where + "device_cache_bytes");
        require(counters.device_expert_bytes == filled * kSlotBytes, where + "device_expert_bytes");
        // A borrowed expert keeps its RAM copy: RAM does not depend on what is lent.
        require(counters.host_bytes == in_ram * kSlotBytes, where + "host_bytes");
    }

private:
    static std::string at(std::uint32_t p) { return "position " + std::to_string(p) + ": "; }
    [[nodiscard]] std::size_t slots(std::size_t s) const { return kPermanent + (s == lender_ ? borrowed() : 0); }

    void advanced(std::uint32_t position, std::size_t rows) {
        reserved_ = std::max(reserved_, rows);
        require(program_->position() == position, "the cursor is at " + std::to_string(program_->position()) +
                                                      ", expected " + std::to_string(position));
        check_slots(at(position - 1));
    }

    void near(const std::vector<float>& got, const reference::Vector& want, const std::string& what) const {
        double scale = 0;
        require(got.size() == want.size(), what + ": wrong size");
        for (const double value : want) { scale = std::max(scale, std::abs(value)); }
        for (std::size_t i = 0; i < want.size(); ++i) { // a NaN fails too
            const double error = std::abs(got[i] - want[i]) / scale;
            require(error < tolerance_, what + " differs from the reference by " + std::to_string(error));
        }
    }

    void compare(const std::vector<float>& hidden, const std::vector<float>& logits, std::uint32_t p) const {
        near(hidden, trace_.hidden[p], at(p) + "hidden state");
        near(logits, trace_.logits[p], at(p) + "logits");
        require(std::max_element(logits.begin(), logits.end()) - logits.begin() == trace_.best(p), at(p) + "argmax");
        require(program_->routed() == trace_.routes[p], at(p) + "routed experts");
    }

    // Experts of each device, most wanted first: they fill the pool, then the borrowed slots from the
    // longest-lived. A borrowed slot gets an expert the trace uses both before and after the slot
    // retires (only before, if the scenario ends first); without one the scenario would prove nothing,
    // so it fails. The pool gets the least used.
    std::vector<std::uint64_t> place(std::uint32_t horizon) {
        const auto& blocks = model_.config().blocks;
        for (std::uint64_t b = 0; b < blocks.size(); ++b) {
            if (blocks[b].ffn == Ffn::Moe) { moe_.push_back(b); }
        }
        const auto uses = [&](std::uint64_t key, std::uint32_t begin, std::uint32_t end) {
            const auto m = static_cast<std::size_t>(std::find(moe_.begin(), moe_.end(), key >> 32) - moe_.begin());
            std::size_t count = 0;
            for (auto p = begin; p < end; ++p) {
                const auto& ids = trace_.routes.at(p)[m];
                count += std::find(ids.begin(), ids.end(), static_cast<std::uint32_t>(key)) != ids.end();
            }
            return count;
        };
        std::vector<std::uint64_t> priority;
        for (std::size_t s = 0; s < model_.segments().size(); ++s) {
            const auto& range = model_.segments()[s];
            std::vector<std::uint64_t> rest, lent;
            for (std::uint64_t b = range.begin; b < range.end; ++b) {
                if (blocks[b].mixer == Mixer::Attention) { lender_ = s; }
                if (blocks[b].ffn != Ffn::Moe) { continue; }
                for (std::uint64_t id = 0; id < model_.config().moe.experts; ++id) { rest.push_back(b << 32 | id); }
            }
            if (s == lender_) {
                for (const auto limit : limits_) {
                    const auto worth = [&](std::uint64_t key) {
                        const auto before = uses(key, 0, std::min(limit, horizon));
                        return limit < horizon ? std::min(before, uses(key, limit, horizon)) : before;
                    };
                    const auto pick  = std::max_element(rest.begin(), rest.end(), [&](auto a, auto b) { return worth(a) < worth(b); });
                    require(pick != rest.end() && worth(*pick) > 0,
                            "no expert is routed on both sides of row " + std::to_string(limit) + ": change the trace seed");
                    lent.push_back(*pick);
                    rest.erase(pick);
                }
            }
            std::stable_sort(rest.begin(), rest.end(), [&](auto a, auto b) { return uses(a, 0, horizon) < uses(b, 0, horizon); });
            if (!rest.empty()) { rest.insert(rest.begin() + kPermanent, lent.begin(), lent.end()); }
            priority.insert(priority.end(), rest.begin(), rest.end());
            order_.push_back(std::move(rest));
        }
        return priority;
    }

    const Model& model_;
    const Trace& trace_;
    std::vector<std::uint32_t> limits_;
    double tolerance_;
    std::vector<std::uint64_t> moe_;                // MoE blocks, in order
    std::vector<std::vector<std::uint64_t>> order_; // per device
    std::size_t lender_   = ~std::size_t{0};        // the device of the attention block
    std::size_t reserved_ = 0;                      // most rows ever reserved: slots never come back
    bool fixed_           = true;
    std::unique_ptr<Program> program_;
};

int check_kv(const char* artifact, int device_count) {
    const Trace trace = make_trace(artifact);
    std::vector<std::unique_ptr<DeviceContext>> contexts;
    for (int d = 0; d < std::min(device_count, 2); ++d) { contexts.push_back(std::make_unique<DeviceContext>(d)); }
    const auto load = [&](std::uint32_t split) {
        Placed placed;
        for (std::size_t d = 0; d < (split ? 2U : 1U); ++d) { placed.devices.push_back(contexts.at(d).get()); }
        const std::vector<std::uint32_t> ends = split ? std::vector<std::uint32_t>{split, 7} : std::vector<std::uint32_t>{7};
        placed.model      = std::make_unique<Model>(artifact, placed.devices, ends);
        const auto expert = placed.model->storage().expert(3, 0);
        require(expert.up.bytes + expert.down.bytes == kSlotBytes, "the slot limits assume 64 KiB experts");
        return placed;
    };
    const auto with = [](std::uint32_t context, std::uint32_t slots) {
        ProgramOptions options;
        options.max_context = context, options.kv_expert_slots = slots;
        return options;
    };
    int failures = 0;
    // A failed scenario does not hide the ones after it.
    const auto scenario = [&](const char* name, auto run) {
        try {
            run();
            std::cout << "PASS kv: " << name << std::endl;
        } catch (const std::exception& error) {
            ++failures;
            std::cout << "FAIL kv: " << name << ": " << error.what() << std::endl;
        }
    };

    const Placed one = load(0);
    scenario("limit 0 lends nothing", [&] {
        KvRun run(one, trace, with(264, 0), kShort);
        run.step_to(kShort);
    });
    for (const bool half : {false, true}) {
        scenario(half ? "boundary at 8 rows, FP16" : "boundary at 8 rows, FP32", [&] {
            auto options        = with(half ? 520 : 264, 8);
            options.half_caches = half;
            KvRun run(one, trace, options, kShort);
            run.step_to(8);
            require(run.borrowed() == 2, "both slots must outlive row 8");
            run.step();
            require(run.borrowed() == 0, "row 9 must retire both slots");
            run.step_to(kShort);
        });
    }
    scenario("reserve_rows: boundary, no return, past the context", [&] {
        KvRun run(one, trace, with(264, 8), kShort);
        run.step_to(4);
        run.reserve(8);
        run.refused<std::out_of_range>("a reservation past the context", [&] { run.program().reserve_rows(265); });
        require(run.borrowed() == 2, "8 rows must keep both slots");
        run.reserve(9);
        run.reserve(0);
        require(run.borrowed() == 0, "9 rows must retire both slots");
        run.step_to(kShort);
    });
    for (const std::uint32_t limit : {8U, 3U}) {
        scenario(limit == 8 ? "tiers 5, 2, 0" : "tiers 3, 2, 0 with a limit of 3", [&] {
            KvRun run(one, trace, with(520, limit), kLong);
            require(run.borrowed() == (limit == 8 ? 5U : 3U), "initial slots");
            run.step_to(9);
            require(run.borrowed() == 2, "slots after row 9");
            run.step_to(264);
            require(run.borrowed() == 2, "slots after row 264");
            run.step_to(kLong);
            require(run.borrowed() == 0, "slots after row 265");
        });
    }
    scenario("prefix restore before and after retirement", [&] {
        KvRun run(one, trace, with(264, 8), kShort);
        run.step_to(4);
        run.program().save_prefix();
        const auto restore = [&] {
            run.program().restore_prefix();
            require(run.program().position() == 4, "prefix cursor");
            run.check_slots("after restore: ");
        };
        run.step_to(8);
        restore();
        require(run.borrowed() == 2, "restoring must not retire slots");
        for (int repeat = 0; repeat < 3; ++repeat) {
            run.step_to(kShort);
            restore();
            require(run.borrowed() == 0, "restoring must not lend slots again");
        }
        run.step_to(kShort);
    });
    for (const bool accept : {true, false}) {
        scenario(accept ? "pair accepted across the boundary" : "pair rejected across the boundary", [&] {
            auto options = with(264, 8);
            options.paired_verification = true, options.prefill_tokens = 2;
            KvRun run(one, trace, options, kShort);
            run.step_to(6);
            run.pair(false); // rows 7 and 8: up to the boundary, not past it
            require(run.program().position() == 7 && run.borrowed() == 2, "a pair up to row 8 must keep both slots");
            run.pair(accept); // rows 8 and 9
            require(run.program().position() == (accept ? 9U : 8U) && run.borrowed() == 0, "a pair up to row 9 must retire both slots");
            run.step_to(kShort);
        });
    }
    scenario("prefill across the boundary", [&] {
        auto options = with(520, 8);
        options.prefill_tokens = 2, options.span_tokens = 3;
        KvRun run(one, trace, options, kShort);
        run.step_to(4);
        run.prefill(4);
        require(run.borrowed() == 5, "a prefill to row 8 must keep every slot");
        run.prefill(4);
        require(run.borrowed() == 2, "a prefill to row 12 must retire three slots");
        run.step_to(kShort);
    });
    // One pass (span 512) and several (span 16) of a prompt one token too long.
    const auto too_long = [&](const Placed& placed, std::uint32_t span) {
        auto options = with(264, 8);
        options.prefill_tokens = 4, options.span_tokens = span;
        KvRun run(placed, trace, options, kShort);
        run.step_to(4);
        run.refused<std::runtime_error>("a prompt past the context", [&] {
            run.program().prefill(std::span(trace.tokens).subspan(4, 261));
        });
        run.step_to(kShort);
    };
    scenario("prompt past the context, one pass", [&] { too_long(one, 512); });
    scenario("prompt past the context, several passes", [&] { too_long(one, 16); });
    scenario("reset keeps the slots that are left", [&] {
        KvRun run(one, trace, with(264, 8), kShort);
        for (const std::uint32_t end : {8U, kShort, kShort}) {
            run.step_to(end);
            run.program().reset();
            require(run.program().position() == 0 && run.borrowed() == (end == 8 ? 2U : 0U), "slots after reset");
            run.check_slots("after reset: ");
        }
        run.step_to(kShort);
    });
    scenario("options that exclude borrowing", [&] {
        auto swaps = with(264, 8), moving = with(264, 8);
        swaps.host_experts = true, swaps.expert_swaps_per_token = 1;
        require(throws<std::invalid_argument>([&] { Program(*one.model, one.devices, swaps); }), "expert swaps were accepted");
        moving.cpu_experts = true;
        require(throws<std::invalid_argument>([&] { Program(*one.model, one.devices, moving); }), "a dynamic cache was accepted");
    });
    scenario("warm_turn leaves borrowed slots alone", [&] {
        KvRun run(one, trace, with(264, 8), kShort);
        // reset() keeps the heat: replaying the turn makes some experts in RAM clearly hot.
        for (int round = 0; round < 8; ++round) {
            run.program().reset();
            run.step_to(7);
        }
        std::uint64_t swaps = 0;
        if (throws<std::logic_error>([&] { swaps = run.program().warm_turn(8); })) {
            std::cout << "     warm_turn refuses borrowed slots\n";
        } else {
            require(swaps > 0, "warm_turn moved nothing: the scenario proves nothing");
            run.permanent_moved();
        }
        run.check_slots("after warm_turn: ");
        run.step_to(8);
        require(run.borrowed() == 2, "warm_turn retired slots");
        run.step_to(kShort);
    });

    if (contexts.size() < 2) {
        std::cout << "NOT RUN kv: two-device scenarios, one device present\n";
    } else {
        const Placed late = load(3), early = load(4); // the attention block on device 1, on device 0
        for (const Placed* placed : {&late, &early}) {
            scenario(placed == &late ? "two devices, device 1 lends" : "two devices, device 0 lends", [&] {
                KvRun run(*placed, trace, with(264, 8), kShort);
                require(run.borrowed() == 2, "the total counts slots that exist, not the limit per device");
                run.step_to(kShort);
            });
            for (const bool parallel : {false, true}) {
                scenario(parallel ? "two devices, parallel prefill over both tiers" : "two devices, serial prefill over both tiers", [&] {
                    auto options = with(520, 8);
                    options.prefill_tokens = 4, options.span_tokens = 16, options.parallel_segments = parallel;
                    KvRun run(*placed, trace, options, kLong);
                    run.step_to(4);
                    run.prefill(36); // three spans, past row 8
                    require(run.borrowed() == 2, "slots after row 40");
                    run.step();
                    run.prefill(225); // to row 266
                    require(run.borrowed() == 0, "slots after row 266");
                    run.step_to(kLong);
                });
            }
        }
        scenario("two devices, prompt past the context", [&] { too_long(late, 16); });
    }
    std::cout << (failures ? "FAIL" : "PASS") << ": Mistral 5 borrowed KV slots, " << failures << " failed scenarios, "
              << contexts.size() << " device(s)\n";
    return failures ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) try {
    // Last arguments "warm" (experts change places between RAM and device after every token) and
    // "half" (attention caches as FP16 rows, looser tolerance), in this order.
    const bool half = argc > 1 && std::string(argv[argc - 1]) == "half";
    if (half) { --argc; }
    const bool warm = argc > 1 && std::string(argv[argc - 1]) == "warm";
    if (warm) { --argc; }
    // Before those, "prefill=N": positions are advanced N at a time with Program::prefill and only
    // the last one of each pass is compared (through a one-token step).
    // Before that, "tc": batched passes on tensor cores (binary16 operands), compared loosely.
    std::uint32_t prefill = 0;
    bool tensor = false;
    const auto take_prefill = [&] {
        if (argc > 1 && std::string(argv[argc - 1]).rfind("prefill=", 0) == 0) {
            prefill = static_cast<std::uint32_t>(std::stoul(std::string(argv[--argc]).substr(8)));
        }
    };
    take_prefill();
    if (argc > 1 && std::string(argv[argc - 1]) == "tc") { tensor = true, --argc; }
    take_prefill();
    if (false) {
        prefill = static_cast<std::uint32_t>(std::stoul(std::string(argv[--argc]).substr(8)));
    }
    if (argc < 3) {
        std::cout << "SKIP: pass the artifact and the token ids\n";
        return 77;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { return 77; }
    if (argc == 3 && std::string(argv[2]) == "kv") { return check_kv(argv[1], count); }
    std::vector<int> tokens;
    std::stringstream list(argv[2]);
    for (std::string item; std::getline(list, item, ',');) { tokens.push_back(std::stoi(item)); }
    const std::uint32_t split = argc > 3 ? static_cast<std::uint32_t>(std::stoul(argv[3])) : 0;

    reference::Forward oracle(argv[1]);
    const auto blocks = static_cast<std::uint32_t>(oracle.config().blocks.size());
    std::vector<std::unique_ptr<DeviceContext>> contexts;
    contexts.push_back(std::make_unique<DeviceContext>(0));
    std::vector<std::uint32_t> ends{blocks};
    if (split > 0) {
        if (count < 2 || split >= blocks) { throw std::runtime_error("a split needs two devices and a block inside the model"); }
        contexts.push_back(std::make_unique<DeviceContext>(1));
        ends = {split, blocks};
    }
    std::vector<DeviceContext*> devices;
    for (auto& context : contexts) { devices.push_back(context.get()); }
    const Model model(argv[1], devices, ends);
    ProgramOptions options;
    if (argc > 4) { options.max_context = static_cast<std::uint32_t>(std::stoul(argv[4])); }
    // A fifth argument is the device expert cache in bytes with the host-RAM (CPU) tier on.
    if (argc > 5) {
        options.cpu_experts        = true;
        options.expert_cache_bytes = std::stoull(argv[5]);
        options.host_experts       = argc > 6 && std::string(argv[6]) == "host"; // a sixth argument: static residency in RAM
    }
    options.half_caches = half;
    options.expert_swaps_per_token = warm ? 4 : 0;
    options.prefill_tokens = prefill;
    options.tensor_prefill = tensor;
    // M5_CHUNK=n: the prefill=N passes are spans of N tokens run block by block in chunks of n.
    if (std::getenv("M5_CHUNK")) {
        options.span_tokens    = options.prefill_tokens;
        options.prefill_tokens = static_cast<std::uint32_t>(std::atoi(std::getenv("M5_CHUNK")));
    }
    options.prefill_helper     = std::getenv("M5_HELPER") ? std::atoi(std::getenv("M5_HELPER")) : -1;
    options.parallel_segments  = !std::getenv("M5_SERIAL");
    if (std::getenv("M5_PIN")) { options.pinned_expert_bytes = std::strtoull(std::getenv("M5_PIN"), nullptr, 10); }
    // M5_SPAN=n: spans of n tokens, so a prefill=N pass is several spans (two segments run them at once).
    if (std::getenv("M5_SPAN")) { options.span_tokens = static_cast<std::uint32_t>(std::atoi(std::getenv("M5_SPAN"))); }
    options.prefill_upload_min = std::getenv("M5_UPMIN") ? std::atoi(std::getenv("M5_UPMIN")) : 2;
    if (std::getenv("M5_REVERSE_PRIORITY")) {
        const auto& config = model.config();
        for (std::size_t b = config.blocks.size(); b-- > 0;) {
            if (config.blocks[b].ffn != Ffn::Moe) { continue; }
            for (auto id = config.moe.experts; id-- > 0;) {
                options.expert_priority.push_back((std::uint64_t{b} << 32) | id);
            }
        }
    }
    const auto* limit = std::getenv("M5_SPAN_LIMIT");
    const auto span_limit = limit ? std::stoull(limit) : 0;
    const int mode = std::getenv("M5_DECODE_MODE") ? std::atoi(std::getenv("M5_DECODE_MODE")) : 0;
    const DecodeOptions decode{bool(mode & 1), bool(mode & 2), bool(mode & 4), bool(mode & 8), bool(mode & 16),
                                      bool(mode & 32), bool(mode & 64), bool(mode & 128), bool(mode & 256), bool(mode & 512)};
    const bool pairs = std::getenv("M5_VERIFY_PAIR") != nullptr;
    if (pairs) {
        if (tokens.size() < 4) { throw std::invalid_argument("pair test needs at least four tokens"); }
        options.paired_verification = true;
        options.prefill_tokens = 16;
        options.expert_swaps_per_token = 0;
    }
    Program program(model, devices, options);
    if (pairs) {
        std::vector<std::vector<float>> states, scores;
        std::vector<int> sequence;
        int next = tokens.at(0);
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            sequence.push_back(next);
            program.step(next, &states.emplace_back(), &scores.emplace_back(), decode);
            next = static_cast<int>(std::max_element(scores.back().begin(), scores.back().end()) - scores.back().begin());
        }
        const auto counts = std::vector<std::uint32_t>(program.route_counts().begin(), program.route_counts().end());
        program.reset();
        std::vector<float> h, l, first;
        bool accept = false;
        for (std::size_t i = 0; i < sequence.size();) {
            if (i + 1 == sequence.size()) {
                program.step(sequence[i], &h, &l, decode);
            } else {
                const int draft = (sequence[i + 1] + (accept ? 0 : 1)) % model.config().vocab_size;
                const bool hit = program.verify_pair(sequence[i], draft, h, l, first, decode);
                if (hit != accept || first != states[i]) { throw std::runtime_error("pair decision or first row mismatch"); }
                if (hit) { ++i; }
                accept = !accept;
            }
            if (h != states[i] || l != scores[i] || program.position() != i + 1) {
                throw std::runtime_error("pair rollback mismatch at " + std::to_string(i));
            }
            ++i;
        }
        for (std::size_t i = 0; i < counts.size(); ++i) {
            if (program.route_counts()[i] != 2 * counts[i]) { throw std::runtime_error("rejected route leaked"); }
        }
        program.reset();
        program.step(sequence[0], &h, &l, decode);
        program.save_prefix();
        const std::vector<std::uint32_t> prefix_counts(program.route_counts().begin(), program.route_counts().end());
        for (int repeat = 0; repeat < 3; ++repeat) {
            program.restore_prefix();
            if (!std::equal(prefix_counts.begin(), prefix_counts.end(), program.route_counts().begin())) {
                throw std::runtime_error("trial routing counts leaked into prefix");
            }
            if (program.position() != 1) { throw std::runtime_error("prefix cursor mismatch"); }
            for (std::size_t i = 1; i < 4; ++i) {
                program.step(sequence[i], &h, &l, decode);
                if (h != states[i] || l != scores[i]) { throw std::runtime_error("prefix replay mismatch"); }
            }
        }
        program.reset();
        bool invalidated = false;
        try { program.restore_prefix(); } catch (const std::logic_error&) { invalidated = true; }
        if (!invalidated) { throw std::runtime_error("stale prefix"); }
        std::cout << "PASS paired acceptance, rejection, states, logits, routing counts and prefix replay\n";
        program.reset();
    }

    double worst_hidden = 0, worst_logit = 0;
    bool same = true;
    std::vector<float> hidden, logits;
    for (std::size_t position = 0; position < tokens.size(); ++position) {
        // With prefill=N: N positions go through one batched pass, then one is stepped and compared.
        if (prefill > 1 && position % (prefill + 1) == 0) {
            const std::size_t batch = std::min<std::size_t>(prefill, tokens.size() - 1 - position);
            if (batch > 0) {
                for (std::size_t skipped = 0; skipped < batch; ++skipped) { oracle.step(tokens[position + skipped]); }
                program.prefill(std::span(tokens).subspan(position, batch), span_limit);
                position += batch;
            }
        }
        const auto& want_hidden = oracle.step(tokens[position]);
        const auto want_logits  = oracle.logits();
        program.step(tokens[position], &hidden, &logits, decode);
        if (std::getenv("M5_TURN_WARM") && position % 4 == 3) { program.warm_turn(8); }
        const auto error = [](const std::vector<float>& got, const reference::Vector& want) {
            double scale = 0, worst = 0;
            for (std::size_t index = 0; index < want.size(); ++index) {
                scale = std::max(scale, std::abs(want[index]));
                worst = std::max(worst, std::abs(got[index] - want[index]));
            }
            return worst / scale;
        };
        const double eh = error(hidden, want_hidden), el = error(logits, want_logits);
        const auto mine   = std::max_element(logits.begin(), logits.end()) - logits.begin();
        const auto theirs = std::max_element(want_logits.begin(), want_logits.end()) - want_logits.begin();
        const bool routes = program.routed() == oracle.trace().experts;
        // Tensor-core passes perturb the state: a near-tie may route or rank differently.
        same              = same && (tensor || (mine == theirs && routes));
        worst_hidden      = std::max(worst_hidden, eh);
        worst_logit       = std::max(worst_logit, el);
        std::cout << "position " << position << " argmax " << mine << " (reference " << theirs
                  << ") hidden " << eh << " logits " << el << (routes ? "" : "  ROUTES DIFFER") << '\n';
    }
    const auto& counters = program.counters();
    std::cout << "worst relative error: hidden " << worst_hidden << ", logits " << worst_logit
              << "; expert hits " << counters.expert_hits << " misses " << counters.expert_misses
              << " on cpu " << counters.cpu_experts << " exchanges " << counters.expert_swaps << '\n';
    if (std::getenv("M5_TURN_WARM") && !counters.expert_swaps) { throw std::runtime_error("no turn swaps exercised"); }
    if (std::getenv("M5_REQUIRE_DIRECT") && (!counters.direct_uploads ||
        counters.direct_uploads != counters.uploaded_experts)) {
        throw std::runtime_error("expected every host upload to use registered memory");
    }
    // FP32 activations against the FP64 reference over the same weights.
    const double tolerance = tensor ? 5e-2 : half ? 5e-3 : 2e-4;
    if (!same || !(worst_hidden < tolerance) || !(worst_logit < tolerance)) {
        std::cerr << "FAIL: the GPU program differs from the reference\n";
        return 1;
    }
    std::cout << "PASS: Mistral 5 GPU program, " << tokens.size() << " positions"
              << (split ? ", two devices" : ", one device") << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
