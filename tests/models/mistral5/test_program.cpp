// Mistral 5 GPU program against the CPU reference forward, token by token.
//   infernix_mistral5_program_test <model.infernix> <tokens> [split] [max_context] [cache_bytes]
// `split` > 0 puts blocks [0, split) on device 0 and the rest on device 1.
// Compares the final hidden state and the logits of every position, and the routed experts.
#include "core/device.h"
#include "models/mistral5/program.h"
#include "models/mistral5/reference/forward.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace infernix;
using namespace infernix::models::mistral5;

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
        options.four_row_verification = std::getenv("M5_VERIFY_FOUR") != nullptr;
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
        if (options.four_row_verification && sequence.size() >= 5) {
            for (int n : {3, 4}) {
                for (int keep = 1; keep <= n; ++keep) {
                    program.reset();
                    std::vector<int> window(sequence.begin(), sequence.begin() + n);
                    if (keep < n) { window[keep] = (window[keep] + 1) % model.config().vocab_size; }
                    if (program.verify_window(window, first, l, decode) != keep || l != scores[keep - 1]) {
                        throw std::runtime_error("window verification mismatch");
                    }
                    program.step(sequence[keep], &h, &l, decode);
                    if (h != states[keep] || l != scores[keep]) { throw std::runtime_error("window continuation mismatch"); }
                }
            }
            std::cout << "PASS 3/4-row windows and continuation" << std::endl;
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
