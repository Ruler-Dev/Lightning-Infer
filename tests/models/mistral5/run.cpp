// Runs Mistral 5 on the GPU program: greedy generation from a chat prompt, with timings.
//   infernix_mistral5_run <model.infernix> --user TEXT [--system TEXT] [--effort none|low|high|max]
//       [--max-tokens N] [--raw] [--split BLOCK] [--context N] [--cache-gib G0[,G1]]
//       [--check FILE] [--cpu-experts] [--cpu-workers N] [--host-experts]
//       [--user-file PATH] [--routes-out FILE] [--placement FILE] [--half-caches | --int8-caches]
// --chat-jsonl PATH: replay each messages array independently, preserving expert residency.
// --reuse-prefix: checkpoint every replay prompt except its last token, reuse only on exact prefix match.
// --mtp-window 2|4: Nano greedy speculation with fixed placement. --draft-vocab PATH limits proposals.
// --lookup-min N: use a verified history continuation after an exact N-token suffix match.
// --nano-offload: dense on PCI device 1, resident experts on device 0, fixed placement.
// --ram-embedding reads the original embedding table into RAM during model load.
// --kv-experts N allows up to N extra experts in unused INT8 cache rows. The
// --mtp-check reserves the turn up front for reproducible serial verification.
// --local-slots N fixes the dual-cache local allocation within the free memory budget.
// --chain-threshold P stops MTP after cumulative top probabilities fall below P.
// Repeat once per decode mode for matched sweeps. Zero keeps fixed-length proposals.
// --nano-mx8: experimental lossy MXFP8 for large Nano block projections and decode head.
// --mtp-check verifies the first trial per prompt against serial and compares later trials by ID. --overlap-nano uses the transfer stream.
// --bench-span N (repeatable): interleave --repeat trials per span before the ordinary run.
// --decode-mode M (repeatable, default 27 for --host-experts, 0 otherwise): mask 1 overlap CPU, 2 pinned router and partial sort,
// 4 four-row Q8 tiles, 8 overlap first-segment promotions, 16 grouped device experts. Multiple modes alternate order with fixed expert placement.
// 32 enqueue mixer/shared before waiting for pinned router, 64 flush + pinned host result,
// 128 alternate Q8 matvec, 256 diagnostic stream intervals (time separately), 512 GDP graphs.
// Bit 13 uses mapped expert transfers, bit 14 queries the expert stream after dispatch (offload only).
// Bit 15 merges host and device experts, bit 16 uses the active CPU lane, bit 17 captures
// mapped remote expert work in a graph, bit 18 dispatches merged remote work on another thread.
// Bits 10..12 select submission before the CPU join: 0 none, 1 stream query, 2 stream sync,
// 3 event record, 4 record + query, 5 record + sync, 6 record + poll.
// --decode-repeat N: replay each prompt from reset (or --reuse-prefix snapshot) and compare greedy IDs.
// Expert residency persists across repetitions, including any --warm promotions.
// --warm N: with --host-experts, up to N experts per device and token move from RAM to the device
// in place of colder ones.
// --prefill-tokens N: the prompt is advanced N tokens per pass (batched prefill) instead of one.
// --int8-caches stores Nano keys, values and index keys as signed bytes with FP32 row scales.
// --half-caches keeps the attention caches as FP16 rows (half the device memory per context row).
// --user and --user-file may repeat: the prompts run one after another from an empty context.
// --host-experts: static residency (devices + process RAM). --placement names a route-count file
// whose most routed experts go on the devices; --routes-out adds this run's counts to a file
// (--routes-first N: only those of the first N prompts).
// --cpu-experts: once the device cache (--cache-gib) is full, experts run on the CPU from RAM.
// --split puts blocks [0, BLOCK) on device 0 and the rest on device 1.
// --check compares every position with a dump written by infernix_mistral5_reference_run
// (same prompt): final hidden state, logits of generated positions, and follows the dump's tokens.
#include "artifact/schema.h"
#include "models/mistral5/draft_window.h"
#include "models/mistral5/prompt_lookup.h"
#include "core/device.h"
#include "core/device_guard.h"
#include "models/mistral5/frontend/chat.h"
#include "models/mistral5/program.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iterator>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace infernix;
using namespace infernix::models::mistral5;

namespace {

// Route counts: "M5RC", blocks, experts, then blocks * experts counts, all little-endian u32.
std::vector<std::uint32_t> read_routes(const std::string& path, std::uint32_t blocks, std::uint32_t experts) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { return {}; }
    std::uint32_t header[3] = {};
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    std::vector<std::uint32_t> counts(std::size_t{blocks} * experts);
    in.read(reinterpret_cast<char*>(counts.data()), static_cast<std::streamsize>(counts.size() * 4));
    if (!in || header[0] != 0x4352354DU || header[1] != blocks || header[2] != experts) {
        throw std::runtime_error(path + " is not a route-count file of this model");
    }
    return counts;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc < 2) { throw std::runtime_error("usage: <model.infernix> --user TEXT [options]"); }
    std::vector<std::string> users;
    std::vector<std::vector<ChatMessage>> histories;
    std::string system, check, routes_out, placement;
    ReasoningEffort effort = ReasoningEffort::None;
    int max_tokens = 32;
    bool half_caches = false, int8_caches = false;
    bool stripe = false;
    bool mx8 = false, offload = false, local_cache = false, compact_head = false, ram_embedding = false;
    int fp4_terms = 0;
    int lookup_min = 0;
    int mtp_window = 0;
    bool check_mtp = false;
    bool overlap_nano = false;
    std::string draft_vocab;
    int draft_limit = 0, local_limit = 0, kv_slots = 0;
    std::vector<float> thresholds;
    bool reuse_prefix = false;
    bool raw = false, cpu_experts = false, profile = false, generic = false, prefetch = false, host = false, serial_segments = false;
    double pin_gib = 0;
    int repeat = 1, decode_repeat = 1;
    unsigned cpu_workers = 11, warm = 0, batch = 0;
    bool exact_prefill = false;
    int helper = -1;
    std::uint32_t span = 0;
    std::vector<std::size_t> bench_spans;
    std::vector<int> modes;
    std::size_t routes_first = 0; // prompts counted by --routes-out (0 = all)
    std::uint32_t split = 0, context = 4096;
    double cache_gib[2] = {-1.0, -1.0}; // negative: all free VRAM but a reserve
    for (int index = 2; index < argc; ++index) {
        const std::string flag = argv[index];
        const auto value = [&] {
            if (index + 1 >= argc) { throw std::runtime_error(flag + " needs a value"); }
            return std::string(argv[++index]);
        };
        if (flag == "--user") { users.push_back(value()); }
        else if (flag == "--ram-embedding") { ram_embedding = true; }
        else if (flag == "--compact-head") { compact_head = true; }
        else if (flag == "--stripe-cache") { stripe = local_cache = offload = true; }
        else if (flag == "--nano-dual-cache") { local_cache = offload = true; }
        else if (flag == "--nano-offload") { offload = true; }
        else if (flag == "--nano-mx8") { mx8 = true; }
        else if (flag == "--nano-fp4") { fp4_terms = std::stoi(value()); }
        else if (flag == "--lookup-min") { lookup_min = std::stoi(value()); }
        else if (flag == "--mtp-window") { mtp_window = std::stoi(value()); }
        else if (flag == "--mtp-check") { check_mtp = true; }
        else if (flag == "--overlap-nano") { overlap_nano = true; }
        else if (flag == "--kv-experts") { kv_slots = std::stoi(value()); }
        else if (flag == "--local-slots") { local_limit = std::stoi(value()); }
        else if (flag == "--chain-threshold") { thresholds.push_back(std::stof(value())); }
        else if (flag == "--draft-limit") { draft_limit = std::stoi(value()); }
        else if (flag == "--draft-vocab") { draft_vocab = value(); }
        else if (flag == "--reuse-prefix") { reuse_prefix = true; }
        else if (flag == "--chat-jsonl") {
            if (!users.empty()) { throw std::invalid_argument("pass --chat-jsonl alone"); }
            std::ifstream in(value(), std::ios::binary);
            if (!in) { throw std::runtime_error("cannot open --chat-jsonl"); }
            for (std::string line; std::getline(in, line);) {
                if (line.empty()) { continue; }
                const auto request = artifact::Json::parse(line);
                auto& history = histories.emplace_back();
                for (const auto& m : request.at("messages")) {
                    ChatMessage msg;
                    const auto role = m.at("role").get<std::string>();
                    if (role == "assistant") { msg.role = ChatRole::Assistant; }
                    else if (role == "system") { msg.role = ChatRole::System; }
                    else if (role == "user") { msg.role = ChatRole::User; }
                    else { throw std::invalid_argument("unsupported replay role"); }
                    msg.parts.push_back(MessagePart{.kind = MessagePartKind::Text,
                                                    .text = m.at("content").get<std::string>()});
                    history.push_back(std::move(msg));
                }
                if (history.empty() || history.back().role != ChatRole::User) {
                    throw std::invalid_argument("replay must end with user");
                }
                users.emplace_back();
            }
        }
        else if (flag == "--user-file") {
            std::ifstream in(value(), std::ios::binary);
            if (!in) { throw std::runtime_error("cannot open the --user-file"); }
            users.emplace_back(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        else if (flag == "--routes-out") { routes_out = value(); }
        else if (flag == "--routes-first") { routes_first = std::stoul(value()); }
        else if (flag == "--placement") { placement = value(); }
        else if (flag == "--system") { system = value(); }
        else if (flag == "--check") { check = value(); }
        else if (flag == "--max-tokens") { max_tokens = std::stoi(value()); }
        else if (flag == "--raw") { raw = true; }
        else if (flag == "--int8-caches") { int8_caches = true; }
        else if (flag == "--half-caches") { half_caches = true; }
        else if (flag == "--warm") { warm = static_cast<unsigned>(std::stoul(value())); }
        else if (flag == "--prefill-tokens") { batch = static_cast<unsigned>(std::stoul(value())); }
        else if (flag == "--exact-prefill") { exact_prefill = true; }
        else if (flag == "--prefill-helper") { helper = std::stoi(value()); }
        else if (flag == "--span-tokens") { span = static_cast<std::uint32_t>(std::stoul(value())); }
        else if (flag == "--bench-span") { bench_spans.push_back(std::stoul(value())); }
        else if (flag == "--serial-segments") { serial_segments = true; }
        else if (flag == "--pin-gib") { pin_gib = std::stod(value()); }
        else if (flag == "--decode-mode") { modes.push_back(std::stoi(value())); }
        else if (flag == "--decode-repeat") { decode_repeat = std::stoi(value()); }
        else if (flag == "--repeat") { repeat = std::stoi(value()); }
        else if (flag == "--cpu-experts") { cpu_experts = true; }
        else if (flag == "--profile") { profile = true; }
        else if (flag == "--prefetch") { prefetch = true; }
        else if (flag == "--host-experts") { host = true; }
        else if (flag == "--generic-matvec") { generic = true; }
        else if (flag == "--cpu-workers") { cpu_workers = static_cast<unsigned>(std::stoul(value())); }
        else if (flag == "--split") { split = static_cast<std::uint32_t>(std::stoul(value())); }
        else if (flag == "--context") { context = static_cast<std::uint32_t>(std::stoul(value())); }
        else if (flag == "--cache-gib") {
            const std::string text = value();
            const auto comma = text.find(',');
            cache_gib[0] = std::stod(text.substr(0, comma));
            cache_gib[1] = comma == std::string::npos ? cache_gib[0] : std::stod(text.substr(comma + 1));
        } else if (flag == "--effort") {
            const std::string name = value();
            effort = name == "none" ? ReasoningEffort::None : name == "low" ? ReasoningEffort::Low
                   : name == "max" ? ReasoningEffort::Max : ReasoningEffort::High;
        } else { throw std::runtime_error("unknown option " + flag); }
    }
    // Explicit mode 0 keeps the serial CPU/router path for comparisons.
    if (int8_caches && half_caches) throw std::invalid_argument("select one cache format");
    if (modes.empty()) { modes.push_back(host ? 27 : 0); }
    if (!thresholds.empty() && (!mtp_window || !compact_head || draft_vocab.empty() ||
        (thresholds.size() != 1 && thresholds.size() != modes.size())))
        throw std::invalid_argument("--chain-threshold needs MTP with compact draft vocabulary and one value or one per mode");
    const bool compare_mtp = check_mtp && reuse_prefix && modes.size() > 1;
    if (std::any_of(modes.begin(), modes.end(), [](int mode) { return mode < 0 || mode > 524287 || ((mode >> 10) & 7) == 7; }) ||
        (modes.size() > 1 && (warm || (!compare_mtp && decode_repeat < 2)))) {
        throw std::invalid_argument("decode modes must be 0..524287 with fence 0..6, comparisons require --warm 0 and either --decode-repeat >= 2 or --reuse-prefix --mtp-check");
    }
    if (decode_repeat < 1 || (decode_repeat > 1 && (repeat != 1 || max_tokens < 1 || !check.empty() || !routes_out.empty()))) {
        throw std::invalid_argument("decode repetitions require positive token counts and no --repeat, --check or --routes-out");
    }
    for (const auto limit : bench_spans) {
        if (!limit || limit > std::max(span, batch) || batch < 2 || repeat < 2 || warm || !check.empty() ||
            !routes_out.empty() || decode_repeat > 1) {
            throw std::invalid_argument("--bench-span requires a positive span within capacity, batched prefill, "
                                        "--repeat >= 2, fixed placement and no dump, route export or decode repetitions");
        }
    }
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::time_point since) {
        return std::chrono::duration<double>(Clock::now() - since).count();
    };
    auto start = Clock::now();
    if (!histories.empty() && (users.size() != histories.size() || raw || !system.empty())) {
        throw std::invalid_argument("pass --chat-jsonl without other prompt options");
    }
    if (reuse_prefix && (histories.empty() || !host || warm || batch < 2 || repeat != 1 ||
                         !check.empty() || !routes_out.empty())) {
        throw std::invalid_argument("--reuse-prefix requires --chat-jsonl, batched prefill, fixed host experts "
                                    "and no --repeat, dumps or route export");
    }
    std::vector<std::unique_ptr<DeviceContext>> contexts;
    if (!offload && std::any_of(modes.begin(), modes.end(), [](int mode) { return mode >= 8192; }))
        throw std::invalid_argument("mapped or flushed expert streams require offload");
    if (lookup_min && (lookup_min < 2 || lookup_min > 64 || !mtp_window))
        throw std::invalid_argument("--lookup-min requires MTP and 2..64 matching tokens");
    if (offload && (split || !host || warm || !overlap_nano || mtp_window != 4 || !mx8 || fp4_terms)) {
        throw std::invalid_argument("--nano-offload needs --host-experts --nano-mx8 --overlap-nano --mtp-window 4, no split, warm or FP4");
    }
    contexts.push_back(std::make_unique<DeviceContext>(offload ? 1 : 0));
    if (split > 0) { contexts.push_back(std::make_unique<DeviceContext>(1)); }
    std::vector<DeviceContext*> devices;
    for (auto& item : contexts) { devices.push_back(item.get()); }

    // The block count is only known from the config: open once to read it.
    std::uint32_t blocks = 0;
    {
        const artifact::Reader reader(argv[1]);
        blocks = static_cast<std::uint32_t>(parse_text_config(reader.directory().component("text").config).blocks.size());
    }
    const std::vector<std::uint32_t> ends = split > 0 ? std::vector{split, blocks} : std::vector{blocks};
    if ((mtp_window || check_mtp || overlap_nano || !draft_vocab.empty()) &&
        ((mtp_window != 2 && mtp_window != 4) || !host || warm || batch < 4 || profile || generic ||
         !check.empty() || !routes_out.empty() || max_tokens < 1 || !bench_spans.empty() || (check_mtp && decode_repeat != 1))) {
        throw std::invalid_argument("MTP needs --mtp-window 2 or 4, batched prefill and fixed host experts");
    }
    if (kv_slots < 0) throw std::invalid_argument("invalid KV slots");
    if (local_limit < 0 || (local_limit && !local_cache)) throw std::invalid_argument("invalid local slots or missing dual cache");
    if (draft_limit < 0 || (draft_limit && draft_vocab.empty())) throw std::invalid_argument("--draft-limit requires a nonnegative limit and a vocabulary");
    if (compact_head && !mx8) throw std::invalid_argument("--compact-head requires --nano-mx8");
    const Model model(argv[1], devices, ends, mtp_window != 0, mx8, compact_head, ram_embedding);
    std::unique_ptr<MtpHead> predictor;
    if (mtp_window) {
        if (!model.nano()) { throw std::invalid_argument("MTP replay requires Nano"); }
        predictor = std::make_unique<MtpHead>(model, *devices.back(), std::min<unsigned>(context, max_tokens));
        if (fp4_terms) { predictor->set_nano_fp4(fp4_terms); }
        if (!draft_vocab.empty()) {
            auto ids = read_draft_ids(draft_vocab);
            if (draft_limit && size_t(draft_limit) < ids.size()) ids.resize(draft_limit);
            predictor->set_draft_vocab(ids);
        }
    }
    ProgramOptions options;
    options.paired_verification = mtp_window != 0;
    if (offload) options.nano_expert_device = 0;
    options.nano_local_cache = local_cache;
    options.nano_stripe_cache = stripe;
    options.nano_local_limit = local_limit;
    options.nano_kv_slots = kv_slots;
    options.nano_fp4_terms = fp4_terms;
    options.overlap_nano_experts = overlap_nano;
    options.four_row_verification = mtp_window == 4;
    options.max_context        = context;
    for (std::size_t index = 0; index < devices.size(); ++index) {
        const DeviceGuard guard(devices[index]->device);
        std::size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        // Reserve for scratch; more on the device that also drives a desktop.
        const double reserve = index == 0 ? 1.0 : 2.0;
        options.segment_cache_bytes.push_back(cache_gib[index] >= 0
            ? static_cast<std::uint64_t>(cache_gib[index] * (1ULL << 30)) : ProgramOptions::kAllFree);
        options.segment_reserve_bytes.push_back(static_cast<std::uint64_t>(reserve * (1ULL << 30)));
        std::cerr << "device " << devices[index]->device << ": dense weights loaded, "
                  << static_cast<double>(free_bytes) / (1ULL << 30) << " GiB free\n";
    }
    options.half_caches = half_caches;
    options.int8_caches = int8_caches;
    options.expert_swaps_per_token = warm;
    options.prefill_tokens = batch;
    options.tensor_prefill = !exact_prefill;
    options.prefill_helper = helper;
    options.span_tokens    = span;
    options.parallel_segments = !serial_segments;
    options.pinned_expert_bytes = static_cast<std::uint64_t>(pin_gib * 1073741824.0);
    options.cpu_experts = cpu_experts;
    options.profile     = profile;
    options.host_experts = host;
    options.fast_matvec = !generic;
    options.cpu_workers = cpu_workers;
    const std::uint32_t experts = model.config().moe.experts;
    if (!placement.empty()) {
        const auto counts = read_routes(placement, blocks, experts);
        if (counts.empty()) { throw std::runtime_error("cannot open " + placement); }
        std::vector<std::uint64_t> keys;
        for (std::size_t at = 0; at < counts.size(); ++at) {
            if (counts[at]) { keys.push_back((static_cast<std::uint64_t>(at / experts) << 32) | (at % experts)); }
        }
        const auto count_of = [&](std::uint64_t key) { return counts[(key >> 32) * experts + (key & 0xFFFFFFFFU)]; };
        std::stable_sort(keys.begin(), keys.end(),
                         [&](std::uint64_t l, std::uint64_t r) { return count_of(l) > count_of(r); });
        options.expert_priority = std::move(keys);
    }
    Program program(model, devices, options);
    std::cerr << "context " << context << " rows (" << (int8_caches ? "INT8" : half_caches ? "FP16" : "FP32") << " caches), expert cache "
              << static_cast<double>(program.counters().device_cache_bytes) / (1ULL << 30) << " GiB on the devices\n";
    if (host) {
        const auto& made = program.counters();
        std::cerr << "expert residency: " << static_cast<double>(made.device_expert_bytes) / (1ULL << 30)
                  << " GiB on the devices, " << static_cast<double>(made.host_bytes) / (1ULL << 30)
                  << " GiB in RAM (" << static_cast<double>(made.pinned_expert_bytes) / 1073741824.0 << " GiB page-locked), read in " << made.residency_seconds << " s\n";
    }
    if (prefetch) {
        const auto began = Clock::now();
        const double gib = static_cast<double>(program.prefetch_experts()) / (1ULL << 30);
        std::cerr << "experts read into RAM: " << gib << " GiB in " << seconds(began) << " s ("
                  << gib * 1024 / std::max(seconds(began), 1e-9) << " MiB/s)\n";
    }
    const frontend::Tekken tekken(model.vocabulary(), static_cast<int>(model.config().special_count));

    if (users.empty()) { throw std::runtime_error("no prompt: pass --user or --user-file"); }
    if (users.size() > 1 && !check.empty()) { throw std::runtime_error("--check takes one prompt"); }
    std::cerr << "loaded in " << seconds(start) << " s\n";

    std::ifstream dump;
    if (!check.empty()) {
        dump.open(check, std::ios::binary);
        if (!dump) { throw std::runtime_error("cannot open " + check); }
    }
    double worst_hidden = 0, worst_logit = 0;
    bool same_tokens = true;
    std::vector<float> hidden, logits, want;
    const auto compare = [&](int token, bool with_logits) {
        if (!dump.is_open()) { return; }
        std::int32_t header[2];
        dump.read(reinterpret_cast<char*>(header), sizeof(header));
        if (!dump || header[0] != token || (header[1] != 0) != with_logits) {
            throw std::runtime_error("the dump does not match this prompt at this position");
        }
        const auto relative = [&](const std::vector<float>& got) {
            want.resize(got.size());
            dump.read(reinterpret_cast<char*>(want.data()), static_cast<std::streamsize>(want.size() * 4));
            double scale = 0, worst = 0;
            for (std::size_t i = 0; i < got.size(); ++i) {
                scale = std::max(scale, std::abs(double{want[i]}));
                worst = std::max(worst, std::abs(double{got[i]} - want[i]));
            }
            return worst / scale;
        };
        const double here = relative(hidden);
        std::cerr << "  position " << program.position() - 1 << " hidden error " << here << '\n';
        worst_hidden = std::max(worst_hidden, here);
        if (with_logits) {
            worst_logit = std::max(worst_logit, relative(logits));
            same_tokens = same_tokens && std::max_element(logits.begin(), logits.end()) - logits.begin() ==
                                             std::max_element(want.begin(), want.end()) - want.begin();
        }
    };

    double prefill_seconds = 0, decode_seconds = 0;
    std::size_t prefill_tokens = 0, decode_tokens = 0;
    std::vector<std::uint32_t> counted;
    std::vector<int> saved;
    int last_anchor = -1;
    DecodeOptions last_options{};
    for (const std::string& user : users) {
        if (routes_first && static_cast<std::size_t>(&user - users.data()) == routes_first) {
            counted.assign(program.route_counts().begin(), program.route_counts().end());
        }
        std::vector<int> prompt;
        if (!histories.empty()) {
            prompt = frontend::render_chat(tekken, histories[&user - users.data()], {.reasoning_effort = effort}).ids;
        } else if (raw) {
            prompt.push_back(model.config().bos_token_id);
            tekken.encode(user, prompt);
        } else {
            std::vector<ChatMessage> chat;
            const auto add = [&](ChatRole role, const std::string& text) {
                ChatMessage message;
                message.role = role;
                message.parts.push_back(MessagePart{.kind = MessagePartKind::Text, .text = text});
                chat.push_back(std::move(message));
            };
            if (!system.empty()) { add(ChatRole::System, system); }
            add(ChatRole::User, user);
            prompt = frontend::render_chat(tekken, chat, {.reasoning_effort = effort}).ids;
        }
        if (!bench_spans.empty()) {
            std::vector<std::vector<double>> rates(bench_spans.size());
            for (int run = 0; run < repeat; ++run) {
                for (std::size_t i = 0; i < bench_spans.size(); ++i) {
                    const auto index = run % 2 ? bench_spans.size() - 1 - i : i;
                    program.reset();
                    const auto before = program.counters();
                    start = Clock::now();
                    program.prefill(std::span(prompt).first(prompt.size() - 1), bench_spans[index]);
                    const double took = seconds(start);
                    const auto after = program.counters();
                    const double rate = (prompt.size() - 1) / took;
                    if (run) { rates[index].push_back(rate); }
                    program.step(prompt.back(), nullptr, &logits);
                    const auto top = std::max_element(logits.begin(), logits.end()) - logits.begin();
                    std::cerr << "span " << bench_spans[index] << " run " << run + 1 << ": " << rate
                              << " tok/s, uploads " << after.uploaded_experts - before.uploaded_experts
                              << ", direct " << after.direct_uploads - before.direct_uploads
                              << ", gather " << after.upload_seconds - before.upload_seconds << " s, top-1 " << top << '\n';
                }
            }
            for (std::size_t i = 0; i < rates.size(); ++i) {
                auto& row = rates[i];
                std::sort(row.begin(), row.end());
                std::cerr << "span " << bench_spans[i] << " warm median "
                          << (row[(row.size() - 1) / 2] + row[row.size() / 2]) * 0.5 << " tok/s\n";
            }
        }
        // --repeat N: the prefill alone N - 1 more times first, each from an empty context.
        for (int run = 1; run < repeat && bench_spans.empty() && batch > 1 && !dump.is_open(); ++run) {
            program.reset();
            start = Clock::now();
            program.prefill(std::span(prompt).first(prompt.size() - 1));
            const double took = seconds(start);
            std::cerr << "prefill run " << run << ": " << took << " s (" << (prompt.size() - 1) / took << " tok/s)";
            for (const auto& row : program.profile()) {
                if (row.first.rfind("wall:", 0) == 0) { std::cerr << "; " << row.first << " " << row.second.first; }
            }
            std::cerr << "; gathered " << program.counters().upload_seconds << " s\n";
        }
        if (kv_slots) {
            if (check_mtp) program.reserve_rows(prompt.size() + size_t(max_tokens) - 1);
            std::cerr << "Nano active slots " << program.resident_slots().front() << "\n";
        }
        std::vector<std::vector<double>> trials(modes.size());
        const auto stage_time = [&](const char* key) {
            for (const auto& entry : program.profile()) {
                if (entry.first == key) { return entry.second.first; }
            }
            return 0.0;
        };
        std::vector<int> first_generation;
        bool identical = true;
        for (std::size_t trial = 0; trial < modes.size() * decode_repeat; ++trial) {
            const auto run = trial / modes.size();
            const auto index = (trial + run) % modes.size();
            const int mode = modes[index];
            const DecodeOptions decode_options{bool(mode & 1), bool(mode & 2), bool(mode & 4), bool(mode & 8), bool(mode & 16),
                                      bool(mode & 32), bool(mode & 64), bool(mode & 128), bool(mode & 256), bool(mode & 512), unsigned((mode >> 10) & 7),
                                      bool(mode & 8192), bool(mode & 16384), bool(mode & 32768), bool(mode & 65536), bool(mode & 131072), bool(mode & 262144)};
            auto& rates = trials[index];
            const auto prefix = std::span(prompt).first(prompt.size() - 1);
            const auto cached = reuse_prefix && saved.size() <= prefix.size() &&
                                std::equal(saved.begin(), saved.end(), prefix.begin()) ? saved.size() : 0;
            const auto fresh = prefix.size() - cached;
            if (!cached) { program.reset(); }
            start = Clock::now();
            if (cached) { program.restore_prefix(); }
            if (batch > 1 && !dump.is_open()) {
                if (fresh) { program.prefill(prefix.subspan(cached)); }
                if (reuse_prefix && (!cached || fresh)) {
                    program.save_prefix();
                    saved.assign(prefix.begin(), prefix.end());
                }
            } else {
                for (std::size_t index = 0; index + 1 < prompt.size(); ++index) {
                    program.step(prompt[index], dump.is_open() ? &hidden : nullptr, nullptr);
                    compare(prompt[index], false);
                }
            }
            if (check_mtp && !reuse_prefix) { program.save_prefix(); }
            const double prefill = seconds(start);
            const auto before = program.counters();
            const auto prior = decode_options.events ? program.profile() : decltype(program.profile()){};
            const double first = stage_time("wall: first segment"), later = stage_time("wall: later segment");
            int token = prompt.back();
            last_anchor = token;
            last_options = decode_options;
            std::vector<int> generated;
            start = Clock::now();
            struct WindowStats {
                std::vector<int>& ids;
                int offered = 0, accepted = 0, pairs = 0;
                double predict_ms = 0, verify_ms = 0, advance_ms = 0;
            } stats{generated};
            std::vector<float> rows;
            if (predictor) {
                predictor->reset();
                if (!thresholds.empty()) {
                    const float threshold = thresholds[thresholds.size() == 1 ? 0 : index];
                    predictor->set_chain_threshold(threshold);
                    std::cerr << "MTP threshold " << threshold << " mode " << mode << '\n';
                }
            }
            const auto eos = model.config().eos_token_id;
            PromptLookup lookup;
            size_t indexed = 0, retrieved = 0, retrieved_hits = 0;
            if (lookup_min) for (const int id : prompt) lookup.append(id);
            while (static_cast<int>(generated.size()) < max_tokens) {
                if (predictor && !generated.empty() && generated.size() + 1 < max_tokens) {
                    std::span<const int> continuation;
                    if (lookup_min) {
                        while (indexed < generated.size()) lookup.append(generated[indexed++]);
                        const auto match = lookup.lookup();
                        if (match.length >= size_t(lookup_min) && match.continuation.size() >= program.window_limit()-1)
                            continuation = match.continuation;
                    }
                    const int prior_hits = stats.accepted;
                    token = verify_drafts(program, *predictor, stats, max_tokens, eos, hidden, rows, logits,
                                          decode_options, continuation);
                    if (!continuation.empty()) {
                        ++retrieved;
                        retrieved_hits += stats.accepted - prior_hits;
                    }
                    if (generated.back() == eos) { generated.pop_back(); break; }
                } else {
                    program.step(token, (predictor || dump.is_open()) ? &hidden : nullptr, &logits, decode_options);
                    compare(token, true);
                    token = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
                }
                if (token == eos) { break; }
                generated.push_back(token);
            }
            const double decode = seconds(start);
            if (lookup_min) std::cerr << "History windows " << retrieved << " accepted " << retrieved_hits << '\n';
            if (predictor) {
                std::cerr << "MTP windows " << stats.pairs << " accepted " << stats.accepted << "/" << stats.offered
                          << " draft ms " << stats.predict_ms << " verify ms " << stats.verify_ms
                          << " advance ms " << stats.advance_ms << std::endl;
            }
            if (predictor && stats.pairs) {
                // Capture before the serial oracle changes counters. Includes initial/final
                // single-token steps, normalized over speculative windows. Timers overlap.
                const auto& now = program.counters();
                const double ms = 1000.0 / stats.pairs;
                std::cerr << "MTP per window: CPU experts " << double(now.cpu_experts-before.cpu_experts)/stats.pairs
                          << ", CPU ms " << ms*(now.cpu_seconds-before.cpu_seconds)
                          << ", join ms " << ms*(now.cpu_join_seconds-before.cpu_join_seconds)
                          << ", router wait ms " << ms*(now.route_wait_seconds-before.route_wait_seconds)
                          << ", first ms " << ms*(stage_time("wall: first segment")-first)
                          << ", later ms " << ms*(stage_time("wall: later segment")-later) << '\n';
            }
            const auto timed_counters = program.counters();
            const auto timed_first = stage_time("wall: first segment") - first;
            const auto timed_later = stage_time("wall: later segment") - later;
            // The first trial is checked against serial. Each later mode
            // must reproduce that exact vector from the same prefix.
            if (check_mtp && !trial) {
                program.restore_prefix();
                token = prompt.back();
                const auto serial_start = Clock::now();
                for (std::size_t i = 0; i < static_cast<std::size_t>(max_tokens); ++i) {
                    program.step(token, nullptr, &logits, decode_options);
                    token = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
                    if (token != (i < generated.size() ? generated[i] : eos)) {
                        throw std::runtime_error("MTP greedy mismatch at " + std::to_string(i));
                    }
                    if (token == eos) { break; }
                }
                std::cerr << "PASS MTP greedy IDs, serial " << generated.size() / seconds(serial_start) << " tok/s\n";
            }
            if (reuse_prefix) { std::cerr << "prefix reused " << cached << " tokens\n"; }
            std::cerr << "prompt " << prompt.size() << " tokens: prefill " << fresh << " in " << prefill
                      << " s (" << fresh / std::max(prefill, 1e-9) << " tok/s), decode "
                      << generated.size() << " in " << decode << " s (" << generated.size() / std::max(decode, 1e-9)
                      << " tok/s); experts on devices so far " << program.counters().expert_hits << ", on cpu "
                      << program.counters().cpu_experts << ", exchanges " << program.counters().expert_swaps << "\n";
            prefill_seconds += prefill, decode_seconds += decode;
            prefill_tokens += fresh, decode_tokens += generated.size();
            if (decode_repeat > 1 || compare_mtp) {
                const auto& after = timed_counters;
                const auto steps = after.tokens - before.tokens;
                if (!steps || decode <= 0) { throw std::runtime_error("empty decode measurement"); }
                rates.push_back(static_cast<double>(generated.size()) / decode);
                std::cerr << "decode mode " << mode << " run " << run + 1 << ": " << steps << " steps including EOS if emitted, "
                          << rates.back() << " tok/s, swaps " << after.expert_swaps - before.expert_swaps
                          << ", CPU experts/step " << double(after.cpu_experts - before.cpu_experts) / steps
                          << ", CPU ms/step " << 1e3 * (after.cpu_seconds - before.cpu_seconds) / steps
                          << ", grouped experts/step " << double(after.grouped_experts - before.grouped_experts) / steps
                          << ", groups/step " << double(after.expert_groups - before.expert_groups) / steps
                          << ", background warming ms/step " << 1e3 * (after.warm_async_seconds - before.warm_async_seconds) / steps
                          << ", warming wait ms/step " << 1e3 * (after.warm_wait_seconds - before.warm_wait_seconds) / steps
                          << ", CPU join ms/step " << 1e3 * (after.cpu_join_seconds - before.cpu_join_seconds) / steps
                          << ", first ms/step " << 1e3 * timed_first / steps
                          << ", later ms/step " << 1e3 * timed_later / steps
                          << ", router readback ms/step " << 1e3 * (after.route_wait_seconds - before.route_wait_seconds) / steps << '\n';
            }
            if (decode_options.events) {
                for (const auto& [key, value] : program.profile()) {
                    if (key.rfind("gpu ", 0) != 0) { continue; }
                    double delta = value.first;
                    for (const auto& old : prior) { if (old.first == key) { delta -= old.second.first; } }
                    std::cerr << "mode " << mode << " " << key << " ms/step "
                              << 1e3 * delta / (program.counters().tokens - before.tokens) << '\n';
                }
            }
            if (!trial) { first_generation = std::move(generated); }
            else if (generated != first_generation) { identical = false; }
        }
        std::cout << tekken.decode(first_generation, false) << '\n';
        for (std::size_t i = 0; (decode_repeat > 1 || compare_mtp) && i < modes.size(); ++i) {
            auto& rates = trials[i];
            std::sort(rates.begin(), rates.end());
            const double median = (rates[(rates.size() - 1) / 2] + rates[rates.size() / 2]) * 0.5;
            if (!thresholds.empty()) std::cerr << "chain threshold " << thresholds[thresholds.size() == 1 ? 0 : i] << " ";
            std::cerr << "decode mode " << modes[i] << " median over " << rates.size() << " runs: " << median
                      << " tok/s, greedy IDs " << (identical ? "equal" : "DIFFER") << '\n';
        }
        if (!identical) { throw std::runtime_error("greedy IDs changed between decode runs"); }
    }
    const auto& counters = program.counters();
    std::cerr << "total: prefill " << prefill_tokens << " tokens, " << prefill_tokens / std::max(prefill_seconds, 1e-9)
              << " tok/s; decode " << decode_tokens << " tokens, " << decode_tokens / std::max(decode_seconds, 1e-9)
              << " tok/s; expert hits " << counters.expert_hits
              << " misses " << counters.expert_misses << " on cpu " << counters.cpu_experts << " read "
              << static_cast<double>(counters.expert_bytes_read) / (1ULL << 30) << " GiB\n"
              << "per token (prefill + decode): CPU lane " << counters.cpu_seconds * 1e3 / static_cast<double>(counters.tokens)
              << " ms, waiting for the router " << counters.route_wait_seconds * 1e3 / static_cast<double>(counters.tokens)
              << " ms, experts on CPU " << static_cast<double>(counters.cpu_experts) / static_cast<double>(counters.tokens)
              << ", on devices " << static_cast<double>(counters.expert_hits) / static_cast<double>(counters.tokens)
              << "; prefill uploads " << counters.uploaded_experts << " experts, " << counters.direct_uploads
              << " direct, gathered in " << counters.upload_seconds << " s\n";
    for (std::size_t index = 0; index < counters.link_gib_per_second.size(); ++index) {
        std::cerr << "host link of segment " << index << ": " << counters.link_gib_per_second[index] << " GiB/s (pageable)\n";
    }
    if (kv_slots && check_mtp && last_anchor >= 0) {
        // After timing, force partial and full reclamation. The same saved
        // prefix must remain readable and host backups must reproduce the logits
        // exactly by keeping the same device reduction order.
        const auto initial_slots = program.counters().borrowed_slots;
        const auto initial_count = program.resident_slots().front();
        std::uint64_t initial_cpu = 0;
        std::vector<float> before;
        for (auto rows : {0U, context / 2, context}) {
            program.reserve_rows(rows);
            program.restore_prefix();
            const auto prior_cpu = program.counters().cpu_experts;
            const auto prior_loads = program.counters().kv_reloads;
            program.step(last_anchor, nullptr, &logits, last_options);
            const auto cpu = program.counters().cpu_experts - prior_cpu;
            if (!rows) initial_cpu = cpu;
            if (rows == context && (program.counters().borrowed_slots ||
                program.resident_slots().front() + initial_slots != initial_count))
                throw std::runtime_error("KV slot accounting after release");
            if (before.empty()) before = logits;
            double error = 0, norm = 0;
            for (size_t j = 0; j < logits.size(); ++j) {
                const double delta = double(logits[j]) - before[j];
                error += delta * delta;
                norm += double(before[j]) * before[j];
            }
            const double relative = std::sqrt(error / norm);
            std::cerr << "KV reservation " << rows << " slots " << program.resident_slots().front()
                      << " reloads " << program.counters().kv_reloads - prior_loads << " CPU routes " << cpu << " initial " << initial_cpu << " logit relative L2 " << relative << '\n';
            if (cpu != initial_cpu || before != logits || !std::isfinite(relative)) throw std::runtime_error("KV slot release changed logits");
        }
    }
    if (!routes_out.empty()) {
        auto total = read_routes(routes_out, blocks, experts);
        const auto mine = counted.empty() ? program.route_counts() : std::span<const std::uint32_t>(counted);
        if (total.empty()) { total.assign(mine.size(), 0); }
        for (std::size_t at = 0; at < mine.size(); ++at) { total[at] += mine[at]; }
        std::ofstream out(routes_out, std::ios::binary | std::ios::trunc);
        const std::uint32_t header[3] = {0x4352354DU, blocks, experts};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(reinterpret_cast<const char*>(total.data()), static_cast<std::streamsize>(total.size() * 4));
        if (!out) { throw std::runtime_error("cannot write " + routes_out); }
    }
    for (const auto& row : program.profile()) {
        if (row.first.rfind("wall:", 0) == 0) {
            std::cerr << row.first << " " << row.second.first << " s over " << row.second.second << " passes\n";
        }
    }
    if (profile) {
        auto rows = program.profile();
        std::sort(rows.begin(), rows.end(), [](const auto& l, const auto& r) { return l.second.first > r.second.first; });
        double total = 0;
        for (const auto& row : rows) { total += row.second.first; }
        std::cerr << "projection time per kind (all " << counters.tokens << " tokens, " << total << " s):\n";
        for (const auto& row : rows) {
            std::cerr << "  " << row.first << ": " << row.second.first * 1e3 / static_cast<double>(counters.tokens)
                      << " ms/token, " << row.second.second / counters.tokens << " calls/token, "
                      << row.second.first * 1e6 / static_cast<double>(row.second.second) << " us/call\n";
        }
    }
    if (dump.is_open()) {
        std::cerr << "against the CPU reference: worst relative error hidden " << worst_hidden << ", logits "
                  << worst_logit << ", greedy tokens " << (same_tokens ? "equal" : "DIFFER") << '\n';
    }
    return dump.is_open() && (!same_tokens || !(worst_hidden < 1e-3)) ? 1 : 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
