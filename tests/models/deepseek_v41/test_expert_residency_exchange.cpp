// GPU qualification of ExpertResidency's WP2 paths through its public API, on a synthetic
// GgufStorage (real block formats, small shapes) whose payloads are written straight into the
// RAM tier, so no file is ever read:
//   - transactional same-class exchanges and the per-round promotion count;
//   - the prompt freeze (no promotion, demotion or RAM move between cancel_prefetch and
//     begin_round);
//   - background promotions driven by CPU-served misses (on_host) and layer-start steps
//     (prefetch), committed between loads;
//   - replicas in the unwritten tails of growing KV banks (kv_tail_experts);
// checking after every operation that each expert lives in exactly one tier with its original
// bytes (a KV-tail replica is the only allowed second copy), and that every returned VRAM frame
// holds the original bytes.
#include "models/deepseek_v41/cpu/canonical_expert.h"
#include "models/deepseek_v41/expert_residency.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::models::deepseek_v41;

namespace {
void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

constexpr std::uint32_t kLayers = 6, kExperts = 8, kHidden = 256, kWidth = 256;
// GGML types per layer: Q8_0, IQ4_NL, Q5_K, ... -> three frame classes.
constexpr std::uint32_t kTypes[kLayers] = {8, 20, 8, 13, 20, 13};

std::uint64_t matrix_bytes(std::uint32_t type) {
    const std::uint64_t elements = std::uint64_t(kHidden) * kWidth;
    switch (type) {
    case 8: return elements / 32 * 34;
    case 20: return elements / 32 * 18;
    case 13: return elements / 256 * 176;
    default: throw std::logic_error("type");
    }
}

std::byte pattern(std::uint32_t layer, std::uint32_t expert, std::size_t offset) {
    return std::byte((layer * 37 + expert * 101 + offset * 13 + (offset >> 8)) & 0xff);
}

struct Synthetic {
    TextConfig config;
    std::unique_ptr<GgufStorage> storage;

    Synthetic() {
        config.hidden_size           = kHidden;
        config.num_hidden_layers     = kLayers;
        config.num_experts           = kExperts;
        config.moe_intermediate_size = kWidth;
        config.engram.head_dim       = 64;
        artifact::Json resource;
        resource["version"] = 1;
        std::uint64_t offset = 4096;
        artifact::Json experts = artifact::Json::array();
        for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
            artifact::Json record;
            record["layer"] = layer;
            for (const char* role : {"gate", "up", "down"}) {
                const auto bytes = matrix_bytes(kTypes[layer]) * kExperts;
                const bool down  = std::string(role) == "down";
                record[role]     = {{"file", 0},
                                    {"offset", offset},
                                    {"bytes", bytes},
                                    {"ggml_type", kTypes[layer]},
                                    {"shape", {kExperts, down ? kHidden : kWidth, down ? kWidth : kHidden}}};
                offset += bytes;
            }
            experts.push_back(record);
        }
        resource["experts"] = experts;
        resource["engram"]  = artifact::Json::array();
        // A path that must never be opened: every payload enters through store_host.
        resource["files"] = {{{"path", "C:/infernix-wp2-never-read/model.gguf"},
                              {"bytes", offset + 4096},
                              {"header_bytes", 4096},
                              {"header_sha256", std::string(64, '0')},
                              {"header_fnv1a64", "0123456789abcdef"}}};
        storage = std::make_unique<GgufStorage>(resource, config);
    }

    std::uint64_t frame(std::uint32_t layer) const {
        const auto record = storage->expert(layer, 0);
        const auto aligned = [](std::uint64_t value) { return (value + 255) / 256 * 256; };
        return aligned(record.gate.bytes) + aligned(record.up.bytes) + aligned(record.down.bytes);
    }
};

class Harness {
public:
    Harness(Synthetic& model, DeviceContext& device, ExpertCacheOptions options)
        : model_(model), device_(device) {
        std::uint64_t largest = 0, useful = 0;
        for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
            largest = std::max(largest, model.frame(layer));
            useful += model.frame(layer) * kExperts;
        }
        // VRAM: about six frames beyond staging; RAM: every expert plus the landing frame.
        options.device_bytes = largest + 6 * 140000;
        options.host_bytes   = useful + largest + 2049 * 4096; // 8 MiB read ring plus alignment
        options.exclusive_tiers = true;
        options.prefetch        = false;
        residency_ = std::make_unique<ExpertResidency>(*model.storage, 0, kLayers, kExperts, device,
                                                       options);
        for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
            for (std::uint32_t expert = 0; expert < kExperts; ++expert) {
                require(residency_->store_host(layer, expert, [&](std::span<std::byte> target) {
                            for (std::size_t offset = 0; offset < target.size(); ++offset) {
                                target[offset] = pattern(layer, expert, offset);
                            }
                        }),
                        "RAM fill");
            }
        }
        // Warm VRAM with the first expert of every layer and a few more (moves, no file read).
        ExpertClassCache::SavedState state;
        for (std::uint32_t key = 0; key < kLayers * kExperts; key += 3) { state.ranked.push_back(key); }
        (void)residency_->warm_start(state, 64, static_cast<std::uint32_t>(state.ranked.size()), false);
        check_all();
    }

    ExpertResidency& residency() { return *residency_; }

    // Every expert in exactly one tier with its original bytes, except that a KV-tail replica
    // also keeps its RAM copy; no file read.
    void check_all() {
        const auto usage = residency_->tier_usage();
        require(usage.unique_keys == kLayers * kExperts && usage.duplicate_bytes == 0,
                "an expert is duplicated or lost");
        std::uint32_t replicas = 0;
        for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
            std::vector<std::byte> bytes(model_.frame(layer));
            for (std::uint32_t expert = 0; expert < kExperts; ++expert) {
                const bool device = residency_->copy_device_resident(layer, expert, bytes);
                const bool host   = residency_->host_resident(layer, expert);
                require(device || host, "expert in no tier");
                replicas += device && host;
                const auto check = [&] {
                    for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
                        if (bytes[offset] != pattern(layer, expert, offset)) {
                            throw std::runtime_error("expert bytes changed");
                        }
                    }
                };
                if (device) { check(); }
                if (host) {
                    require(residency_->copy_host_resident(layer, expert, bytes), "RAM copy");
                    check();
                }
            }
        }
        require(replicas == residency_->kv_tail_stats().resident, "expert not in exactly one tier");
        require(residency_->stats().read_bytes == 0, "the synthetic GGUF was read");
    }

    // One routed layer: touch, then load every route; checks the returned frame bytes.
    void route(std::uint32_t layer, const std::vector<std::int32_t>& experts) {
        residency_->touch(layer, experts);
        for (const auto expert : experts) {
            const auto weights = residency_->load(layer, static_cast<std::uint32_t>(expert));
            std::vector<std::byte> bytes(model_.frame(layer));
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            CUDA_CHECK(cudaMemcpy(bytes.data(), weights[0].payload, bytes.size(),
                                  cudaMemcpyDeviceToHost));
            for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
                if (bytes[offset] != pattern(layer, static_cast<std::uint32_t>(expert), offset)) {
                    throw std::runtime_error("loaded frame bytes differ from the original");
                }
            }
        }
    }

private:
    Synthetic& model_;
    DeviceContext& device_;
    std::unique_ptr<ExpertResidency> residency_;
};

std::vector<std::int32_t> group(std::uint32_t& state) {
    std::vector<std::int32_t> experts;
    while (experts.size() < 3) {
        state = state * 1664525U + 1013904223U;
        const auto expert = static_cast<std::int32_t>((state >> 8) % kExperts);
        if (std::find(experts.begin(), experts.end(), expert) == experts.end()) {
            experts.push_back(expert);
        }
    }
    return experts;
}

void transactional_and_freeze(Synthetic& model, DeviceContext& device) {
    ExpertCacheOptions options;
    options.transactional_exchange    = true;
    options.freeze_prompt             = true;
    options.promotion_count_per_round = 2;
    Harness harness(model, device, options);
    auto& residency = harness.residency();
    std::uint32_t state = 7;
    std::uint64_t rounds = 0;
    for (int token = 0; token < 40; ++token) {
        residency.begin_round();
        const auto before = residency.stats().promotion_count;
        for (std::uint32_t layer = 0; layer < kLayers; ++layer) { harness.route(layer, group(state)); }
        require(residency.stats().promotion_count - before <= 2, "promotion count budget exceeded");
        harness.check_all();
        ++rounds;
    }
    const auto decode = residency.stats();
    require(decode.promotion_count > 10 && decode.exchange_swaps > 5 && decode.demotions > 5,
            "transactional decode did not exchange");
    require(decode.wasted_writebacks == 0 && decode.host_copy_bytes == 0,
            "transactional exchange wasted a writeback or copied on the host");
    require(decode.demotions == decode.exchange_swaps, "writebacks differ from committed exchanges");
    // The phase is shared by the residencies over one storage: the first segment's prompt
    // freezes the worker that executes its MoE before the worker prepares its own prompt.
    {
        ExpertCacheOptions peer_options;
        peer_options.freeze_prompt          = true;
        peer_options.transactional_exchange = true;
        Harness peer(model, device, peer_options);
        peer.residency().cancel_prefetch();
        require(residency.prompt_phase() && peer.residency().prompt_phase(),
                "a prompt did not freeze every residency of the model");
        residency.begin_round();
        require(!residency.prompt_phase() && !peer.residency().prompt_phase(),
                "a decode round did not end the shared prompt phase");
    }
    // Prompt: nothing moves until the next round.
    residency.cancel_prefetch();
    require(residency.prompt_phase(), "cancel_prefetch did not start the prompt phase");
    const auto prompt_before = residency.stats();
    for (int column = 0; column < 20; ++column) {
        for (std::uint32_t layer = 0; layer < kLayers; ++layer) { harness.route(layer, group(state)); }
    }
    harness.check_all();
    const auto prompt = residency.stats();
    require(prompt.promotion_count == prompt_before.promotion_count &&
                prompt.demotions == prompt_before.demotions &&
                prompt.prompt_frozen > prompt_before.prompt_frozen,
            "the prompt phase promoted or demoted");
    require(!residency.promotion_allowed(0, 0), "promotion allowed in the prompt phase");
    residency.begin_round();
    require(!residency.prompt_phase(), "begin_round did not end the prompt phase");
    std::printf("transactional rounds=%llu promotions=%llu swaps=%llu moves=%llu writebacks=%llu "
                "denials=%llu skipped=%llu prompt_frozen=%llu upload_bytes=%llu\n",
                static_cast<unsigned long long>(rounds),
                static_cast<unsigned long long>(decode.promotion_count),
                static_cast<unsigned long long>(decode.exchange_swaps),
                static_cast<unsigned long long>(decode.exchange_moves),
                static_cast<unsigned long long>(decode.demotions),
                static_cast<unsigned long long>(decode.demotion_denials),
                static_cast<unsigned long long>(decode.promotion_skipped),
                static_cast<unsigned long long>(prompt.prompt_frozen),
                static_cast<unsigned long long>(prompt.upload_bytes));
}

void background(Synthetic& model, DeviceContext& device) {
    ExpertCacheOptions options;
    options.freeze_prompt          = true;
    options.background_promotions  = true;
    options.background_min_count   = 1;
    options.background_margin      = 1;
    options.background_chunk_bytes = 32 * 1024;
    options.background_link_bytes_per_second = 1e9;
    options.background_link_seconds          = 0.0002; // 200 KB per layer start
    Harness harness(model, device, options);
    auto& residency = harness.residency();
    require(!residency.promotion_allowed(1, 1), "background mode allowed a synchronous promotion");
    std::uint32_t state = 11;
    for (int token = 0; token < 60; ++token) {
        residency.begin_round();
        for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
            residency.prefetch(layer, {}); // a layer start: background copies may run
            const auto experts = group(state);
            residency.touch(layer, experts);
            for (const auto expert : experts) {
                const auto id = static_cast<std::uint32_t>(expert);
                if (residency.device_resident(layer, id)) {
                    (void)residency.load(layer, id);
                    continue;
                }
                residency.on_host(layer, id, [&](const std::array<Weight, 3>& weights) {
                    // The CPU reads the RAM frame while background copies may run.
                    const auto* bytes = static_cast<const std::byte*>(weights[0].payload);
                    for (std::size_t offset = 0; offset < model.frame(layer); offset += 97) {
                        if (bytes[offset] != pattern(layer, id, offset)) {
                            throw std::runtime_error("CPU-served RAM bytes differ");
                        }
                    }
                });
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        harness.check_all();
    }
    // A prompt completes the move in flight and freezes the tiers.
    residency.cancel_prefetch();
    harness.check_all();
    const auto stats = residency.stats();
    std::printf("background up=%llu down=%llu bytes=%llu chunks=%llu deferred=%llu aborted=%llu "
                "promotions=%llu\n",
                static_cast<unsigned long long>(stats.background_up),
                static_cast<unsigned long long>(stats.background_down),
                static_cast<unsigned long long>(stats.background_bytes),
                static_cast<unsigned long long>(stats.background_chunks),
                static_cast<unsigned long long>(stats.background_deferred),
                static_cast<unsigned long long>(stats.background_aborted),
                static_cast<unsigned long long>(stats.promotion_count));
    require(stats.background_up > 5 && stats.background_down > 5,
            "background promotions did not move experts");
    require(stats.demotions == 0, "background mode wrote back synchronously");
}

constexpr std::uint32_t kCapacity = 1024;

// The two compressed banks of one KV source layer, written like the compressor does: rows
// [0, end / ratio) in order, never past them.
struct KvBanks {
    struct Bank {
        DeviceBuffer buffer;
        std::size_t stride, written = 0;
    };
    std::uint32_t ratio;
    std::vector<Bank> banks;

    explicit KvBanks(std::uint32_t ratio) : ratio(ratio) {
        for (const std::size_t stride : {1024, 256}) {
            banks.push_back({DeviceBuffer(kCapacity * stride), stride});
            banks.back().buffer.fill(0);
        }
    }

    std::vector<CompressedKvBank> views() const {
        std::vector<CompressedKvBank> result;
        for (const auto& bank : banks) {
            result.push_back({static_cast<std::byte*>(bank.buffer.p), bank.buffer.bytes,
                              bank.stride, ratio});
        }
        return result;
    }

    static std::byte value(std::size_t offset) { return std::byte((offset * 7 + 91) & 0xff); }

    void write(std::uint32_t end) {
        for (auto& bank : banks) {
            const auto stop = end / ratio * bank.stride;
            if (stop <= bank.written) { continue; }
            std::vector<std::byte> rows(stop - bank.written);
            for (std::size_t at = 0; at < rows.size(); ++at) { rows[at] = value(bank.written + at); }
            bank.buffer.copy_from_host(rows.data(), rows.size(), bank.written);
            bank.written = stop;
        }
    }

    void check() const {
        for (const auto& bank : banks) {
            if (!bank.written) { continue; }
            std::vector<std::byte> rows(bank.written);
            bank.buffer.copy_to_host(rows.data(), rows.size());
            for (std::size_t at = 0; at < rows.size(); ++at) {
                require(rows[at] == value(at), "an expert overwrote live KV rows");
            }
        }
    }
};

ExpertCacheOptions tail_options() {
    ExpertCacheOptions options;
    options.transactional_exchange = true;
    options.freeze_prompt          = true;
    options.kv_tail_experts        = true;
    return options;
}

// An expert both in VRAM and in RAM: a tail replica.
std::pair<std::uint32_t, std::uint32_t> replica(const ExpertResidency& residency) {
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
        for (std::uint32_t expert = 0; expert < kExperts; ++expert) {
            if (residency.device_resident(layer, expert) && residency.host_resident(layer, expert)) {
                return {layer, expert};
            }
        }
    }
    throw std::runtime_error("no KV-tail replica");
}

// An expert owned by the VRAM pool whose frame has the same size as `layer`'s.
std::pair<std::uint32_t, std::uint32_t> pool_resident(const Synthetic& model,
                                                      const ExpertResidency& residency,
                                                      std::uint32_t like) {
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
        if (model.frame(layer) != model.frame(like)) { continue; }
        for (std::uint32_t expert = 0; expert < kExperts; ++expert) {
            if (residency.device_resident(layer, expert) &&
                !residency.host_resident(layer, expert)) {
                return {layer, expert};
            }
        }
    }
    throw std::runtime_error("no VRAM resident of the replica's class");
}

void store(ExpertResidency& residency, std::uint32_t layer, std::uint32_t expert) {
    require(residency.store_host(layer, expert, [&](std::span<std::byte> target) {
                for (std::size_t offset = 0; offset < target.size(); ++offset) {
                    target[offset] = pattern(layer, expert, offset);
                }
            }),
            "RAM store");
}

// Decode with exchanges while the KV banks grow over the lent slots.
void tails_growth(Synthetic& model, DeviceContext& device, std::uint32_t ratio) {
    KvBanks kv(ratio);
    Harness harness(model, device, tail_options());
    auto& residency = harness.residency();
    require(residency.kv_tails_enabled(), "KV tails not enabled");
    // The startup order of Program: a reset (which starts the prompt phase), then the fill.
    residency.cancel_prefetch();
    residency.attach_kv_tails(kv.views(), kCapacity);
    require(residency.fill_kv_tails(2, 60) == 2, "fill ignored its upload limit");
    require(residency.fill_kv_tails(100, 0) == 0, "fill ignored its time limit");
    require(residency.fill_kv_tails(100, 60) == 4 && residency.kv_tail_stats().slots == 6,
            "fill did not use every slot");
    harness.check_all();
    std::uint32_t state = 7;
    for (std::uint32_t end = 1; end <= kCapacity; end = end == kCapacity ? end + 1
                                                        : std::min(end + 37, kCapacity)) {
        residency.begin_round();
        residency.reserve_kv_positions(end);
        kv.write(end);
        for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
            harness.route(layer, group(state));
        }
        harness.check_all();
        kv.check();
    }
    const auto stats = residency.kv_tail_stats();
    // Ratio 2 fills half of its bank, so two latent slots live as long as the context.
    require(stats.lendable == (ratio == 2 ? 2U : 0U) && stats.resident == stats.lendable &&
                stats.retired == 6 - stats.lendable && stats.uploads == 6,
            "unexpected replicas at the full context");
    require(stats.hits > 0, "no replica served a load");
    require(residency.stats().promotion_count > 5, "exchanges stopped beside the replicas");
    residency.retire_kv_tails();
    require(residency.fill_kv_tails(100, 60) == 0, "retired slots were lent again");
    harness.check_all();
    kv.check();
    std::printf("tails ratio=%u hits=%llu retired=%llu fence_ms=%.3f\n", ratio,
                static_cast<unsigned long long>(stats.hits),
                static_cast<unsigned long long>(stats.retired), stats.fence_seconds * 1e3);
}

// Every path that takes a replica's RAM copy away, and readers against retirement.
void tails_moves(Synthetic& model, DeviceContext& device) {
    KvBanks kv(1);
    Harness harness(model, device, tail_options());
    auto& residency = harness.residency();
    residency.attach_kv_tails(kv.views(), kCapacity);
    require(residency.fill_kv_tails(100, 60) == 6, "fill");
    {
        // A load is served from the slot without a copy.
        const auto [layer, expert] = replica(residency);
        const auto before = residency.stats();
        harness.route(layer, {static_cast<std::int32_t>(expert)});
        const auto after = residency.stats();
        require(residency.kv_tail_stats().hits == 1 && after.device_hits == before.device_hits + 1 &&
                    after.upload_bytes == before.upload_bytes,
                "a replica was not a VRAM hit");
        // The same expert is still the active load: a peer takes it away.
        residency.discard_copy(layer, expert, false);
        require(!residency.device_resident(layer, expert) && !residency.host_resident(layer, expert),
                "discard_copy left a replica");
        store(residency, layer, expert);
        harness.check_all();
    }
    require(residency.fill_kv_tails(100, 60) == 1, "a dropped slot was not refilled");
    {
        const auto [layer, expert]               = replica(residency);
        const auto [victim_layer, victim_expert] = pool_resident(model, residency, layer);
        require(residency.swap_into_device(layer, expert, victim_layer, victim_expert),
                "swap of a replica refused");
        require(residency.device_resident(layer, expert) && !residency.host_resident(layer, expert),
                "swap did not move the replica's expert");
        harness.check_all();
    }
    require(residency.fill_kv_tails(100, 60) == 1, "a swapped slot was not refilled");
    {
        const auto [layer, expert]           = replica(residency);
        const auto [freed_layer, freed_expert] = pool_resident(model, residency, layer);
        residency.discard_copy(freed_layer, freed_expert, true);
        store(residency, freed_layer, freed_expert);
        ExpertClassCache::SavedState single;
        single.ranked.push_back(layer * kExperts + expert);
        require(residency.warm_start(single, 64, 1, false) == 1, "warm start of a replica");
        require(residency.device_resident(layer, expert) && !residency.host_resident(layer, expert),
                "warm start did not move the replica's expert");
        harness.check_all();
    }
    require(residency.fill_kv_tails(100, 60) == 1, "a warmed slot was not refilled");
    {
        const auto [layer, expert] = replica(residency);
        const auto hits            = residency.kv_tail_stats().hits;
        const auto lease           = residency.acquire_prefill(layer, expert, true);
        require(lease && lease->tail && residency.kv_tail_stats().hits == hits,
                "prefill did not lease the replica");
        std::vector<std::byte> bytes(lease->size);
        CUDA_CHECK(cudaMemcpy(bytes.data(), lease->bytes, bytes.size(), cudaMemcpyDeviceToHost));
        for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
            require(bytes[offset] == pattern(layer, expert, offset), "prefill lease bytes");
        }
        bool refused = false;
        try {
            residency.retire_kv_tails();
        } catch (const std::logic_error&) { refused = true; }
        require(refused && residency.device_resident(layer, expert),
                "a leased replica was retired");
        residency.release_prefill(*lease);
        // Still the active load: retirement orders itself after it.
        harness.route(layer, {static_cast<std::int32_t>(expert)});
        residency.retire_kv_tails();
        require(!residency.kv_tail_stats().resident, "retirement left a replica");
        harness.check_all();
    }
}

void tails_options(Synthetic& model, DeviceContext& device) {
    KvBanks kv(1);
    const auto rejected = [](const auto& function) {
        try {
            function();
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    {
        Harness off(model, device, {});
        auto& residency = off.residency();
        require(!residency.kv_tails_enabled(), "KV tails must default to off");
        residency.attach_kv_tails(kv.views(), kCapacity);
        require(residency.fill_kv_tails(100, 60) == 0, "disabled KV tails were filled");
        residency.reserve_kv_positions(1);
        residency.retire_kv_tails();
        require(!residency.kv_tail_stats().slots, "disabled KV tails were lent");
        off.check_all();
    }
    require(rejected([&] {
                auto options                  = tail_options();
                options.background_promotions = true;
                Harness invalid(model, device, options);
            }),
            "KV tails accepted background promotions");
    Harness harness(model, device, tail_options());
    struct Kernel {
        cpu::CanonicalCpuKernel previous = cpu::canonical_cpu_default_kernel();
        Kernel() { cpu::set_canonical_cpu_default_kernel(cpu::CanonicalCpuKernel::ggml); }
        ~Kernel() { cpu::set_canonical_cpu_default_kernel(previous); }
    } ggml;
    require(rejected([&] { harness.residency().attach_kv_tails(kv.views(), kCapacity); }),
            "KV tails accepted a CPU kernel that differs from the GPU");
}
} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::puts("expert_residency_exchange=SKIP no CUDA device");
        return 77;
    }
    try {
        int ordinal = 0;
        if (const char* chosen = std::getenv("INFERNIX_TEST_DEVICE"); chosen && *chosen) {
            ordinal = std::atoi(chosen);
        }
        DeviceContext device(ordinal);
        Synthetic model;
        transactional_and_freeze(model, device);
        background(model, device);
        for (const std::uint32_t ratio : {1U, 2U}) { tails_growth(model, device, ratio); }
        tails_moves(model, device);
        tails_options(model, device);
        std::puts("expert_residency_exchange=PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "expert_residency_exchange=FAIL %s\n", error.what());
        return 1;
    }
}
