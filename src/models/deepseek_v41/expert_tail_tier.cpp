#include "models/deepseek_v41/expert_tail_tier.h"

#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infernix::models::deepseek_v41 {

ExpertTailTier::ExpertTailTier(std::size_t keys, Io io) : io_(std::move(io)) {
    if (!keys || !io_.fence || !io_.release_ram) {
        throw std::invalid_argument("DeepSeek KV tail tier: keys and callbacks are required");
    }
    slot_of_.assign(keys, kAbsent);
}

void ExpertTailTier::attach(std::span<const CompressedKvBank> banks, std::uint32_t capacity,
                            std::size_t slot_bytes, std::uint32_t max_slots) {
    if (attached_ || reserved_) {
        throw std::logic_error("DeepSeek KV tail tier: attach once, before any reservation");
    }
    auto slots = kv_expert_layout(banks, capacity, slot_bytes,
                                  max_slots ? max_slots : (std::numeric_limits<std::size_t>::max)());
    residents_.resize(slots.size());
    slots_          = std::move(slots);
    slot_bytes_     = slot_bytes;
    capacity_       = capacity;
    attached_       = true;
    counters_.slots = static_cast<std::uint32_t>(slots_.size());
}

void ExpertTailTier::reserve(std::uint32_t end) {
    if (attached_ && end > capacity_) {
        throw std::invalid_argument("DeepSeek KV tail tier: reservation beyond the KV capacity");
    }
    if (end <= reserved_) { return; }
    bool fenced = false;
    reserve_kv_tokens(slots_, end, [&](const KvExpertSlot&) { retire_last(fenced); });
    reserved_ = end;
}

void ExpertTailTier::retire_all() {
    bool fenced = false;
    while (!slots_.empty()) {
        retire_last(fenced);
        slots_.pop_back();
    }
}

std::byte* ExpertTailTier::find(std::uint32_t key) const {
    const auto index = slot(key);
    return index ? slots_[*index].address : nullptr;
}

std::byte* ExpertTailTier::acquire(std::uint32_t key, bool count_hit) {
    const auto index = slot(key);
    if (!index) { return nullptr; }
    ++residents_[*index]->readers;
    counters_.hits += count_hit;
    return slots_[*index].address;
}

void ExpertTailTier::release(std::uint32_t key) {
    const auto index = slot(key);
    if (!index || !residents_[*index]->readers) {
        throw std::logic_error("DeepSeek KV tail tier: release without a reader");
    }
    --residents_[*index]->readers;
}

std::byte* ExpertTailTier::vacant() const {
    const auto index = first_vacant();
    return index < slots_.size() ? slots_[index].address : nullptr;
}

void ExpertTailTier::publish(const Lease& ram, double upload_seconds) {
    const auto index = first_vacant();
    if (slot(ram.key) || index == slots_.size() || ram.bytes > slot_bytes_) {
        throw std::logic_error("DeepSeek KV tail tier: publication without a matching slot");
    }
    residents_[index] = Resident{ram};
    slot_of_[ram.key] = static_cast<std::uint32_t>(index);
    ++counters_.uploads;
    counters_.upload_bytes += ram.bytes;
    counters_.upload_seconds += upload_seconds;
}

bool ExpertTailTier::drop(std::uint32_t key) {
    const auto index = slot(key);
    if (!index) { return false; }
    fence();
    evict(*index);
    return true;
}

KvTailStats ExpertTailTier::stats() const {
    auto result     = counters_;
    result.lendable = static_cast<std::uint32_t>(slots_.size());
    for (const auto& resident : residents_) { result.resident += resident.has_value(); }
    return result;
}

void ExpertTailTier::reset_stats() {
    const auto slots = counters_.slots;
    counters_        = {};
    counters_.slots  = slots;
}

std::optional<std::size_t> ExpertTailTier::slot(std::uint32_t key) const {
    if (key >= slot_of_.size()) {
        throw std::out_of_range("DeepSeek KV tail tier: expert key");
    }
    if (slot_of_[key] == kAbsent) { return std::nullopt; }
    return slot_of_[key];
}

std::size_t ExpertTailTier::first_vacant() const {
    std::size_t index = 0;
    while (index < residents_.size() && residents_[index]) { ++index; }
    return index;
}

void ExpertTailTier::fence() {
    const auto started = std::chrono::steady_clock::now();
    io_.fence();
    counters_.fence_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

// After a fence: the slot is unrouted and the expert is served from its RAM frame again.
void ExpertTailTier::evict(std::size_t index) {
    const auto resident = *residents_[index];
    if (resident.readers) {
        throw std::logic_error("DeepSeek KV tail tier: slot reclaimed while an expert is read");
    }
    slot_of_[resident.ram.key] = kAbsent;
    residents_[index].reset();
    io_.release_ram(resident.ram);
}

// Empties the shortest-lived slot; the caller removes it from slots_. One fence covers all the
// slots of a call because nothing is enqueued in between.
void ExpertTailTier::retire_last(bool& fenced) {
    if (residents_.back()) {
        if (!fenced) {
            fence();
            fenced = true;
        }
        evict(residents_.size() - 1);
        ++counters_.retired;
    }
    residents_.pop_back();
}

} // namespace infernix::models::deepseek_v41
