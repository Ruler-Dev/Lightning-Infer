// Expert slots lent from the unused tail of the compressed KV caches: the planner
// (core/kv_expert_slots.h) and the DeepSeek layout over banks of both compression ratios
// (kv_expert_layout.h). Checks slot geometry, the exact retirement token, the range reset and
// restore may clear, and a host model whose shadow bytes show that growing rows and lent experts
// never overwrite each other. Host only: Program's use of these calls is not covered here.
#include "core/kv_expert_slots.h"
#include "models/deepseek_v41/kv_expert_layout.h"
#include "models/deepseek_v41/prefill_plan.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

using namespace infernix;
using namespace infernix::models::deepseek_v41;

namespace {

// BF16 rows of the compressed caches: latents [512], index keys [128].
constexpr std::size_t latent_stride = 512 * 2, key_stride = 128 * 2;
constexpr std::size_t largest_frame = 10229760; // largest routed expert of the 1214 artifact

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <typename Function>
void rejects(Function&& function, const char* message) {
    try {
        function();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error(message);
}

std::size_t offset_of(const KvExpertSlot& slot, const std::byte* data) {
    return static_cast<std::size_t>(slot.address - data);
}

void geometry() {
    constexpr std::size_t slot = 768;
    std::vector<std::byte> storage(8 * slot);
    for (const std::size_t stride : {latent_stride, key_stride, std::size_t(260)}) {
        for (std::size_t bytes = 0; bytes <= storage.size(); ++bytes) {
            std::vector<KvExpertSlot> slots;
            append_kv_slots(slots, storage.data(), bytes, stride, slot);
            require(slots.size() == bytes / 256 * 256 / slot, "slot count");
            auto end = bytes;
            for (const auto& item : slots) {
                const auto start = offset_of(item, storage.data());
                require(start % 256 == 0, "slot offset alignment");
                require(start + slot <= end, "slot overlaps its neighbor or the buffer end");
                end = start;
            }
        }
    }

    // A second buffer is appended: the slots already collected stay as they were.
    std::vector<std::byte> other(2 * slot);
    std::vector<KvExpertSlot> slots;
    append_kv_slots(slots, storage.data(), slot, key_stride, slot);
    slots.front().backup = 7;
    append_kv_slots(slots, other.data(), other.size(), key_stride, slot);
    require(slots.size() == 3 && slots[0].address == storage.data() && slots[0].backup == 7 &&
                slots[1].address == other.data() + slot && slots[2].address == other.data(),
            "append across buffers");

    append_kv_slots(slots, nullptr, 0, key_stride, slot);
    require(slots.size() == 3, "an empty buffer lends nothing");
    rejects([&] { append_kv_slots(slots, storage.data(), slot, 0, slot); }, "zero stride accepted");
    rejects([&] { append_kv_slots(slots, storage.data(), slot, key_stride, 0); },
            "zero slot accepted");
    rejects([&] { append_kv_slots(slots, storage.data(), slot, key_stride, slot + 1); },
            "unaligned slot size accepted");
    rejects([&] { append_kv_slots(slots, nullptr, slot, key_stride, slot); },
            "null buffer accepted");
    require(slots.size() == 3, "a rejected buffer changed the slots");
}

void ranking() {
    std::array<std::byte, 5> tags{};
    const std::vector<KvExpertSlot> input{{&tags[0], 4, 10},
                                          {&tags[1], 9, 11},
                                          {&tags[2], 4, 12},
                                          {&tags[3], 0, 13},
                                          {&tags[4], 9, 14}};
    const std::array<int, 5> order{11, 14, 10, 12, 13}; // longest-lived first, ties in input order
    for (std::size_t limit = 0; limit <= input.size() + 1; ++limit) {
        auto slots = input;
        rank_kv_slots(slots, limit);
        require(slots.size() == (std::min)(limit, input.size()), "slot limit");
        for (std::size_t index = 0; index < slots.size(); ++index) {
            const auto& slot   = slots[index];
            const auto& source = input[static_cast<std::size_t>(order[index] - 10)];
            require(slot.backup == order[index] && slot.address == source.address &&
                        slot.safe_rows == source.safe_rows,
                    "ranking order or slot identity");
        }
    }
}

// Every position of a small cache: the slots left are exactly those the completed rows do not
// reach. The oracle compares byte extents and never looks at safe_rows.
void boundaries() {
    constexpr std::uint32_t capacity = 97;
    constexpr std::size_t slot       = 512;
    for (const std::uint32_t ratio : {1U, 2U}) {
        for (const std::size_t stride : {latent_stride, key_stride, std::size_t(260)}) {
            std::vector<std::byte> storage(capacity * stride);
            std::vector<KvExpertSlot> all;
            append_kv_slots(all, storage.data(), storage.size(), stride, slot);
            rank_kv_slots(all, all.size());
            auto growing = all;
            for (std::uint32_t position = 0; position <= capacity; ++position) {
                const std::size_t rows = compressed_rows(0, position, ratio).second;
                std::vector<std::byte*> expected;
                for (const auto& item : all) {
                    if (rows * stride <= offset_of(item, storage.data())) {
                        expected.push_back(item.address);
                    }
                }
                const auto same = [&](const std::vector<KvExpertSlot>& slots) {
                    return std::equal(slots.begin(), slots.end(), expected.begin(), expected.end(),
                                      [](const auto& item, const std::byte* address) {
                                          return item.address == address;
                                      });
                };
                const auto ignore = [](const KvExpertSlot&) {};
                reserve_kv_rows(growing, rows, ignore); // token by token
                require(same(growing), "premature or missed retirement");
                auto jumped = all;
                reserve_kv_rows(jumped, rows, ignore); // one prompt
                require(same(jumped), "one reservation differs from growing step by step");
            }
            // A ratio-2 cache completes half of its allocated rows, so its upper half stays lent.
            require(growing.empty() == (ratio == 1), "slots left at full context");
        }
    }
}

// kv_safe_tokens against its definition: feeding P tokens completes floor(P / ratio) rows.
void safe_tokens() {
    static_assert(kv_safe_tokens(0, 1, 100) == 0 && kv_safe_tokens(0, 2, 100) == 1);
    static_assert(kv_safe_tokens(5, 1, 100) == 5 && kv_safe_tokens(5, 2, 100) == 11);
    static_assert(kv_safe_tokens(60, 2, 100) == 100 && kv_safe_tokens(100, 1, 100) == 100);
    static_assert(kv_safe_tokens(0xFFFFFFFFU, 2, 0xFFFFFFFFU) == 0xFFFFFFFFU); // no 32-bit wrap
    for (const std::uint32_t capacity : {1U, 2U, 96U, 97U}) {
        for (const std::uint32_t ratio : {1U, 2U}) {
            for (std::uint32_t row = 0; row <= capacity; ++row) {
                std::uint32_t expected = 0;
                for (std::uint32_t fed = 0; fed <= capacity; ++fed) {
                    if (compressed_rows(0, fed, ratio).second <= row) { expected = fed; }
                }
                require(kv_safe_tokens(row, ratio, capacity) == expected, "safe token count");
            }
        }
    }
}

struct Shape {
    std::size_t stride;
    std::uint32_t ratio;
};

// The first 256-byte boundary, where every device allocation starts.
std::byte* aligned(std::byte* data) {
    return data + (256 - reinterpret_cast<std::uintptr_t>(data) % 256) % 256;
}

// Banks at consecutive 256-byte boundaries of one allocation, as close as device buffers get.
std::vector<CompressedKvBank> make_banks(std::vector<std::byte>& memory,
                                         std::span<const Shape> shapes, std::uint32_t capacity) {
    std::size_t total = 0;
    const auto padded = [&](const Shape& shape) {
        return (shape.stride * capacity + 255) / 256 * 256;
    };
    for (const auto& shape : shapes) { total += padded(shape); }
    memory.assign(total + 255, std::byte{});
    auto* const base = aligned(memory.data());
    std::vector<CompressedKvBank> banks;
    std::size_t offset = 0;
    for (const auto& shape : shapes) {
        banks.push_back({base + offset, shape.stride * capacity, shape.stride, shape.ratio});
        offset += padded(shape);
    }
    return banks;
}

// The bank that holds a slot entirely.
std::size_t bank_of(std::span<const CompressedKvBank> banks, const KvExpertSlot& slot,
                    std::size_t slot_bytes) {
    for (std::size_t bank = 0; bank < banks.size(); ++bank) {
        const auto& item = banks[bank];
        if (slot.address >= item.data && slot.address < item.data + item.bytes) {
            require(offset_of(slot, item.data) + slot_bytes <= item.bytes, "slot leaves its bank");
            return bank;
        }
    }
    throw std::runtime_error("slot outside every bank");
}

// Whether the rows completed by `fed` tokens stop before the slot (byte extents only).
bool untouched(const CompressedKvBank& bank, const KvExpertSlot& slot, std::uint32_t fed) {
    return std::size_t(fed / bank.ratio) * bank.stride <= offset_of(slot, bank.data);
}

// The compressed source layers of one device: ratio 2 and ratio 1, latents and index keys.
const std::vector<std::vector<Shape>> devices{
    {{latent_stride, 2}, {key_stride, 2}, {latent_stride, 1}, {key_stride, 1}},
    {{latent_stride, 1}, {key_stride, 1}, {latent_stride, 2}, {key_stride, 2}},
    {{latent_stride, 2}, {key_stride, 2}},
    {{260, 1}, {132, 2}, {260, 2}, {132, 1}},
};

// Every token of a small context: mixed ratios retire exactly the slots their own bank reaches.
void mixed_ratios() {
    constexpr std::uint32_t capacity = 97;
    for (const auto& shapes : devices) {
        for (const std::size_t slot : {std::size_t(512), std::size_t(768), std::size_t(4096)}) {
            std::vector<std::byte> memory;
            const auto banks  = make_banks(memory, shapes, capacity);
            const auto all    = kv_expert_layout(banks, capacity, slot, SIZE_MAX);
            std::size_t count = 0;
            for (const auto& bank : banks) { count += bank.bytes / 256 * 256 / slot; }
            require(count && all.size() == count, "slots of every bank");
            for (std::size_t index = 0; index < all.size(); ++index) {
                const auto& bank = banks[bank_of(banks, all[index], slot)];
                require(!index || all[index - 1].safe_rows >= all[index].safe_rows,
                        "slots are not longest-lived first");
                require(all[index].safe_rows <= capacity &&
                            untouched(bank, all[index],
                                      static_cast<std::uint32_t>(all[index].safe_rows)) &&
                            (all[index].safe_rows == capacity ||
                             !untouched(bank, all[index],
                                        static_cast<std::uint32_t>(all[index].safe_rows) + 1)),
                        "slot token limit");
            }
            auto growing = all;
            for (std::uint32_t fed = 0; fed <= capacity; ++fed) {
                std::vector<std::byte*> expected;
                for (const auto& item : all) {
                    if (untouched(banks[bank_of(banks, item, slot)], item, fed)) {
                        expected.push_back(item.address);
                    }
                }
                const auto same = [&](const std::vector<KvExpertSlot>& slots) {
                    return std::equal(slots.begin(), slots.end(), expected.begin(), expected.end(),
                                      [](const auto& item, const std::byte* address) {
                                          return item.address == address;
                                      });
                };
                const auto ignore = [](const KvExpertSlot&) {};
                reserve_kv_tokens(growing, fed, ignore);
                require(same(growing), "mixed ratios: premature or missed retirement");
                auto jumped = all;
                reserve_kv_tokens(jumped, fed, ignore);
                require(same(jumped), "mixed ratios: one reservation differs from steps");
            }
            // A smaller limit keeps the longest-lived slots.
            for (const std::size_t limit :
                 {std::size_t(0), std::size_t(1), count / 2, count - 1, count, count + 1}) {
                const auto limited = kv_expert_layout(banks, capacity, slot, limit);
                require(limited.size() == (std::min)(limit, count) &&
                            std::equal(limited.begin(), limited.end(), all.begin(),
                                       [](const auto& left, const auto& right) {
                                           return left.address == right.address &&
                                                  left.safe_rows == right.safe_rows;
                                       }),
                        "limited layout");
            }
        }
    }
}

void layout_rejections() {
    constexpr std::uint32_t capacity = 8;
    std::vector<std::byte> memory;
    const std::array<Shape, 1> shape{{{key_stride, 2}}};
    const auto valid = make_banks(memory, shape, capacity).front();
    require(kv_expert_layout({}, capacity, 512, SIZE_MAX).empty(), "no banks lend nothing");
    const auto bad = [&](auto&& change, const char* message) {
        auto bank = valid;
        change(bank);
        const std::array<CompressedKvBank, 1> banks{bank};
        rejects([&] { (void)kv_expert_layout(banks, capacity, 512, SIZE_MAX); }, message);
    };
    bad([](auto& bank) { bank.ratio = 0; }, "window-only bank accepted");
    bad([](auto& bank) { bank.ratio = 3; }, "unknown ratio accepted");
    bad([](auto& bank) { bank.data = nullptr; }, "null bank accepted");
    bad([](auto& bank) { bank.stride = 0; }, "zero bank stride accepted");
    bad([](auto& bank) { bank.bytes -= 256; }, "bank smaller than its capacity accepted");
    bad([](auto& bank) { ++bank.data; }, "unaligned bank accepted");
    const std::array<CompressedKvBank, 1> banks{valid};
    rejects([&] { (void)kv_expert_layout(banks, capacity, 513, SIZE_MAX); },
            "unaligned layout slot accepted");
    const std::array<CompressedKvBank, 2> twice{valid, valid};
    rejects([&] { (void)kv_expert_layout(twice, capacity, 512, SIZE_MAX); },
            "one bank described twice accepted");
    const std::array<CompressedKvBank, 1> unset{};
    require(kv_expert_layout(unset, capacity, 512, 0).empty(), "lending off looked at the banks");
}

// The range reset and restore may clear, at the edges a shadow run does not isolate.
void clearable_ranges() {
    constexpr std::uint32_t capacity = 3;
    constexpr std::size_t slot       = 1024;
    std::vector<std::byte> memory;
    const std::array<Shape, 2> shapes{{{key_stride, 1}, {latent_stride, 1}}};
    const auto banks = make_banks(memory, shapes, capacity);
    auto slots       = kv_expert_layout(banks, capacity, slot, SIZE_MAX);
    // The first bank is smaller than a slot and ends exactly where the second one's slot starts.
    require(slots.size() == 3 && slots.back().address == banks[0].data + banks[0].bytes,
            "adjacent bank fixture");
    const auto clearable = [&](std::size_t bank) { return kv_clearable_bytes(banks[bank], slots); };
    require(clearable(0) == banks[0].bytes, "a neighbor's slot limits the clearable range");
    require(clearable(1) == 0, "a lent bank start is clearable");
    const auto ignore = [](const KvExpertSlot&) {};
    for (std::uint32_t fed = 1; fed <= capacity; ++fed) {
        reserve_kv_tokens(slots, fed, ignore);
        require(clearable(0) == banks[0].bytes && clearable(1) == fed * slot,
                "clearable range after retirement");
    }
    require(slots.empty(), "slots left");

    // A limit leaves the unlent rows below the first slot clearable.
    slots = kv_expert_layout(banks, capacity, slot, 1);
    require(clearable(1) == 2 * slot, "clearable range of a limited layout");
}

// The real cache and frame sizes: one source layer's banks. The storage is never touched, only
// addressed. Three ratio-2 layers and one ratio-1 layer give 64 slots, 21 of them permanent.
void release_geometry() {
    constexpr std::uint32_t context = 131072;
    const std::unique_ptr<std::byte[]> storage(new std::byte[context * latent_stride + 255]);
    auto* const base = aligned(storage.get());
    const auto lend  = [&](std::uint32_t capacity, std::size_t stride, std::uint32_t ratio) {
        const std::array<CompressedKvBank, 1> banks{{{base, capacity * stride, stride, ratio}}};
        return kv_expert_layout(banks, capacity, largest_frame, SIZE_MAX);
    };

    struct Case {
        std::size_t stride;
        std::uint32_t ratio;
        std::size_t lent, kept, first_limit; // first_limit: tokens the shortest-lived slot allows
    };

    for (const auto& item :
         {Case{latent_stride, 1, 13, 0, 1202}, Case{latent_stride, 2, 13, 6, 2405},
          Case{key_stride, 1, 3, 0, 11192}, Case{key_stride, 2, 3, 1, 22385}}) {
        auto slots = lend(context, item.stride, item.ratio);
        require(slots.size() == item.lent && slots.back().safe_rows == item.first_limit,
                "slots of the full context");
        std::size_t retired = 0;
        const auto retire   = [&](const KvExpertSlot&) { ++retired; };
        reserve_kv_tokens(slots, static_cast<std::uint32_t>(item.first_limit), retire);
        require(retired == 0, "first slot retired early");
        reserve_kv_tokens(slots, static_cast<std::uint32_t>(item.first_limit) + 1, retire);
        require(retired == 1, "first slot not retired");
        reserve_kv_tokens(slots, context, retire);
        require(slots.size() == item.kept && retired == item.lent - item.kept,
                "slots kept at the full context");
    }
    // 9,990 latent rows hold exactly one frame; the usual 4,100-token test context holds none.
    for (const std::uint32_t ratio : {1U, 2U}) {
        require(lend(9990, latent_stride, ratio).size() == 1 &&
                    lend(9989, latent_stride, ratio).empty() &&
                    lend(4100, latent_stride, ratio).empty() &&
                    lend(4100, key_stride, ratio).empty(),
                "smallest lending context");
    }
}

// One device's banks with experts in their tails. A second copy of the banks holds what the KV
// writes alone would leave; `high` is the furthest token ever fed, since retirement is one-way.
class ShadowDevice {
public:
    struct Snapshot {
        std::uint32_t position = 0;
        std::vector<std::vector<std::byte>> rows;
    };

    ShadowDevice(std::span<const Shape> shapes, std::uint32_t capacity, std::size_t slot_bytes,
                 std::size_t limit)
        : slot_bytes_(slot_bytes), banks_(make_banks(memory_, shapes, capacity)),
          expected_(memory_), slots_(kv_expert_layout(banks_, capacity, slot_bytes, limit)) {
        for (std::size_t index = 0; index < slots_.size(); ++index) {
            slots_[index].backup = static_cast<int>(index);
            auto& bytes          = experts_.emplace_back(slot_bytes);
            for (std::size_t at = 0; at < bytes.size(); ++at) {
                bytes[at] =
                    std::byte((index * 101 + (index >> 8) * 59 + at * 13 + (at >> 8)) & 0xff);
            }
            std::memcpy(slots_[index].address, bytes.data(), bytes.size());
        }
        lent_ = slots_;
        host_.resize(lent_.size());
    }

    ShadowDevice(const ShadowDevice&)            = delete;
    ShadowDevice& operator=(const ShadowDevice&) = delete;

    void reserve(std::uint32_t fed_end) {
        high_ = (std::max)(high_, fed_end);
        reserve_kv_tokens(slots_, fed_end, [&](const KvExpertSlot& slot) {
            const auto index = static_cast<std::size_t>(slot.backup);
            require(host_.at(index).empty(), "expert retired twice");
            host_[index].assign(slot.address, slot.address + slot_bytes_);
            require(host_[index] == experts_[index], "expert overwritten before its retirement");
        });
    }

    void feed(std::uint32_t begin, std::uint32_t end, std::mt19937_64& random) {
        reserve(end);
        for (const auto& bank : banks_) {
            const auto [first, last] = compressed_rows(begin, end, bank.ratio);
            for (auto at = first * bank.stride; at < last * bank.stride; ++at) {
                bank.data[at] = expected(bank)[at] = std::byte(random() & 0xff);
            }
        }
    }

    void reset() {
        for (const auto& bank : banks_) {
            const auto bytes = kv_clearable_bytes(bank, slots_);
            std::memset(bank.data, 0, bytes);
            std::memset(expected(bank), 0, bytes);
        }
    }

    Snapshot save(std::uint32_t position) const {
        Snapshot result{position, {}};
        for (const auto& bank : banks_) {
            result.rows.emplace_back(bank.data, bank.data + live_bytes(bank, position));
        }
        return result;
    }

    // The snapshot may come from a device that went further than this one.
    void restore(const Snapshot& saved) {
        reserve(saved.position);
        reset();
        for (std::size_t bank = 0; bank < banks_.size(); ++bank) {
            const auto& rows = saved.rows.at(bank);
            require(rows.size() <= kv_clearable_bytes(banks_[bank], slots_),
                    "restored rows reach a lent slot");
            std::copy(rows.begin(), rows.end(), banks_[bank].data);
            std::copy(rows.begin(), rows.end(), expected(banks_[bank]));
        }
    }

    void check(std::uint32_t position) const {
        std::vector<std::size_t> first_lent;
        for (const auto& bank : banks_) {
            require(std::memcmp(bank.data, expected(bank), live_bytes(bank, position)) == 0,
                    "live KV rows changed");
            first_lent.push_back(bank.bytes);
        }
        std::vector<bool> resident(lent_.size());
        for (const auto& slot : slots_) {
            const auto index = static_cast<std::size_t>(slot.backup);
            require(!resident.at(index), "expert lent twice");
            resident[index] = true;
            require(std::memcmp(slot.address, experts_[index].data(), slot_bytes_) == 0,
                    "lent expert overwritten");
        }
        for (std::size_t index = 0; index < lent_.size(); ++index) {
            const auto bank = bank_of(banks_, lent_[index], slot_bytes_);
            require(resident[index] == untouched(banks_[bank], lent_[index], high_),
                    "slot retired early or late");
            require(resident[index] == host_[index].empty(), "expert lost or in both places");
            if (resident[index]) {
                first_lent[bank] =
                    (std::min)(first_lent[bank], offset_of(lent_[index], banks_[bank].data));
            }
        }
        for (std::size_t bank = 0; bank < banks_.size(); ++bank) {
            require(kv_clearable_bytes(banks_[bank], slots_) == first_lent[bank],
                    "clearable range");
            require(live_bytes(banks_[bank], position) <= first_lent[bank],
                    "live rows are not clearable");
        }
    }

    std::size_t lent() const { return lent_.size(); }

    std::size_t resident() const { return slots_.size(); }

private:
    static std::size_t live_bytes(const CompressedKvBank& bank, std::uint32_t position) {
        return std::size_t(position / bank.ratio) * bank.stride;
    }

    std::byte* expected(const CompressedKvBank& bank) {
        return expected_.data() + (bank.data - memory_.data());
    }

    const std::byte* expected(const CompressedKvBank& bank) const {
        return expected_.data() + (bank.data - memory_.data());
    }

    // Declaration order matters: the banks point into memory_.
    std::size_t slot_bytes_;
    std::uint32_t high_ = 0;
    std::vector<std::byte> memory_;
    std::vector<CompressedKvBank> banks_;
    std::vector<std::byte> expected_;
    std::vector<KvExpertSlot> slots_, lent_;
    std::vector<std::vector<std::byte>> experts_, host_;
};

// Batches of up to six columns (one anchor, five drafts); some keep only a prefix and feed the
// other positions again.
void grow(ShadowDevice& device, std::uint32_t next, std::uint32_t end, std::mt19937_64& random) {
    while (next < end) {
        const auto count = (std::min)(static_cast<std::uint32_t>(1 + random() % 6), end - next);
        device.feed(next, next + count, random);
        device.check(next + count);
        next += random() % 3 ? count : static_cast<std::uint32_t>(1 + random() % count);
        device.check(next);
    }
}

void shadow_bytes() {
    constexpr std::uint32_t capacity = 139, saved_at = 47, turned_at = 90;
    std::mt19937_64 random(20261221);
    for (const auto& shapes : devices) {
        for (const std::size_t slot : {std::size_t(512), std::size_t(768), std::size_t(4096)}) {
            std::size_t limit = SIZE_MAX;
            for (int trial = 0; trial < 4; ++trial) {
                ShadowDevice device(shapes, capacity, slot, limit);
                device.check(0);
                grow(device, 0, saved_at, random);
                const auto saved = device.save(saved_at);
                require(limit != SIZE_MAX ||
                            (device.resident() > 0 && device.resident() < device.lent()),
                        "partial retirement not covered");
                grow(device, saved_at, turned_at, random);
                device.restore(saved);
                device.check(saved_at);
                require(device.save(saved_at).rows == saved.rows, "restored rows differ");
                grow(device, saved_at, turned_at, random);
                device.reset();
                device.check(0);
                grow(device, 0, capacity, random);

                ShadowDevice fresh(shapes, capacity, slot, limit);
                fresh.restore(saved);
                fresh.check(saved_at);
                require(fresh.save(saved_at).rows == saved.rows, "rows of a fresh device differ");
                grow(fresh, saved_at, capacity, random);
                limit = device.lent() / 2; // later trials lend fewer slots
            }
        }
    }
}

// A failing retirement keeps its slot, so a retry retires it before any row is written.
void failed_retirement() {
    constexpr std::uint32_t capacity = 16;
    std::vector<std::byte> memory;
    const std::array<Shape, 1> shape{{{key_stride, 2}}};
    const auto banks = make_banks(memory, shape, capacity);
    auto slots       = kv_expert_layout(banks, capacity, 512, SIZE_MAX);
    require(slots.size() == 8, "retry fixture");
    for (std::size_t index = 0; index < slots.size(); ++index) {
        slots[index].backup = static_cast<int>(index);
    }
    std::vector<int> retired;
    bool fail         = true;
    const auto retire = [&](const KvExpertSlot& slot) {
        if (fail && slot.backup == 6) { throw std::runtime_error("injected"); }
        retired.push_back(slot.backup);
    };
    // The shortest-lived slots allow 1, 5, 9 and 13 tokens.
    bool thrown = false;
    try {
        reserve_kv_tokens(slots, 10, retire);
    } catch (const std::runtime_error&) { thrown = true; }
    require(thrown && slots.size() == 7 && slots.back().backup == 6 &&
                retired == std::vector<int>{7},
            "failed retirement lost a slot");
    require(kv_clearable_bytes(banks[0], slots) == 512, "a failed slot became clearable");
    fail = false;
    reserve_kv_tokens(slots, 10, retire);
    require(slots.size() == 5 && retired == std::vector<int>({7, 6, 5}), "retry after a failure");
    reserve_kv_tokens(slots, 10, retire);
    reserve_kv_tokens(slots, 1, retire); // a rollback never lends or retires
    require(slots.size() == 5 && retired.size() == 3, "a covered reservation retired a slot");
}

} // namespace

int main() {
    try {
        geometry();
        ranking();
        boundaries();
        safe_tokens();
        mixed_ratios();
        layout_rejections();
        clearable_ranges();
        release_geometry();
        shadow_bytes();
        failed_retirement();
        std::puts("PASS DeepSeek KV expert slots: geometry, mixed ratios, clearable ranges, shadow "
                  "bytes");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "DeepSeek KV expert slots: %s\n", error.what());
        return 1;
    }
}
