// Batched DSpark verification undo (verification_undo.h): ring slot runs and retain bounds, with
// a host model of a segment's ring, tail and history state checked against feeding only the kept
// prefix.
#include "models/deepseek_v41/verification_undo.h"

#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace infernix::models::deepseek_v41;

namespace {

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

// Host model of the cross-token state of one segment: a sliding-window ring (slot = position %
// window), a ratio-2 tail ring (slot = position % 2) and an Engram-like history.
struct Segment {
    std::uint32_t window = 0;
    std::vector<std::uint64_t> ring;
    std::array<std::uint64_t, 2> tail{};
    std::uint64_t history = 0;
    std::uint64_t next    = 0;

    explicit Segment(std::uint32_t slots) : window(slots), ring(slots, 0) {}

    static std::uint64_t value(std::uint64_t position, std::int32_t token) {
        return position * 1000003ULL + std::uint64_t(token) * 7919ULL + 1;
    }

    void feed(std::int32_t token) {
        history = history * 31 + std::uint64_t(token) + 1;
        ring[next % window] = value(next, token) ^ history;
        tail[next % 2]      = value(next, token) + tail[(next + 1) % 2];
        ++next;
    }

    bool operator==(const Segment&) const = default;
};

// The undo protocol of Program::verify_columns / retain_verified on the host model.
struct Recorded {
    std::uint64_t begin = 0;
    std::uint32_t count = 0;
    std::vector<std::uint64_t> saved_rows;               // verification_max_columns rows
    std::vector<std::array<std::uint64_t, 2>> tails;    // per column
    std::vector<std::uint64_t> histories;               // count + 1
};

Recorded verify(Segment& segment, const std::vector<std::int32_t>& tokens) {
    Recorded record;
    record.begin = segment.next;
    record.count = static_cast<std::uint32_t>(tokens.size());
    record.saved_rows.assign(verification_max_columns, 0);
    record.tails.assign(verification_max_columns, {});
    for (const auto& span : ring_spans(record.begin, record.count, segment.window)) {
        for (std::uint32_t row = 0; row < span.count; ++row) {
            record.saved_rows[span.offset + row] = segment.ring[span.slot + row];
        }
    }
    record.histories.push_back(segment.history);
    for (std::uint32_t column = 0; column < record.count; ++column) {
        segment.feed(tokens[column]);
        record.histories.push_back(segment.history);
        if (verification_tail_snapshot(column, record.count)) {
            record.tails[column] = segment.tail;
        }
    }
    return record;
}

void retain(Segment& segment, const Recorded& record, std::uint32_t keep) {
    check_verification_retain(keep, record.count, true);
    if (keep == record.count) { return; }
    const auto end = record.begin + keep;
    for (const auto& span : ring_spans(end, record.count - keep, segment.window)) {
        for (std::uint32_t row = 0; row < span.count; ++row) {
            segment.ring[span.slot + row] = record.saved_rows[keep + span.offset + row];
        }
    }
    segment.tail    = record.tails[keep - 1];
    segment.history = record.histories[keep];
    segment.next    = end;
}

void spans() {
    require(ring_spans(5, 3, 8) == std::vector<RingSpan>{{5, 3, 0}}, "single run");
    require(ring_spans(6, 4, 8) == std::vector<RingSpan>({{6, 2, 0}, {0, 2, 2}}), "wrapped run");
    require(ring_spans(8, 6, 8) == std::vector<RingSpan>{{0, 6, 0}}, "aligned run");
    require(ring_spans(123456789ULL, 0, 128).empty(), "empty run");
    require(ring_spans(127, 6, 128) == std::vector<RingSpan>({{127, 1, 0}, {0, 5, 1}}),
            "wrap at the last slot");
    rejects([] { (void)ring_spans(0, 3, 0); }, "zero ring accepted");
    rejects([] { (void)ring_spans(0, 9, 8); }, "count above the ring accepted");
    require(verification_tail_snapshot(0, 6) && verification_tail_snapshot(4, 6) &&
                !verification_tail_snapshot(5, 6) && !verification_tail_snapshot(0, 1),
            "tail snapshots are needed for strict prefixes only");
    rejects([] { check_verification_retain(0, 3, true); }, "keep 0 accepted");
    rejects([] { check_verification_retain(4, 3, true); }, "keep beyond the pass accepted");
    rejects([] { check_verification_retain(1, 3, false); }, "unrecorded pass accepted");
    rejects([] { check_verification_retain(1, 7, true); }, "oversized pass accepted");
    check_verification_retain(3, 3, true);
}

// For every start position around the ring wrap, every pass width and every kept prefix, the
// truncated state equals feeding the kept tokens alone, and the following tokens evolve equally.
void truncation_equals_prefix_feeding() {
    for (const std::uint32_t window : {8U, 128U}) {
        for (std::uint64_t prefix = 1; prefix < 2ULL * window + 8; ++prefix) {
            Segment warm(window);
            for (std::uint64_t index = 0; index < prefix; ++index) {
                warm.feed(std::int32_t(index % 11));
            }
            for (std::uint32_t count = 1; count <= verification_max_columns; ++count) {
                std::vector<std::int32_t> tokens;
                for (std::uint32_t index = 0; index < count; ++index) {
                    tokens.push_back(std::int32_t(100 + index));
                }
                for (std::uint32_t keep = 1; keep <= count; ++keep) {
                    auto verified = warm;
                    const auto record = verify(verified, tokens);
                    retain(verified, record, keep);
                    auto oracle = warm;
                    for (std::uint32_t index = 0; index < keep; ++index) { oracle.feed(tokens[index]); }
                    require(verified == oracle, "truncated state differs from prefix feeding");
                    for (std::int32_t token = 0; token < 10; ++token) {
                        verified.feed(token + 50);
                        oracle.feed(token + 50);
                    }
                    require(verified == oracle, "continuation after truncation diverged");
                }
            }
        }
    }
}

} // namespace

int main() {
    try {
        spans();
        truncation_equals_prefix_feeding();
        std::puts("PASS DeepSeek verification undo: ring runs, retain bounds, prefix equality");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "DeepSeek verification undo: %s\n", error.what());
        return 1;
    }
}
