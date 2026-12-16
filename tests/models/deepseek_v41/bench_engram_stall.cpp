// Standalone unbuffered random-read latency microbench (read-only; Windows).
//
//   infernix_deepseek_v41_engram_stall_bench <file> <set> [qds=1,32] [repeats=3] [read_bytes=4096]
//
// <set>: "offsets:<csv>[:<column>]"  file offsets from a CSV column (default: the "offset" column
//        of an engram_replay dump, header line skipped; 0 = first column of a plain list); each
//        read covers the aligned read_bytes block(s) holding offset .. offset + 143
//        "random:<lo>:<hi>:<count>[:<seed>]"  aligned random blocks in [lo, hi)
// Every read is FILE_FLAG_NO_BUFFERING (no OS cache), issued with an IOCP at the given queue
// depth, in list order. Prints the latency distribution (submit -> completion, us) per
// qd x repeat and the throughput.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

std::vector<std::string> split(const std::string& text, char by) {
    std::vector<std::string> parts;
    std::string part;
    std::istringstream input(text);
    while (std::getline(input, part, by)) { parts.push_back(part); }
    return parts;
}

struct Read {
    std::uint64_t offset;
    std::uint32_t bytes;
};

void report(const char* label, std::uint32_t qd, int repeat, std::vector<double> latency,
            double seconds) {
    std::sort(latency.begin(), latency.end());
    const auto at = [&](double q) {
        return latency[std::min(latency.size() - 1, std::size_t(q * double(latency.size())))];
    };
    double sum = 0;
    for (const auto value : latency) { sum += value; }
    std::printf("%-8s qd=%-3u rep=%d reads=%zu us: mean=%.0f p50=%.0f p90=%.0f p99=%.0f "
                "p99.9=%.0f max=%.0f  >10ms=%zu  iops=%.0f\n",
                label, qd, repeat, latency.size(), sum / double(latency.size()), at(0.5), at(0.9),
                at(0.99), at(0.999), latency.back(),
                std::size_t(std::count_if(latency.begin(), latency.end(),
                                          [](double v) { return v > 10000; })),
                double(latency.size()) / seconds);
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
#ifndef _WIN32
    std::cerr << "Windows only\n";
    return 77;
#else
    try {
        if (argc < 3) {
            std::cerr << "usage: " << argv[0]
                      << " <file> <offsets:csv[:col]|random:lo:hi:count[:seed]> [qds] [repeats] "
                         "[read_bytes]\n";
            return 77;
        }
        const std::wstring path(argv[1], argv[1] + std::strlen(argv[1]));
        std::vector<std::uint32_t> qds{1, 32};
        if (argc > 3) {
            qds.clear();
            for (const auto& part : split(argv[3], ',')) { qds.push_back(std::uint32_t(std::stoul(part))); }
        }
        const int repeats       = argc > 4 ? std::stoi(argv[4]) : 3;
        const std::uint32_t blk = argc > 5 ? std::uint32_t(std::stoul(argv[5])) : 4096;
        constexpr std::uint64_t row_bytes = 144;

        HANDLE file = ::CreateFileW(path.c_str(), GENERIC_READ,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                    OPEN_EXISTING,
                                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (file == INVALID_HANDLE_VALUE) { throw std::runtime_error("cannot open file"); }
        LARGE_INTEGER size{};
        ::GetFileSizeEx(file, &size);
        const auto file_bytes = std::uint64_t(size.QuadPart);

        std::vector<Read> reads;
        const auto set = split(argv[2], ':');
        std::string label;
        if (set.at(0) == "offsets") {
            // the path itself may hold a drive colon: rejoin the middle parts
            std::string csv = set.at(1);
            std::size_t next = 2;
            if (csv.size() == 1 && set.size() > 2) { csv += ":" + set.at(2); next = 3; }
            std::ifstream input(csv);
            if (!input) { throw std::runtime_error("cannot open " + csv); }
            std::string line;
            int column = -1;
            if (set.size() > next) { column = std::stoi(set.at(next)); }
            bool header = true;
            while (std::getline(input, line)) {
                const auto fields = split(line, ',');
                if (fields.empty()) { continue; }
                if (header) {
                    header = false;
                    if (column < 0) {
                        const auto found = std::find(fields.begin(), fields.end(), "offset");
                        if (found == fields.end()) { throw std::runtime_error("no offset column"); }
                        column = int(found - fields.begin());
                        continue;
                    }
                }
                const auto offset = std::stoull(fields.at(std::size_t(column)));
                const auto first  = offset / blk * blk;
                const auto last   = (offset + row_bytes - 1) / blk * blk;
                reads.push_back({first, std::uint32_t(last - first + blk)});
            }
            label = "offsets";
        } else if (set.at(0) == "random") {
            const auto lo    = std::stoull(set.at(1)) / blk;
            const auto hi    = std::min<std::uint64_t>(std::stoull(set.at(2)), file_bytes) / blk;
            const auto count = std::stoull(set.at(3));
            std::mt19937_64 random(set.size() > 4 ? std::stoull(set.at(4)) : 12345);
            for (std::uint64_t k = 0; k < count; ++k) {
                reads.push_back({(lo + random() % (hi - lo)) * blk, blk});
            }
            label = "random";
        } else {
            throw std::runtime_error("unknown set");
        }
        if (reads.empty()) { throw std::runtime_error("no reads"); }
        std::uint32_t largest = 0;
        for (auto& read : reads) {
            if (read.offset + read.bytes > file_bytes) { read.offset = (file_bytes - read.bytes) / blk * blk; }
            largest = std::max(largest, read.bytes);
        }
        std::printf("file=%s bytes=%llu set=%s reads=%zu block=%u\n", argv[1],
                    static_cast<unsigned long long>(file_bytes), argv[2], reads.size(), blk);

        HANDLE port = ::CreateIoCompletionPort(file, nullptr, 1, 1);
        for (const auto qd : qds) {
            std::vector<OVERLAPPED> overlapped(qd);
            auto* pool = static_cast<std::byte*>(::VirtualAlloc(
                nullptr, std::size_t(qd) * largest, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            std::vector<Clock::time_point> issued(qd);
            std::vector<OVERLAPPED_ENTRY> entries(qd);
            for (int repeat = 1; repeat <= repeats; ++repeat) {
                std::vector<double> latency;
                latency.reserve(reads.size());
                std::vector<std::uint32_t> free_slots;
                for (std::uint32_t k = 0; k < qd; ++k) { free_slots.push_back(k); }
                std::size_t next = 0, in_flight = 0;
                const auto started = Clock::now();
                while (next < reads.size() || in_flight) {
                    while (next < reads.size() && !free_slots.empty()) {
                        const auto slot = free_slots.back();
                        free_slots.pop_back();
                        auto& request      = overlapped[slot];
                        request            = OVERLAPPED{};
                        request.Offset     = DWORD(reads[next].offset & 0xffffffffULL);
                        request.OffsetHigh = DWORD(reads[next].offset >> 32U);
                        issued[slot]       = Clock::now();
                        if (!::ReadFile(file, pool + std::size_t(slot) * largest, reads[next].bytes,
                                        nullptr, &request) &&
                            ::GetLastError() != ERROR_IO_PENDING) {
                            throw std::runtime_error("ReadFile failed " + std::to_string(::GetLastError()));
                        }
                        ++next;
                        ++in_flight;
                    }
                    ULONG count = 0;
                    if (!::GetQueuedCompletionStatusEx(port, entries.data(), ULONG(entries.size()),
                                                       &count, INFINITE, FALSE)) {
                        throw std::runtime_error("GQCS failed");
                    }
                    const auto now = Clock::now();
                    for (ULONG e = 0; e < count; ++e) {
                        const auto slot = std::uint32_t(entries[e].lpOverlapped - overlapped.data());
                        latency.push_back(
                            std::chrono::duration<double, std::micro>(now - issued[slot]).count());
                        free_slots.push_back(slot);
                        --in_flight;
                    }
                }
                const auto seconds = std::chrono::duration<double>(Clock::now() - started).count();
                report(label.c_str(), qd, repeat, std::move(latency), seconds);
            }
            ::VirtualFree(pool, 0, MEM_RELEASE);
        }
        ::CloseHandle(port);
        ::CloseHandle(file);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
#endif
}
