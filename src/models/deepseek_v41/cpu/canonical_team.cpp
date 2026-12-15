#include "models/deepseek_v41/cpu/canonical_team.h"

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

#if defined(__AVX__)
#    error Compile the canonical CPU team for baseline x86-64 without AVX.
#endif
#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#else
#    error The canonical CPU team requires x86-64.
#endif
#if defined(__linux__)
#    include <pthread.h>
#    include <sched.h>
#endif

namespace infernix::models::deepseek_v41::cpu {
namespace {

std::optional<std::string> environment(const char* name) {
#if defined(_WIN32)
    char buffer[512];
    const auto length = GetEnvironmentVariableA(name, buffer, sizeof(buffer));
    if (!length || length >= sizeof(buffer)) { return std::nullopt; }
    return std::string(buffer, length);
#else
    const char* value = std::getenv(name);
    return value ? std::optional<std::string>(value) : std::nullopt;
#endif
}

std::uint32_t environment_unsigned(const char* name, std::uint32_t fallback, std::uint32_t minimum,
                                   std::uint32_t maximum) {
    const auto text = environment(name);
    if (!text) { return fallback; }
    std::uint32_t value = 0;
    const auto parsed   = std::from_chars(text->data(), text->data() + text->size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text->data() + text->size() || value < minimum ||
        value > maximum) {
        throw std::invalid_argument(std::string("DeepSeek CPU team option outside its domain: ") +
                                    name);
    }
    return value;
}

std::vector<int> environment_cpus(const char* name) {
    std::vector<int> result;
    const auto text = environment(name);
    if (!text || text->empty()) { return result; }
    std::string_view rest(*text);
    while (!rest.empty()) {
        const auto comma  = rest.find(',');
        const auto item   = rest.substr(0, comma);
        int cpu           = -1;
        const auto parsed = std::from_chars(item.data(), item.data() + item.size(), cpu);
        if (parsed.ec != std::errc{} || parsed.ptr != item.data() + item.size() || cpu < -1 ||
            cpu > 63) {
            throw std::invalid_argument("DeepSeek CPU_CPUS must list logical CPUs 0..63 or -1");
        }
        result.push_back(cpu);
        rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
    }
    return result;
}

CanonicalTeamOptions options_from_environment() {
    CanonicalTeamOptions options;
    options.pin = environment_unsigned("INFERNIX_DEEPSEEK_CPU_PIN", options.pin ? 1 : 0, 0, 1) != 0;
    options.spin_us =
        environment_unsigned("INFERNIX_DEEPSEEK_CPU_SPIN_US", options.spin_us, 0, 1'000'000);
    options.prefetch_rows =
        environment_unsigned("INFERNIX_DEEPSEEK_CPU_PREFETCH_ROWS", options.prefetch_rows, 0, 16);
    options.gate_up_rows =
        environment_unsigned("INFERNIX_DEEPSEEK_CPU_GATE_UP_ROWS", options.gate_up_rows, 1, 64);
    options.down_rows =
        environment_unsigned("INFERNIX_DEEPSEEK_CPU_DOWN_ROWS", options.down_rows, 1, 1U << 16);
    options.cpus = environment_cpus("INFERNIX_DEEPSEEK_CPU_CPUS");
    return options;
}

std::mutex& options_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::optional<CanonicalTeamOptions>& stored_options() {
    static std::optional<CanonicalTeamOptions> options;
    return options;
}

void validate(const CanonicalTeamOptions& options) {
    if (options.gate_up_rows < 1 || options.gate_up_rows > 64 || options.down_rows < 1 ||
        options.prefetch_rows > 16 || options.spin_us > 1'000'000 ||
        std::any_of(options.cpus.begin(), options.cpus.end(),
                    [](int cpu) { return cpu < -1 || cpu > 63; })) {
        throw std::invalid_argument("DeepSeek CPU team options outside their domain");
    }
}

inline void cpu_relax() { _mm_pause(); }

std::atomic<bool>& affinity_state() {
    static std::atomic<bool> state{false};
    return state;
}

// Logical CPU (group 0) -> L3 domain index, from the OS cache topology; empty when unknown.
struct L3Domains {
    std::array<std::uint8_t, 64> of{};
    unsigned count = 1;
};

const L3Domains& l3_domains() {
    static const L3Domains table = [] {
        L3Domains result;
#if defined(_WIN32)
        DWORD length = 0;
        GetLogicalProcessorInformationEx(RelationCache, nullptr, &length);
        if (!length) { return result; }
        std::vector<std::byte> buffer(length);
        auto* first = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data());
        if (!GetLogicalProcessorInformationEx(RelationCache, first, &length)) { return result; }
        unsigned domains = 0;
        for (DWORD offset = 0; offset < length;) {
            const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
                buffer.data() + offset);
            if (info->Relationship == RelationCache && info->Cache.Level == 3 &&
                info->Cache.GroupMask.Group == 0 && info->Cache.GroupMask.Mask && domains < 8) {
                for (unsigned cpu = 0; cpu < 64; ++cpu) {
                    if (info->Cache.GroupMask.Mask & (KAFFINITY{1} << cpu)) {
                        result.of[cpu] = static_cast<std::uint8_t>(domains);
                    }
                }
                ++domains;
            }
            offset += info->Size;
        }
        result.count = std::max(1U, domains);
#endif
        return result;
    }();
    return table;
}

void pin_current_thread(int cpu) {
    if (cpu < 0 || cpu > 63) { return; }
#if defined(_WIN32)
    (void)SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu);
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
}

class CanonicalTeam {
public:
    static constexpr std::size_t max_phases = 4;
    static constexpr unsigned max_domains   = 8;

    static CanonicalTeam& instance() {
        static CanonicalTeam team;
        return team;
    }

    ~CanonicalTeam() {
        stop_.store(true, std::memory_order_seq_cst);
        epoch_.fetch_add(1, std::memory_order_seq_cst);
        signal_.fetch_add(1, std::memory_order_seq_cst);
        signal_.notify_all();
        for (auto& thread : threads_) {
            if (thread.joinable()) { thread.join(); }
        }
    }

    void run(unsigned workers, std::span<const detail::TeamPhase> phases) {
        if (phases.size() > max_phases || !workers) {
            throw std::invalid_argument("canonical CPU team: invalid round");
        }
        const auto options = canonical_team_options();
        const std::lock_guard dispatch(dispatch_);
        spin_us_.store(options.spin_us, std::memory_order_relaxed);
        if (workers > 1) { start_helpers(workers - 1, options); }
        phase_count_  = phases.size();
        participants_ = workers;
        domains_      = affinity_state().load(std::memory_order_relaxed)
                            ? std::min(detail::l3_domain_count(), max_domains)
                            : 1;
        for (std::size_t phase = 0; phase < phases.size(); ++phase) {
            phases_[phase] = phases[phase];
            next_[phase].value.store(0, std::memory_order_relaxed);
            done_[phase].value.store(0, std::memory_order_relaxed);
            for (unsigned domain = 0; domain < max_domains; ++domain) {
                domain_next_[phase][domain].value.store(0, std::memory_order_relaxed);
            }
        }
        if (workers == 1) {
            participate(true);
            return;
        }
        // Publish the round; a helper that sees it registers in active_ and then re-checks that
        // the round is still open, so after closing it the caller only waits for registered ones.
        const auto round = epoch_.load(std::memory_order_relaxed) + 1;
        epoch_.store(round, std::memory_order_seq_cst);
        signal_.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) { signal_.notify_all(); }
        participate(true);
        closed_.store(round, std::memory_order_seq_cst);
        while (active_.load(std::memory_order_seq_cst) != 0) { cpu_relax(); }
    }

    // Starts missing helpers and wakes parked ones into a fresh spin, without waiting: the round
    // that follows within the spin budget finds every helper running.
    void prepare(unsigned workers) {
        const auto options = canonical_team_options();
        if (std::unique_lock dispatch(dispatch_, std::try_to_lock); dispatch.owns_lock()) {
            spin_us_.store(options.spin_us, std::memory_order_relaxed);
            if (workers > 1) { start_helpers(workers - 1, options); }
        }
        signal_.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) { signal_.notify_all(); }
    }

private:
    struct alignas(64) Counter {
        std::atomic<std::size_t> value{0};
    };

    void start_helpers(unsigned helpers, const CanonicalTeamOptions& options) {
        if (threads_.size() >= helpers) { return; }
        std::vector<int> cpus = options.cpus;
        if (cpus.empty() && options.pin) { cpus = canonical_team_default_cpus(helpers); }
        const auto seen = epoch_.load(std::memory_order_relaxed);
        while (threads_.size() < helpers) {
            const auto index = static_cast<unsigned>(threads_.size()) + 1;
            const int cpu    = options.pin && index - 1 < cpus.size() ? cpus[index - 1] : -1;
            threads_.emplace_back([this, index, cpu, seen] { helper_main(index, cpu, seen); });
        }
    }

    // Affine phase: domain d owns items [n d / D, n (d+1) / D) of every job (n items per job);
    // a worker drains its own domain's chunks, then the other domains' in turn.
    void participate_affine(std::size_t phase, unsigned own) noexcept {
        const auto& current = phases_[phase];
        const auto per_job  = current.affine_items;
        const auto jobs     = current.items / per_job;
        const auto domains  = domains_;
        for (unsigned step = 0; step < domains; ++step) {
            const auto domain = (own + step) % domains;
            const auto start  = per_job * domain / domains;
            const auto chunk  = per_job * (domain + 1) / domains - start;
            if (!chunk) { continue; }
            const auto total = jobs * chunk;
            auto& next       = domain_next_[phase][domain].value;
            for (auto local = next.fetch_add(1, std::memory_order_relaxed); local < total;
                 local      = next.fetch_add(1, std::memory_order_relaxed)) {
                current.run(current.context, local / chunk * per_job + start + local % chunk);
                done_[phase].value.fetch_add(1, std::memory_order_release);
            }
        }
    }

    void participate(bool caller) noexcept {
        const unsigned own = domains_ > 1 ? detail::current_l3_domain() % domains_ : 0;
        for (std::size_t phase = 0; phase < phase_count_; ++phase) {
            const auto& current = phases_[phase];
            if (domains_ > 1 && current.affine_items && current.items % current.affine_items == 0) {
                participate_affine(phase, own);
            } else {
                for (auto item = next_[phase].value.fetch_add(1, std::memory_order_relaxed);
                     item < current.items;
                     item = next_[phase].value.fetch_add(1, std::memory_order_relaxed)) {
                    current.run(current.context, item);
                    done_[phase].value.fetch_add(1, std::memory_order_release);
                }
            }
            if (!caller && phase + 1 == phase_count_) { return; }
            while (done_[phase].value.load(std::memory_order_acquire) < current.items) {
                cpu_relax();
            }
        }
    }

    // Spins until a new round is published or the spin budget runs out; returns the epoch.
    std::uint64_t spin(std::uint64_t seen) const noexcept {
        auto now            = epoch_.load(std::memory_order_acquire);
        const auto budget   = std::chrono::microseconds(spin_us_.load(std::memory_order_relaxed));
        const auto deadline = std::chrono::steady_clock::now() + budget;
        while (now == seen && budget.count()) {
            for (int step = 0; step < 64 && now == seen; ++step) {
                cpu_relax();
                now = epoch_.load(std::memory_order_acquire);
            }
            if (std::chrono::steady_clock::now() >= deadline) { break; }
        }
        return now;
    }

    void helper_main(unsigned index, int cpu, std::uint64_t seen) {
        pin_current_thread(cpu);
        for (;;) {
            auto now = spin(seen);
            while (now == seen) {
                // Park on signal_, bumped by every round and by prepare(). Registering as a
                // sleeper before re-reading the epoch pairs with the publisher's epoch store and
                // sleeper load, so a round is never missed.
                const auto signal = signal_.load(std::memory_order_seq_cst);
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                if (epoch_.load(std::memory_order_seq_cst) == seen) {
                    signal_.wait(signal, std::memory_order_seq_cst);
                }
                sleepers_.fetch_sub(1, std::memory_order_seq_cst);
                now = spin(seen); // woken by a round (returns at once) or by prepare()
            }
            seen = now;
            if (stop_.load(std::memory_order_acquire)) { return; }
            active_.fetch_add(1, std::memory_order_seq_cst);
            if (closed_.load(std::memory_order_seq_cst) < seen &&
                epoch_.load(std::memory_order_seq_cst) == seen && index < participants_) {
                // Round-to-nearest-even, no flush-to-zero or denormals-are-zero, all masked.
                _mm_setcsr(0x1F80U);
                participate(false);
            }
            active_.fetch_sub(1, std::memory_order_seq_cst);
        }
    }

    std::mutex dispatch_;
    std::vector<std::thread> threads_;
    std::array<detail::TeamPhase, max_phases> phases_{};
    std::size_t phase_count_ = 0;
    unsigned participants_   = 0;
    std::array<Counter, max_phases> next_{};
    std::array<Counter, max_phases> done_{};
    std::array<std::array<Counter, max_domains>, max_phases> domain_next_{};
    unsigned domains_ = 1;
    alignas(64) std::atomic<std::uint64_t> epoch_{0};
    alignas(64) std::atomic<std::uint64_t> closed_{0};
    alignas(64) std::atomic<int> active_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    alignas(64) std::atomic<std::uint64_t> signal_{0};
    alignas(64) std::atomic<std::uint32_t> spin_us_{0};
    std::atomic<bool> stop_{false};
};

} // namespace

CanonicalTeamOptions canonical_team_options() {
    const std::lock_guard lock(options_mutex());
    auto& options = stored_options();
    if (!options) { options = options_from_environment(); }
    return *options;
}

void set_canonical_team_options(const CanonicalTeamOptions& options) {
    validate(options);
    const std::lock_guard lock(options_mutex());
    stored_options() = options;
}

std::vector<int> canonical_team_default_cpus(unsigned count) {
    std::vector<int> result;
#if defined(_WIN32)
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &length);
    if (!length) { return result; }
    std::vector<std::byte> buffer(length);
    auto* first = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data());
    if (!GetLogicalProcessorInformationEx(RelationAll, first, &length)) { return result; }
    std::vector<KAFFINITY> cores;  // group-0 masks of physical cores
    std::vector<KAFFINITY> caches; // group-0 masks of L3 domains
    for (DWORD offset = 0; offset < length;) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
            buffer.data() + offset);
        if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount >= 1 &&
            info->Processor.GroupMask[0].Group == 0 && info->Processor.GroupMask[0].Mask) {
            cores.push_back(info->Processor.GroupMask[0].Mask);
        } else if (info->Relationship == RelationCache && info->Cache.Level == 3 &&
                   info->Cache.GroupMask.Group == 0 && info->Cache.GroupMask.Mask) {
            caches.push_back(info->Cache.GroupMask.Mask);
        }
        offset += info->Size;
    }
    if (caches.empty()) { caches.push_back(~KAFFINITY{0}); }
    std::vector<std::vector<int>> domains(caches.size());
    for (const auto mask : cores) {
        const int cpu = std::countr_zero(static_cast<std::uint64_t>(mask));
        for (std::size_t domain = 0; domain < caches.size(); ++domain) {
            if (caches[domain] & mask) {
                domains[domain].push_back(cpu);
                break;
            }
        }
    }
    // Highest core of each domain first, alternating domains, so the lowest cores (where the OS,
    // the unpinned caller and the CUDA host threads tend to run) are taken last.
    for (auto& domain : domains) { std::sort(domain.rbegin(), domain.rend()); }
    for (std::size_t rank = 0; result.size() < count; ++rank) {
        bool any = false;
        for (const auto& domain : domains) {
            if (rank < domain.size() && result.size() < count) {
                result.push_back(domain[rank]);
                any = true;
            }
        }
        if (!any) { break; }
    }
#else
    (void)count;
#endif
    return result;
}

void set_canonical_team_affinity(bool enabled) {
    affinity_state().store(enabled, std::memory_order_relaxed);
}

bool canonical_team_affinity() { return affinity_state().load(std::memory_order_relaxed); }

namespace detail {

unsigned current_l3_domain() noexcept {
#if defined(_WIN32)
    PROCESSOR_NUMBER number{};
    GetCurrentProcessorNumberEx(&number);
    if (number.Group != 0 || number.Number >= 64) { return 0; }
    return l3_domains().of[number.Number];
#else
    return 0;
#endif
}

unsigned l3_domain_count() noexcept { return l3_domains().count; }

bool environment_flag(const char* name, bool fallback) {
    return environment_unsigned(name, fallback ? 1 : 0, 0, 1) != 0;
}

void team_run(unsigned workers, std::span<const TeamPhase> phases) {
    CanonicalTeam::instance().run(workers, phases);
}

} // namespace detail

void canonical_cpu_team_prepare(unsigned workers) {
    if (workers < 1 || workers > 64) {
        throw std::invalid_argument("canonical CPU team: invalid worker count");
    }
    CanonicalTeam::instance().prepare(workers);
}

namespace detail {} // namespace detail

} // namespace infernix::models::deepseek_v41::cpu
