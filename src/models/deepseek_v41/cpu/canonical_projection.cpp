#include "models/deepseek_v41/cpu/canonical_projection.h"
#include "models/deepseek_v41/cpu/canonical_fused.h"
#include "models/deepseek_v41/cpu/canonical_team.h"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__AVX__)
#    error Compile the canonical CPU dispatcher for baseline x86-64 without AVX.
#endif
#if defined(__FAST_MATH__)
#    error Canonical projection requires strict floating-point compilation.
#endif

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#    if defined(_MSC_VER)
#        include <intrin.h>
#    endif
#else
#    error Canonical projection requires x86-64.
#endif

namespace infernix::models::deepseek_v41::cpu {
namespace detail {

void canonical_projection_tile_avx2_unchecked(QType format, const std::byte* packed_rows,
                                              const std::uint16_t* input, float* output,
                                              std::size_t rows, std::size_t columns,
                                              std::size_t tokens, std::size_t output_stride,
                                              bool fast_blocks);

CanonicalFloatEnvironment::CanonicalFloatEnvironment() : saved_mxcsr_(_mm_getcsr()) {
    if (std::feholdexcept(&saved_environment_) != 0) {
        throw std::runtime_error("cannot save canonical projection floating-point state");
    }
    if (std::fesetround(FE_TONEAREST) != 0) {
        std::fesetenv(&saved_environment_);
        _mm_setcsr(saved_mxcsr_);
        throw std::runtime_error("cannot establish canonical projection round-to-nearest");
    }
    _mm_setcsr((_mm_getcsr() & ~(0x6000U | 0x8000U | 0x0040U | 0x003FU)) | 0x1F80U);
}

CanonicalFloatEnvironment::~CanonicalFloatEnvironment() {
    std::fesetenv(&saved_environment_);
    _mm_setcsr(saved_mxcsr_);
}

} // namespace detail

namespace {

constexpr std::size_t tile_rows = 8;

class CanonicalWorkerPool {
public:
    ~CanonicalWorkerPool() {
        {
            const std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& thread : threads_) {
            if (thread.joinable()) { thread.join(); }
        }
    }

    template <class Function>
    void execute(unsigned workers, const Function& function) {
        const std::unique_lock dispatch(dispatch_mutex_);
        std::unique_lock lock(mutex_);
        while (started_ + 1 < workers) {
            const auto worker     = started_ + 1;
            const auto generation = generation_;
            threads_[started_] =
                std::jthread([this, worker, generation] { work(worker, generation); });
            ++started_;
        }
        context_ = &function;
        invoke_  = [](const void* context, unsigned worker) {
            (*static_cast<const Function*>(context))(worker);
        };
        active_workers_ = workers;
        pending_        = workers - 1;
        ++generation_;
        lock.unlock();
        ready_.notify_all();
        function(0);
        lock.lock();
        done_.wait(lock, [this] { return pending_ == 0; });
        context_ = nullptr;
        invoke_  = nullptr;
    }

private:
    void work(unsigned worker, std::uint64_t generation) {
        std::unique_lock lock(mutex_);
        for (;;) {
            ready_.wait(lock,
                        [this, generation] { return stopping_ || generation_ != generation; });
            if (stopping_) { return; }
            generation = generation_;
            if (worker >= active_workers_) { continue; }
            const auto invoke  = invoke_;
            const auto context = context_;
            lock.unlock();
            invoke(context, worker);
            lock.lock();
            if (--pending_ == 0) { done_.notify_one(); }
        }
    }

    std::mutex dispatch_mutex_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::condition_variable done_;
    std::array<std::jthread, canonical_projection_max_workers - 1> threads_;
    const void* context_                   = nullptr;
    void (*invoke_)(const void*, unsigned) = nullptr;
    std::uint64_t generation_              = 0;
    unsigned started_                      = 0;
    unsigned active_workers_               = 0;
    unsigned pending_                      = 0;
    bool stopping_                         = false;
};

CanonicalWorkerPool& worker_pool() {
    static CanonicalWorkerPool pool;
    return pool;
}

// AVX2 + OS YMM state; with `fused` also FMA3, BMI1 and BMI2 (the fused path).
bool detect_avx2(bool fused) noexcept {
#if defined(_MSC_VER)
    int registers[4];
    __cpuid(registers, 0);
    if (registers[0] < 7) { return false; }
    __cpuidex(registers, 1, 0);
    const int required = (1 << 27) | (1 << 28) | (fused ? 1 << 12 : 0);
    if ((registers[2] & required) != required || (_xgetbv(0) & 6) != 6) { return false; }
    __cpuidex(registers, 7, 0);
    const int extended = (1 << 5) | (fused ? (1 << 3) | (1 << 8) : 0);
    return (registers[1] & extended) == extended;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") &&
           (!fused || (__builtin_cpu_supports("fma") && __builtin_cpu_supports("bmi") &&
                     __builtin_cpu_supports("bmi2")));
#endif
}

std::size_t checked_product(std::size_t first, std::size_t second) {
    constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (second && first > maximum / second) {
        throw std::invalid_argument("canonical projection extent exceeds addressable storage");
    }
    return first * second;
}

bool overlaps(const void* first, std::size_t first_bytes, const void* second,
              std::size_t second_bytes) noexcept {
    const auto first_address  = reinterpret_cast<std::uintptr_t>(first);
    const auto second_address = reinterpret_cast<std::uintptr_t>(second);
    return first_address <= second_address ? second_address - first_address < first_bytes
                                           : first_address - second_address < second_bytes;
}

void validate_address(const void* data, std::size_t bytes, std::size_t alignment) {
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    if (!data || address % alignment ||
        address > std::numeric_limits<std::uintptr_t>::max() - bytes) {
        throw std::invalid_argument("canonical projection requires valid aligned operand spans");
    }
}

// Validates a projection's operands and returns its packed row size in bytes.
std::size_t validate_projection(QType format, std::span<const std::byte> packed_rows_nk,
                                std::span<const std::uint16_t> input_tk,
                                std::span<float> output_tn, std::size_t rows_n,
                                std::size_t columns_k, std::size_t tokens_t, unsigned workers) {
    if (format != QType::GGUF_IQ1_M && format != QType::GGUF_IQ2_XXS &&
        format != QType::GGUF_IQ2_XS) {
        throw std::invalid_argument("canonical projection requires IQ1_M, IQ2_XXS or IQ2_XS");
    }
    if (!rows_n || !columns_k || columns_k % 256 || !tokens_t || !workers ||
        workers > canonical_projection_max_workers) {
        throw std::invalid_argument(
            "canonical projection requires N,T>0, K divisible by 256 and workers in 1..11");
    }
    const auto row_bytes    = checked_product(columns_k / 256, gguf_block_shape(format).bytes);
    const auto weight_bytes = checked_product(rows_n, row_bytes);
    const auto input_count  = checked_product(columns_k, tokens_t);
    const auto output_count = checked_product(rows_n, tokens_t);
    const auto input_bytes  = checked_product(input_count, sizeof(std::uint16_t));
    const auto output_bytes = checked_product(output_count, sizeof(float));
    if (packed_rows_nk.size() != weight_bytes || input_tk.size() != input_count ||
        output_tn.size() != output_count) {
        throw std::invalid_argument(
            "canonical projection requires exact packed [N,K], BF16 [K,T], FP32 [N,T] spans");
    }
    validate_address(packed_rows_nk.data(), weight_bytes, 1);
    validate_address(input_tk.data(), input_bytes, alignof(std::uint16_t));
    validate_address(output_tn.data(), output_bytes, alignof(float));
    if (overlaps(packed_rows_nk.data(), weight_bytes, input_tk.data(), input_bytes) ||
        overlaps(packed_rows_nk.data(), weight_bytes, output_tn.data(), output_bytes) ||
        overlaps(input_tk.data(), input_bytes, output_tn.data(), output_bytes)) {
        throw std::invalid_argument("canonical projection operand spans must be disjoint");
    }
    return row_bytes;
}

struct FusedProjectionRound {
    detail::FusedMatrixView matrix;
    const float* input;
    float* output;
    std::size_t rows;
    std::size_t tokens;
    std::size_t rows_per_item;
    std::size_t prefetch_rows;
};

void fused_projection_item(const void* context, std::size_t item) noexcept {
    const auto& round = *static_cast<const FusedProjectionRound*>(context);
    const auto first  = item * round.rows_per_item;
    const auto last   = std::min(round.rows, first + round.rows_per_item);
    detail::fused_projection_rows_avx2(round.matrix, round.input, round.tokens, first, last,
                                       round.output, round.rows, 0, round.prefetch_rows);
}

} // namespace

bool canonical_projection_avx2_available() noexcept {
    static const bool available = detect_avx2(false);
    return available;
}

bool canonical_fused_avx2_available() noexcept {
    static const bool available = detect_avx2(true);
    return available;
}

void canonical_projection_fused_avx2(QType format, std::span<const std::byte> packed_rows_nk,
                                     std::span<const std::uint16_t> input_tk,
                                     std::span<float> output_tn, std::size_t rows_n,
                                     std::size_t columns_k, std::size_t tokens_t,
                                     unsigned workers) {
    const auto row_bytes = validate_projection(format, packed_rows_nk, input_tk, output_tn, rows_n,
                                               columns_k, tokens_t, workers);
    if (!canonical_fused_avx2_available()) {
        throw std::runtime_error(
            "fused canonical projection requires AVX2, FMA, BMI2 and OS YMM state");
    }
    const auto options = canonical_team_options();
    thread_local std::vector<float> widened;
    widened.resize(input_tk.size());
    detail::widen_bf16_avx2(input_tk.data(), input_tk.size(), widened.data());
    const FusedProjectionRound round{{format, packed_rows_nk.data(), columns_k, row_bytes},
                                     widened.data(),
                                     output_tn.data(),
                                     rows_n,
                                     tokens_t,
                                     options.down_rows,
                                     options.prefetch_rows};
    const auto items = rows_n / round.rows_per_item + (rows_n % round.rows_per_item != 0);
    const detail::TeamPhase phase{items, fused_projection_item, &round};
    const detail::CanonicalFloatEnvironment environment;
    detail::team_run(static_cast<unsigned>(std::min<std::size_t>(workers, items)), {&phase, 1});
}

void canonical_projection_avx2(QType format, std::span<const std::byte> packed_rows_nk,
                               std::span<const std::uint16_t> input_tk, std::span<float> output_tn,
                               std::size_t rows_n, std::size_t columns_k, std::size_t tokens_t,
                               unsigned workers, bool fast_blocks) {
    const auto row_bytes = validate_projection(format, packed_rows_nk, input_tk, output_tn, rows_n,
                                               columns_k, tokens_t, workers);
    if (!canonical_projection_avx2_available()) {
        throw std::runtime_error("canonical projection requires AVX2 and OS YMM state support");
    }

    const auto tiles          = rows_n / tile_rows + (rows_n % tile_rows != 0);
    const auto active_workers = static_cast<unsigned>(std::min<std::size_t>(workers, tiles));
    std::array<std::exception_ptr, canonical_projection_max_workers> failures{};
    const auto run = [&](unsigned worker) {
        try {
            const detail::CanonicalFloatEnvironment environment;
            for (std::size_t tile = worker; tile < tiles; tile += active_workers) {
                const auto first = tile * tile_rows;
                detail::canonical_projection_tile_avx2_unchecked(
                    format, packed_rows_nk.data() + first * row_bytes, input_tk.data(),
                    output_tn.data() + first, std::min(tile_rows, rows_n - first), columns_k,
                    tokens_t, rows_n, fast_blocks);
            }
        } catch (...) { failures[worker] = std::current_exception(); }
    };
    if (active_workers == 1) {
        run(0);
    } else {
        worker_pool().execute(active_workers, run);
    }
    for (const auto& failure : failures) {
        if (failure) { std::rethrow_exception(failure); }
    }
}

} // namespace infernix::models::deepseek_v41::cpu
