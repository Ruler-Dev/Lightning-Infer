#include "models/mistral5/cpu/expert.h"

#include "ggml_x86_iq_kernels.h"
#include "models/deepseek_v41/cpu/canonical_team.h"
#include "models/deepseek_v41/cpu/ggml_expert.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>

namespace infernix::models::mistral5::cpu {
namespace {

namespace team = infernix::models::deepseek_v41::cpu::detail;

constexpr std::size_t kUpRows = 32, kDownRows = 32, kQ8K = INFERNIX_GGML_Q8_K_BLOCK_BYTES;

bool uses_q8(QType format) { return format == QType::GGUF_IQ2_XXS || format == QType::GGUF_Q2_K; }

struct Round {
    std::span<const ExpertView> experts;
    std::size_t latent, width;
    float clamp;
    const float* x;
    const std::byte* q_latent; // [latent / 256] blocks
    std::byte* q_hidden;       // [experts][width / 256] blocks
    float* hidden;             // [experts][width]
    float* out;                // [experts][latent]
    std::size_t up_items, down_items;
};

void up_item(const void* context, std::size_t item) noexcept {
    const Round& r      = *static_cast<const Round*>(context);
    const std::size_t e = item / r.up_items, first = item % r.up_items * kUpRows;
    const std::size_t last = std::min(first + kUpRows, r.width);
    const ExpertView& expert = r.experts[e];
    float* target = r.hidden + e * r.width + first;
    detail::rows(expert.up_format, expert.up, r.latent, r.x, r.q_latent, first, last, target);
    detail::sqrelu(target, last - first, r.clamp);
}

void quantize_item(const void* context, std::size_t item) noexcept {
    const Round& r           = *static_cast<const Round*>(context);
    const std::size_t blocks = r.width / 256, row = item / blocks, block = item % blocks;
    if (!uses_q8(r.experts[row].down_format)) { return; }
    infernix_ggml_quantize_row_q8_K(r.hidden + row * r.width + block * 256,
                                    r.q_hidden + (row * blocks + block) * kQ8K, 256);
}

void down_item(const void* context, std::size_t item) noexcept {
    const Round& r      = *static_cast<const Round*>(context);
    const std::size_t e = item / r.down_items, first = item % r.down_items * kDownRows;
    const std::size_t last = std::min(first + kDownRows, r.latent);
    const ExpertView& expert = r.experts[e];
    detail::rows(expert.down_format, expert.down, r.width, r.hidden + e * r.width,
                 r.q_hidden + e * (r.width / 256) * kQ8K, first, last, r.out + e * r.latent + first);
}

// Each group contains the indices of at most one route from each token.
// Missing routes use the corresponding span size as their sentinel.
struct PairRound {
    std::array<Round, 2> rows;
    std::vector<std::array<std::size_t, 2>> groups;
};

template<bool Up>
void pair_item(const void* context, std::size_t item) noexcept {
    const auto& pair = *static_cast<const PairRound*>(context);
    const auto stride = Up ? pair.rows[0].up_items : pair.rows[0].down_items;
    const auto& group = pair.groups[item / stride];
    const auto tile = item % stride;
    const auto& a = pair.rows[0];
    const auto& b = pair.rows[1];
    if (group[0] < a.experts.size() && group[1] < b.experts.size()) {
        const auto& left = a.experts[group[0]];
        const auto& right = b.experts[group[1]];
        const auto format = Up ? left.up_format : left.down_format;
        if (format != QType::FP32 && format == (Up ? right.up_format : right.down_format)) {
            const auto* matrix = Up ? left.up : left.down;
            const auto columns = Up ? a.latent : a.width;
            const auto rows = Up ? a.width : a.latent;
            const auto step = Up ? kUpRows : kDownRows;
            const auto first = tile * step, last = std::min(first + step, rows);
            auto* ya = (Up ? a.hidden : a.out) + group[0] * rows;
            auto* yb = (Up ? b.hidden : b.out) + group[1] * rows;
            if (format == QType::NVFP4_MUL) {
                const auto* xa = Up ? a.x : a.hidden + group[0] * columns;
                const auto* xb = Up ? b.x : b.hidden + group[1] * columns;
                detail::nano_rows(matrix, columns, first, last, xa, ya + first, xb, yb + first);
            } else {
                const auto bytes = detail::row_bytes(format, columns);
                const auto qbytes = columns / 256 * kQ8K;
                const auto* qa = Up ? a.q_latent : a.q_hidden + group[0] * qbytes;
                const auto* qb = Up ? b.q_latent : b.q_hidden + group[1] * qbytes;
                const auto dot = format == QType::GGUF_IQ2_XXS ? (detail::iq2_mode()==2 ? infernix_iq2_simd_pair : detail::iq2_mode()==1 ? infernix_iq2_gather_pair : infernix_ggml_vec_dot_iq2_xxs_q8_K_pair)
                                                               : infernix_ggml_vec_dot_q2_K_q8_K_pair;
                for (auto r = first; r < last; ++r) {
                    dot(static_cast<int>(columns), matrix + r * bytes, qa, qb, ya + r, yb + r);
                }
            }
            if constexpr (Up) {
                detail::sqrelu(ya + first, last - first, a.clamp);
                detail::sqrelu(yb + first, last - first, b.clamp);
            }
            return;
        }
    }
    // Disjoint routes and FP32 tiles retain the single-input kernels.
    for (std::size_t t = 0; t < 2; ++t) {
        const auto& round = pair.rows[t];
        if (group[t] == round.experts.size()) { continue; }
        const auto index = group[t] * stride + tile;
        if constexpr (Up) { up_item(&round, index); }
        else { down_item(&round, index); }
    }
}

// Own one complete Q8_K activation block, keeping the eight existing
// 32-row tiles and their arithmetic intact. No inter-core handoff between
// the last ReLU and quantization, one fewer global barrier per layer.
template<bool Pair>
void fused_up(const void* context, std::size_t item) noexcept {
    constexpr auto tiles = 256 / kUpRows;
    for (std::size_t i = item * tiles; i < (item + 1) * tiles; ++i) {
        if constexpr (Pair) { pair_item<true>(context, i); }
        else { up_item(context, i); }
    }
    if constexpr (Pair) {
        const auto& pair = *static_cast<const PairRound*>(context);
        const auto blocks = pair.rows[0].width / 256;
        const auto& group = pair.groups[item / blocks];
        for (std::size_t t = 0; t < 2; ++t) {
            if (group[t] != pair.rows[t].experts.size()) {
                quantize_item(&pair.rows[t], group[t] * blocks + item % blocks);
            }
        }
    } else { quantize_item(context, item); }
}

void pair_quantize(const void* context, std::size_t item) noexcept {
    const auto& pair = *static_cast<const PairRound*>(context);
    const auto split = pair.rows[0].experts.size() * (pair.rows[0].width / 256);
    if (item < split) { quantize_item(&pair.rows[0], item); }
    else { quantize_item(&pair.rows[1], item - split); }
}

} // namespace

int detail::iq2_mode() noexcept {
    static const int enabled = [] {
        const auto* value = std::getenv("INFERNIX_M5_IQ2_GATHER");
        return value && *value == '2' ? 2 : int(value && *value == '1');
    }();
    return enabled;
}

void prepare(unsigned workers) { infernix::models::deepseek_v41::cpu::canonical_cpu_team_prepare(workers); }

bool available() noexcept { return infernix::models::deepseek_v41::cpu::ggml_cpu_available(); }

ExpertLane::ExpertLane(std::size_t latent, std::size_t width, float clamp, std::size_t max_experts)
    : latent_(latent), width_(width), max_experts_(max_experts), clamp_(clamp) {
    if (!latent || !width || !max_experts) {
        throw std::invalid_argument("Mistral 5 CPU experts: empty shape");
    }
}

void ExpertLane::run(std::span<const ExpertView> experts, const float* latent, float* accumulated,
                     unsigned workers) {
    if (experts.empty()) { throw std::invalid_argument("Mistral 5 CPU experts: empty route list"); }
    run_batch(experts, {}, latent, accumulated, workers, 1);
}

namespace {
struct NanoGroup {
    const std::byte *up, *down;
    const float* x[2];
    float* hidden[2];
    float* result[2];
};
struct NanoWork {
    std::array<NanoGroup, 40> groups{};
    float clamp;
};

template<bool Up>
void nano_tile(const void* context, std::size_t item) noexcept {
    const auto& work = *static_cast<const NanoWork*>(context);
    constexpr int cols = Up ? 768 : 4096, rows = Up ? 4096 : 768;
    constexpr int tile = Up ? kUpRows : kDownRows;
    const auto& group = work.groups[item / (rows / tile)];
    const auto first = (item % (rows / tile)) * tile;
    const float* x[] = {Up ? group.x[0] : group.hidden[0], Up ? group.x[1] : group.hidden[1]};
    const auto& y = Up ? group.hidden : group.result;
    detail::nano_rows(Up ? group.up : group.down, cols, first, first + tile, x[0], y[0] + first,
                      x[1], y[1] ? y[1] + first : nullptr);
    if constexpr (Up) {
        detail::sqrelu(y[0] + first, tile, work.clamp);
        if (y[1]) { detail::sqrelu(y[1] + first, tile, work.clamp); }
    }
}
} // namespace

void ExpertLane::run_nano_window(std::span<const std::vector<ExpertView>> routes, const float* latent,
                                 float* accumulated, unsigned workers) {
    if (latent_ != 768 || width_ != 4096 || routes.empty() || routes.size() > 4 || !workers) {
        throw std::invalid_argument("invalid Nano CPU window");
    }
    std::size_t count = 0;
    for (const auto& list : routes) {
        if (list.size() > std::min<std::size_t>(10, max_experts_)) { throw std::invalid_argument("too many Nano experts"); }
        count += list.size();
    }
    hidden_.resize(count * width_);
    out_.resize(count * latent_);
    NanoWork work{};
    work.clamp = clamp_;
    std::size_t groups = 0, index = 0;
    for (const auto& list : routes) {
        for (const auto& e : list) {
            if (!e.up || !e.down || e.up_format != QType::NVFP4_MUL || e.down_format != QType::NVFP4_MUL) {
                throw std::invalid_argument("expected NVFP4 expert");
            }
            std::size_t i = 0;
            while (i < groups && (work.groups[i].x[1] || work.groups[i].up != e.up || work.groups[i].down != e.down)) { ++i; }
            auto& g = work.groups[i];
            const int slot = i < groups;
            if (!slot) { ++groups; g.up = e.up; g.down = e.down; }
            g.x[slot] = latent;
            g.hidden[slot] = hidden_.data() + index * width_;
            g.result[slot] = out_.data() + index * latent_;
            ++index;
        }
        latent += latent_;
    }
    if (groups) {
        const team::TeamPhase phases[] = {{groups * (width_ / kUpRows), nano_tile<true>, &work},
                                           {groups * (latent_ / kDownRows), nano_tile<false>, &work}};
        team::team_run(workers, phases);
    }
    index = 0;
    for (const auto& list : routes) {
        for (std::size_t d = 0; d < latent_; ++d) {
            double sum = 0;
            for (std::size_t e = 0; e < list.size(); ++e) {
                sum += double(list[e].weight) * out_[(index + e) * latent_ + d];
            }
            accumulated[d] = static_cast<float>(sum);
        }
        index += list.size();
        accumulated += latent_;
    }
}

void ExpertLane::run_pair(std::span<const ExpertView> first, std::span<const ExpertView> second,
                          const float* latent, float* accumulated, unsigned workers) {
    run_batch(first, second, latent, accumulated, workers, 2);
}

void ExpertLane::run_batch(std::span<const ExpertView> first, std::span<const ExpertView> second,
                           const float* latent, float* accumulated, unsigned workers, std::size_t tokens) {
    if (first.size() > max_experts_ || second.size() > max_experts_ || !workers) {
        throw std::invalid_argument("Mistral 5 CPU experts: invalid expert count or workers");
    }
    const std::size_t count = first.size() + second.size();
    if (!count) {
        std::fill_n(accumulated, tokens * latent_, 0.0F);
        return;
    }
    const std::array lists{first, second};
    bool any_up = false, any_down = false;
    for (const auto experts : lists) {
        for (const ExpertView& expert : experts) {
            if (!expert_format(expert.up_format) || !expert_format(expert.down_format) || !expert.up || !expert.down) {
                throw std::invalid_argument("Mistral 5 CPU experts: unsupported expert storage");
            }
            if ((expert.up_format == QType::NVFP4_MUL || expert.down_format == QType::NVFP4_MUL) &&
                (latent_ != 768 || width_ != 4096)) {
                throw std::invalid_argument("Mistral 5 CPU experts: invalid Nano shape");
            }
            any_up   = any_up || uses_q8(expert.up_format);
            any_down = any_down || uses_q8(expert.down_format);
        }
    }
    if ((any_up && latent_ % 256) || (any_down && width_ % 256)) {
        throw std::invalid_argument("Mistral 5 CPU experts: block formats need widths in multiples of 256");
    }
    const auto qx = (latent_ / 256) * kQ8K, qh = (width_ / 256) * kQ8K;
    q_latent_.resize(std::max<std::size_t>(1, tokens * qx));
    q_hidden_.resize(std::max<std::size_t>(1, count * qh));
    hidden_.resize(count * width_);
    out_.resize(count * latent_);
    PairRound pair{};
    const auto up = (width_ + kUpRows - 1) / kUpRows, down = (latent_ + kDownRows - 1) / kDownRows;
    for (std::size_t t = 0; t < tokens; ++t) {
        const auto base = t ? first.size() : 0;
        auto& row = pair.rows[t];
        row = {lists[t], latent_, width_, clamp_, latent + t * latent_, q_latent_.data() + t * qx,
               q_hidden_.data() + base * qh, hidden_.data() + base * width_, out_.data() + base * latent_, up, down};
        if (any_up && !lists[t].empty()) {
            infernix_ggml_quantize_row_q8_K(row.x, q_latent_.data() + t * qx, static_cast<std::int64_t>(latent_));
        }
    }
    const bool paired = tokens == 2;
    if (paired) {
        pair.groups.reserve(count);
        for (std::size_t i = 0; i < first.size(); ++i) { pair.groups.push_back({i, second.size()}); }
        for (std::size_t j = 0; j < second.size(); ++j) {
            std::size_t i = 0;
            while (i < first.size() && (pair.groups[i][1] != second.size() ||
                   first[i].up != second[j].up || first[i].down != second[j].down)) { ++i; }
            if (i < first.size()) { pair.groups[i][1] = j; }
            else { pair.groups.push_back({first.size(), j}); }
        }
    }
    std::array<team::TeamPhase, 3> phases{};
    const auto groups = paired ? pair.groups.size() : count;
    const void* context = paired ? static_cast<const void*>(&pair) : &pair.rows[0];
    std::size_t n = 0;
    static const bool fuse = [] {
        const auto* value = std::getenv("INFERNIX_M5_FUSE_UP");
        return value && *value == '1';
    }();
    if (fuse && any_down && groups * (width_ / 256) >= workers * 2) {
        phases[n++] = {groups * (width_ / 256), paired ? fused_up<true> : fused_up<false>, context};
    } else {
        phases[n++] = {groups * up, paired ? pair_item<true> : up_item, context};
        if (any_down) { phases[n++] = {count * (width_ / 256), paired ? pair_quantize : quantize_item, context}; }
    }
    phases[n++] = {groups * down, paired ? pair_item<false> : down_item, context};
    team::team_run(workers, std::span(phases).first(n));
    // Sample one route group per 64 rounds, never in the worker hot loop.
    // Q8_K stores d, 256 signed bytes and 16 partial sums in that order.
    static const bool sample = std::getenv("INFERNIX_M5_Q2_STATS") != nullptr;
    if (sample && any_down && (++sample_round_ % 64 == 0)) {
        for (const auto& row : pair.rows) {
            for (std::size_t e = 0; e < row.experts.size(); ++e) {
                if (row.experts[e].down_format != QType::GGUF_Q2_K) { continue; }
                for (std::size_t b = 0; b < width_ / 256; ++b) {
                    const auto* q = row.q_hidden + (e * (width_ / 256) + b) * kQ8K + sizeof(float);
                    for (std::size_t i = 0; i < 256; i += 16) {
                        const auto zeros = std::count(q+i, q+i+16, std::byte{});
                        nonzero_ += 16 - zeros;
                        zero_groups_ += zeros == 16;
                        ++groups_seen_;
                    }
                }
            }
        }
        if (sample_round_ % 4096 == 0 && groups_seen_) {
            std::fprintf(stderr, "Q2 sampled groups %llu nonzero %.5f zero16 %.5f\n",
                         static_cast<unsigned long long>(groups_seen_),
                         double(nonzero_)/(16*groups_seen_), double(zero_groups_)/groups_seen_);
        }
    }
    for (std::size_t t = 0; t < tokens; ++t) {
        const auto& row = pair.rows[t];
        for (std::size_t d = 0; d < latent_; ++d) {
            double sum = 0;
            for (std::size_t e = 0; e < row.experts.size(); ++e) {
                sum += static_cast<double>(row.experts[e].weight) * row.out[e * latent_ + d];
            }
            accumulated[t * latent_ + d] = static_cast<float>(sum);
        }
    }
}

} // namespace infernix::models::mistral5::cpu
