#include "models/deepseek_v41/dspark_program.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/device_guard.h"
#include "infernix/ops/block_float_round.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/manifold_hyper_connection.h"
#include "infernix/ops/moe_gates.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/rotary_tail.h"
#include "infernix/ops/sparse_mqa.h"
#include "ops/gguf_decode_fast/projection.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace infernix::models::deepseek_v41 {
namespace {

void require(bool valid, const char* message) {
    if (!valid) { throw std::invalid_argument(message); }
}

class HostTransferFence {
public:
    explicit HostTransferFence(cudaStream_t stream)
        : stream_(stream), exceptions_(std::uncaught_exceptions()) {}
    ~HostTransferFence() noexcept {
        if (std::uncaught_exceptions() > exceptions_) {
            (void)cudaStreamSynchronize(stream_);
        }
    }

private:
    cudaStream_t stream_;
    int exceptions_;
};

class ExpertUploadPipeline {
public:
    // cache_bytes > 0: a device cache of whole expert triples (slot_bytes each, least recently
    // used out) filled by a device-to-device copy of each upload after its use, so a routed
    // expert seen in an earlier draft is not uploaded again (INFERNIX_DEEPSEEK_DSPARK_EXPERT_CACHE_MIB).
    ExpertUploadPipeline(const DSparkModel& model, DeviceContext& device,
                         std::uint64_t cache_bytes = 0)
        : device_(device), slot_bytes_(maximum_slot_bytes(model)) {
        for (auto& slot : slots_) { slot = std::make_unique<Slot>(device_, slot_bytes_); }
        CUDA_CHECK(cudaStreamCreateWithFlags(&transfer_stream_, cudaStreamNonBlocking));
        const auto all = std::uint64_t(model.config().num_hidden_layers) * model.config().num_experts;
        const auto entries = std::min<std::uint64_t>(cache_bytes / slot_bytes_, all);
        if (entries) {
            cache_ = DeviceBuffer(static_cast<std::size_t>(entries) * slot_bytes_);
            cache_entries_.resize(static_cast<std::size_t>(entries));
            cache_index_.reserve(static_cast<std::size_t>(entries));
        }
    }

    ~ExpertUploadPipeline() noexcept {
        device_.bind_to_current_thread_noexcept();
        synchronize_noexcept();
        (void)cudaStreamDestroy(transfer_stream_);
    }

    ExpertUploadPipeline(const ExpertUploadPipeline&) = delete;
    ExpertUploadPipeline& operator=(const ExpertUploadPipeline&) = delete;

    void prefetch(std::size_t index, const DSparkExpertWeights& source) {
        auto& slot = *slots_.at(index);
        require(!slot.upload_recorded || slot.consumed_recorded,
                "DSpark: cannot replace an unconsumed expert upload");
        const std::array<const DSparkTensor*, 3> tensors{&source.gate, &source.up, &source.down};
        std::array<std::size_t, 3> offsets{};
        std::array<Weight, 3> weights{};
        std::size_t end = 0;
        for (std::size_t matrix = 0; matrix < tensors.size(); ++matrix) {
            const auto& tensor = *tensors[matrix];
            offsets[matrix] = matrix_offset(end, tensor.stored_bytes.size(), slot_bytes_);
            end = offsets[matrix] + tensor.stored_bytes.size();
            weights[matrix] = tensor.device == device_.device ? tensor.weight :
                relocated(tensor, static_cast<std::byte*>(slot.device.p) + offsets[matrix]);
        }
        if (slot.upload_recorded) { slot.ready.synchronize(); }
        if (slot.consumed_recorded) { slot.consumed.wait(transfer_stream_); }
        const auto copy_begin = std::chrono::steady_clock::now();
        for (std::size_t matrix = 0; matrix < tensors.size(); ++matrix) {
            const auto& tensor = *tensors[matrix];
            if (tensor.device == device_.device) { continue; }
            std::memcpy(static_cast<std::byte*>(slot.host.data()) + offsets[matrix],
                        tensor.stored_bytes.data(), tensor.stored_bytes.size());
            upload_bytes += tensor.stored_bytes.size();
        }
        host_copy_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - copy_begin).count();
        slot.offsets = offsets;
        for (std::size_t matrix = 0; matrix < tensors.size(); ++matrix) {
            const auto& tensor = *tensors[matrix];
            if (tensor.device == device_.device) { continue; }
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(slot.device.p) + offsets[matrix],
                static_cast<const std::byte*>(slot.host.data()) + offsets[matrix],
                tensor.stored_bytes.size(), cudaMemcpyHostToDevice, transfer_stream_));
        }
        slot.ready.record(transfer_stream_);
        slot.weights = weights;
        slot.upload_recorded = true;
        slot.consumed_recorded = false;
    }

    const std::array<Weight, 3>& acquire(std::size_t index) {
        auto& slot = *slots_.at(index);
        require(slot.upload_recorded && !slot.consumed_recorded,
                "DSpark: expert upload is not ready for consumption");
        slot.ready.wait(device_.stream);
        return slot.weights;
    }

    void consumed(std::size_t index) {
        auto& slot = *slots_.at(index);
        slot.consumed.record(device_.stream);
        slot.consumed_recorded = true;
    }

    // Cache protocol of one moe() call: begin_call(), cached() for every routed expert (hits are
    // protected from eviction until the next call), then retain() each miss between its
    // acquire() and consumed(). All cache writes and reads are ordered on the compute stream.
    bool cache_enabled() const noexcept { return !cache_entries_.empty(); }
    void begin_call() noexcept { ++call_; }

    const std::array<Weight, 3>* cached(std::uint64_t key) {
        const auto found = cache_index_.find(key);
        if (found == cache_index_.end()) { ++cache_misses; return nullptr; }
        auto& entry = cache_entries_[found->second];
        entry.used = ++tick_;
        entry.call = call_;
        ++cache_hits;
        return &entry.weights;
    }

    void retain(std::size_t index, std::uint64_t key, const DSparkExpertWeights& source) {
        if (cache_entries_.empty() || cache_index_.count(key)) { return; }
        const std::array<const DSparkTensor*, 3> tensors{&source.gate, &source.up, &source.down};
        if (std::all_of(tensors.begin(), tensors.end(), [&](const DSparkTensor* tensor) {
                return tensor->device == device_.device;
            })) {
            return;
        }
        std::size_t victim = cache_entries_.size();
        for (std::size_t entry = 0; entry < cache_entries_.size(); ++entry) {
            const auto& candidate = cache_entries_[entry];
            if (candidate.call == call_ && candidate.key != empty_key) { continue; }
            if (victim == cache_entries_.size() || candidate.used < cache_entries_[victim].used) {
                victim = entry;
            }
        }
        if (victim == cache_entries_.size()) { return; }
        auto& entry = cache_entries_[victim];
        if (entry.key != empty_key) { cache_index_.erase(entry.key); }
        const auto& slot = *slots_.at(index);
        auto* base = static_cast<std::byte*>(cache_.p) + victim * slot_bytes_;
        for (std::size_t matrix = 0; matrix < tensors.size(); ++matrix) {
            const auto& tensor = *tensors[matrix];
            if (tensor.device == device_.device) {
                entry.weights[matrix] = tensor.weight;
                continue;
            }
            CUDA_CHECK(cudaMemcpyAsync(base + slot.offsets[matrix],
                static_cast<const std::byte*>(slot.device.p) + slot.offsets[matrix],
                tensor.stored_bytes.size(), cudaMemcpyDeviceToDevice, device_.stream));
            entry.weights[matrix] = relocated(tensor, base + slot.offsets[matrix]);
        }
        entry.key = key;
        entry.used = ++tick_;
        entry.call = call_;
        cache_index_[key] = victim;
    }

    std::size_t cache_slots() const noexcept { return cache_entries_.size(); }
    std::uint64_t cache_hits = 0, cache_misses = 0, upload_bytes = 0;
    double host_copy_seconds = 0;

    void synchronize() {
        CUDA_CHECK(cudaStreamSynchronize(transfer_stream_));
        device_.synchronize();
        for (auto& slot : slots_) {
            slot->upload_recorded = false;
            slot->consumed_recorded = false;
        }
    }

    void synchronize_noexcept() const noexcept {
        (void)cudaStreamSynchronize(transfer_stream_);
        (void)cudaStreamSynchronize(device_.stream);
    }

    std::uint64_t host_bytes() const noexcept { return 2ULL * slot_bytes_; }
    std::uint64_t device_bytes() const noexcept { return 2ULL * slot_bytes_ + cache_.bytes; }

private:
    struct Slot {
        PinnedHostBuffer host;
        DeviceBuffer device;
        CudaCompletionEvent ready, consumed;
        std::array<Weight, 3> weights{};
        std::array<std::size_t, 3> offsets{};
        bool upload_recorded = false, consumed_recorded = false;

        Slot(DeviceContext& context, std::size_t bytes)
            : host(bytes), device(bytes), ready(context), consumed(context) {}
    };

    static std::size_t matrix_offset(std::size_t end, std::size_t bytes, std::size_t capacity) {
        require(bytes > 0 && end <= capacity, "DSpark: invalid expert upload geometry");
        const auto padding = (256 - end % 256) % 256;
        require(padding <= capacity - end && bytes <= capacity - end - padding,
                "DSpark: expert upload triple exceeds bounded slot capacity");
        return end + padding;
    }

    static std::size_t maximum_slot_bytes(const DSparkModel& model) {
        static constexpr std::size_t slot_cap = 18ULL << 20;
        std::size_t maximum = 0;
        for (std::uint32_t block = 0; block < model.config().num_hidden_layers; ++block) {
            const auto& weights = model.block(block).moe;
            const std::array<const DSparkExpertBank*, 3> banks{
                &weights.gate_experts, &weights.up_experts, &weights.down_experts};
            std::size_t end = 0;
            for (const auto* bank : banks) {
                require(bank->experts > 0 && bank->experts == model.config().num_experts &&
                            bank->stored_bytes.size() % bank->experts == 0,
                        "DSpark: invalid original expert bank geometry");
                const auto bytes = bank->stored_bytes.size() / bank->experts;
                end = matrix_offset(end, bytes, slot_cap) + bytes;
            }
            maximum = std::max(maximum, end);
        }
        require(maximum > 0, "DSpark: missing expert upload geometry");
        return maximum;
    }

    static Weight relocated(const DSparkTensor& source, void* destination) {
        require(source.weight.qdata != nullptr && source.weight.payload_bytes > 0 &&
                    source.weight.payload_bytes <= source.stored_bytes.size(),
                "DSpark: invalid original expert weight bytes");
        const auto relocate = [&](const void* pointer) -> const void* {
            if (!pointer) { return nullptr; }
            const auto address = reinterpret_cast<std::uintptr_t>(pointer);
            const auto begin = reinterpret_cast<std::uintptr_t>(source.weight.qdata);
            require(address >= begin && address - begin < source.stored_bytes.size(),
                    "DSpark: expert weight plane outside original span");
            return static_cast<const std::byte*>(destination) + (address - begin);
        };
        auto weight = source.weight;
        weight.payload = relocate(weight.payload);
        weight.qdata = relocate(weight.qdata);
        weight.qhigh = relocate(weight.qhigh);
        weight.scales = relocate(weight.scales);
        return weight;
    }

    static constexpr std::uint64_t empty_key = ~std::uint64_t(0);
    struct CacheEntry {
        std::uint64_t key = empty_key, used = 0, call = 0;
        std::array<Weight, 3> weights{};
    };

    DeviceContext& device_;
    std::size_t slot_bytes_;
    std::array<std::unique_ptr<Slot>, 2> slots_;
    cudaStream_t transfer_stream_ = nullptr;
    DeviceBuffer cache_;
    std::vector<CacheEntry> cache_entries_;
    std::unordered_map<std::uint64_t, std::size_t> cache_index_;
    std::uint64_t tick_ = 0, call_ = 0;
};

void finite(std::span<const float> values) {
    require(std::all_of(values.begin(), values.end(), [](float value) {
        return std::isfinite(value);
    }), "DSpark: nonfinite represented operand");
}

std::size_t extent(std::uint32_t hidden, std::uint32_t streams, std::uint32_t tokens) {
    require(hidden > 0 && streams > 0 && streams <= 4,
            "DSpark: invalid hidden/stream dimensions");
    const auto row = std::uint64_t(hidden) * streams;
    require(tokens <= std::numeric_limits<std::size_t>::max() / sizeof(float) / row,
            "DSpark: tensor extent overflow");
    return static_cast<std::size_t>(row * tokens);
}

Weight rows(const Weight& whole, std::uint32_t begin, std::uint32_t count) {
    require(whole.n > 0 && begin <= std::uint32_t(whole.n) && count > 0 &&
                count <= std::uint32_t(whole.n) - begin &&
                whole.payload_bytes % std::uint32_t(whole.n) == 0,
            "DSpark: invalid encoded row view");
    const auto stride = whole.payload_bytes / std::uint32_t(whole.n);
    auto part = whole;
    part.qdata = static_cast<const std::byte*>(whole.qdata) + begin * stride;
    part.payload = part.qdata;
    part.payload_bytes = count * stride;
    part.n = part.shape[0] = part.padded_shape[0] = static_cast<int>(count);
    return part;
}

void project_device(const Tensor& input, const Weight& weight, Tensor& output,
                    cudaStream_t stream) {
    if (weight.qtype == QType::BF16 && input.dtype == DType::BF16) {
        Tensor matrix(const_cast<void*>(weight.qdata), DType::BF16, {weight.k, weight.n});
        const Tensor* parts[] = {&matrix};
        ops::projection_fp32(input, parts, output, stream);
        return;
    }
    // Original GGUF blocks (routed MXFP4 experts, the trunk's vocabulary head): the register
    // kernels decode each stored weight once for T=2..6 and are bitwise the linear_dispatch result
    // of ops::projection_fp32 (same lane association, RN without FMA). A view they do not accept
    // throws before launch and keeps the original route.
    if (is_gguf(weight.qtype) && weight.layout == QuantLayout::GgufBlocks) {
        try {
            const bool done = input.dtype == DType::FP32
                ? ops::detail::try_gguf_projection_fp32_float_input(input, weight, output, stream)
                : input.dtype == DType::BF16 &&
                  ops::detail::try_gguf_projection_fp32(input, weight, output, stream, false);
            if (done) { return; }
        } catch (const std::invalid_argument&) {
        }
    }
    ops::projection_fp32(input, weight, output, stream);
}

std::vector<float> dense_host(const DSparkTensor& tensor) {
    require(tensor.weight.qtype == QType::FP32 || tensor.weight.qtype == QType::BF16,
            "DSpark: expected original dense host tensor");
    const auto width = tensor.weight.qtype == QType::FP32 ? 4U : 2U;
    require(tensor.stored_bytes.size() % width == 0, "DSpark: malformed dense host tensor");
    std::vector<float> result(tensor.stored_bytes.size() / width);
    for (std::size_t index = 0; index < result.size(); ++index) {
        if (width == 4) {
            std::memcpy(&result[index], tensor.stored_bytes.data() + index * 4, 4);
        } else {
            std::uint16_t bits;
            std::memcpy(&bits, tensor.stored_bytes.data() + index * 2, 2);
            result[index] = std::bit_cast<float>(std::uint32_t(bits) << 16);
        }
    }
    return result;
}

}

std::vector<float> dspark_target_means(const std::array<std::span<const float>, 3>& residuals,
                                      std::uint32_t hidden, std::uint32_t streams,
                                      std::uint32_t tokens) {
    const auto count = extent(hidden, streams, tokens);
    for (const auto residual : residuals) {
        require(residual.size() == count, "DSpark: target tap shape mismatch");
        finite(residual);
    }
    std::vector<float> result(std::size_t(tokens) * 3 * hidden);
    for (std::uint32_t token = 0; token < tokens; ++token) {
        for (std::size_t layer = 0; layer < residuals.size(); ++layer) {
            for (std::uint32_t feature = 0; feature < hidden; ++feature) {
                float sum = 0;
                for (std::uint32_t branch = 0; branch < streams; ++branch) {
                    sum += residuals[layer][(std::size_t(token) * streams + branch) * hidden +
                                            feature];
                }
                result[(std::size_t(token) * 3 + layer) * hidden + feature] = sum / streams;
            }
        }
    }
    finite(result);
    return result;
}

std::vector<float> dspark_collapse(std::span<const float> residual,
                                  std::span<const float> coefficients, std::uint32_t hidden,
                                  std::uint32_t streams, std::uint32_t tokens) {
    require(residual.size() == extent(hidden, streams, tokens) &&
                coefficients.size() == std::size_t(tokens) * streams,
            "DSpark: collapse shape mismatch");
    finite(residual);
    finite(coefficients);
    std::vector<float> result(std::size_t(hidden) * tokens);
    for (std::uint32_t token = 0; token < tokens; ++token) {
        for (std::uint32_t feature = 0; feature < hidden; ++feature) {
            float value = 0;
            for (std::uint32_t branch = 0; branch < streams; ++branch) {
                value += coefficients[std::size_t(token) * streams + branch] *
                         residual[(std::size_t(token) * streams + branch) * hidden + feature];
            }
            result[std::size_t(token) * hidden + feature] = value;
        }
    }
    finite(result);
    return result;
}

std::vector<std::uint32_t> dspark_history_positions(std::uint32_t block_position,
                                                  std::uint32_t window) {
    require(window > 0, "DSpark: empty attention window");
    const auto count = std::min(block_position, window);
    std::vector<std::uint32_t> result(count);
    std::iota(result.begin(), result.end(), block_position - count);
    return result;
}

std::uint32_t dspark_seed_history_begin(std::uint32_t begin, std::uint32_t tokens,
                                       std::uint32_t window) {
    require(window > 0 && window < std::numeric_limits<std::uint32_t>::max() &&
                tokens > 0 && tokens <= std::numeric_limits<std::uint32_t>::max() - begin,
            "DSpark: invalid rebase extent/window");
    const auto end = begin + tokens;
    const auto retained = std::min(end, window + 1);
    require(tokens >= retained, "DSpark: rebase requires the full window plus committed anchor");
    return end - retained;
}

std::int32_t dspark_greedy(std::span<const float> logits, std::span<const float> markov_bias) {
    require(!logits.empty() && logits.size() == markov_bias.size() &&
                logits.size() <= std::size_t(std::numeric_limits<std::int32_t>::max()),
            "DSpark: Markov/logit shape mismatch");
    finite(logits);
    finite(markov_bias);
    std::int32_t best = 0;
    float maximum = -std::numeric_limits<float>::infinity();
    for (std::size_t token = 0; token < logits.size(); ++token) {
        const float value = logits[token] + markov_bias[token];
        require(std::isfinite(value), "DSpark: nonfinite biased logit");
        if (value > maximum) {
            maximum = value;
            best = static_cast<std::int32_t>(token);
        }
    }
    return best;
}

float dspark_confidence(std::span<const float> hidden, std::span<const float> previous_embedding,
                        std::span<const float> coefficients) {
    require(!hidden.empty() && !previous_embedding.empty() &&
                coefficients.size() == hidden.size() + previous_embedding.size(),
            "DSpark: confidence shape mismatch");
    finite(hidden);
    finite(previous_embedding);
    finite(coefficients);
    double value = 0;
    for (std::size_t index = 0; index < hidden.size(); ++index) {
        value += double(hidden[index]) * coefficients[index];
    }
    for (std::size_t index = 0; index < previous_embedding.size(); ++index) {
        value += double(previous_embedding[index]) * coefficients[hidden.size() + index];
    }
    const double exponential = std::exp(-std::abs(value));
    return static_cast<float>(value >= 0 ? 1 / (1 + exponential) : exponential / (1 + exponential));
}

struct DSparkProgramState::Impl {
    const DSparkModel* model = nullptr;
    const Model* trunk = nullptr;
    std::uint32_t next = 0, context = 0, history_begin = 0;
    std::vector<std::uint16_t> rings;
};

std::uint32_t DSparkProgramState::position() const noexcept { return impl_ ? impl_->next : 0; }

std::uint32_t DSparkProgramState::earliest_valid_position() const noexcept {
    return impl_ ? impl_->history_begin : 0;
}

std::uint64_t DSparkProgramState::bytes() const noexcept {
    return impl_ ? impl_->rings.size() * sizeof(std::uint16_t) : 0;
}

// Modified for Infernix (DSpark drafter placement): the routed experts resident on another
// device (DSparkModel::expert_device) run there on their own stream and workspace. The expert
// input and routing weights cross once per block; the routed sum crosses back once.
struct DSparkExpertLane {
    int device = -1;
    cudaStream_t stream = nullptr;
    DeviceArena workspace;

    static DeviceArena arena_on(int device_value, std::size_t bytes) {
        const DeviceGuard guard(device_value);
        return DeviceArena(bytes);
    }

    DSparkExpertLane(int device_value, std::size_t bytes)
        : device(device_value), workspace(arena_on(device_value, bytes)) {
        const DeviceGuard guard(device);
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    ~DSparkExpertLane() {
        const DeviceGuard guard(device);
        (void)cudaStreamSynchronize(stream);
        (void)cudaStreamDestroy(stream);
    }
    DSparkExpertLane(const DSparkExpertLane&) = delete;
    DSparkExpertLane& operator=(const DSparkExpertLane&) = delete;
};

struct DSparkProgram::Impl {
    struct Coefficients { Tensor pre, post, comb; };

    const DSparkModel& model;
    const Model& trunk;
    DeviceContext& device;
    const DSparkConfig& config;
    std::uint32_t context, next = 0, history_begin = 0;
    bool poisoned = false;
    DeviceArena workspace, staging;
    DeviceBuffer ring_storage, frequencies;
    std::vector<float> confidence_weights;
    std::unique_ptr<ExpertUploadPipeline> expert_upload_pipeline;
    bool expert_upload_pipeline_enabled = false;
    std::unique_ptr<DSparkExpertLane> lane;
    DeviceBuffer lane_one;
    // INFERNIX_DEEPSEEK_DSPARK_PROFILE: per-phase draft wall time (phase ends synchronize the
    // stream), printed every 32 drafts as deepseek_dspark_profile.
    struct Profile {
        std::uint64_t drafts = 0, experts = 0, routes = 0;
        double total = 0, embed = 0, attention = 0, router = 0, routed = 0, shared = 0,
               head = 0, markov = 0;
    };
    bool profile_enabled = false;
    Profile profile;
    using Clock = std::chrono::steady_clock;
    static double since(Clock::time_point begin) {
        return std::chrono::duration<double>(Clock::now() - begin).count();
    }
    void emit_profile() const;

    Impl(const DSparkModel& model_value, const Model& trunk_value, DeviceContext& device_value,
         std::uint32_t context_value, DSparkProgramOptions options)
        : model(model_value), trunk(trunk_value), device(device_value), config(model.config()),
          context(context_value), workspace(options.workspace_bytes), staging(options.staging_bytes),
          ring_storage(std::size_t(config.num_hidden_layers) * (config.sliding_window + 1) *
                       config.head_dim * 2), frequencies(std::size_t(config.rope_dim / 2) * 4),
          confidence_weights(dense_host(model.confidence())) {
        config.validate();
        require(config.num_hidden_layers == 3 && config.target_layers ==
                    std::vector<std::uint32_t>{37, 38, 39} && config.hc_mult <= 4 &&
                    config.block_size == 5 && config.head_dim <= 512 &&
                    config.num_experts <= 512 && config.experts_per_token <= 8 &&
                    config.sample_from_anchor && config.has_confidence_head,
                "DSpark: expected three drafter blocks and target taps 37,38,39");
        require(context > 0 && context <= config.context_length &&
                    context <= std::uint32_t(std::numeric_limits<int>::max()) -
                    config.block_size && config.hidden_size == trunk.config().hidden_size &&
                    config.vocab_size == trunk.config().vocab_size &&
                    config.hc_mult == trunk.config().hc_mult &&
                    trunk.config().num_hidden_layers >= 40,
                "DSpark: incompatible trunk/context");
        require(!trunk.segments().empty() && trunk.segments().back().device == device.device,
                "DSpark: execute on the trunk head device; head weights are shared");
        require(confidence_weights.size() == config.hidden_size + config.markov_rank,
                "DSpark: malformed confidence head");
        std::vector<float> host(config.rope_dim / 2);
        for (std::size_t pair = 0; pair < host.size(); ++pair) {
            host[pair] = static_cast<float>(1 / std::pow(double(config.rope_theta),
                                                        double(2 * pair) / config.rope_dim));
        }
        frequencies.copy_from_host(host.data(), host.size() * 4);
        ring_storage.fill();
        if (model.expert_device() >= 0 && model.expert_device() != device.device) {
            lane = std::make_unique<DSparkExpertLane>(model.expert_device(), 32ULL << 20);
            const DeviceGuard lane_guard(lane->device);
            lane_one = DeviceBuffer(4);
            const float one = 1;
            lane_one.copy_from_host(&one, 4);
        } else if (options.expert_upload_pipeline) {
            expert_upload_pipeline = std::make_unique<ExpertUploadPipeline>(
                model, device, options.expert_cache_bytes);
            expert_upload_pipeline_enabled = true;
        }
        profile_enabled = options.profile;
    }

    // One routed-expert evaluation on (arena, stream): gate/up projections, clamped SwiGLU scaled
    // by the routing weight, down projection. Same arithmetic as moe()'s evaluate.
    void evaluate_expert(DeviceArena& arena, cudaStream_t on, const Tensor& batch,
                         const Weight& gate, const Weight& up, const Weight& down, float limit,
                         const Tensor* routing, Tensor& result) {
        auto expert_scope = arena.scope();
        const auto count = static_cast<std::int32_t>(batch.ne[1]);
        const auto width = static_cast<std::int32_t>(gate.n);
        auto gate_values = arena.alloc(DType::FP32, {width, count});
        auto up_values = arena.alloc(DType::FP32, {width, count});
        auto gate_up = arena.alloc(DType::FP32, {2 * width, count});
        auto activation = arena.alloc(DType::FP32, {width, count});
        project_device(batch, gate, gate_values, on);
        project_device(batch, up, up_values, on);
        CUDA_CHECK(cudaMemcpy2DAsync(gate_up.data, std::size_t(gate.n) * 8, gate_values.data,
            std::size_t(gate.n) * 4, std::size_t(gate.n) * 4, count, cudaMemcpyDeviceToDevice, on));
        CUDA_CHECK(cudaMemcpy2DAsync(static_cast<float*>(gate_up.data) + gate.n,
            std::size_t(gate.n) * 8, up_values.data, std::size_t(gate.n) * 4,
            std::size_t(gate.n) * 4, count, cudaMemcpyDeviceToDevice, on));
        ops::clamped_swiglu_fp32(gate_up, limit, nullptr, 1, activation, on, routing);
        project_device(activation, down, result, on);
    }

    // Routed experts of `block` on the expert lane; their sum lands in `routed` (main device,
    // FP32 [hidden, tokens], overwritten). `input` and `scales` must be complete (moe() has
    // synchronized the main stream for the routes).
    void routed_on_lane(std::uint32_t block, const Tensor& input,
                        const std::vector<std::int32_t>& host_ids, const Tensor& scales,
                        Tensor& routed) {
        const auto tokens = static_cast<std::uint32_t>(input.ne[1]);
        const auto hidden = config.hidden_size, top = config.experts_per_token;
        const DeviceGuard guard(lane->device);
        auto& arena = lane->workspace;
        arena.reset();
        const auto on = lane->stream;
        auto x = arena.alloc(DType::FP32, {int(hidden), int(tokens)});
        auto weights = arena.alloc(DType::FP32, {int(top), int(tokens)});
        auto sum = arena.alloc(DType::FP32, {int(hidden), int(tokens)});
        CUDA_CHECK(cudaMemcpyPeerAsync(x.data, lane->device, input.data, device.device,
                                       x.bytes(), on));
        CUDA_CHECK(cudaMemcpyPeerAsync(weights.data, lane->device, scales.data, device.device,
                                       weights.bytes(), on));
        CUDA_CHECK(cudaMemsetAsync(sum.data, 0, sum.bytes(), on));
        const Tensor one(lane_one.p, DType::FP32, {1});
        std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> jobs(config.num_experts);
        for (std::uint32_t token = 0; token < tokens; ++token) {
            for (std::uint32_t rank = 0; rank < top; ++rank) {
                const auto id = host_ids[std::size_t(token) * top + rank];
                require(id >= 0 && std::uint32_t(id) < config.num_experts,
                        "DSpark: router returned invalid expert");
                jobs[id].emplace_back(token, rank);
            }
        }
        for (std::uint32_t expert = 0; expert < config.num_experts; ++expert) {
            const auto& routes = jobs[expert];
            if (routes.empty()) { continue; }
            const auto source = model.expert(block, expert);
            require(source.gate.device == lane->device && source.up.device == lane->device &&
                        source.down.device == lane->device,
                    "DSpark: expert lane requires every routed expert resident on its device");
            auto scope = arena.scope();
            const auto count = static_cast<std::uint32_t>(routes.size());
            auto batch = arena.alloc(DType::FP32, {int(hidden), int(count)});
            auto routing = arena.alloc(DType::FP32, {int(count)});
            auto result = arena.alloc(DType::FP32, {int(hidden), int(count)});
            for (std::size_t row = 0; row < routes.size(); ++row) {
                const auto [token, rank] = routes[row];
                CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(batch.data) + row * hidden,
                    static_cast<const float*>(x.data) + std::size_t(token) * hidden,
                    std::size_t(hidden) * 4, cudaMemcpyDeviceToDevice, on));
                CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(routing.data) + row,
                    static_cast<const float*>(weights.data) + std::size_t(token) * top + rank, 4,
                    cudaMemcpyDeviceToDevice, on));
            }
            evaluate_expert(arena, on, batch, source.gate.weight, source.up.weight,
                            source.down.weight, config.swiglu_clamp_exp.at(block), &routing,
                            result);
            for (std::size_t row = 0; row < routes.size(); ++row) {
                auto contribution = result.slice(1, static_cast<int>(row), 1);
                auto target = sum.slice(1, static_cast<int>(routes[row].first), 1);
                ops::manifold_hc_post(contribution, one, one, 1, target, on);
            }
        }
        CUDA_CHECK(cudaMemcpyPeerAsync(routed.data, device.device, sum.data, lane->device,
                                       sum.bytes(), on));
        CUDA_CHECK(cudaStreamSynchronize(on));
    }

    cudaStream_t stream() const { return device.stream; }

    Tensor alloc(DType dtype, std::uint32_t width, std::uint32_t tokens = 1) {
        return workspace.alloc(dtype, {static_cast<int>(width), static_cast<int>(tokens)});
    }

    Tensor ring(std::uint32_t block) const {
        const auto stride = std::size_t(config.sliding_window + 1) * config.head_dim;
        return Tensor(static_cast<std::uint16_t*>(ring_storage.p) + block * stride, DType::BF16,
                      {static_cast<int>(config.head_dim),
                       static_cast<int>(config.sliding_window + 1), 1});
    }

    Weight stage(const DSparkTensor& source) {
        if (source.device == device.device) { return source.weight; }
        require(!source.stored_bytes.empty(), "DSpark: missing original host weight bytes");
        const auto allocation = staging.alloc_bytes(source.stored_bytes.size());
        CUDA_CHECK(cudaMemcpyAsync(allocation.data, source.stored_bytes.data(),
                                    source.stored_bytes.size(), cudaMemcpyHostToDevice, stream()));
        auto weight = source.weight;
        const auto relocate = [&](const void* pointer) -> const void* {
            if (!pointer) { return nullptr; }
            const auto address = reinterpret_cast<std::uintptr_t>(pointer);
            const auto begin = reinterpret_cast<std::uintptr_t>(source.weight.qdata);
            require(address >= begin && address - begin < source.stored_bytes.size(),
                    "DSpark: encoded weight plane outside original host span");
            return static_cast<const std::byte*>(allocation.data) + address - begin;
        };
        weight.payload = allocation.data;
        weight.qdata = allocation.data;
        weight.qhigh = relocate(weight.qhigh);
        weight.scales = relocate(weight.scales);
        return weight;
    }

    void project(const Tensor& input, const DSparkTensor& weight, Tensor& output) {
        auto scope = staging.scope();
        project_device(input, stage(weight), output, stream());
    }

    Tensor vector(const DSparkTensor& source) {
        const auto weight = stage(source);
        require(weight.qtype == QType::FP32, "DSpark: norm/HC operands must remain FP32");
        return Tensor(const_cast<void*>(weight.qdata), DType::FP32,
                      {static_cast<int>(source.stored_bytes.size() / 4)});
    }

    Tensor normalize(const Tensor& input, const DSparkTensor& weight,
                     const Tensor* coefficients = nullptr, std::uint32_t streams = 1) {
        const auto width = static_cast<std::uint32_t>(weight.stored_bytes.size() / 4);
        auto output = alloc(DType::FP32, width, input.ne[1]);
        auto scope = staging.scope();
        ops::manifold_hc_pre_norm_fp32(input, coefficients, vector(weight), streams,
                                       config.rms_norm_eps, output, stream());
        return output;
    }

    Coefficients coefficients(const Tensor& residual, const DSparkHyperConnectionWeights& weight) {
        const auto tokens = static_cast<std::uint32_t>(residual.ne[1]);
        const auto branches = config.hc_mult;
        Coefficients result{alloc(DType::FP32, branches, tokens),
                            alloc(DType::FP32, branches, tokens),
                            alloc(DType::FP32, branches * branches, tokens)};
        auto mixes = alloc(DType::FP32, (2 + branches) * branches, tokens);
        project(residual, weight.fn, mixes);
        auto scope = staging.scope();
        const auto scale = vector(weight.scale), base = vector(weight.base);
        ops::manifold_hc_coefficients(residual, mixes, scale, base, branches, config.rms_norm_eps,
                                      config.hc_eps, config.hc_sinkhorn_iters, result.pre,
                                      result.post, result.comb, stream());
        return result;
    }

    Tensor positions(std::uint32_t begin, std::uint32_t tokens) {
        auto output = alloc(DType::I32, tokens);
        std::vector<std::int32_t> host(tokens);
        std::iota(host.begin(), host.end(), static_cast<std::int32_t>(begin));
        const HostTransferFence transfer_fence(stream());
        CUDA_CHECK(cudaMemcpyAsync(output.data, host.data(), host.size() * 4,
                                    cudaMemcpyHostToDevice, stream()));
        device.synchronize();
        return output;
    }

    void rotate(Tensor& values, const Tensor& at, std::uint32_t heads, bool inverse = false) {
        auto shaped = values.reshape({static_cast<int>(config.head_dim), static_cast<int>(heads),
                                      values.ne[1]});
        const Tensor frequency(frequencies.p, DType::FP32, {static_cast<int>(config.rope_dim / 2)});
        ops::rotary_tail_fp32(shaped, at, frequency, config.rope_dim, inverse, shaped, stream());
    }

    Tensor kv(const Tensor& input, const DSparkAttentionWeights& weights, const Tensor& at) {
        auto raw = alloc(DType::FP32, config.head_dim, input.ne[1]);
        project(input, weights.kv, raw);
        auto normalized = normalize(raw, weights.kv_norm);
        rotate(normalized, at, 1);
        auto output = alloc(DType::BF16, config.head_dim, input.ne[1]);
        ops::block_float_round_fp32(normalized, ops::BlockFloatRounding::E4M3_E8M0, output, stream());
        return output;
    }

    std::vector<float> download(const Tensor& source) const {
        require(source.dtype == DType::FP32 && source.is_contiguous(),
                "DSpark: expected contiguous FP32 readback");
        std::vector<float> result(source.numel());
        const HostTransferFence transfer_fence(stream());
        CUDA_CHECK(cudaMemcpyAsync(result.data(), source.data, source.bytes(),
                                    cudaMemcpyDeviceToHost, stream()));
        device.synchronize();
        return result;
    }

    void seed(std::uint32_t begin, std::span<const float> means, std::uint32_t tokens,
              bool rebase = false);
    void attention(std::uint32_t block, const Tensor& input, const Tensor& at,
                   std::uint32_t block_position, Tensor& output);
    void moe(std::uint32_t block, const Tensor& input, Tensor& output);
    Tensor embeddings(std::int32_t anchor);
    DSparkDraft draft(std::int32_t anchor, std::uint32_t maximum, bool anchor_seeded = true);
};

void DSparkProgram::Impl::seed(std::uint32_t begin, std::span<const float> means,
                               std::uint32_t tokens, bool rebase) {
    require((rebase || (!poisoned && begin == next)) && begin <= context &&
                tokens <= context - begin &&
                means.size() == std::size_t(tokens) * 3 * config.hidden_size,
            "DSpark: seed must append consecutive committed target taps");
    finite(means);
    const auto end = begin + tokens;
    const auto first_valid = rebase ? dspark_seed_history_begin(begin, tokens, config.sliding_window)
                                   : std::max(history_begin, end - std::min(end, config.sliding_window + 1));
    if (tokens == 0) { return; }
    if (rebase && expert_upload_pipeline) { expert_upload_pipeline->synchronize(); }
    const HostTransferFence transfer_fence(stream());
    poisoned = true;
    if (rebase) {
        CUDA_CHECK(cudaMemsetAsync(ring_storage.p, 0, ring_storage.bytes, stream()));
    }
    const auto keep = std::min(tokens, config.sliding_window + 1);
    for (std::uint32_t first = tokens - keep; first < tokens;) {
        workspace.reset();
        staging.reset();
        const auto count = std::min(32U, tokens - first);
        const auto at = positions(begin + first, count);
        auto input = alloc(DType::FP32, 3 * config.hidden_size, count);
        CUDA_CHECK(cudaMemcpyAsync(input.data,
                    means.data() + std::size_t(first) * 3 * config.hidden_size, input.bytes(),
                    cudaMemcpyHostToDevice, stream()));
        auto projected = alloc(DType::FP32, config.hidden_size, count);
        project(input, model.main_proj(), projected);
        const auto main = normalize(projected, model.main_norm());
        for (std::uint32_t block = 0; block < config.num_hidden_layers; ++block) {
            auto scope = workspace.scope();
            const auto values = kv(main, model.block(block).attention, at);
            const auto bank = ring(block);
            for (std::uint32_t row = 0; row < count; ++row) {
                const auto slot = (begin + first + row) % (config.sliding_window + 1);
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::uint16_t*>(bank.data) + std::size_t(slot) * config.head_dim,
                    static_cast<std::uint16_t*>(values.data) + std::size_t(row) * config.head_dim,
                    std::size_t(config.head_dim) * 2, cudaMemcpyDeviceToDevice, stream()));
            }
        }
        device.synchronize();
        first += count;
    }
    next = end;
    history_begin = first_valid;
    poisoned = false;
}

void DSparkProgram::Impl::attention(std::uint32_t block, const Tensor& input, const Tensor& at,
                                   std::uint32_t block_position, Tensor& output) {
    auto scope = workspace.scope();
    const auto& weights = model.block(block).attention;
    const auto tokens = static_cast<std::uint32_t>(input.ne[1]);
    auto query_raw = alloc(DType::FP32, config.q_lora_rank, tokens);
    project(input, weights.query_a, query_raw);
    const auto query_low = normalize(query_raw, weights.query_norm);
    auto query_full = alloc(DType::FP32, config.num_attention_heads * config.head_dim, tokens);
    project(query_low, weights.query_b, query_full);
    auto query = query_full;
    rotate(query, at, config.num_attention_heads);
    const auto current = kv(input, weights, at);
    const auto history = dspark_history_positions(block_position, config.sliding_window);
    const auto total = static_cast<std::uint32_t>(history.size()) + tokens;
    auto joined = alloc(DType::BF16, config.head_dim, total);
    const auto bank = ring(block);
    for (std::size_t row = 0; row < history.size(); ++row) {
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::uint16_t*>(joined.data) + row * config.head_dim,
            static_cast<std::uint16_t*>(bank.data) +
                std::size_t(history[row] % (config.sliding_window + 1)) * config.head_dim,
            std::size_t(config.head_dim) * 2, cudaMemcpyDeviceToDevice, stream()));
    }
    CUDA_CHECK(cudaMemcpyAsync(
        static_cast<std::uint16_t*>(joined.data) + history.size() * config.head_dim,
        current.data, current.bytes(), cudaMemcpyDeviceToDevice, stream()));
    auto selected = alloc(DType::I32, total - 1, tokens);
    std::vector<std::int32_t> host_selected(std::size_t(total - 1) * tokens);
    const HostTransferFence selected_transfer_fence(stream());
    for (std::uint32_t token = 0; token < tokens; ++token) {
        std::iota(host_selected.begin() + std::size_t(token) * (total - 1),
                  host_selected.begin() + std::size_t(token + 1) * (total - 1), 1);
    }
    CUDA_CHECK(cudaMemcpyAsync(selected.data, host_selected.data(), selected.bytes(),
                                cudaMemcpyHostToDevice, stream()));
    auto zero = alloc(DType::I32, tokens);
    CUDA_CHECK(cudaMemsetAsync(zero.data, 0, zero.bytes(), stream()));
    auto attended = alloc(DType::FP32, config.num_attention_heads * config.head_dim, tokens);
    const auto shaped_query = query.reshape({static_cast<int>(config.head_dim),
        static_cast<int>(config.num_attention_heads), static_cast<int>(tokens)});
    auto shaped_output = attended.reshape({static_cast<int>(config.head_dim),
        static_cast<int>(config.num_attention_heads), static_cast<int>(tokens)});
    const Tensor first(joined.data, DType::BF16, {static_cast<int>(config.head_dim), 1, 1});
    const auto compressed = joined.reshape({static_cast<int>(config.head_dim),
                                            static_cast<int>(total), 1});
    {
        auto weight_scope = staging.scope();
        ops::sparse_mqa_fp32(shaped_query, first, zero, zero, vector(weights.sinks), 1,
                        &compressed, &selected, 1 / std::sqrt(float(config.head_dim)),
                        shaped_output, stream());
    }
    rotate(attended, at, config.num_attention_heads, true);
    ops::block_float_round_fp32(attended, ops::BlockFloatRounding::E4M3_E8M0, attended, stream());
    const auto group_width = config.num_attention_heads * config.head_dim / config.o_groups;
    auto grouped = alloc(DType::FP32, group_width, tokens);
    auto projected = alloc(DType::FP32, config.o_lora_rank, tokens);
    auto latent = alloc(DType::FP32, config.o_groups * config.o_lora_rank, tokens);
    {
        auto weight_scope = staging.scope();
        const auto whole = stage(weights.output_a);
        for (std::uint32_t group = 0; group < config.o_groups; ++group) {
            CUDA_CHECK(cudaMemcpy2DAsync(grouped.data, std::size_t(group_width) * 4,
                static_cast<float*>(attended.data) + std::size_t(group) * group_width,
                std::size_t(config.num_attention_heads) * config.head_dim * 4,
                std::size_t(group_width) * 4, tokens, cudaMemcpyDeviceToDevice, stream()));
            project_device(grouped, rows(whole, group * config.o_lora_rank, config.o_lora_rank),
                            projected, stream());
            CUDA_CHECK(cudaMemcpy2DAsync(
                static_cast<float*>(latent.data) + std::size_t(group) * config.o_lora_rank,
                std::size_t(config.o_groups) * config.o_lora_rank * 4, projected.data,
                std::size_t(config.o_lora_rank) * 4, std::size_t(config.o_lora_rank) * 4,
                tokens, cudaMemcpyDeviceToDevice, stream()));
        }
    }
    project(latent, weights.output_b, output);
    device.synchronize();
}

void DSparkProgram::Impl::moe(std::uint32_t block, const Tensor& input, Tensor& output) {
    auto scope = workspace.scope();
    const auto& weights = model.block(block).moe;
    const auto tokens = static_cast<std::uint32_t>(input.ne[1]);
    auto logits = alloc(DType::FP32, config.num_experts, tokens);
    auto ids = alloc(DType::I32, config.experts_per_token, tokens);
    auto scales = alloc(DType::FP32, config.experts_per_token, tokens);
    const auto router_begin = Clock::now();
    project(input, weights.router, logits);
    {
        auto weight_scope = staging.scope();
        ops::sqrt_softplus_topk(logits, vector(weights.router_bias), config.experts_per_token,
                                config.routed_scaling_factor, ids, scales, stream());
    }
    std::vector<std::int32_t> host_ids(ids.numel());
    const HostTransferFence ids_transfer_fence(stream());
    CUDA_CHECK(cudaMemcpyAsync(host_ids.data(), ids.data, ids.bytes(),
                                cudaMemcpyDeviceToHost, stream()));
    auto one = alloc(DType::FP32, 1);
    const float host_one = 1;
    const HostTransferFence one_transfer_fence(stream());
    CUDA_CHECK(cudaMemcpyAsync(one.data, &host_one, 4, cudaMemcpyHostToDevice, stream()));
    device.synchronize();
    if (profile_enabled) {
        profile.router += since(router_begin);
        profile.routes += host_ids.size();
        std::vector<std::int32_t> distinct(host_ids);
        std::sort(distinct.begin(), distinct.end());
        profile.experts += std::size_t(
            std::unique(distinct.begin(), distinct.end()) - distinct.begin());
    }
    const auto routed_begin = Clock::now();
    const auto evaluate = [&](const Tensor& batch, const Weight& gate, const Weight& up,
                              const Weight& down, float limit, const Tensor* routing,
                              Tensor& result) {
        auto expert_scope = workspace.scope();
        const auto count = static_cast<std::uint32_t>(batch.ne[1]);
        auto gate_values = alloc(DType::FP32, gate.n, count);
        auto up_values = alloc(DType::FP32, gate.n, count);
        auto gate_up = alloc(DType::FP32, 2 * gate.n, count);
        auto activation = alloc(DType::FP32, gate.n, count);
        project_device(batch, gate, gate_values, stream());
        project_device(batch, up, up_values, stream());
        CUDA_CHECK(cudaMemcpy2DAsync(gate_up.data, std::size_t(gate.n) * 8, gate_values.data,
            std::size_t(gate.n) * 4, std::size_t(gate.n) * 4, count,
            cudaMemcpyDeviceToDevice, stream()));
        CUDA_CHECK(cudaMemcpy2DAsync(static_cast<float*>(gate_up.data) + gate.n,
            std::size_t(gate.n) * 8, up_values.data, std::size_t(gate.n) * 4,
            std::size_t(gate.n) * 4, count, cudaMemcpyDeviceToDevice, stream()));
        ops::clamped_swiglu_fp32(gate_up, limit, nullptr, 1, activation, stream(), routing);
        project_device(activation, down, result, stream());
    };
    CUDA_CHECK(cudaMemsetAsync(output.data, 0, output.bytes(), stream()));
    if (lane) {
        // The shared expert runs on this device while the lane computes the routed sum.
        auto weight_scope = staging.scope();
        const auto gate = stage(weights.shared_gate), up = stage(weights.shared_up),
                   down = stage(weights.shared_down);
        evaluate(input, gate, up, down, config.swiglu_clamp_shexp.at(block), nullptr, output);
        device.flush();
        auto routed = alloc(DType::FP32, config.hidden_size, tokens);
        routed_on_lane(block, input, host_ids, scales, routed);
        for (std::uint32_t token = 0; token < tokens; ++token) {
            auto contribution = routed.slice(1, static_cast<int>(token), 1);
            auto target = output.slice(1, static_cast<int>(token), 1);
            ops::manifold_hc_post(contribution, one, one, 1, target, stream());
        }
        if (profile_enabled) {
            device.synchronize();
            profile.routed += since(routed_begin);
        }
        return;
    }
    if (expert_upload_pipeline_enabled) {
        struct ExpertJob {
            std::uint32_t expert;
            std::vector<std::pair<std::uint32_t, std::uint32_t>> routes;
        };
        std::vector<ExpertJob> expert_jobs;
        for (std::uint32_t expert = 0; expert < config.num_experts; ++expert) {
            ExpertJob job{expert, {}};
            for (std::uint32_t token = 0; token < tokens; ++token) {
                for (std::uint32_t rank = 0; rank < config.experts_per_token; ++rank) {
                    const auto id = host_ids[std::size_t(token) * config.experts_per_token + rank];
                    require(id >= 0 && std::uint32_t(id) < config.num_experts,
                            "DSpark: router returned invalid expert");
                    if (std::uint32_t(id) == expert) { job.routes.emplace_back(token, rank); }
                }
            }
            if (!job.routes.empty()) { expert_jobs.push_back(std::move(job)); }
        }
        // Resident (cached) experts skip the upload; misses keep the double-buffered pipeline.
        // Experts are still evaluated in ascending id order, so the output sums are unchanged.
        auto& pipeline = *expert_upload_pipeline;
        const auto key = [&](std::uint32_t expert) {
            return (std::uint64_t(block) << 32) | expert;
        };
        std::vector<const std::array<Weight, 3>*> resident(expert_jobs.size(), nullptr);
        std::vector<std::size_t> misses;
        pipeline.begin_call();
        for (std::size_t index = 0; index < expert_jobs.size(); ++index) {
            if (pipeline.cache_enabled()) {
                resident[index] = pipeline.cached(key(expert_jobs[index].expert));
            }
            if (!resident[index]) { misses.push_back(index); }
        }
        if (!misses.empty()) {
            pipeline.prefetch(0, model.expert(block, expert_jobs[misses.front()].expert));
        }
        std::size_t miss = 0;
        for (std::size_t index = 0; index < expert_jobs.size(); ++index) {
            const bool upload = resident[index] == nullptr;
            const auto slot = miss % 2;
            const auto& weights = upload ? pipeline.acquire(slot) : *resident[index];
            const auto& jobs = expert_jobs[index].routes;
            auto expert_scope = workspace.scope();
            const auto count = static_cast<std::uint32_t>(jobs.size());
            auto batch = alloc(DType::FP32, config.hidden_size, count);
            auto routing = alloc(DType::FP32, count);
            auto result = alloc(DType::FP32, config.hidden_size, count);
            for (std::size_t row = 0; row < jobs.size(); ++row) {
                const auto [token, rank] = jobs[row];
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<float*>(batch.data) + row * config.hidden_size,
                    static_cast<const float*>(input.data) + std::size_t(token) * config.hidden_size,
                    std::size_t(config.hidden_size) * 4, cudaMemcpyDeviceToDevice, stream()));
                CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(routing.data) + row,
                    static_cast<const float*>(scales.data) +
                        std::size_t(token) * config.experts_per_token + rank,
                    4, cudaMemcpyDeviceToDevice, stream()));
            }
            evaluate(batch, weights[0], weights[1], weights[2],
                     config.swiglu_clamp_exp.at(block), &routing, result);
            for (std::size_t row = 0; row < jobs.size(); ++row) {
                auto routed = result.slice(1, static_cast<int>(row), 1);
                auto target = output.slice(1, static_cast<int>(jobs[row].first), 1);
                ops::manifold_hc_post(routed, one, one, 1, target, stream());
            }
            if (!upload) { continue; }
            if (pipeline.cache_enabled()) {
                pipeline.retain(slot, key(expert_jobs[index].expert),
                                model.expert(block, expert_jobs[index].expert));
            }
            pipeline.consumed(slot);
            ++miss;
            if (miss < misses.size()) {
                device.flush();
                pipeline.prefetch(miss % 2, model.expert(block, expert_jobs[misses[miss]].expert));
            }
        }
    } else {
        for (std::uint32_t expert = 0; expert < config.num_experts; ++expert) {
            std::vector<std::pair<std::uint32_t, std::uint32_t>> jobs;
            for (std::uint32_t token = 0; token < tokens; ++token) {
                for (std::uint32_t rank = 0; rank < config.experts_per_token; ++rank) {
                    const auto id = host_ids[std::size_t(token) * config.experts_per_token + rank];
                    require(id >= 0 && std::uint32_t(id) < config.num_experts,
                            "DSpark: router returned invalid expert");
                    if (std::uint32_t(id) == expert) { jobs.emplace_back(token, rank); }
                }
            }
            if (jobs.empty()) { continue; }
            auto expert_scope = workspace.scope();
            auto weight_scope = staging.scope();
            const auto source = model.expert(block, expert);
            const auto gate = stage(source.gate), up = stage(source.up), down = stage(source.down);
            const auto count = static_cast<std::uint32_t>(jobs.size());
            auto batch = alloc(DType::FP32, config.hidden_size, count);
            auto routing = alloc(DType::FP32, count);
            auto result = alloc(DType::FP32, config.hidden_size, count);
            for (std::size_t row = 0; row < jobs.size(); ++row) {
                const auto [token, rank] = jobs[row];
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<float*>(batch.data) + row * config.hidden_size,
                    static_cast<const float*>(input.data) + std::size_t(token) * config.hidden_size,
                    std::size_t(config.hidden_size) * 4, cudaMemcpyDeviceToDevice, stream()));
                CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(routing.data) + row,
                    static_cast<const float*>(scales.data) +
                        std::size_t(token) * config.experts_per_token + rank,
                    4, cudaMemcpyDeviceToDevice, stream()));
            }
            evaluate(batch, gate, up, down, config.swiglu_clamp_exp.at(block), &routing, result);
            for (std::size_t row = 0; row < jobs.size(); ++row) {
                auto routed = result.slice(1, static_cast<int>(row), 1);
                auto target = output.slice(1, static_cast<int>(jobs[row].first), 1);
                ops::manifold_hc_post(routed, one, one, 1, target, stream());
            }
        }
    }
    Clock::time_point shared_begin;
    if (profile_enabled) {
        device.synchronize();
        profile.routed += since(routed_begin);
        shared_begin = Clock::now();
    }
    {
        auto weight_scope = staging.scope();
        const auto gate = stage(weights.shared_gate), up = stage(weights.shared_up),
                   down = stage(weights.shared_down);
        auto result = alloc(DType::FP32, config.hidden_size, tokens);
        evaluate(input, gate, up, down, config.swiglu_clamp_shexp.at(block), nullptr, result);
        auto post = alloc(DType::FP32, 1, tokens);
        for (std::uint32_t token = 0; token < tokens; ++token) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(post.data) + token, one.data, 4,
                                        cudaMemcpyDeviceToDevice, stream()));
        }
        ops::manifold_hc_post(result, post, post, 1, output, stream());
    }
    if (profile_enabled) {
        device.synchronize();
        profile.shared += since(shared_begin);
    }
}

void DSparkProgram::Impl::emit_profile() const {
    const auto drafts = double(profile.drafts);
    const auto ms = [&](double seconds) { return seconds * 1e3 / drafts; };
    const auto* pipeline = expert_upload_pipeline.get();
    const auto per = [&](double value) { return value / drafts; };
    std::fprintf(stderr,
                 "deepseek_dspark_profile drafts=%llu ms_per_draft total=%.2f embed=%.2f "
                 "attention=%.2f router=%.2f routed=%.2f shared=%.2f head=%.2f markov=%.2f "
                 "other=%.2f experts_per_draft=%.1f routes_per_draft=%.1f cache_slots=%zu "
                 "cache_hits_per_draft=%.1f cache_misses_per_draft=%.1f host_copy_ms=%.2f "
                 "upload_mib_per_draft=%.1f\n",
                 static_cast<unsigned long long>(profile.drafts), ms(profile.total),
                 ms(profile.embed), ms(profile.attention), ms(profile.router), ms(profile.routed),
                 ms(profile.shared), ms(profile.head), ms(profile.markov),
                 ms(profile.total - profile.embed - profile.attention - profile.router -
                    profile.routed - profile.shared - profile.head - profile.markov),
                 per(double(profile.experts)), per(double(profile.routes)),
                 pipeline ? pipeline->cache_slots() : std::size_t(0),
                 pipeline ? per(double(pipeline->cache_hits)) : 0.0,
                 pipeline ? per(double(pipeline->cache_misses)) : 0.0,
                 pipeline ? ms(pipeline->host_copy_seconds) : 0.0,
                 pipeline ? per(double(pipeline->upload_bytes)) / 1048576.0 : 0.0);
}

Tensor DSparkProgram::Impl::embeddings(std::int32_t anchor) {
    const auto& whole = trunk.weight("text/token_embedding");
    require(whole.qtype == QType::BF16 || is_gguf(whole.qtype),
            "DSpark: trunk embedding must retain original BF16/GGUF rows");
    const auto stride = whole.payload_bytes / std::uint32_t(whole.n);
    require(stride > 0 && stride * std::uint32_t(whole.n) == whole.payload_bytes,
            "DSpark: invalid trunk embedding row stride");
    std::vector<std::byte> encoded(std::size_t(config.block_size) * stride);
    const HostTransferFence encoded_transfer_fence(stream());
    {
        const DeviceGuard source(trunk.segments().front().device);
        CUDA_CHECK(cudaMemcpy(encoded.data(),
            static_cast<const std::byte*>(whole.qdata) + std::size_t(anchor) * stride,
            stride, cudaMemcpyDeviceToHost));
        if (config.block_size > 1) {
            CUDA_CHECK(cudaMemcpy(encoded.data() + stride,
                static_cast<const std::byte*>(whole.qdata) + std::size_t(config.noise_token_id) * stride,
                stride, cudaMemcpyDeviceToHost));
            for (std::uint32_t token = 2; token < config.block_size; ++token) {
                std::memcpy(encoded.data() + std::size_t(token) * stride,
                            encoded.data() + stride, stride);
            }
        }
    }
    auto output = alloc(DType::FP32, config.hidden_size, config.block_size);
    if (whole.qtype == QType::BF16) {
        std::vector<float> host(output.numel());
        const HostTransferFence transfer_fence(stream());
        require(stride == std::size_t(config.hidden_size) * 2,
                "DSpark: malformed BF16 embedding row");
        for (std::size_t index = 0; index < host.size(); ++index) {
            std::uint16_t bits;
            std::memcpy(&bits, encoded.data() + index * 2, 2);
            host[index] = std::bit_cast<float>(std::uint32_t(bits) << 16);
        }
        CUDA_CHECK(cudaMemcpyAsync(output.data, host.data(), output.bytes(),
                                    cudaMemcpyHostToDevice, stream()));
        device.synchronize();
    } else {
        auto weight_scope = staging.scope();
        auto table = rows(whole, 0, config.block_size);
        const auto allocation = staging.alloc_bytes(encoded.size());
        CUDA_CHECK(cudaMemcpyAsync(allocation.data, encoded.data(), encoded.size(),
                                    cudaMemcpyHostToDevice, stream()));
        table.payload = table.qdata = allocation.data;
        auto ids = positions(0, config.block_size);
        ops::embedding(ids.reshape({static_cast<int>(config.block_size)}), table, output, stream());
        device.synchronize();
    }
    return output;
}

DSparkDraft DSparkProgram::Impl::draft(std::int32_t anchor, std::uint32_t maximum,
                                       bool anchor_seeded) {
    require(!poisoned && next > 0 && anchor >= 0 && std::uint32_t(anchor) < config.vocab_size,
            "DSpark: draft requires a seeded, committed anchor");
    DSparkDraft result;
    // The anchor's position: its taps are seeded (next - 1) or it is the next target position.
    result.block_position = anchor_seeded ? next - 1 : next;
    if (result.block_position >= context) { return result; }
    const auto after = context - result.block_position; // positions from the anchor on
    maximum = std::min({maximum, config.block_size, after - 1});
    if (maximum == 0 || after < config.block_size) { return result; }
    require(history_begin <= result.block_position -
                std::min(result.block_position, config.sliding_window),
            "DSpark: incomplete historical KV window; seed_rebase with retained target taps");
    workspace.reset();
    staging.reset();
    const auto draft_begin = Clock::now();
    const auto tokens = config.block_size, hidden = config.hidden_size, branches = config.hc_mult;
    const auto at = positions(result.block_position, tokens);
    const auto embedding = embeddings(anchor);
    if (profile_enabled) { profile.embed += since(draft_begin); }
    auto residual = alloc(DType::FP32, branches * hidden, tokens);
    ops::manifold_hc_expand(embedding, branches, residual, stream());
    auto previous = alloc(DType::FP32, branches, tokens);
    std::vector<float> initial(std::size_t(tokens) * branches, 0);
    const HostTransferFence initial_transfer_fence(stream());
    for (std::uint32_t token = 0; token < tokens; ++token) { initial[token * branches] = 1; }
    CUDA_CHECK(cudaMemcpyAsync(previous.data, initial.data(), previous.bytes(),
                                cudaMemcpyHostToDevice, stream()));
    for (std::uint32_t block = 0; block < config.num_hidden_layers; ++block) {
        auto block_scope = workspace.scope();
        const auto& weights = model.block(block);
        const auto attention_begin = Clock::now();
        const auto attention_mix = coefficients(residual, weights.hc_attention);
        const auto attention_input = normalize(residual, weights.attention_norm, &previous, branches);
        auto attention_output = alloc(DType::FP32, hidden, tokens);
        attention(block, attention_input, at, result.block_position, attention_output);
        if (profile_enabled) { profile.attention += since(attention_begin); }
        ops::manifold_hc_post(attention_output, attention_mix.post, attention_mix.comb,
                              branches, residual, stream());
        const auto ffn_mix = coefficients(residual, weights.hc_ffn);
        const auto ffn_input = normalize(residual, weights.ffn_norm, &attention_mix.pre, branches);
        auto ffn_output = alloc(DType::FP32, hidden, tokens);
        moe(block, ffn_input, ffn_output);
        ops::manifold_hc_post(ffn_output, ffn_mix.post, ffn_mix.comb, branches, residual, stream());
        CUDA_CHECK(cudaMemcpyAsync(previous.data, ffn_mix.pre.data, previous.bytes(),
                                    cudaMemcpyDeviceToDevice, stream()));
    }
    const auto head_begin = Clock::now();
    const auto host_hidden = dspark_collapse(download(residual), download(previous), hidden,
                                            branches, tokens);
    const HostTransferFence hidden_transfer_fence(stream());
    auto collapsed = alloc(DType::FP32, hidden, tokens);
    CUDA_CHECK(cudaMemcpyAsync(collapsed.data, host_hidden.data(), collapsed.bytes(),
                                cudaMemcpyHostToDevice, stream()));
    const auto normalized = normalize(collapsed, model.output_norm());
    auto logits = alloc(DType::FP32, config.vocab_size, tokens);
    project_device(normalized, trunk.weight("text/output_head"), logits, stream());
    const auto host_logits = download(logits);
    const auto markov_begin = Clock::now();
    if (profile_enabled) { profile.head += since(head_begin); }
    const auto& embedding_weight = model.markov_first();
    require(embedding_weight.weight.qtype == QType::BF16 &&
                embedding_weight.stored_bytes.size() ==
                    std::size_t(config.vocab_size) * config.markov_rank * 2,
            "DSpark: Markov embeddings must retain original BF16 words");
    auto markov_input = alloc(DType::BF16, config.markov_rank);
    auto markov_bias = alloc(DType::FP32, config.vocab_size);
    auto weight_scope = staging.scope();
    const auto head = stage(model.markov_second());
    std::int32_t previous_token = anchor;
    for (std::uint32_t token = 0; token < maximum; ++token) {
        const auto source = embedding_weight.stored_bytes.subspan(
            std::size_t(previous_token) * config.markov_rank * 2,
            std::size_t(config.markov_rank) * 2);
        CUDA_CHECK(cudaMemcpyAsync(markov_input.data, source.data(), source.size(),
                                    cudaMemcpyHostToDevice, stream()));
        project_device(markov_input, head, markov_bias, stream());
        const auto bias = download(markov_bias);
        const auto prediction = dspark_greedy(
            std::span(host_logits).subspan(std::size_t(token) * config.vocab_size, config.vocab_size),
            bias);
        std::vector<float> previous_embedding(config.markov_rank);
        for (std::size_t index = 0; index < previous_embedding.size(); ++index) {
            std::uint16_t bits;
            std::memcpy(&bits, source.data() + index * 2, 2);
            previous_embedding[index] = std::bit_cast<float>(std::uint32_t(bits) << 16);
        }
        result.tokens.push_back(prediction);
        result.confidence.push_back(dspark_confidence(
            std::span(host_hidden).subspan(std::size_t(token) * hidden, hidden),
            previous_embedding, confidence_weights));
        previous_token = prediction;
    }
    device.synchronize();
    if (profile_enabled) {
        profile.markov += since(markov_begin);
        profile.total += since(draft_begin);
        if (++profile.drafts % 32 == 0) { emit_profile(); }
    }
    return result;
}

DSparkProgram::DSparkProgram(const DSparkModel& model, const Model& trunk, DeviceContext& device,
                             std::uint32_t context, DSparkProgramOptions options) {
    require(options.workspace_bytes > 0 && options.staging_bytes > 0 &&
                options.workspace_bytes <= std::numeric_limits<std::size_t>::max() &&
                options.staging_bytes <= std::numeric_limits<std::size_t>::max(),
            "DSpark: invalid bounded workspace/staging budget");
    const DeviceGuard guard(device.device);
    impl_ = std::make_unique<Impl>(model, trunk, device, context, options);
}

DSparkProgram::~DSparkProgram() {
    if (impl_) {
        impl_->device.bind_to_current_thread_noexcept();
        (void)cudaStreamSynchronize(impl_->stream());
        impl_.reset();
    }
}

void DSparkProgram::seed(std::uint32_t begin, std::span<const float> target_means,
                         std::uint32_t tokens) {
    const DeviceGuard guard(impl_->device.device);
    impl_->seed(begin, target_means, tokens);
}

void DSparkProgram::seed_streams(std::uint32_t begin,
                                 const std::array<std::span<const float>, 3>& target_residuals,
                                 std::uint32_t tokens) {
    const auto means = dspark_target_means(target_residuals, impl_->config.hidden_size,
                                            impl_->config.hc_mult, tokens);
    seed(begin, means, tokens);
}

void DSparkProgram::seed_rebase(std::uint32_t begin, std::span<const float> target_means,
                                std::uint32_t tokens) {
    const DeviceGuard guard(impl_->device.device);
    impl_->seed(begin, target_means, tokens, true);
}

void DSparkProgram::seed_streams_rebase(
    std::uint32_t begin, const std::array<std::span<const float>, 3>& target_residuals,
    std::uint32_t tokens) {
    const auto means = dspark_target_means(target_residuals, impl_->config.hidden_size,
                                          impl_->config.hc_mult, tokens);
    seed_rebase(begin, means, tokens);
}

DSparkDraft DSparkProgram::draft(std::int32_t last_committed_token, std::uint32_t maximum_drafts) {
    return draft(last_committed_token, maximum_drafts, true);
}

DSparkDraft DSparkProgram::draft(std::int32_t last_committed_token, std::uint32_t maximum_drafts,
                                 bool anchor_seeded) {
    const DeviceGuard guard(impl_->device.device);
    try {
        return impl_->draft(last_committed_token, maximum_drafts, anchor_seeded);
    } catch (...) {
        impl_->poisoned = true;
        if (impl_->expert_upload_pipeline) {
            impl_->expert_upload_pipeline->synchronize_noexcept();
        }
        throw;
    }
}

DSparkProgramState DSparkProgram::save_state() const {
    require(!impl_->poisoned, "DSpark: incomplete seed must be reset/restored before snapshot");
    const DeviceGuard guard(impl_->device.device);
    auto state = std::make_shared<DSparkProgramState::Impl>();
    state->model = &impl_->model;
    state->trunk = &impl_->trunk;
    state->next = impl_->next;
    state->history_begin = impl_->history_begin;
    state->context = impl_->context;
    state->rings.resize(impl_->ring_storage.bytes / 2);
    const HostTransferFence transfer_fence(impl_->stream());
    CUDA_CHECK(cudaMemcpyAsync(state->rings.data(), impl_->ring_storage.p, impl_->ring_storage.bytes,
                                cudaMemcpyDeviceToHost, impl_->stream()));
    impl_->device.synchronize();
    return DSparkProgramState(std::move(state));
}

void DSparkProgram::restore_state(const DSparkProgramState& state) {
    require(state.impl_ && state.impl_->model == &impl_->model &&
                state.impl_->trunk == &impl_->trunk && state.impl_->context == impl_->context &&
                state.impl_->next <= impl_->context &&
                state.impl_->history_begin <= state.impl_->next &&
                state.impl_->next - state.impl_->history_begin <= impl_->config.sliding_window + 1 &&
                state.impl_->rings.size() * 2 == impl_->ring_storage.bytes,
            "DSpark: incompatible drafter snapshot");
    const DeviceGuard guard(impl_->device.device);
    if (impl_->expert_upload_pipeline) { impl_->expert_upload_pipeline->synchronize(); }
    const HostTransferFence transfer_fence(impl_->stream());
    impl_->poisoned = true;
    CUDA_CHECK(cudaMemcpyAsync(impl_->ring_storage.p, state.impl_->rings.data(),
                                impl_->ring_storage.bytes, cudaMemcpyHostToDevice, impl_->stream()));
    impl_->device.synchronize();
    impl_->next = state.impl_->next;
    impl_->history_begin = state.impl_->history_begin;
    impl_->poisoned = false;
    impl_->workspace.reset();
    impl_->staging.reset();
}

void DSparkProgram::reset() {
    const DeviceGuard guard(impl_->device.device);
    if (impl_->expert_upload_pipeline) { impl_->expert_upload_pipeline->synchronize(); }
    impl_->poisoned = true;
    CUDA_CHECK(cudaMemsetAsync(impl_->ring_storage.p, 0, impl_->ring_storage.bytes, impl_->stream()));
    impl_->device.synchronize();
    impl_->next = 0;
    impl_->history_begin = 0;
    impl_->poisoned = false;
    impl_->workspace.reset();
    impl_->staging.reset();
}

void DSparkProgram::set_expert_upload_pipeline(bool enabled) {
    require(!enabled || expert_upload_pipeline_available(),
            "DSpark: expert upload pipeline was not prepared at construction");
    if (impl_->expert_upload_pipeline_enabled == enabled) { return; }
    const DeviceGuard guard(impl_->device.device);
    impl_->expert_upload_pipeline->synchronize();
    impl_->expert_upload_pipeline_enabled = enabled;
}

bool DSparkProgram::expert_upload_pipeline_available() const noexcept {
    return bool(impl_->expert_upload_pipeline);
}

bool DSparkProgram::expert_upload_pipeline_enabled() const noexcept {
    return impl_->expert_upload_pipeline_enabled;
}

std::uint64_t DSparkProgram::expert_upload_pipeline_host_bytes() const noexcept {
    return impl_->expert_upload_pipeline ? impl_->expert_upload_pipeline->host_bytes() : 0;
}

std::uint64_t DSparkProgram::expert_upload_pipeline_device_bytes() const noexcept {
    return impl_->expert_upload_pipeline ? impl_->expert_upload_pipeline->device_bytes() : 0;
}

std::uint32_t DSparkProgram::position() const noexcept { return impl_->next; }

std::uint32_t DSparkProgram::earliest_valid_position() const noexcept {
    return impl_->history_begin;
}

std::uint64_t DSparkProgram::device_bytes() const noexcept {
    return impl_->workspace.capacity() + impl_->staging.capacity() + impl_->ring_storage.bytes +
           impl_->frequencies.bytes + expert_upload_pipeline_device_bytes() +
           (impl_->lane ? impl_->lane->workspace.capacity() + impl_->lane_one.bytes : 0);
}

}
