#include "models/mistral5/mtp.h"
#include "models/mistral5/nano_dense.h"
#include "models/mistral5/nano_storage.h"

#include "core/device.h"
#include "core/device_guard.h"
#include "models/mistral5/kernels.h"
#include "models/mistral5/router.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace infernix::models::mistral5 {

struct MtpHead::Impl {
    const Model& model;
    const TextConfig& c;
    int device;
    cudaStream_t stream;
    std::size_t capacity, position = 0;
    DeviceBuffer up, down, draft_matrix, mma_scratch, head_input;
    int terms = 0;
    float chain_threshold = 0, confidence = 1;
    std::vector<int> draft_ids;
    struct Stack {
        std::byte* ptr = nullptr;
        std::size_t bytes = 0;
        Stack() = default;
        Stack(const Stack&) = delete;
        Stack& operator=(const Stack&) = delete;
        ~Stack() { if (ptr) { (void)cudaFreeHost(ptr); } }
    } host_up, host_down;
    std::vector<int> owners;
    std::vector<int> slots;
    std::vector<std::uint64_t> ages;
    std::uint64_t tick = 0, transfers = 0;
    unsigned resident = 0;
    StoredExpert sample;
    std::vector<DeviceBuffer> buffers;
    std::vector<float> embedding, scores, logits, selection;
    std::vector<std::uint32_t> ids;
    float *cat, *raw, *x, *norm, *tmp, *query, *mixed, *keys, *values, *index_keys, *iq, *ik, *iw;
    float *router, *latent, *acc, *normalized, *hidden, *out, *vocab;
    kernels::AttentionBatch batch;

    float* buffer(std::size_t size) {
        return static_cast<float*>(buffers.emplace_back(size * sizeof(float)).p);
    }

    DeviceBuffer load(const StoredMatrix& first, Stack& host, bool is_down) {
        const auto size = first.bytes * c.moe.experts;
        if (model.nano()) {
            NanoExpertTable table(model.reader(), "text/mtp/moe/experts");
            DeviceBuffer result(resident * first.bytes);
            std::vector<std::byte> temp(first.bytes);
            if (resident < c.moe.experts) {
                void* data = nullptr;
                CUDA_CHECK(cudaHostAlloc(&data, size, cudaHostAllocPortable));
                host.ptr = static_cast<std::byte*>(data);
                host.bytes = size;
            }
            for (std::uint32_t id = 0; id < c.moe.experts; ++id) {
                const auto offset = id * first.bytes;
                auto* dst = host.ptr ? host.ptr + offset : temp.data();
                table.read_frame(id, is_down, {dst, first.bytes});
                if (!host.ptr) { result.copy_from_host(dst, first.bytes, offset); }
            }
            return result;
        }
        ReadOnlyFile file(model.storage().file_path(first.file));
        const auto bytes = file.mapped_bytes();
        if (first.offset > bytes.size() || size > bytes.size() - first.offset) {
            throw std::runtime_error("MTP expert stack truncated");
        }
        if (resident < c.moe.experts) {
            void* data = nullptr;
            CUDA_CHECK(cudaHostAlloc(&data, size, cudaHostAllocPortable));
            host.ptr = static_cast<std::byte*>(data);
            host.bytes = size;
            std::memcpy(data, bytes.data()+first.offset, size);
            return DeviceBuffer(resident*first.bytes);
        }
        DeviceBuffer result(size);
        constexpr std::size_t chunk = 32ULL << 20;
        for (std::size_t off = 0; off < size; off += chunk) {
            result.copy_from_host(bytes.data() + first.offset + off, std::min<std::size_t>(size - off, chunk), off);
        }
        return result;
    }

    // Protect the entire current top-k before choosing a victim. In
    // particular an early miss cannot evict a hit later in router order.
    void prepare_experts() {
        if (owners.empty()) { return; }
        ++tick;
        for (auto id : ids) {
            if (slots[id]>=0) { ages[slots[id]]=tick; }
        }
        for (auto id : ids) {
            if (slots[id]>=0) { continue; }
            const auto victim = std::min_element(ages.begin(),ages.end());
            if (*victim==tick) { throw std::logic_error("MTP cache smaller than top-k"); }
            const auto s = static_cast<int>(victim-ages.begin());
            const auto copy = [&](const Stack& host, DeviceBuffer& device_buffer, std::size_t bytes) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(device_buffer.p)+s*bytes, host.ptr+id*bytes,
                                           bytes, cudaMemcpyHostToDevice, stream));
            };
            copy(host_up, up, sample.up.bytes);
            copy(host_down, down, sample.down.bytes);
            if (owners[s]>=0) { slots[owners[s]]=-1; }
            owners[s]=static_cast<int>(id);
            slots[id]=s;
            *victim=tick;
            ++transfers;
        }
    }

    Impl(const Model& target, DeviceContext& context, std::uint32_t cap, unsigned expert_slots)
        : model(target), c(model.config()), device(context.device), stream(context.stream), capacity(cap) {
        if (!cap || cap > c.context_length || (model.nano() ? !c.mtp_layers : !model.storage().has_mtp()) || device != model.segments().back().device) {
            throw std::invalid_argument("invalid MTP device, capacity or model");
        }
        const DeviceGuard guard(device);
        const auto& a = c.attention;
        const auto& i = c.index;
        const auto& m = c.moe;
        const std::size_t d = c.hidden_size;
        sample = model.nano() ? nano_expert_layout() : model.storage().mtp_expert(0);
        if (m.used > kernels::DecodeExperts::limit ||
            !(model.nano() || (sample.up.format == QType::GGUF_IQ2_XXS && sample.down.format == QType::GGUF_Q2_K) ||
              (sample.up.format == QType::FP32 && sample.down.format == QType::FP32))) {
            throw std::invalid_argument("unsupported MTP expert formats");
        }
        resident = expert_slots ? expert_slots : m.experts;
        if (resident<m.used || resident>m.experts) { throw std::invalid_argument("invalid MTP expert slots"); }
        if (resident<m.experts) {
            owners.assign(resident,-1);
            ages.assign(resident,0);
            slots.assign(m.experts,-1);
        }
        up = load(sample.up, host_up, false);
        down = load(sample.down, host_down, true);
        embedding.resize(d);
        scores.resize(m.experts);
        logits.resize(c.vocab_size);
        ids.resize(m.experts);
        raw = buffer(d * 2);
        cat = buffer(d * 2);
        x = buffer(d);
        norm = buffer(d);
        tmp = buffer(d);
        query = buffer(std::size_t{a.heads} * a.key_length);
        mixed = buffer(std::size_t{a.heads} * a.value_length);
        keys = buffer(capacity * a.key_length);
        values = buffer(capacity * a.value_length);
        index_keys = buffer(capacity * i.head_dim);
        iq = buffer(std::size_t{i.heads} * i.head_dim);
        ik = buffer(i.head_dim);
        iw = buffer(i.heads);
        batch.nano_window = model.nano();
        batch.heads = a.heads;
        batch.key_dim = a.key_length;
        batch.value_dim = a.value_length;
        batch.index_heads = i.heads;
        batch.index_dim = i.head_dim;
        batch.top_k = std::min(i.top_k, cap);
        batch.queries = query;
        batch.keys = keys;
        batch.values = values;
        batch.index_queries = iq;
        batch.index_keys = index_keys;
        batch.index_weights = iw;
        batch.tokens = 1;
        batch.scale = 1.0F / std::sqrt(float(a.key_length));
        batch.index_scale = 1.0F / std::sqrt(float(i.head_dim * i.heads));
        batch.index_scores = buffer(cap);
        batch.index_pitch = cap;
        batch.selected = reinterpret_cast<std::int32_t*>(buffer(batch.top_k));
        batch.scores = buffer(std::size_t{a.heads} * batch.top_k);
        batch.out = mixed;
        router = buffer(m.experts);
        latent = buffer(m.latent);
        acc = buffer(m.latent);
        normalized = buffer(m.latent);
        hidden = buffer(std::size_t{m.used} * m.width);
        out = buffer(std::size_t{m.used} * m.latent);
        vocab = buffer(c.vocab_size);
    }

    void project(const char* name, const float* input, float* output, int rows, int cols) {
        const Weight& w = model.weight(name);
        if (w.n != rows || w.k != cols) { throw std::runtime_error(std::string("MTP matrix shape: ") + name); }
        const void* data = w.qdata ? w.qdata : w.payload;
        if (w.qtype == QType::BF16) {
            kernels::nano_dense(data, rows, cols, input, output, 1, stream);
        } else if (w.qtype == QType::GGUF_Q8_0) {
            kernels::matvec_q8_0(data, rows, cols, input, output, stream);
        } else if (w.qtype == QType::FP32) {
            kernels::matvec_fp32(static_cast<const float*>(data), rows, cols, input, output, stream);
        } else {
            throw std::runtime_error(std::string("MTP matrix format: ") + name);
        }
    }

    void rms(const float* src, const char* name, float* dest, int width) {
        kernels::group_rms(src, model.values(name), width, 1, c.rms_norm_eps, dest, 1, stream);
    }

    void attention(bool readout) {
        const auto& a = c.attention;
        const auto& i = c.index;
        const int d = c.hidden_size;
        rms(x, "text/mtp/mixer_norm", norm, d);
        project("text/mtp/attention/key", norm, keys + position * a.key_length, a.key_length, d);
        project("text/mtp/attention/value", norm, values + position * a.value_length, a.value_length, d);
        project("text/mtp/attention/index/key", norm, ik, i.head_dim, d);
        kernels::layer_norm(ik, model.values("text/mtp/attention/index/key_norm"),
                            model.values("text/mtp/attention/index/key_norm_bias"), i.head_dim, 1e-6F,
                            index_keys + position * i.head_dim, 1, stream);
        if (!readout) { return; }
        if (position >= i.top_k) {
            kernels::layer_norm(norm, model.values("text/mtp/attention/index/query_norm"),
                                model.values("text/mtp/attention/index/query_norm_bias"), d, 1e-6F, tmp, 1, stream);
            project("text/mtp/attention/index/query", tmp, iq, i.heads * i.head_dim, d);
            project("text/mtp/attention/index/weights", norm, iw, i.heads, d);
        }
        project("text/mtp/attention/query", norm, query, a.heads * a.key_length, d);
        batch.first_count = static_cast<int>(position + 1);
        kernels::attention_tokens(batch, stream);
        project("text/mtp/attention/output", mixed, tmp, d, a.heads * a.value_length);
        kernels::axpy(x, tmp, 1.0F, d, stream);
    }

    void moe(const float* shortcut) {
        const auto& m = c.moe;
        const int d = c.hidden_size;
        rms(x, "text/mtp/ffn_norm", norm, d);
        const float* routed = shortcut ? shortcut : norm;
        project("text/mtp/moe/router", routed, router, m.experts, d);
        project("text/mtp/moe/latent_down", routed, latent, m.latent, d);
        CUDA_CHECK(cudaMemcpyAsync(scores.data(), router, scores.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto& bias = model.host("text/mtp/moe/router_bias");
        rank_experts(ids, selection, scores.data(), bias, m.experts, m.used, m.score_bias, true);
        prepare_experts();
        kernels::DecodeExperts jobs{};
        jobs.nano = model.nano();
        jobs.count = m.used;
        double den = 0, maximum = -INFINITY;
        double weights[kernels::DecodeExperts::limit]{};
        for (int j = 0; j < jobs.count; ++j) {
            const auto id = ids[j];
            const auto slot = owners.empty() ? id : static_cast<unsigned>(slots[id]);
            jobs.up[j] = static_cast<const std::byte*>(up.p) + slot * sample.up.bytes;
            jobs.down[j] = static_cast<const std::byte*>(down.p) + slot * sample.down.bytes;
            const double v = scores[id];
            weights[j] = std::min(v, 0.0) - std::log1p(std::exp(-std::abs(v)));
            maximum = std::max(maximum, weights[j]);
        }
        for (int j = 0; j < jobs.count; ++j) { den += (weights[j] = std::exp(weights[j] - maximum)); }
        for (int j = 0; j < jobs.count; ++j) { jobs.scale[j] = static_cast<float>(m.weight_scale * weights[j] / den); }
        if (terms) {
            kernels::decode_nano_window(&jobs, 1, m.latent, m.width, m.clamp_scale, latent, hidden, out, acc,
                                        stream, mma_scratch.p, terms);
        } else if (model.nano() || sample.up.format == QType::GGUF_IQ2_XXS) {
            kernels::decode_experts(jobs, m.latent, m.width, m.clamp_scale, latent, hidden, out, acc, stream);
        } else {
            CUDA_CHECK(cudaMemsetAsync(acc, 0, m.latent * sizeof(float), stream));
            for (int j = 0; j < jobs.count; ++j) {
                kernels::matvec_fp32(static_cast<const float*>(jobs.up[j]), m.width, m.latent, latent, hidden, stream);
                kernels::sqrelu(hidden, m.width, m.clamp_scale, stream);
                kernels::matvec_fp32(static_cast<const float*>(jobs.down[j]), m.latent, m.width, hidden, out, stream);
                kernels::axpy(acc, out, jobs.scale[j], m.latent, stream);
            }
        }
        rms(acc, "text/mtp/moe/latent_norm", normalized, m.latent);
        project("text/mtp/moe/latent_up", normalized, tmp, d, m.latent);
        project("text/mtp/moe/shared_up", norm, hidden, m.width, d);
        kernels::sqrelu(hidden, m.width, m.clamp_scale, stream);
        project("text/mtp/moe/shared_down", hidden, norm, d, m.width);
        kernels::axpy(tmp, norm, 1.0F, d, stream);
        kernels::axpy(x, tmp, 1.0F, d, stream);
    }

    int append(std::span<const float> h, int token, bool readout, bool chained = false, bool shortlist = false) {
        if (position >= capacity || h.size() != c.hidden_size) { throw std::out_of_range("MTP capacity or hidden size"); }
        const DeviceGuard guard(device);
        const int d = c.hidden_size;
        model.embedding(token, embedding);
        CUDA_CHECK(cudaMemcpyAsync(raw, embedding.data(), h.size_bytes(), cudaMemcpyHostToDevice, stream));
        if (chained) {
            CUDA_CHECK(cudaMemcpyAsync(raw + d, norm, h.size_bytes(), cudaMemcpyDeviceToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(raw + d, h.data(), h.size_bytes(), cudaMemcpyHostToDevice, stream));
        }
        rms(raw, "text/mtp/embedding_norm", cat, d);
        rms(raw + d, "text/mtp/hidden_norm", cat + d, d);
        project("text/mtp/projection", cat, x, d, 2 * d);
        // The projection has consumed cat. Reuse its first row before attention updates x.
        float* shortcut = readout && c.mtp_shortcut ? cat : nullptr;
        if (shortcut) { rms(x, "text/mtp/moe/shortcut_norm", shortcut, d); }
        attention(readout);
        if (!readout) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            ++position;
            ids.clear();
            return -1;
        }
        moe(shortcut);
        rms(x, "text/mtp/head_norm", norm, d);
        if (shortlist && !draft_ids.empty()) {
            kernels::nano_dense(draft_matrix.p, static_cast<int>(draft_ids.size()), d, norm, vocab, 1, stream);
            if (!model.host_head().empty()) {
                // raw is dead after the input projection. The original shortlist order
                // breaks ties, exactly as with max_element on the host.
                auto* pick = reinterpret_cast<int*>(raw);
                struct Choice { int id; float probability; } choice{-1, 1};
                static_assert(sizeof(Choice) == 8 && offsetof(Choice, probability) == 4);
                kernels::nano_pick(vocab, static_cast<int>(draft_ids.size()), 1, pick, stream,
                                   chain_threshold ? raw + 1 : nullptr);
                CUDA_CHECK(cudaMemcpyAsync(&choice, pick, chain_threshold ? sizeof(choice) : sizeof(int),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                confidence = choice.probability;
                const int id = choice.id;
                if (static_cast<size_t>(id) >= draft_ids.size()) throw std::runtime_error("invalid Nano draft pick");
                ++position;
                return draft_ids[id];
            }
            CUDA_CHECK(cudaMemcpyAsync(logits.data(), vocab, draft_ids.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            ++position;
            return draft_ids[std::max_element(logits.begin(), logits.begin() + draft_ids.size()) - logits.begin()];
        }
        if (model.host_head().empty()) {
            project("text/output_head", norm, vocab, c.vocab_size, d);
        } else {
            const auto& head = model.packed_matrices().at("text/output_head");
            if (!head_input.p) head_input = DeviceBuffer(kernels::mx8_input_size(d));
            kernels::nano_mx8(head.data.p, head.rows, d, norm, vocab, 1, head_input.p, stream);
        }
        CUDA_CHECK(cudaMemcpyAsync(logits.data(), vocab, logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        ++position;
        return static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
};

MtpHead::MtpHead(const Model& model, DeviceContext& device, std::uint32_t capacity, unsigned expert_slots)
    : impl_(std::make_unique<Impl>(model, device, capacity, expert_slots)) {}
std::uint64_t MtpHead::uploads() const noexcept { return impl_->transfers; }
std::uint64_t MtpHead::pinned_bytes() const noexcept { return impl_->host_up.bytes + impl_->host_down.bytes; }
MtpHead::~MtpHead() = default;
void MtpHead::set_nano_fp4(int terms) {
    auto& p = *impl_;
    if (!p.model.nano() || (terms != 2 && terms != 8)) { throw std::invalid_argument("Nano MMA terms"); }
    const DeviceGuard guard(p.device);
    p.mma_scratch = DeviceBuffer(kernels::nano_mma_scratch(1));
    p.terms = terms;
}

void MtpHead::set_draft_vocab(std::span<const int> ids) {
    auto& p = *impl_;
    if (!p.model.nano() || ids.empty() || ids.size() > p.c.vocab_size) {
        throw std::invalid_argument("expected nonempty Nano draft vocabulary");
    }
    std::vector<bool> seen(p.c.vocab_size);
    for (auto id : ids) {
        if (static_cast<unsigned>(id) >= seen.size() || seen[id]) { throw std::invalid_argument("invalid draft ID"); }
        seen[id] = true;
    }
    const DeviceGuard guard(p.device);
    const size_t stride = size_t(p.c.hidden_size) * 2;
    DeviceBuffer packed(ids.size() * stride);
    const auto host = p.model.host_head();
    if (!host.empty()) {
        std::vector<std::byte> rows(packed.bytes);
        for (size_t i = 0; i < ids.size(); ++i)
            std::memcpy(rows.data() + i*stride, host.data() + ids[i]*stride, stride);
        CUDA_CHECK(cudaMemcpyAsync(packed.p, rows.data(), rows.size(), cudaMemcpyHostToDevice, p.stream));
        CUDA_CHECK(cudaStreamSynchronize(p.stream));
    } else {
        const auto& w = p.model.weight("text/output_head");
        if (w.qtype != QType::BF16) throw std::invalid_argument("expected BF16 draft source");
        DeviceBuffer map(ids.size_bytes());
        CUDA_CHECK(cudaMemcpyAsync(map.p, ids.data(), ids.size_bytes(), cudaMemcpyHostToDevice, p.stream));
        kernels::nano_gather(w.qdata ? w.qdata : w.payload, static_cast<const int*>(map.p),
                             static_cast<int>(ids.size()), p.c.hidden_size, packed.p, p.stream);
        CUDA_CHECK(cudaStreamSynchronize(p.stream));
    }
    p.draft_ids.assign(ids.begin(), ids.end());
    p.draft_matrix = std::move(packed);
}

void MtpHead::reset() {
    impl_->position = 0;
    impl_->ids.clear();
}
void MtpHead::set_chain_threshold(float threshold) {
    if (!(threshold >= 0 && threshold <= 1) ||
        (threshold && (impl_->draft_ids.empty() || impl_->model.host_head().empty())))
        throw std::invalid_argument("adaptive drafts require a compact head and draft vocabulary");
    impl_->chain_threshold = threshold;
}

std::vector<std::int32_t> MtpHead::predict_chain(std::span<const float> hidden, std::int32_t token, std::size_t count) {
    auto& p = *impl_;
    if (!count || count > p.capacity - p.position) { throw std::out_of_range("MTP chain length"); }
    std::vector<std::int32_t> drafts;
    drafts.reserve(count);
    drafts.push_back(p.append(hidden, token, true, false, true));
    const auto committed = p.position;
    auto first_routes = p.ids;
    try {
        // This estimate controls work only. Every emitted ID still comes from target verification.
        float cumulative = p.confidence;
        for (std::size_t k = 1; k < count && cumulative >= p.chain_threshold; ++k) {
            drafts.push_back(p.append(hidden, drafts.back(), true, true, true));
            cumulative *= p.confidence;
        }
    } catch (...) {
        p.position = committed;
        p.ids.swap(first_routes);
        throw;
    }
    p.position = committed;
    p.ids.swap(first_routes);
    return drafts;
}
void MtpHead::advance(std::span<const float> hidden, std::int32_t token) {
    impl_->append(hidden, token, false);
}
const std::vector<std::uint32_t>& MtpHead::routed() const { return impl_->ids; }
std::int32_t MtpHead::predict(std::span<const float> hidden, std::int32_t token, std::vector<float>* logits, float* margin) {
    const int result = impl_->append(hidden, token, true);
    if (margin) {
        const auto& scores = impl_->logits;
        float runner_up = -INFINITY;
        for (std::size_t i = 0; i < scores.size(); ++i) {
            if (i != static_cast<std::size_t>(result)) { runner_up = std::max(runner_up, scores[i]); }
        }
        *margin = scores[result] - runner_up;
    }
    if (logits) { *logits = impl_->logits; }
    return result;
}

} // namespace infernix::models::mistral5
