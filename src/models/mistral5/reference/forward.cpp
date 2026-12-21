#include "models/mistral5/reference/forward.h"

#include "ops/linear/gguf/blocks_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace infernix::models::mistral5::reference {
namespace {

double sigmoid(double x) { return x >= 0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x)); }
double silu(double x) { return x * sigmoid(x); }
double softplus(double x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }
double log_sigmoid(double x) { return x >= 0 ? -std::log1p(std::exp(-x)) : x - std::log1p(std::exp(x)); }

void sqrelu(Vector& values, double clamp) {
    for (double& value : values) {
        if (clamp > 0) { value = clamp * std::tanh(value / clamp); }
        value = value > 0 ? value * value : 0.0;
    }
}

Vector layer_norm(const Vector& input, std::span<const float> gain, std::span<const float> bias) {
    const double count = static_cast<double>(input.size());
    const double mean  = std::accumulate(input.begin(), input.end(), 0.0) / count;
    double variance    = 0;
    for (const double value : input) { variance += (value - mean) * (value - mean); }
    const double inverse = 1.0 / std::sqrt(variance / count + 1e-6);
    Vector out(input.size());
    for (std::size_t index = 0; index < input.size(); ++index) {
        out[index] = (input[index] - mean) * inverse * gain[index] + bias[index];
    }
    return out;
}

} // namespace

struct Forward::Tensor {
    QType format       = QType::FP32;
    std::uint64_t rows = 0, columns = 0;
    std::vector<std::byte> bytes;

    [[nodiscard]] std::uint64_t row_bytes() const {
        if (format == QType::FP32) { return columns * 4; }
        const auto block = gguf_block_shape(format);
        return columns / block.elements * block.bytes;
    }
    void row(std::uint64_t index, std::span<float> out) const {
        const auto encoded = std::span(bytes).subspan(index * row_bytes(), row_bytes());
        if (format == QType::FP32) {
            std::memcpy(out.data(), encoded.data(), encoded.size());
        } else {
            ops::gguf::decode_blocks(format, encoded, out);
        }
    }
};

struct Forward::BlockState {
    // Recurrent mixer: one [qk_dim, v_dim] state per head and the last kernel-1 conv inputs.
    std::vector<Vector> state;
    std::vector<Vector> query_history, key_history, value_history;
    // Attention: one key, value and index-key row per past position.
    std::vector<Vector> keys, values, index_keys;
};

Forward::Forward(const std::filesystem::path& artifact, unsigned threads)
    : reader_(artifact), threads_(threads ? threads : std::max(1U, std::thread::hardware_concurrency())) {
    const auto& component = reader_.directory().component("text");
    config_               = parse_text_config(component.config);
    const auto resource   = reader_.read_object(component.resources.at("gguf_storage.json"));
    storage_ = std::make_unique<GgufStorage>(
        artifact::parse_json({reinterpret_cast<const char*>(resource.data()), resource.size()},
                             "gguf_storage.json"),
        config_);
    storage_->validate_files();
    reset();
}

Forward::~Forward() = default;

void Forward::reset() {
    states_.clear();
    const auto& g = config_.gdp;
    for (const Block& block : config_.blocks) {
        auto state = std::make_unique<BlockState>();
        if (block.mixer == Mixer::Gdp) {
            const std::size_t qk = g.qk_heads * g.qk_head_dim, v = g.v_heads * g.v_head_dim;
            state->state.assign(g.v_heads, Vector(std::size_t{g.qk_head_dim} * g.v_head_dim, 0.0));
            state->query_history.assign(g.conv_kernel - 1, Vector(qk, 0.0));
            state->key_history.assign(g.conv_kernel - 1, Vector(g.householder * qk, 0.0));
            state->value_history.assign(g.conv_kernel - 1, Vector(g.householder * v, 0.0));
        }
        states_.push_back(std::move(state));
    }
    if (config_.mtp_layers) { states_.push_back(std::make_unique<BlockState>()); }
    position_ = 0;
    hidden_.clear();
}

const Forward::Tensor& Forward::tensor(const std::string& id) const {
    auto& slot = tensors_[id];
    if (!slot) {
        const auto handle    = reader_.find(id);
        const auto& geometry = reader_.geometry(handle);
        auto loaded          = std::make_unique<Tensor>();
        loaded->format       = geometry.format;
        const bool blocks    = geometry.layout == QuantLayout::GgufBlocks;
        if (!(geometry.format == QType::FP32 && geometry.layout == QuantLayout::Contiguous) && !blocks) {
            throw std::runtime_error("reference forward: unsupported storage of " + id);
        }
        loaded->columns = geometry.shape.back();
        loaded->rows    = geometry.elements / loaded->columns;
        loaded->bytes   = reader_.read_object(handle);
        if (loaded->bytes.size() != loaded->rows * loaded->row_bytes()) {
            throw std::runtime_error("reference forward: byte count of " + id);
        }
        slot = std::move(loaded);
    }
    return *slot;
}

std::span<const float> Forward::values(const std::string& id) const {
    const Tensor& t = tensor(id);
    if (t.format != QType::FP32) { throw std::runtime_error("reference forward: " + id + " is not FP32"); }
    return {reinterpret_cast<const float*>(t.bytes.data()), t.bytes.size() / 4};
}

void Forward::matvec(const Tensor& matrix, const Vector& input, Vector& output) const {
    if (input.size() != matrix.columns) { throw std::runtime_error("reference forward: matvec width"); }
    output.assign(matrix.rows, 0.0);
    const auto work = [&](std::uint64_t begin, std::uint64_t end) {
        std::vector<float> row(matrix.columns);
        for (std::uint64_t index = begin; index < end; ++index) {
            matrix.row(index, row);
            double sum = 0;
            for (std::uint64_t column = 0; column < matrix.columns; ++column) {
                sum += static_cast<double>(row[column]) * input[column];
            }
            output[index] = sum;
        }
    };
    const std::uint64_t jobs =
        matrix.rows * matrix.columns < (1U << 20) ? 1 : std::min<std::uint64_t>(threads_, matrix.rows);
    if (jobs <= 1) {
        work(0, matrix.rows);
        return;
    }
    std::vector<std::thread> pool;
    for (std::uint64_t job = 0; job < jobs; ++job) {
        pool.emplace_back(work, matrix.rows * job / jobs, matrix.rows * (job + 1) / jobs);
    }
    for (auto& thread : pool) { thread.join(); }
}

Vector Forward::project(const std::string& id, const Vector& input) const {
    Vector out;
    matvec(tensor(id), input, out);
    return out;
}

Vector Forward::read(const std::vector<Vector>& residual, const std::string& id) const {
    const auto logits = values(id);
    Vector out(residual.front().size(), 0.0);
    for (std::size_t stream = 0; stream < residual.size(); ++stream) {
        const double weight = sigmoid(logits[stream]);
        for (std::size_t index = 0; index < out.size(); ++index) { out[index] += weight * residual[stream][index]; }
    }
    return out;
}

void Forward::write(std::vector<Vector>& residual, const Vector& update, const std::string& prefix) const {
    const auto write_logits = values(prefix + "_write"), retain_logits = values(prefix + "_retain");
    for (std::size_t stream = 0; stream < residual.size(); ++stream) {
        const double gamma  = 1.0 - config_.max_forget * sigmoid(-static_cast<double>(retain_logits[stream]));
        const double weight = 2.0 * sigmoid(write_logits[stream]);
        for (std::size_t index = 0; index < update.size(); ++index) {
            residual[stream][index] = gamma * residual[stream][index] + weight * update[index];
        }
    }
}

Vector Forward::rms(const Vector& input, const std::string& gain_id) const {
    const auto gain = values(gain_id);
    double sum      = 0;
    for (const double value : input) { sum += value * value; }
    const double inverse = 1.0 / std::sqrt(sum / static_cast<double>(input.size()) + config_.rms_norm_eps);
    Vector out(input.size());
    for (std::size_t index = 0; index < input.size(); ++index) { out[index] = input[index] * inverse * gain[index]; }
    return out;
}

Vector Forward::gdp(std::size_t block, const Vector& input) {
    const auto& g       = config_.gdp;
    const std::string p = "text/blocks/" + std::to_string(block) + "/gdp/";
    BlockState& state   = *states_[block];
    const std::size_t qd = g.qk_head_dim, vd = g.v_head_dim, steps = g.householder;
    const std::size_t v_dim = g.v_heads * vd;

    const auto conv = [&](std::vector<Vector>& history, Vector current, const std::string& id) {
        const auto taps        = values(id); // [channels][kernel], oldest tap first
        const std::size_t kernel = g.conv_kernel;
        history.push_back(std::move(current));
        Vector out(history.back().size());
        for (std::size_t channel = 0; channel < out.size(); ++channel) {
            double sum = 0;
            for (std::size_t tap = 0; tap < kernel; ++tap) { sum += taps[channel * kernel + tap] * history[tap][channel]; }
            out[channel] = silu(sum);
        }
        history.erase(history.begin());
        return out;
    };
    Vector q = conv(state.query_history, project(p + "query", input), p + "query_conv");
    Vector k = conv(state.key_history, project(p + "key", input), p + "key_conv");
    const Vector v = conv(state.value_history, project(p + "value", input), p + "value_conv");
    const Vector decay = project(p + "decay", input), beta = project(p + "beta", input);
    const Vector gate  = project(p + "gate", input);
    const auto a_log = values(p + "a_log"), dt_bias = values(p + "dt_bias");

    const auto normalise = [&](Vector& data, std::size_t begin, double scale) {
        double sum = 0;
        for (std::size_t d = 0; d < qd; ++d) { sum += data[begin + d] * data[begin + d]; }
        const double inverse = scale / std::sqrt(sum + 1e-6);
        for (std::size_t d = 0; d < qd; ++d) { data[begin + d] *= inverse; }
    };
    for (std::size_t head = 0; head < g.qk_heads; ++head) {
        normalise(q, head * qd, 1.0 / std::sqrt(static_cast<double>(qd)));
        for (std::size_t step = 0; step < steps; ++step) { normalise(k, (head * steps + step) * qd, 1.0); }
    }

    Vector out(v_dim, 0.0);
    const std::size_t group = g.v_heads / g.qk_heads;
    for (std::size_t head = 0; head < g.v_heads; ++head) {
        const std::size_t qk_head = head / group;
        double log_decay = -std::exp(static_cast<double>(a_log[head])) * softplus(decay[head] + dt_bias[head]);
        if (g.decay_lower_bound < 0 && log_decay < g.decay_lower_bound) { log_decay = g.decay_lower_bound; }
        Vector& s = state.state[head]; // [qd][vd]
        const double factor = std::exp(log_decay);
        for (double& value : s) { value *= factor; } // once, before the first update
        for (std::size_t step = 0; step < steps; ++step) {
            const double b   = sigmoid(beta[head * steps + step]);
            const double* kk = &k[(qk_head * steps + step) * qd];
            const double* vv = &v[(head * steps + step) * vd];
            for (std::size_t j = 0; j < vd; ++j) {
                double predicted = 0;
                for (std::size_t i = 0; i < qd; ++i) { predicted += s[i * vd + j] * kk[i]; }
                const double difference = (vv[j] - predicted) * b;
                for (std::size_t i = 0; i < qd; ++i) { s[i * vd + j] += kk[i] * difference; }
            }
        }
        for (std::size_t j = 0; j < vd; ++j) {
            double sum = 0;
            for (std::size_t i = 0; i < qd; ++i) { sum += s[i * vd + j] * q[qk_head * qd + i]; }
            out[head * vd + j] = sum;
        }
    }

    // Gate, then RMS per key-head group with a per-channel gain.
    const auto gain = values(p + "output_norm");
    const std::size_t size = v_dim / g.qk_heads;
    for (std::size_t index = 0; index < v_dim; ++index) { out[index] *= silu(gate[index]); }
    for (std::size_t begin = 0; begin < v_dim; begin += size) {
        double sum = 0;
        for (std::size_t j = 0; j < size; ++j) { sum += out[begin + j] * out[begin + j]; }
        const double inverse = 1.0 / std::sqrt(sum / static_cast<double>(size) + config_.rms_norm_eps);
        for (std::size_t j = 0; j < size; ++j) { out[begin + j] *= inverse * gain[begin + j]; }
    }
    return project(p + "output", out);
}

Vector Forward::attention(std::size_t block, const Vector& input) {
    const auto& a = config_.attention;
    const auto& x = config_.index;
    const std::string p = block == config_.blocks.size() ? "text/mtp/attention/"
                                                         : "text/blocks/" + std::to_string(block) + "/attention/";
    BlockState& state   = *states_[block];
    const Vector query  = project(p + "query", input);
    state.keys.push_back(project(p + "key", input));
    state.values.push_back(project(p + "value", input));

    const Vector index_query = project(
        p + "index/query", layer_norm(input, values(p + "index/query_norm"), values(p + "index/query_norm_bias")));
    state.index_keys.push_back(layer_norm(project(p + "index/key", input), values(p + "index/key_norm"),
                                          values(p + "index/key_norm_bias")));
    Vector head_weights = project(p + "index/weights", input);
    for (double& weight : head_weights) { weight /= std::sqrt(static_cast<double>(x.head_dim) * x.heads); }

    const std::size_t count = state.keys.size();
    std::vector<std::size_t> selected(count);
    std::iota(selected.begin(), selected.end(), std::size_t{0});
    if (count > x.top_k) {
        Vector scores(count, 0.0);
        for (std::size_t row = 0; row < count; ++row) {
            for (std::size_t head = 0; head < x.heads; ++head) {
                double dot = 0;
                for (std::size_t d = 0; d < x.head_dim; ++d) {
                    dot += index_query[head * x.head_dim + d] * state.index_keys[row][d];
                }
                if (dot > 0) { scores[row] += head_weights[head] * dot; }
            }
        }
        std::stable_sort(selected.begin(), selected.end(),
                         [&](std::size_t l, std::size_t r) { return scores[l] > scores[r]; });
        selected.resize(x.top_k);
    }

    Vector mixed(std::size_t{a.heads} * a.value_length, 0.0);
    const double scale = 1.0 / std::sqrt(static_cast<double>(a.key_length));
    Vector scores(selected.size());
    for (std::size_t head = 0; head < a.heads; ++head) {
        double maximum = -INFINITY;
        for (std::size_t index = 0; index < selected.size(); ++index) {
            double dot = 0;
            const Vector& key = state.keys[selected[index]];
            for (std::size_t d = 0; d < a.key_length; ++d) { dot += query[head * a.key_length + d] * key[d]; }
            scores[index] = dot * scale;
            maximum       = std::max(maximum, scores[index]);
        }
        double denominator = 0;
        for (double& score : scores) {
            score = std::exp(score - maximum);
            denominator += score;
        }
        for (std::size_t index = 0; index < selected.size(); ++index) {
            const double probability = scores[index] / denominator;
            const Vector& value      = state.values[selected[index]];
            for (std::size_t d = 0; d < a.value_length; ++d) { mixed[head * a.value_length + d] += probability * value[d]; }
        }
    }
    return project(p + "output", mixed);
}

Forward::Tensor Forward::load_expert(const StoredMatrix& stored) const {
    Tensor out;
    out.format  = stored.format;
    out.rows    = stored.shape[0];
    out.columns = stored.shape[1];
    out.bytes.resize(stored.bytes);
    std::ifstream stream(storage_->file_path(stored.file), std::ios::binary);
    stream.seekg(static_cast<std::streamoff>(stored.offset));
    stream.read(reinterpret_cast<char*>(out.bytes.data()), static_cast<std::streamsize>(stored.bytes));
    if (stream.gcount() != static_cast<std::streamsize>(stored.bytes)) {
        throw std::runtime_error("reference forward: cannot read an expert from the GGUF");
    }
    return out;
}

Vector Forward::moe(std::size_t block, const Vector& routed, const Vector& shared) {
    const auto& m       = config_.moe;
    const bool predictor = block == config_.blocks.size();
    const std::string p = predictor ? "text/mtp/moe/" : "text/blocks/" + std::to_string(block) + "/moe/";
    const Vector logits = project(p + "router", routed);
    const auto bias     = values(p + "router_bias");
    if (bias.size() != m.experts || logits.size() != m.experts) {
        throw std::runtime_error("reference forward: inconsistent router dimensions");
    }
    std::vector<std::uint32_t> ranked(m.experts);
    std::iota(ranked.begin(), ranked.end(), 0U);
    std::stable_sort(ranked.begin(), ranked.end(), [&](std::uint32_t l, std::uint32_t r) {
        if (m.score_bias) { return sigmoid(logits[l]) + bias[l] > sigmoid(logits[r]) + bias[r]; }
        return logits[l] + bias[l] > logits[r] + bias[r];
    });
    ranked.resize(m.used);
    Vector weights(m.used);
    double maximum = -INFINITY, denominator = 0;
    for (std::size_t slot = 0; slot < m.used; ++slot) {
        weights[slot] = log_sigmoid(logits[ranked[slot]]);
        maximum       = std::max(maximum, weights[slot]);
    }
    for (double& weight : weights) {
        weight = std::exp(weight - maximum);
        denominator += weight;
    }

    const Vector latent = project(p + "latent_down", routed);
    Vector accumulated(m.latent, 0.0), hidden, expert_out;
    for (std::size_t slot = 0; slot < m.used; ++slot) {
        const StoredExpert stored = predictor ? storage_->mtp_expert(ranked[slot])
                                              : storage_->expert(static_cast<std::uint32_t>(block), ranked[slot]);
        matvec(load_expert(stored.up), latent, hidden);
        sqrelu(hidden, m.clamp_scale);
        matvec(load_expert(stored.down), hidden, expert_out);
        const double weight = m.weight_scale * weights[slot] / denominator;
        for (std::size_t d = 0; d < m.latent; ++d) { accumulated[d] += weight * expert_out[d]; }
    }
    Vector out = project(p + "latent_up", rms(accumulated, p + "latent_norm"));

    Vector shared_hidden = project(p + "shared_up", shared);
    sqrelu(shared_hidden, m.clamp_scale);
    const Vector shared_out = project(p + "shared_down", shared_hidden);
    for (std::size_t d = 0; d < out.size(); ++d) { out[d] += shared_out[d]; }
    trace_.experts.push_back(std::move(ranked));
    return out;
}

Vector Forward::mtp(std::span<const float> hidden, std::int32_t token, Vector* next_hidden) {
    if (!config_.mtp_layers || hidden.size() != config_.hidden_size ||
        token < 0 || static_cast<std::uint32_t>(token) >= config_.vocab_size) {
        throw std::invalid_argument("reference MTP input");
    }
    const auto index = config_.blocks.size();
    std::vector<float> embedding(config_.hidden_size);
    tensor("text/token_embedding").row(token, embedding);
    Vector cat = rms(Vector(embedding.begin(), embedding.end()), "text/mtp/embedding_norm");
    const auto h = rms(Vector(hidden.begin(), hidden.end()), "text/mtp/hidden_norm");
    cat.insert(cat.end(), h.begin(), h.end());
    Vector x = project("text/mtp/projection", cat);
    Vector shortcut;
    if (config_.mtp_shortcut) { shortcut = rms(x, "text/mtp/moe/shortcut_norm"); }
    const auto attn = attention(index, rms(x, "text/mtp/mixer_norm"));
    for (std::size_t d = 0; d < x.size(); ++d) { x[d] += attn[d]; }
    const auto normalized = rms(x, "text/mtp/ffn_norm");
    trace_.experts.clear();
    const auto ffn = moe(index, config_.mtp_shortcut ? shortcut : normalized, normalized);
    for (std::size_t d = 0; d < x.size(); ++d) { x[d] += ffn[d]; }
    const auto state = rms(x, "text/mtp/head_norm");
    if (next_hidden) { *next_hidden = state; }
    return project("text/output_head", state);
}

const Vector& Forward::step(std::int32_t token) {
    if (token < 0 || static_cast<std::uint32_t>(token) >= config_.vocab_size) {
        throw std::out_of_range("reference forward: token id");
    }
    trace_.experts.clear();
    const Tensor& embedding = tensor("text/token_embedding");
    std::vector<float> row(embedding.columns);
    embedding.row(static_cast<std::uint64_t>(token), row);
    std::vector<Vector> residual(config_.streams, Vector(row.begin(), row.end()));

    for (std::size_t index = 0; index < config_.blocks.size(); ++index) {
        const Block& block  = config_.blocks[index];
        const std::string p = "text/blocks/" + std::to_string(index) + "/";
        const std::vector<Vector> entry = block.ffn == Ffn::Moe ? residual : std::vector<Vector>{};
        if (block.mixer != Mixer::None) {
            const Vector input = rms(read(residual, p + "attn_read"), p + "mixer_norm");
            write(residual, block.mixer == Mixer::Gdp ? gdp(index, input) : attention(index, input), p + "attn");
        }
        if (block.ffn == Ffn::Dense) {
            Vector hidden = project(p + "dense/up", rms(read(residual, p + "ffn_read"), p + "ffn_norm"));
            sqrelu(hidden, config_.moe.clamp_scale);
            write(residual, project(p + "dense/down", hidden), p + "ffn");
        } else if (block.ffn == Ffn::Moe) {
            // The routed path reads the residual from before this block's mixer.
            const Vector routed = rms(read(entry, p + "moe/shortcut_read"), p + "moe/shortcut_norm");
            const Vector shared = rms(read(residual, p + "ffn_read"), p + "ffn_norm");
            write(residual, moe(index, routed, shared), p + "ffn");
        }
    }
    hidden_ = rms(read(residual, "text/final_read"), "text/final_norm");
    ++position_;
    return hidden_;
}

Vector Forward::logits() const { return project("text/output_head", hidden_); }

} // namespace infernix::models::mistral5::reference
