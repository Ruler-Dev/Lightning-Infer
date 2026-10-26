#pragma once

#include "models/deepseek_v41/program.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>

class ForwardBoundaryOracle {
    const infernix::models::deepseek_v41::Model& model_;
    std::map<std::string, std::vector<float>> parameters_;
    std::vector<float> previous_, last_after_;
    std::uint32_t position_ = std::numeric_limits<std::uint32_t>::max(), layer_ = 0;
    bool attention_      = true;
    double coefficients_ = 0, normalization_ = 0, post_ = 0;
    std::size_t checks_ = 0;

    static float bf16(float value) {
        auto bits = std::bit_cast<std::uint32_t>(value);
        bits += 0x7fffU + ((bits >> 16) & 1U);
        return std::bit_cast<float>(bits & 0xffff0000U);
    }

    const std::vector<float>& parameter(const std::string& name) {
        const auto found = parameters_.find(name);
        if (found != parameters_.end()) { return found->second; }
        const auto tensor = model_.tensor(name);
        std::vector<float> values(tensor.numel());
        CUDA_CHECK(cudaMemcpy(values.data(), tensor.data, values.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
        return parameters_.emplace(name, std::move(values)).first->second;
    }

    static void ratio(double actual, double ideal, double bound, double& worst, const char* stage) {
        const double error = std::abs(actual - ideal);
        const double value = bound > 0 ? error / bound : (error == 0 ? 0 : INFINITY);
        worst              = std::max(worst, value);
        if (!std::isfinite(value) || value > 1) {
            std::printf(
                "boundary_failure stage=%s actual=%.17g ideal=%.17g bound=%.17g ratio=%.9g\n",
                stage, actual, ideal, bound, value);
            throw std::runtime_error("FP64 forward boundary mismatch");
        }
    }

public:
    explicit ForwardBoundaryOracle(const infernix::models::deepseek_v41::Model& model)
        : model_(model) {}

    void check(const infernix::models::deepseek_v41::SublayerTrace& trace) {
        const auto& config = model_.config();
        const int streams = config.hc_mult, hidden = config.hidden_size;
        if (trace.position != position_) {
            position_  = trace.position;
            layer_     = 0;
            attention_ = true;
            previous_.assign(streams, 0);
            previous_[0] = 1;
            last_after_.clear();
        }
        if (trace.layer != layer_ || trace.attention != attention_ ||
            trace.before.size() != std::size_t(streams) * hidden ||
            trace.after.size() != trace.before.size() ||
            trace.input.size() != std::size_t(hidden) ||
            trace.output.size() != std::size_t(hidden) ||
            trace.pre.size() != std::size_t(streams) || trace.post.size() != std::size_t(streams) ||
            trace.comb.size() != std::size_t(streams * streams)) {
            throw std::runtime_error("forward boundary order or extent mismatch");
        }
        if (!trace.attention &&
            !std::equal(trace.before.begin(), trace.before.end(), last_after_.begin())) {
            throw std::runtime_error("FFN did not consume the attention residual");
        }
        const auto prefix = "text/layers/" + std::to_string(trace.layer) + "/";
        const auto hc     = prefix + (trace.attention ? "hc_attention/" : "hc_ffn/");
        const auto& fn    = parameter(hc + "fn");
        const auto& base  = parameter(hc + "base");
        const auto& scale = parameter(hc + "scale");
        double squares    = 0;
        for (const double value : trace.before) { squares += value * value; }
        const double inverse = 1 / std::sqrt(squares / trace.before.size() + config.rms_norm_eps);
        std::vector<double> mixes(config.hc_mixes());
        for (std::size_t row = 0; row < mixes.size(); ++row) {
            double value = 0;
            for (std::size_t column = 0; column < trace.before.size(); ++column) {
                value += double(fn[row * trace.before.size() + column]) * trace.before[column];
            }
            const int group = row < std::size_t(streams)       ? 0
                              : row < std::size_t(2 * streams) ? 1
                                                               : 2;
            mixes[row]      = value * inverse * scale[group] + base[row];
        }
        for (int branch = 0; branch < streams; ++branch) {
            const double pre  = 1 / (1 + std::exp(-mixes[branch])) + config.hc_eps;
            const double post = 2 / (1 + std::exp(-mixes[streams + branch]));
            ratio(trace.pre[branch], pre, 2e-5 * (1 + std::abs(pre)), coefficients_, "hc_pre");
            ratio(trace.post[branch], post, 2e-5 * (1 + std::abs(post)), coefficients_,
                  "hc_post_weight");
        }
        std::vector<double> comb(streams * streams);
        for (int row = 0; row < streams; ++row) {
            const auto first     = mixes.begin() + 2 * streams + row * streams;
            const double maximum = *std::max_element(first, first + streams);
            double sum           = 0;
            for (int column = 0; column < streams; ++column) {
                comb[row * streams + column] = std::exp(first[column] - maximum);
                sum += comb[row * streams + column];
            }
            for (int column = 0; column < streams; ++column) {
                comb[row * streams + column] = comb[row * streams + column] / sum + config.hc_eps;
            }
        }
        for (std::uint32_t iteration = 0; iteration < config.hc_sinkhorn_iters; ++iteration) {
            if (iteration > 0) {
                for (int row = 0; row < streams; ++row) {
                    double sum = config.hc_eps;
                    for (int column = 0; column < streams; ++column) {
                        sum += comb[row * streams + column];
                    }
                    for (int column = 0; column < streams; ++column) {
                        comb[row * streams + column] /= sum;
                    }
                }
            }
            for (int column = 0; column < streams; ++column) {
                double sum = config.hc_eps;
                for (int row = 0; row < streams; ++row) { sum += comb[row * streams + column]; }
                for (int row = 0; row < streams; ++row) { comb[row * streams + column] /= sum; }
            }
        }
        for (std::size_t index = 0; index < comb.size(); ++index) {
            ratio(trace.comb[index], comb[index], 2e-5 * (1 + std::abs(comb[index])), coefficients_,
                  "sinkhorn");
        }
        std::vector<float> collapsed(hidden);
        double norm_squares = 0;
        for (int feature = 0; feature < hidden; ++feature) {
            double value = 0;
            for (int branch = 0; branch < streams; ++branch) {
                value += double(previous_[branch]) * trace.before[branch * hidden + feature];
            }
            collapsed[feature] = bf16(float(value));
            norm_squares += double(collapsed[feature]) * collapsed[feature];
        }
        const auto& norm = parameter(prefix + (trace.attention ? "attention_norm" : "ffn_norm"));
        const double norm_inverse = 1 / std::sqrt(norm_squares / hidden + config.rms_norm_eps);
        for (int feature = 0; feature < hidden; ++feature) {
            const double ideal = collapsed[feature] * norm_inverse * norm[feature];
            ratio(trace.input[feature], ideal, 2e-6 + std::abs(ideal) / 128, normalization_,
                  "hc_pre_norm");
            for (int target = 0; target < streams; ++target) {
                double value     = double(trace.post[target]) * trace.output[feature];
                double magnitude = std::abs(value);
                for (int source = 0; source < streams; ++source) {
                    const double term = double(trace.comb[source * streams + target]) *
                                        trace.before[source * hidden + feature];
                    value += term;
                    magnitude += std::abs(term);
                }
                ratio(trace.after[target * hidden + feature], value, std::ldexp(magnitude, -21),
                      post_, "hc_residual");
            }
        }
        previous_.assign(trace.pre.begin(), trace.pre.end());
        last_after_.assign(trace.after.begin(), trace.after.end());
        ++checks_;
        std::printf("boundary_audit position=%u layer=%u sublayer=%s PASS coefficients=%.9g "
                    "norm=%.9g post=%.9g\n",
                    trace.position, trace.layer, trace.attention ? "attention" : "ffn",
                    coefficients_, normalization_, post_);
        std::fflush(stdout);
        attention_ = !attention_;
        if (attention_) { ++layer_; }
    }

    void report() const {
        std::printf("forward_boundary_fp64=PASS sublayers=%zu worst_coefficients=%.9g "
                    "worst_norm=%.9g worst_post=%.9g\n",
                    checks_, coefficients_, normalization_, post_);
    }
};
