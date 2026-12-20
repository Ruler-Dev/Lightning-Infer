#include "core/decode_graph.h"
#include "infernix/ops/manifold_hyper_connection.h"
#include "ops/op_tester.h"

#include <array>

using namespace infernix;
using namespace infernix::test;

namespace {

double coefficient_ratio = 0, norm_ratio = 0, post_ratio = 0;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("manifold HC accepted invalid geometry");
}

double sigmoid(double value) { return 1.0 / (1.0 + std::exp(-value)); }

std::vector<double> coefficients(const std::vector<float>& residual,
                                 const std::vector<float>& mixes, const std::vector<float>& scale,
                                 const std::vector<float>& base, int streams, int hidden,
                                 int tokens, int iterations, float norm_eps, float hc_eps) {
    const int count = (2 + streams) * streams;
    std::vector<double> expected(static_cast<std::size_t>(tokens) * count);
    for (int token = 0; token < tokens; ++token) {
        double square_sum = 0;
        for (int index = 0; index < streams * hidden; ++index) {
            const double value =
                residual[static_cast<std::size_t>(token) * streams * hidden + index];
            square_sum += value * value;
        }
        const double inverse = 1 / std::sqrt(square_sum / (streams * hidden) + norm_eps);
        auto* output         = expected.data() + static_cast<std::size_t>(token) * count;
        for (int index = 0; index < count; ++index) {
            const auto group = index < streams ? 0 : index < 2 * streams ? 1 : 2;
            output[index] =
                mixes[static_cast<std::size_t>(token) * count + index] * inverse * scale[group] +
                base[index];
        }
        for (int stream = 0; stream < streams; ++stream) {
            output[stream]           = sigmoid(output[stream]) + hc_eps;
            output[streams + stream] = 2 * sigmoid(output[streams + stream]);
        }
        for (int row = 0; row < streams; ++row) {
            auto* values         = output + 2 * streams + row * streams;
            const double largest = *std::max_element(values, values + streams);
            double total         = 0;
            for (int column = 0; column < streams; ++column) {
                values[column] = std::exp(values[column] - largest);
                total += values[column];
            }
            for (int column = 0; column < streams; ++column) {
                values[column] = values[column] / total + hc_eps;
            }
        }
        for (int step = 0; step < iterations * 2 - 1; ++step) {
            for (int axis = 0; axis < streams; ++axis) {
                std::array<int, 4> indices{};
                double total = hc_eps;
                for (int index = 0; index < streams; ++index) {
                    indices[index] = 2 * streams +
                                     ((step % 2) ? axis * streams + index : index * streams + axis);
                    total += output[indices[index]];
                }
                for (int index = 0; index < streams; ++index) { output[indices[index]] /= total; }
            }
        }
    }
    return expected;
}

void run_case(int streams, int hidden, int tokens, int iterations, bool graph, bool zero) {
    const int width = streams * hidden, count = (2 + streams) * streams;
    const int input_pitch = width + 5, output_pitch = hidden + 3, fp32_pitch = hidden + 7;
    const float norm_eps = 1e-20F, hc_eps = 1e-6F;
    std::vector<float> residual(static_cast<std::size_t>(width) * tokens),
        mixes(static_cast<std::size_t>(count) * tokens);
    std::vector<float> scale = {0.02F, -0.3F, 0.7F}, base(count), weight(hidden);
    std::vector<float> mix(static_cast<std::size_t>(streams) * tokens),
        block_output(static_cast<std::size_t>(hidden) * tokens);
    std::vector<float> post(mix.size()), comb(static_cast<std::size_t>(streams) * streams * tokens);
    fill_uniform(residual, 4101 + tokens, -4, 4);
    if (zero) { std::fill(residual.begin(), residual.end(), 0.0F); }
    fill_uniform(mixes, 4201 + tokens, -20, 20);
    fill_uniform(base, 4301 + tokens, -2, 2);
    fill_uniform(weight, 4401 + tokens, 0.5F, 1.5F);
    fill_uniform(mix, 4501 + tokens, -1, 1);
    fill_uniform(block_output, 4601 + tokens, -2, 2);
    fill_uniform(post, 4701 + tokens, -2, 2);
    fill_uniform(comb, 4801 + tokens, -1, 1);
    std::vector<float> pitched(static_cast<std::size_t>(input_pitch) * tokens, 1234.F);
    for (int token = 0; token < tokens; ++token) {
        std::copy_n(residual.data() + static_cast<std::size_t>(token) * width, width,
                    pitched.data() + static_cast<std::size_t>(token) * input_pitch);
    }
    auto d_mixes = to_device(mixes), d_scale = to_device(scale), d_base = to_device(base),
         d_weight = to_device(weight);
    auto d_mix = to_device(mix), d_y = to_device(block_output), d_post = to_device(post),
         d_comb = to_device(comb), d_pitched = to_device(pitched);
    GuardedDeviceBuffer d_h(residual.size() * 4), d_pre(mix.size() * 4),
        d_coeff_post(post.size() * 4), d_coeff_comb(comb.size() * 4);
    GuardedDeviceBuffer d_out(static_cast<std::size_t>(output_pitch) * tokens * 2),
        d_out32(static_cast<std::size_t>(fp32_pitch) * tokens * 4);
    GuardedDeviceBuffer d_expand(residual.size() * 4);
    d_h.copy_from_host(residual.data(), residual.size() * 4);
    d_out.fill(0xa5);
    d_out32.fill(0xa5);
    Tensor ht(d_h.data(), DType::FP32, {width, tokens}),
        mt(d_mixes.p, DType::FP32, {count, tokens});
    Tensor st(d_scale.p, DType::FP32, {3}), bt(d_base.p, DType::FP32, {count}),
        wt(d_weight.p, DType::FP32, {hidden});
    Tensor mixt(d_mix.p, DType::FP32, {streams, tokens}), yt(d_y.p, DType::FP32, {hidden, tokens});
    Tensor postt(d_post.p, DType::FP32, {streams, tokens}),
        combt(d_comb.p, DType::FP32, {streams * streams, tokens});
    Tensor pret(d_pre.data(), DType::FP32, {streams, tokens}),
        cp(d_coeff_post.data(), DType::FP32, {streams, tokens});
    Tensor cc(d_coeff_comb.data(), DType::FP32, {streams * streams, tokens});
    Tensor ph(d_pitched.p, DType::FP32, {width, tokens});
    ph.nb[1] = std::int64_t(input_pitch) * 4;
    Tensor out(d_out.data(), DType::BF16, {hidden, tokens});
    out.nb[1] = std::int64_t(output_pitch) * 2;
    Tensor out32(d_out32.data(), DType::FP32, {hidden, tokens});
    out32.nb[1] = std::int64_t(fp32_pitch) * 4;
    Tensor expanded(d_expand.data(), DType::FP32, {width, tokens});
    const auto launch = [&](cudaStream_t stream) {
        ops::manifold_hc_coefficients(ht, mt, st, bt, streams, norm_eps, hc_eps, iterations, pret,
                                      cp, cc, stream);
        ops::manifold_hc_pre_norm(ph, &mixt, wt, streams, norm_eps, out, &out32, stream);
        ops::manifold_hc_expand(yt, streams, expanded, stream);
        ops::manifold_hc_post(yt, postt, combt, streams, ht, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    std::vector<float> actual_pre(mix.size()), actual_post(post.size()), actual_comb(comb.size()),
        actual_h(residual.size()), actual_expanded(residual.size());
    std::vector<std::uint16_t> actual_out(static_cast<std::size_t>(output_pitch) * tokens);
    std::vector<float> actual_out32(static_cast<std::size_t>(fp32_pitch) * tokens);
    d_pre.copy_to_host(actual_pre.data(), actual_pre.size() * 4);
    d_coeff_post.copy_to_host(actual_post.data(), actual_post.size() * 4);
    d_coeff_comb.copy_to_host(actual_comb.data(), actual_comb.size() * 4);
    d_h.copy_to_host(actual_h.data(), actual_h.size() * 4);
    d_expand.copy_to_host(actual_expanded.data(), actual_expanded.size() * 4);
    d_out.copy_to_host(actual_out.data(), actual_out.size() * 2);
    d_out32.copy_to_host(actual_out32.data(), actual_out32.size() * 4);
    const auto reference = coefficients(residual, mixes, scale, base, streams, hidden, tokens,
                                        iterations, norm_eps, hc_eps);
    for (int token = 0; token < tokens; ++token) {
        for (int index = 0; index < count; ++index) {
            const double expected = reference[static_cast<std::size_t>(token) * count + index];
            const double actual =
                index < streams ? actual_pre[static_cast<std::size_t>(token) * streams + index]
                : index < 2 * streams
                    ? actual_post[static_cast<std::size_t>(token) * streams + index - streams]
                    : actual_comb[static_cast<std::size_t>(token) * streams * streams + index -
                                  2 * streams];
            const double ratio = std::abs(actual - expected) / (2e-5 * (1 + std::abs(expected)));
            coefficient_ratio  = std::max(coefficient_ratio, ratio);
            require(ratio <= 1, "manifold HC coefficients differ from independent FP64 oracle");
        }
        std::vector<double> mixed(hidden);
        double squares = 0;
        for (int feature = 0; feature < hidden; ++feature) {
            double value = 0;
            for (int stream = 0; stream < streams; ++stream) {
                value += double(mix[static_cast<std::size_t>(token) * streams + stream]) *
                         residual[(static_cast<std::size_t>(token) * streams + stream) * hidden +
                                  feature];
            }
            mixed[feature] = bf16_to_f32(f32_to_bf16(static_cast<float>(value)));
            squares += mixed[feature] * mixed[feature];
        }
        const double inverse = 1 / std::sqrt(squares / hidden + norm_eps);
        for (int feature = 0; feature < output_pitch; ++feature) {
            const auto index = static_cast<std::size_t>(token) * output_pitch + feature;
            if (feature >= hidden) {
                require(actual_out[index] == 0xa5a5, "manifold HC norm overwrote pitched output");
                continue;
            }
            const double expected = mixed[feature] * inverse * weight[feature];
            const double ratio    = std::abs(bf16_to_f32(actual_out[index]) - expected) /
                                    (2e-6 + std::abs(expected) / 128);
            norm_ratio            = std::max(norm_ratio, ratio);
            if (!(ratio <= 1)) {
                double exact_mixed = 0;
                float fused_mixed  = 0;
                for (int source = 0; source < streams; ++source) {
                    const float factor = mix[static_cast<std::size_t>(token) * streams + source];
                    const float value =
                        residual[(static_cast<std::size_t>(token) * streams + source) * hidden +
                                 feature];
                    exact_mixed += double(factor) * value;
                    fused_mixed = std::fma(factor, value, fused_mixed);
                }
                std::fprintf(stderr,
                             "HC norm S=%d H=%d T=%d token=%d feature=%d got=%.12g expected=%.12g "
                             "ratio=%.12g exact_mix=%.12g fused_mix=%.12g\n",
                             streams, hidden, tokens, token, feature,
                             bf16_to_f32(actual_out[index]), expected, ratio, exact_mixed,
                             fused_mixed);
                throw std::runtime_error("manifold HC norm differs from FP64 oracle");
            }
            const float widened =
                actual_out32[static_cast<std::size_t>(token) * fp32_pitch + feature];
            const float bf16 = bf16_to_f32(actual_out[index]);
            require(std::memcmp(&widened, &bf16, 4) == 0,
                    "manifold HC FP32 output is not exact BF16 widening");
        }
        for (int feature = hidden; feature < fp32_pitch; ++feature) {
            const auto index = static_cast<std::size_t>(token) * fp32_pitch + feature;
            std::uint32_t bits;
            std::memcpy(&bits, &actual_out32[index], 4);
            require(bits == 0xa5a5a5a5U, "manifold HC norm overwrote FP32 pitch padding");
        }
        for (int target = 0; target < streams; ++target) {
            for (int feature = 0; feature < hidden; ++feature) {
                double value = double(post[static_cast<std::size_t>(token) * streams + target]) *
                               block_output[static_cast<std::size_t>(token) * hidden + feature];
                double magnitude = std::abs(value);
                for (int source = 0; source < streams; ++source) {
                    const double product =
                        double(comb[(static_cast<std::size_t>(token) * streams + source) * streams +
                                    target]) *
                        residual[(static_cast<std::size_t>(token) * streams + source) * hidden +
                                 feature];
                    value += product;
                    magnitude += std::abs(product);
                }
                const auto index =
                    (static_cast<std::size_t>(token) * streams + target) * hidden + feature;
                const double bound = std::ldexp(magnitude, -21);
                const double ratio = bound == 0 ? (actual_h[index] == value ? 0 : INFINITY)
                                                : std::abs(actual_h[index] - value) / bound;
                post_ratio         = std::max(post_ratio, ratio);
                require(ratio <= 1, "manifold HC residual update differs from FP64 oracle");
                require(
                    std::memcmp(&actual_expanded[index],
                                &block_output[static_cast<std::size_t>(token) * hidden + feature],
                                4) == 0,
                    "manifold HC expansion is not exact");
            }
        }
    }
    if (graph) {
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        {
            DecodeGraphDefinition definition;
            DecodeGraphExecutable executable;
            definition.capture(stream, [&] { launch(stream); });
            executable.instantiate(definition);
            for (int repeat = 0; repeat < 3; ++repeat) {
                d_h.copy_from_host(residual.data(), residual.size() * 4);
                d_out.fill(0xa5);
                d_out32.fill(0xa5);
                executable.launch(stream);
                cuda_synchronize(stream);
                std::vector<float> replay_h(residual.size()), replay_comb(comb.size());
                std::vector<std::uint16_t> replay_out(actual_out.size());
                d_h.copy_to_host(replay_h.data(), replay_h.size() * 4);
                d_coeff_comb.copy_to_host(replay_comb.data(), replay_comb.size() * 4);
                d_out.copy_to_host(replay_out.data(), replay_out.size() * 2);
                require(replay_h == actual_h && replay_comb == actual_comb &&
                            replay_out == actual_out,
                        "manifold HC graph replay changed output");
            }
        }
        cuda_check(cudaStreamDestroy(stream), "destroy stream");
    }
    DeviceBuffer single_h(static_cast<std::size_t>(width) * 4);
    Tensor single_ht(single_h.p, DType::FP32, {width, 1});
    for (int token : {0, tokens / 2, tokens - 1}) {
        single_h.copy_from_host(residual.data() + static_cast<std::size_t>(token) * width,
                                width * 4);
        auto single_mixes = mt.slice(1, token, 1), single_pre = pret.slice(1, token, 1);
        auto single_cp = cp.slice(1, token, 1), single_cc = cc.slice(1, token, 1);
        ops::manifold_hc_coefficients(single_ht, single_mixes, st, bt, streams, norm_eps, hc_eps,
                                      iterations, single_pre, single_cp, single_cc, nullptr);
        auto single_ph = ph.slice(1, token, 1), single_mix = mixt.slice(1, token, 1);
        auto single_out = out.slice(1, token, 1), single_out32 = out32.slice(1, token, 1);
        ops::manifold_hc_pre_norm(single_ph, &single_mix, wt, streams, norm_eps, single_out,
                                  &single_out32, nullptr);
        auto single_y = yt.slice(1, token, 1), single_post = postt.slice(1, token, 1),
             single_comb = combt.slice(1, token, 1);
        ops::manifold_hc_post(single_y, single_post, single_comb, streams, single_ht, nullptr);
        cuda_synchronize();
        const auto actual_single = from_device<float>(single_h, width);
        require(std::memcmp(actual_single.data(),
                            actual_h.data() + static_cast<std::size_t>(token) * width,
                            width * 4) == 0,
                "manifold HC residual depends on batch extent");
    }
    std::vector<float> checked_pre(actual_pre.size()), checked_cp(actual_post.size()),
        checked_cc(actual_comb.size());
    std::vector<std::uint16_t> checked_norm(actual_out.size());
    d_pre.copy_to_host(checked_pre.data(), checked_pre.size() * 4);
    d_coeff_post.copy_to_host(checked_cp.data(), checked_cp.size() * 4);
    d_coeff_comb.copy_to_host(checked_cc.data(), checked_cc.size() * 4);
    d_out.copy_to_host(checked_norm.data(), checked_norm.size() * 2);
    require(checked_pre == actual_pre && checked_cp == actual_post && checked_cc == actual_comb &&
                checked_norm == actual_out,
            "manifold HC coefficients or normalization depend on batch extent");
    ops::manifold_hc_pre_norm(ph, nullptr, wt, streams, norm_eps, out, nullptr, nullptr);
    cuda_synchronize();
    std::vector<std::uint16_t> stream_zero(actual_out.size());
    d_out.copy_to_host(stream_zero.data(), stream_zero.size() * 2);
    for (int token = 0; token < tokens; ++token) {
        double sum = 0;
        for (int feature = 0; feature < hidden; ++feature) {
            const double value = bf16_to_f32(
                f32_to_bf16(residual[static_cast<std::size_t>(token) * width + feature]));
            sum += value * value;
        }
        for (int feature = 0; feature < hidden; ++feature) {
            const double value = bf16_to_f32(
                f32_to_bf16(residual[static_cast<std::size_t>(token) * width + feature]));
            const double expected = value / std::sqrt(sum / hidden + norm_eps) * weight[feature];
            const double ratio =
                std::abs(
                    bf16_to_f32(
                        stream_zero[static_cast<std::size_t>(token) * output_pitch + feature]) -
                    expected) /
                (2e-6 + std::abs(expected) / 128);
            require(ratio <= 1, "manifold HC null mix did not normalize stream zero");
        }
    }
    require(from_device<float>(d_pitched, pitched.size()) == pitched &&
                from_device<float>(d_mixes, mixes.size()) == mixes &&
                from_device<float>(d_mix, mix.size()) == mix &&
                from_device<float>(d_weight, weight.size()) == weight &&
                from_device<float>(d_post, post.size()) == post &&
                from_device<float>(d_comb, comb.size()) == comb &&
                from_device<float>(d_y, block_output.size()) == block_output &&
                from_device<float>(d_scale, scale.size()) == scale &&
                from_device<float>(d_base, base.size()) == base,
            "manifold HC modified a read-only input");
    for (auto* guarded :
         {&d_h, &d_pre, &d_coeff_post, &d_coeff_comb, &d_out, &d_out32, &d_expand}) {
        require(guarded->verify_guards("manifold HC") == 0, "manifold HC guard corrupted");
    }
    rejects([&] {
        ops::manifold_hc_coefficients(ht, mt, st, bt, streams, norm_eps, hc_eps, 0, pret, cp, cc,
                                      nullptr);
    });
    rejects([&] { ops::manifold_hc_pre_norm(ph, &mixt, wt, streams, -1, out, &out32, nullptr); });
    auto bad  = out;
    bad.dtype = DType::FP32;
    rejects(
        [&] { ops::manifold_hc_pre_norm(ph, &mixt, wt, streams, norm_eps, bad, &out32, nullptr); });
    rejects([&] { ops::manifold_hc_post(yt, postt, combt, 5, ht, nullptr); });
    rejects([&] { ops::manifold_hc_expand(yt, 0, ht, nullptr); });
    std::printf("manifold HC S=%d H=%d T=%d iterations=%d zero=%d graph=%d: PASS\n", streams,
                hidden, tokens, iterations, zero, graph);
}

}

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        const auto* selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        cuda_check(cudaSetDevice(selected ? std::stoi(selected) : 0), "select CUDA device");
        for (int streams : {1, 2, 3, 4}) {
            run_case(streams, 7, 1, 1, false, false);
            run_case(streams, 1280, 9, 2, true, false);
            run_case(streams, 5120, 17, 20, true, false);
        }
        run_case(4, 5120, 257, 20, false, false);
        run_case(1, 1, 65537, 2, true, false);
        run_case(4, 7, 2, 20, true, true);
        std::printf("manifold HC FP64 qualification: PASS; worst ratios coefficients=%.9g "
                    "norm=%.9g post=%.9g\n",
                    coefficient_ratio, norm_ratio, post_ratio);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
