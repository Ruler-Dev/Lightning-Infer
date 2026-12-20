#include "core/device.h"
#include "kernels/qsa/qsa.h"
#include "model/state.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace qwengine::kernels;

namespace {

void run_case(int ctx_len, int T, bool sparse) {
    constexpr int kQHeads = 16;
    constexpr int kKvHeads = 2;
    constexpr int kD = 256;
    constexpr int kQkvCols = 9216;  // 16*2*256 (q+gate) + 2*256 (k) + 2*256 (v)

    std::mt19937 rng(100 + ctx_len + T);
    std::normal_distribution<float> dist(0.0f, 0.7f);

    std::vector<__nv_bfloat16> h_k(std::size_t(ctx_len) * kKvHeads * kD);
    std::vector<__nv_bfloat16> h_v(std::size_t(ctx_len) * kKvHeads * kD);
    std::vector<__nv_bfloat16> h_q(std::size_t(T) * kQHeads * kD);
    std::vector<__nv_bfloat16> h_qkv(std::size_t(T) * kQkvCols, __float2bfloat16_rn(0.0f));
    for (auto& x : h_k) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_v) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_q) x = __float2bfloat16_rn(dist(rng));
    // Put gate = 0.5f in qkv (cols h*512 + 256 .. h*512 + 511)
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < kQHeads; ++h) {
            for (int d = 0; d < kD; ++d) {
                h_qkv[std::size_t(t) * kQkvCols + h * 512 + 256 + d] = __float2bfloat16_rn(0.5f);
            }
        }
    }

    std::vector<int32_t> h_all_pos(ctx_len);
    for (int i = 0; i < ctx_len; ++i) h_all_pos[i] = i;
    std::vector<int32_t> h_q_pos(T);
    for (int t = 0; t < T; ++t) h_q_pos[t] = ctx_len - T + t;

    std::vector<int32_t> h_sel(std::size_t(T) * 512, 0);
    std::vector<int32_t> h_cnt(T, 0);
    if (sparse) {
        const int blocks = (ctx_len - 16) / 4;
        for (int t = 0; t < T; ++t) {
            h_cnt[t] = std::min(512, blocks);
            for (int b = 0; b < h_cnt[t]; ++b) h_sel[std::size_t(t) * 512 + b] = b;
        }
    }

    const size_t bf16_bytes = qsa_kv_layer_bytes(QsaKvFormat::BF16, ctx_len);
    const size_t k4v4_bytes = qsa_kv_layer_bytes(QsaKvFormat::K4V4, ctx_len);
    const size_t k8v8_bytes = qsa_kv_layer_bytes(QsaKvFormat::K8V8, ctx_len);
    const size_t ws_bytes   = qsa_attention_workspace_bytes(T);

    void *d_bf16_buf = nullptr, *d_k4v4_buf = nullptr, *d_k8v8_buf = nullptr, *d_ws = nullptr;
    __nv_bfloat16 *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_qkv = nullptr;
    __nv_bfloat16 *d_out_bf16 = nullptr, *d_out_k4v4 = nullptr, *d_out_k8v8 = nullptr;
    int32_t *d_all_pos = nullptr, *d_q_pos = nullptr, *d_sel = nullptr, *d_cnt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_bf16_buf, bf16_bytes));
    CUDA_CHECK(cudaMalloc(&d_k4v4_buf, k4v4_bytes));
    CUDA_CHECK(cudaMalloc(&d_k8v8_buf, k8v8_bytes));
    CUDA_CHECK(cudaMalloc(&d_ws, std::max<size_t>(ws_bytes, 256)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out_bf16, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out_k4v4, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out_k8v8, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_all_pos, h_all_pos.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_q_pos, h_q_pos.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sel, h_sel.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_cnt, h_cnt.size() * 4));

    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_all_pos, h_all_pos.data(), h_all_pos.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_pos, h_q_pos.data(), h_q_pos.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * 4, cudaMemcpyHostToDevice));

    QsaKvCache c_bf16 = qsa_kv_cache_view(QsaKvFormat::BF16, d_bf16_buf, ctx_len);
    QsaKvCache c_k4v4 = qsa_kv_cache_view(QsaKvFormat::K4V4, d_k4v4_buf, ctx_len);
    QsaKvCache c_k8v8 = qsa_kv_cache_view(QsaKvFormat::K8V8, d_k8v8_buf, ctx_len);

    qsa_kv_append(c_bf16, d_k, d_v, kKvHeads * kD, d_all_pos, ctx_len, nullptr);
    qsa_kv_append(c_k4v4, d_k, d_v, kKvHeads * kD, d_all_pos, ctx_len, nullptr);
    qsa_kv_append(c_k8v8, d_k, d_v, kKvHeads * kD, d_all_pos, ctx_len, nullptr);

    qsa_attention(c_bf16, d_q, d_qkv, d_q_pos, d_sel, d_cnt, T, d_ws, ws_bytes, d_out_bf16, nullptr);
    qsa_attention(c_k4v4, d_q, d_qkv, d_q_pos, d_sel, d_cnt, T, d_ws, ws_bytes, d_out_k4v4, nullptr);
    qsa_attention(c_k8v8, d_q, d_qkv, d_q_pos, d_sel, d_cnt, T, d_ws, ws_bytes, d_out_k8v8, nullptr,
                  ctx_len - T);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_ob(h_q.size()), h_o4(h_q.size()), h_o8(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_ob.data(), d_out_bf16, h_ob.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_o4.data(), d_out_k4v4, h_o4.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_o8.data(), d_out_k8v8, h_o8.size() * 2, cudaMemcpyDeviceToHost));

    double err2 = 0.0, err8 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < h_ob.size(); ++i) {
        const double rb = double(__bfloat162float(h_ob[i]));
        const double r4 = double(__bfloat162float(h_o4[i]));
        const double r8 = double(__bfloat162float(h_o8[i]));
        err2 += (r4 - rb) * (r4 - rb);
        err8 += (r8 - rb) * (r8 - rb);
        ref2 += rb * rb;
    }
    const double rel_rmse  = std::sqrt(err2 / std::max(ref2, 1e-12));
    const double rel_rmse8 = std::sqrt(err8 / std::max(ref2, 1e-12));
    std::cout << "K4V4 ctx=" << ctx_len << " T=" << T << " sparse=" << sparse
              << " rel_rmse=" << rel_rmse << " K8V8_rmse=" << rel_rmse8
              << " bytes/tok=" << qsa_kv_bytes_per_token(QsaKvFormat::K4V4) << "\n";
    if (rel_rmse > 0.15 || std::isnan(rel_rmse) || rel_rmse8 > 0.05 || std::isnan(rel_rmse8)) {
        std::cerr << "FAIL: rel_rmse too high!\n";
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_bf16_buf));
    CUDA_CHECK(cudaFree(d_k4v4_buf));
    CUDA_CHECK(cudaFree(d_k8v8_buf));
    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_out_bf16));
    CUDA_CHECK(cudaFree(d_out_k4v4));
    CUDA_CHECK(cudaFree(d_out_k8v8));
    CUDA_CHECK(cudaFree(d_all_pos));
    CUDA_CHECK(cudaFree(d_q_pos));
    CUDA_CHECK(cudaFree(d_sel));
    CUDA_CHECK(cudaFree(d_cnt));
}

void test_fused_append_parity(QsaKvFormat fmt, const char* name, int kT) {
    constexpr int kQHeads  = 16;
    constexpr int kKvHeads = 2;
    constexpr int kD       = 256;
    constexpr int kQkvCols = 9216;
    constexpr int kCap     = 256;

    std::mt19937 rng(42 + int(fmt) + kT * 17);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<__nv_bfloat16> h_qkv(std::size_t(kT) * kQkvCols);
    for (auto& x : h_qkv) x = __float2bfloat16_rn(dist(rng));
    std::vector<float> h_qn(kD), h_kn(kD);
    for (int i = 0; i < kD; ++i) {
        h_qn[std::size_t(i)] = 0.8f + 0.002f * float(i);
        h_kn[std::size_t(i)] = 1.1f - 0.001f * float(i);
    }
    std::vector<int32_t> h_pos(kT);
    for (int t = 0; t < kT; ++t) h_pos[std::size_t(t)] = 117 + t;

    const size_t kv_bytes = qsa_kv_layer_bytes(fmt, kCap);
    void *d_ref = nullptr, *d_fused = nullptr;
    __nv_bfloat16 *d_qkv = nullptr, *d_q_ref = nullptr, *d_q_fused = nullptr, *d_k_scr = nullptr;
    float *d_qn = nullptr, *d_kn = nullptr;
    int32_t* d_pos = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ref, kv_bytes));
    CUDA_CHECK(cudaMalloc(&d_fused, kv_bytes));
    CUDA_CHECK(cudaMemset(d_ref, 0, kv_bytes));
    CUDA_CHECK(cudaMemset(d_fused, 0, kv_bytes));
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_q_ref, std::size_t(kT) * kQHeads * kD * 2));
    CUDA_CHECK(cudaMalloc(&d_q_fused, std::size_t(kT) * kQHeads * kD * 2));
    CUDA_CHECK(cudaMalloc(&d_k_scr, std::size_t(kT) * kKvHeads * kD * 2));
    CUDA_CHECK(cudaMalloc(&d_qn, kD * 4));
    CUDA_CHECK(cudaMalloc(&d_kn, kD * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, kT * 4));

    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), kD * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), kD * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), kT * 4, cudaMemcpyHostToDevice));

    QsaKvCache c_ref   = qsa_kv_cache_view(fmt, d_ref, kCap);
    QsaKvCache c_fused = qsa_kv_cache_view(fmt, d_fused, kCap);

    qsa_qk_norm_rope(d_qkv, d_qn, d_kn, d_pos, kT, d_q_ref, d_k_scr, nullptr);
    qsa_kv_append(c_ref, d_k_scr, d_qkv + (kQHeads * 2 + kKvHeads) * kD, kQkvCols, d_pos, kT,
                  nullptr);
    qsa_qk_norm_rope_kv_append(c_fused, d_qkv, d_qn, d_kn, d_pos, kT, d_q_fused, nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> hb_ref(kv_bytes), hb_fused(kv_bytes);
    std::vector<uint16_t> hq_ref(std::size_t(kT) * kQHeads * kD),
        hq_fused(std::size_t(kT) * kQHeads * kD);
    CUDA_CHECK(cudaMemcpy(hb_ref.data(), d_ref, kv_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb_fused.data(), d_fused, kv_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hq_ref.data(), d_q_ref, hq_ref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hq_fused.data(), d_q_fused, hq_fused.size() * 2, cudaMemcpyDeviceToHost));

    if (hb_ref != hb_fused || hq_ref != hq_fused) {
        std::cerr << "FAIL: fused qsa_qk_norm_rope_kv_append mismatch for " << name << " T=" << kT << "\n";
        std::exit(1);
    }
    std::cout << "PASS fused qsa_qk_norm_rope_kv_append (" << name << ", T=" << kT << "): BIT-EXACT\n";

    CUDA_CHECK(cudaFree(d_ref));
    CUDA_CHECK(cudaFree(d_fused));
    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_q_ref));
    CUDA_CHECK(cudaFree(d_q_fused));
    CUDA_CHECK(cudaFree(d_k_scr));
    CUDA_CHECK(cudaFree(d_qn));
    CUDA_CHECK(cudaFree(d_kn));
    CUDA_CHECK(cudaFree(d_pos));
}

void test_state_vmm_demand_paging() {
    qwengine::model::StateOptions sopt;
    sopt.max_context = 65536;
    sopt.kv_format   = QsaKvFormat::K8V8;
    sopt.has_mtp     = false;
    sopt.has_dflash  = true;

    qwengine::model::ModelState st(sopt);
    if (!st.is_vmm()) {
        std::cout << "SKIP state_vmm (VMM not supported on this device)\n";
        return;
    }
    const std::size_t init_mapped = st.mapped_bytes();
    if (init_mapped >= st.bytes() / 2) {
        std::cerr << "FAIL: VMM initial mapped bytes too large (" << init_mapped << " vs "
                  << st.bytes() << ")\n";
        std::exit(1);
    }
    st.reset(nullptr);
    st.ensure_capacity(20000);
    if (st.mapped_tokens() < 20000 || st.mapped_bytes() <= init_mapped) {
        std::cerr << "FAIL: VMM did not grow on ensure_capacity(20000)\n";
        std::exit(1);
    }
    // Verify newly mapped KV and block_keys pages at position 19999 are writable & readable.
    constexpr int32_t kPos = 19999;
    std::vector<int32_t> h_pos = {kPos};
    std::vector<uint16_t> h_qkv(13312, 0x3f80);
    std::vector<float> h_norm(256, 1.0f);
    int32_t* d_pos = nullptr;
    __nv_bfloat16 *d_qkv = nullptr, *d_q = nullptr;
    float* d_norm = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_q, 24 * 256 * 2));
    CUDA_CHECK(cudaMalloc(&d_norm, 256 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm, h_norm.data(), 256 * sizeof(float), cudaMemcpyHostToDevice));
    for (int i = 0; i < 10; ++i) {
        qsa_qk_norm_rope_kv_append(st.qsa(i).kv, d_qkv, d_norm, d_norm, d_pos, 1, d_q, nullptr,
                                   nullptr);
        uint16_t pat = uint16_t(0x4000 + i);
        CUDA_CHECK(cudaMemcpy(st.qsa(i).block_keys + std::size_t(kPos / 4) * 128, &pat, 2,
                              cudaMemcpyHostToDevice));
        uint16_t got = 0;
        CUDA_CHECK(cudaMemcpy(&got, st.qsa(i).block_keys + std::size_t(kPos / 4) * 128, 2,
                              cudaMemcpyDeviceToHost));
        if (got != pat) {
            std::cerr << "FAIL: VMM block_keys readback mismatch\n";
            std::exit(1);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    st.reset(nullptr);
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_norm));
    std::cout << "PASS state_vmm_demand_paging: init " << (init_mapped >> 20) << " MiB -> 20K "
              << (st.mapped_bytes() >> 20) << " MiB / " << (st.bytes() >> 20) << " MiB reserved\n";
}

}  // namespace

int main() {
    run_case(128, 1, false);
    run_case(128, 6, false);
    run_case(128, 32, false);
    run_case(2560, 1, true);
    run_case(2560, 6, true);
    run_case(2560, 32, true);
    for (int t : {8, 73}) {
        test_fused_append_parity(QsaKvFormat::K8V8, "K8V8", t);
        test_fused_append_parity(QsaKvFormat::K8V4, "K8V4", t);
        test_fused_append_parity(QsaKvFormat::K4V4, "K4V4", t);
        test_fused_append_parity(QsaKvFormat::BF16, "BF16", t);
    }
    test_state_vmm_demand_paging();
    std::cout << "ALL K4V4 TESTS PASSED\n";
    return 0;
}
