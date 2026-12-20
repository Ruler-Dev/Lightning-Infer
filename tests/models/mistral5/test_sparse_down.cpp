// Offline Q2_K sparse-layout experiment. The live model always retains
// original GGUF bytes. Measure the layout separately from its conversion.
#include "models/deepseek_v41/cpu/canonical_team.h"
#include "models/mistral5/cpu/expert.h"
#include "ops/linear/gguf/blocks_cpu.h"
#include "ggml_x86_iq_kernels.h"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace infernix;
namespace team = infernix::models::deepseek_v41::cpu::detail;
namespace {
constexpr int N = 1536, B = 28, K = B*256, E = 36;
constexpr int matrix = N*B*84;
struct Q8 { float d; signed char q[256]; short sums[16]; };
static_assert(sizeof(Q8)==292);
using Byte = unsigned char;
using Clock = std::chrono::steady_clock;
struct Inputs {
    std::vector<Byte> raw, packed;
    std::array<Q8, B> y{};
    mutable std::vector<float> out;
    int expert = 0;
    Inputs(): raw(E*matrix), packed(E*matrix), out(E*N) {}
};

// T rows per panel. The scale/min bytes are interleaved by pairs to
// reproduce the eight integer min contributions of the original dot.
// In a 32-row subpanel, each byte holds the same column of four rows
// spaced eight apart. Four adjacent columns form a single maddubs group.
template<int T>
void pack(const Byte* src, Byte* dest) {
    for (int r=0; r<N; ++r) {
        const int row = r%T, panel = r/T;
        for (int b=0; b<B; ++b) {
            auto* p = dest + (panel*B+b)*T*84;
            const auto* w = src + (r*B+b)*84;
            std::memcpy(p+2*row, w+80, 2);
            std::memcpy(p+2*T+2*row, w+82, 2);
            for (int j=0; j<8; ++j) {
                std::memcpy(p+(4+2*j)*T+2*row, w+2*j, 2);
            }
            for (int l=0; l<8; ++l) {
                for (int j=0; j<8; ++j) {
                    auto* codes = p + (20+l*8+j)*T + 32*(row/32) + 4*(row%8);
                    for (int k=0; k<4; ++k) {
                        const int code = (w[16+(j/4)*32+4*l+k] >> (2*(j%4)))&3;
                        if ((row/8)%4==0) { codes[k]=0; }
                        codes[k] |= static_cast<Byte>(code << (2*((row/8)%4)));
                    }
                }
            }
        }
    }
}

inline __m256i load8(const Byte* p) {
    return _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}
inline __m256 half8(const Byte* p) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}
template<int Shift>
inline void accumulate(__m256i v, __m256i q, const Byte* scale, int odd, __m256i& result) {
    const auto codes = _mm256_and_si256(_mm256_srli_epi16(v,Shift),_mm256_set1_epi8(3));
    const auto s = load8(scale);
    const auto nibble = _mm256_and_si256(odd ? _mm256_srli_epi32(s,8) : s,_mm256_set1_epi32(15));
    const auto both = _mm256_or_si256(nibble,_mm256_slli_epi32(nibble,16));
    result = _mm256_add_epi32(result,_mm256_madd_epi16(_mm256_maddubs_epi16(codes,q),both));
}

template<int T, bool Skip>
void sparse(const void* ptr, std::size_t item) noexcept {
    const auto& job = *static_cast<const Inputs*>(ptr);
    const int first = job.expert*N + static_cast<int>(item)*T;
    const auto* base = job.packed.data()+first*B*84;
    alignas(32) float sum[8][T]{};
    for (int b=0; b<B; ++b) {
        const auto& y = job.y[b];
        if (y.d==0) { continue; }
        const auto* p = base+b*T*84;
        const auto yd = _mm256_set1_ps(y.d);
        for (int l=0; l<8; ++l) {
            __m256i partial[T/8]{};
            for (int j=0; j<8; ++j) {
                int word;
                std::memcpy(&word,y.q+j*32+l*4,4);
                if (Skip && word==0) { continue; }
                const auto q = _mm256_set1_epi32(word);
                for (int r=0; r<T; r+=32) {
                    const auto* sc = p + (4+j*2)*T + 2*r;
                    const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+(20+l*8+j)*T+r));
                    accumulate<0>(v,q,sc,l/4,partial[r/8]);
                    accumulate<2>(v,q,sc+16,l/4,partial[r/8+1]);
                    accumulate<4>(v,q,sc+32,l/4,partial[r/8+2]);
                    accumulate<6>(v,q,sc+48,l/4,partial[r/8+3]);
                }
            }
            int pair;
            std::memcpy(&pair,y.sums+2*l,4);
            for (int r=0; r<T; r+=8) {
                const auto sm = load8(p+(4+l*2)*T+2*r);
                const auto minima = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(sm,4),_mm256_set1_epi32(15)),
                    _mm256_slli_epi32(_mm256_srli_epi32(sm,12),16));
                const auto m = _mm256_madd_epi16(minima,_mm256_set1_epi32(pair));
                auto a = _mm256_load_ps(sum[l]+r);
                a = _mm256_fnmadd_ps(_mm256_mul_ps(yd,half8(p+2*T+2*r)),_mm256_cvtepi32_ps(m),a);
                a = _mm256_fmadd_ps(_mm256_mul_ps(yd,half8(p+2*r)),_mm256_cvtepi32_ps(partial[r/8]),a);
                _mm256_store_ps(sum[l]+r,a);
            }
        }
    }
    for (int r=0; r<T; ++r) {
        const auto part = [&](int i){ return sum[i+4][r]+sum[i][r]; };
        job.out[first+r] = (part(0)+part(2))+(part(1)+part(3));
    }
}

void dense(const void* ptr, std::size_t item) noexcept {
    const auto& job = *static_cast<const Inputs*>(ptr);
    const int first = job.expert*N + static_cast<int>(item)*32;
    for (int r=first; r<first+32; ++r) {
        infernix_ggml_vec_dot_q2_K_q8_K(K,&job.out[r],0,job.raw.data()+r*B*84,0,job.y.data(),0,1);
    }
}

template<int T, bool Skip>
void measure(Inputs& x, const std::vector<float>& ref) {
    const auto begin = Clock::now();
    if constexpr (T>0) {
        pack<T>(x.raw.data(),x.packed.data());
        for (int e=1; e<E; ++e) { std::memcpy(x.packed.data()+e*matrix,x.packed.data(),matrix); }
    }
    const auto compute = T>0 ? Clock::now() : begin;
    std::vector<double> times;
    team::TeamPhase phase{};
    phase.context = &x;
    if constexpr (T>0) { phase.items = N/T*6; phase.run = sparse<T,Skip>; }
    else { phase.items = N/32*6; phase.run = dense; }
    for (int i=0; i<26; ++i) {
        x.expert = (i%6)*6;
        const auto start = Clock::now();
        team::team_run(11,std::span(&phase,1));
        if (i>=2) { times.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count()/6); }
        if (std::memcmp(x.out.data()+x.expert*N,ref.data(),N*sizeof(float))) {
            throw std::runtime_error("sparse dot differs from original AVX2 bits");
        }
    }
    std::sort(times.begin(),times.end());
    std::cout << "T " << T << " skip " << Skip << " us/expert " << (times[11]+times[12])/2
              << " layout_ms " << std::chrono::duration<double,std::milli>(compute-begin).count() << std::endl;
}
} // namespace

int main() try {
    if (!models::mistral5::cpu::available()) { return 77; }
    Inputs x;
    std::mt19937 rng(5102);
    for (int i=0; i<matrix; ++i) { x.raw[i] = static_cast<Byte>(rng()); }
    for (int i=0; i<N*B; ++i) {
        for (int k : {81,83}) { x.raw[i*84+k] = static_cast<Byte>(0x20+rng()%12); }
    }
    for (int e=1; e<E; ++e) { std::memcpy(x.raw.data()+e*matrix,x.raw.data(),matrix); }
    std::vector<float> weights(N*K), ref(N);
    ops::gguf::decode_blocks(QType::GGUF_Q2_K, std::as_bytes(std::span(x.raw).first(matrix)),weights);
    for (const int density : {5,13,25,50}) {
        for (auto& block : x.y) {
            block = {};
            block.d = -0.03125F;
            for (int i=0;i<256;++i) {
                if (rng()%100 < density) { block.q[i] = static_cast<signed char>(-1-int(rng()%127)); }
                block.sums[i/16] += block.q[i];
            }
        }
        x.expert=0;
        for (int i=0; i<N/32; ++i) { dense(&x,i); }
        std::copy_n(x.out.begin(),N,ref.begin());
        double norm=0, err=0;
        for (int r=0; r<N; ++r) {
            double dot=0;
            for (int k=0;k<K;++k) { dot+=double(weights[r*K+k])*x.y[k/256].d*x.y[k/256].q[k%256]; }
            norm+=dot*dot;
            err+=(dot-ref[r])*(dot-ref[r]);
        }
        const double rel = std::sqrt(err/norm);
        if (!(rel<1e-5)) { throw std::runtime_error("FP64 mismatch"); }
        std::cout << "density " << density << " FP64 relative " << rel << std::endl;
        measure<0,false>(x,ref);
        measure<32,false>(x,ref); measure<32,true>(x,ref);
        measure<64,false>(x,ref); measure<64,true>(x,ref);
        measure<128,false>(x,ref); measure<128,true>(x,ref);
    }
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << std::endl; return 1; }
