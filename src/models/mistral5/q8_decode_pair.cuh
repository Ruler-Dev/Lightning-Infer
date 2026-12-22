#pragma once

// Included by kernels.cu inside infernix::models::mistral5::kernels.
namespace {

// The two inputs use the same Q8_0 record. Keep the wide single-token
// kernel's order within each dot, each shuffle tree and the final warp sum.
// A physical warp may handle several 1024-column groups for wide projections.
// Store each group separately so this never changes the reduction tree.
template<bool Packed, int Loads = 0, int tile = 8>
__global__ void __launch_bounds__(256) q8_pair_kernel(const unsigned char* weight, int rows, int blocks,
                                                     const float* x, float* out) {
    __shared__ float2 partial[tile][33];
    const int lane = threadIdx.x & 31;
    const int groups = (blocks + 31) / 32;
    const int first = blockIdx.x * tile;
    for (int group = threadIdx.x >> 5; group < groups; group += blockDim.x >> 5) {
        const int block = group * 32 + lane;
        const bool active = block < blocks;
        const bool odd = block & 1;
        float a[32], b[32];
        if constexpr (Loads & 1) {
            const auto* v = reinterpret_cast<const float4*>(x);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const auto u = active ? v[block*8+k] : make_float4(0,0,0,0);
                const auto w = active ? v[(blocks+block)*8+k] : make_float4(0,0,0,0);
                a[4*k] = u.x; a[4*k+1] = u.y; a[4*k+2] = u.z; a[4*k+3] = u.w;
                b[4*k] = w.x; b[4*k+1] = w.y; b[4*k+2] = w.z; b[4*k+3] = w.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                a[i] = active ? x[block * 32 + i] : 0.0F;
                b[i] = active ? x[(blocks + block) * 32 + i] : 0.0F;
            }
        }
#pragma unroll 2
        for (int r = 0; r < tile; ++r) {
            const int row = first + r;
            float va = 0.0F, vb = 0.0F;
            if (active && row < rows) {
                const long long index = static_cast<long long>(row) * blocks + block;
                unsigned qs[8];
                float scale;
                if constexpr (Packed) {
                    // Strata's two-plane layout, retaining the FP32 dot and reduction tree.
                    const auto* values = reinterpret_cast<const uint4*>(weight) + 2 * index;
                    const auto* scales = reinterpret_cast<const unsigned short*>(
                        weight + 32LL * rows * blocks);
                    const uint4 lo = values[0], hi = values[1];
                    qs[0] = lo.x; qs[1] = lo.y; qs[2] = lo.z; qs[3] = lo.w;
                    qs[4] = hi.x; qs[5] = hi.y; qs[6] = hi.z; qs[7] = hi.w;
                    scale = __half2float(__ushort_as_half(scales[index]));
                } else if constexpr (Loads & 2) {
                    const auto* p = reinterpret_cast<const uint4*>(weight) + (index*17)/8;
                    const uint4 u=p[0], v=p[1], w=p[2];
                    const unsigned words[12] = {u.x,u.y,u.z,u.w,v.x,v.y,v.z,v.w,w.x,w.y,w.z,w.w};
                    unsigned aligned[9];
#pragma unroll
                    for (int i=0; i<9; ++i) {
                        const unsigned lo = (lane&2) ? words[i+1] : words[i];
                        const unsigned hi = (lane&2) ? words[i+3] : words[i+2];
                        aligned[i] = (lane&4) ? hi : lo;
                    }
                    const unsigned scale_bits = aligned[0] >> ((lane&1)*16);
                    scale = __half2float(__ushort_as_half(static_cast<unsigned short>(scale_bits)));
#pragma unroll
                    for (int k=0; k<8; ++k) {
                        qs[k] = __funnelshift_rc(aligned[k],aligned[k+1],16+(lane&1)*16);
                    }
                } else {
                    // Even records borrow the next scale, odd records the preceding two bytes.
                    const auto* w = reinterpret_cast<const unsigned*>(weight + index * 34 - (odd ? 2 : 0));
                    unsigned words[9];
#pragma unroll
                    for (int i = 0; i < 9; ++i) { words[i] = w[i]; }
                    scale = __half2float(__ushort_as_half(static_cast<unsigned short>(odd ? words[0] >> 16 : words[0])));
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        qs[k] = odd ? words[k + 1] : (words[k] >> 16) | (words[k + 1] << 16);
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const unsigned q = qs[k];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float v = static_cast<float>(static_cast<signed char>((q >> (8 * j)) & 255U));
                        va += v * a[4 * k + j];
                        vb += v * b[4 * k + j];
                    }
                }
                va = scale * va;
                vb = scale * vb;
            }
            for (int d = 16; d > 0; d >>= 1) {
                va += __shfl_down_sync(0xffffffffU, va, d);
                vb += __shfl_down_sync(0xffffffffU, vb, d);
            }
            if (lane == 0) { partial[r][group] = make_float2(va, vb); }
        }
    }
    __syncthreads();
    const int row = first + threadIdx.x;
    if (threadIdx.x < tile && row < rows) {
        float va = 0.0F, vb = 0.0F;
        for (int group = 0; group < groups; ++group) {
            const float2 pair = partial[threadIdx.x][group];
            va += pair.x;
            vb += pair.y;
        }
        out[row] = va;
        out[rows + row] = vb;
    }
}

} // namespace

void matvec_q8_0_pair(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream) {
    static const int mode = [] {
        const auto* value = std::getenv("INFERNIX_M5_PAIR_LOAD");
        return value && *value >= '1' && *value <= '8' ? *value-'0' : 0;
    }();
    matvec_q8_0_pair_variant(weight,rows,cols,x,out,stream,mode);
}

void matvec_q8_0_pair_variant(const void* weight, int rows, int cols, const float* x, float* out,
                              cudaStream_t stream, int variant) {
    const int blocks = cols / 32, groups = (blocks + 31) / 32;
    if (cols % 64 || groups > 32 || reinterpret_cast<std::uintptr_t>(weight) % 4) {
        matvec_q8_0(weight, rows, cols, x, out, stream);
        matvec_q8_0(weight, rows, cols, x + cols, out + rows, stream);
        return;
    }
    // On both SM120 devices 12 rows win on these common dense projections.
    // Keep eight rows for short outputs and unmeasured shapes.
    if (variant == 8) {
        variant = ((cols == 5632 && (rows == 5632 || rows == 7168)) ||
                   (cols == 7168 && rows == 5632)) ? 7 : 1;
    }
    const int warps = groups < 8 ? groups : 8;
    // Three 16-byte reads stay inside each row when it has a whole
    // number of 8-record groups. Keep the unaligned fallback otherwise.
    if (cols%256 || reinterpret_cast<std::uintptr_t>(weight)%16 || reinterpret_cast<std::uintptr_t>(x)%16) {
        variant = 0;
    }
    const auto* src = static_cast<const unsigned char*>(weight);
    switch (variant) {
    case 1: q8_pair_kernel<false,1><<<(rows+7)/8, warps*32, 0, stream>>>(src,rows,blocks,x,out); break;
    case 2: q8_pair_kernel<false,2><<<(rows+7)/8, warps*32, 0, stream>>>(src,rows,blocks,x,out); break;
    case 3: q8_pair_kernel<false,3><<<(rows+7)/8, warps*32, 0, stream>>>(src,rows,blocks,x,out); break;
    case 4: q8_pair_kernel<false,3,4><<<(rows+3)/4, warps*32, 0, stream>>>(src,rows,blocks,x,out); break;
    case 5: q8_pair_kernel<false,3,12><<<(rows+11)/12, warps*32, 0, stream>>>(src,rows,blocks,x,out); break;
    case 6: q8_pair_kernel<false,3,16><<<(rows+15)/16, warps*32, 0, stream>>>(src,rows,blocks,x,out); break;
    case 7: q8_pair_kernel<false,1,12><<<(rows+11)/12, warps*32, 0, stream>>>(src,rows,blocks,x,out); break;
    default: q8_pair_kernel<false><<<(rows+7)/8, warps*32, 0, stream>>>(src,rows,blocks,x,out); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void matvec_q8_0_pair_planes(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream) {
    const int blocks = cols / 32, groups = (blocks + 31) / 32;
    if (cols <= 0 || cols % 32 || groups > 32 || reinterpret_cast<std::uintptr_t>(weight) % 16) {
        throw std::invalid_argument("Q8 planes require aligned data and 1 to 1024 blocks per row");
    }
    const int warps = groups < 8 ? groups : 8;
    q8_pair_kernel<true><<<(rows + 7) / 8, warps * 32, 0, stream>>>(
        static_cast<const unsigned char*>(weight), rows, blocks, x, out);
    CUDA_CHECK(cudaGetLastError());
}
