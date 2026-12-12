// conv_t4.cu - implicit GEMM with four 16x16 WMMA tiles sharing a 32x32 block tile.
// FP16 inputs and filters, FP32 accumulation and fused epilogue.
#include "kernels.h"

#ifdef ENABLE_FP16
#ifndef CPU_EMULATION
#include <mma.h>

namespace {
namespace wmma = nvcuda::wmma;
constexpr int kTile = 16;
constexpr int kWarp = 32;
constexpr int kBlockTile = 32;
constexpr int kTileK = 32;
constexpr int kThreads = 4 * kWarp;

// This path handles the stage-1 same-size, stride-1 convolutions.
constexpr int kSpatial = 56;
constexpr int kChannels = 64;
constexpr int kFilter = 3;
constexpr int kReduction = kFilter * kFilter * kChannels;

__global__ void conv_direct_wmma_kernel(ConvParams p, const half* __restrict__ in,
                                       const half* __restrict__ w, const half* __restrict__ bias,
                                       const half* __restrict__ skip, half* __restrict__ out) {
    // A is [pixel][reduction]. B is [channel][reduction], so WMMA sees B as column-major.
    __shared__ __align__(32) half tile_a[kBlockTile * kTileK];
    __shared__ __align__(32) half tile_b[kBlockTile * kTileK];
    __shared__ __align__(32) float tile_out[kBlockTile * kBlockTile];

    const int tid = threadIdx.x;
    const int warp = tid / kWarp;
    const int warp_m = (warp / 2) * kTile;
    const int warp_n = (warp % 2) * kTile;
    const long long M = (long long)p.B * kSpatial * kSpatial;
    const long long m0 = (long long)blockIdx.x * kBlockTile;
    const int n0 = blockIdx.y * kBlockTile;

    wmma::fragment<wmma::matrix_a, kTile, kTile, kTile, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, kTile, kTile, kTile, half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k0 = 0; k0 < kReduction; k0 += kTileK) {
        // Each warp loads contiguous channels from one input pixel and one filter.
        const int kk = k0 + tid % kTileK;
        const int ci = kk % kChannels;
        const int kh = kk / kChannels / kFilter;
        const int kw = kk / kChannels % kFilter;
        for (int i = tid; i < kBlockTile * kTileK; i += kThreads) {
            const int row = i / kTileK;
            const long long m = m0 + row;
            const int co = n0 + row;
            const int ox = (int)(m % kSpatial);
            const long long r = m / kSpatial;
            const int oy = (int)(r % kSpatial);
            const int image = (int)(r / kSpatial);
            const int iy = oy + kh - 1;
            const int ix = ox + kw - 1;
            half input = from_f32<half>(0.0f);
            if (m < M && (unsigned)iy < kSpatial && (unsigned)ix < kSpatial)
                input = in[(((long long)image * kSpatial + iy) * kSpatial + ix) * kChannels + ci];
            tile_a[i] = input;
            tile_b[i] = w[(long long)co * kReduction + kk];
        }

        __syncthreads();
        // Each A tile feeds two output-channel warps. Each B tile feeds two output-pixel warps.
        #pragma unroll
        for (int k = 0; k < kTileK; k += kTile) {
            wmma::load_matrix_sync(a, tile_a + warp_m * kTileK + k, kTileK);
            wmma::load_matrix_sync(b, tile_b + warp_n * kTileK + k, kTileK);
            wmma::mma_sync(acc, a, b, acc);
        }
        __syncthreads();
    }

    // Store each warp's quadrant, then apply the channel-specific epilogue.
    wmma::store_matrix_sync(tile_out + warp_m * kBlockTile + warp_n, acc, kBlockTile, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < kBlockTile * kBlockTile; i += kThreads) {
        const long long m = m0 + i / kBlockTile;
        const int co = n0 + i % kBlockTile;
        if (m < M) {
            const long long idx = m * kChannels + co;
            float v = tile_out[i] + to_f32(bias[co]);
            if (p.epi == Epi::AddRelu) v += to_f32(skip[idx]);
            if (p.epi != Epi::None) v = fmaxf(v, 0.0f);
            out[idx] = from_f32<half>(v);
        }
    }
}
}  // namespace
#endif

void launch_conv_direct_t4(const ConvParams& p, const half* in, const half* w, const half* bias,
                           const half* skip, half* out) {
#ifndef CPU_EMULATION
    // Start with the four stage-1 3x3 convolutions. The other shapes use the existing FP16 path.
    if (p.k == kFilter && p.s == 1 && p.p == 1 && p.C == kChannels && p.K == kChannels &&
        p.H == kSpatial && p.W == kSpatial && p.OH == kSpatial && p.OW == kSpatial) {
        const long long M = (long long)p.B * kSpatial * kSpatial;
        const dim3 grid((unsigned)((M + kBlockTile - 1) / kBlockTile), kChannels / kBlockTile);
        conv_direct_wmma_kernel<<<grid, kThreads>>>(p, in, w, bias, skip, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    launch_conv_direct_t3<half>(p, in, w, bias, skip, out);
}
#endif  // ENABLE_FP16
