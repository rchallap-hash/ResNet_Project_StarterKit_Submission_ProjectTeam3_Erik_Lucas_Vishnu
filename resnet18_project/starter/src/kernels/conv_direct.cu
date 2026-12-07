// conv_direct.cu - direct convolution, NHWC, with the fused epilogue (bias, optional skip, optional ReLU).
// Naive (Tier 0): one thread per output element; every input is read straight from global memory.
// Weight layout: w[co][kh][kw][ci]. Output element (b, oy, ox, co) sits at ((b*OH + oy)*OW + ox)*K + co.
#include "kernels.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

// ---------------------------------------------------------------------------------- tuning-sweep knobs
// Set these environment variables to try other launch/tile configurations without editing code.
// When a variable is NOT set, the launcher uses the original configuration, so normal runs and the grader
// behave exactly as before.
//   CONV_TS  Tier 2 (--conv direct):    8 | 16 | 32 (default 32)                 -> block TS x TS threads
//   CONV_T3  Tier 3 (--conv direct_t3): BMxBNxBKxTM, one of
//            96x96x4x24 (default, 384 thr) | 32x32x4x8 (128) | 64x64x4x16 (256) | 64x64x8x8 (512) | 128x128x4x32 (512)
static const char* tune_env(const char* name) {
    const char* v = std::getenv(name);
    return (v && *v) ? v : nullptr;
}

template <typename T>
__global__ void conv_direct_kernel(ConvParams p, const T* __restrict__ in, const T* __restrict__ w,
    const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out) {
    long long n = (long long)p.B * p.OH * p.OW * p.K;
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    int co = (int)(i % p.K);
    long long r = i / p.K;
    int ox = (int)(r % p.OW); r /= p.OW;
    int oy = (int)(r % p.OH);
    int b = (int)(r / p.OH);

    float acc = to_f32(bias[co]);
    for (int kh = 0; kh < p.k; ++kh) {
        int iy = oy * p.s + kh - p.p;
        if (iy < 0 || iy >= p.H) continue;
        for (int kw = 0; kw < p.k; ++kw) {
            int ix = ox * p.s + kw - p.p;
            if (ix < 0 || ix >= p.W) continue;
            const T* ip = in + (((long long)b * p.H + iy) * p.W + ix) * p.C;
            const T* wp = w + (((long long)co * p.k + kh) * p.k + kw) * p.C;
            for (int ci = 0; ci < p.C; ++ci) acc += to_f32(ip[ci]) * to_f32(wp[ci]);
        }
    }
    if (p.epi == Epi::AddRelu) acc += to_f32(skip[i]);
    if (p.epi != Epi::None) acc = fmaxf(acc, 0.0f);
    out[i] = from_f32<T>(acc);
}

#ifndef CPU_EMULATION   // SMEM kernels need __shared__/__syncthreads, which the serial CPU emulation cannot run
template <typename T, int TS>   // TS = tile edge = block edge (was a fixed constexpr 32)
__global__ void conv_direct_sharedmem_kernel_vishnu(ConvParams p, const T* __restrict__ in, const T* __restrict__ w,
    const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out) {
    __shared__ float sA[TS][TS];       // input patch tile:  [pixel][k]
    __shared__ float sB[TS][TS + 1];   // weight tile:       [k][co]  (+1 avoids bank conflicts)

    const int tx = threadIdx.x, ty = threadIdx.y;
    const long long M = (long long)p.B * p.OH * p.OW;
    const int Kred = p.k * p.k * p.C;

    long long m = (long long)blockIdx.y * TS + ty;   // output pixel index
    int n = blockIdx.x * TS + tx;                    // output channel

    // decompose pixel -> (b, oy, ox)
    int ox = (int)(m % p.OW);
    long long r = m / p.OW;
    int oy = (int)(r % p.OH);
    int b = (int)(r / p.OH);

    float acc = 0.0f;
    for (int k0 = 0; k0 < Kred; k0 += TS) {
        int kk = k0 + tx;

        // A tile: gather input patch element for (m, kk)
        float a = 0.0f;
        if (m < M && kk < Kred) {
            int ci = kk % p.C;
            int t = kk / p.C;
            int kw = t % p.k;
            int kh = t / p.k;
            int iy = oy * p.s + kh - p.p;
            int ix = ox * p.s + kw - p.p;
            if (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                a = to_f32(in[(((long long)b * p.H + iy) * p.W + ix) * p.C + ci]);
        }
        sA[ty][tx] = a;

        int co_l = blockIdx.x * TS + ty;
        float wv = (co_l < p.K && kk < Kred) ? to_f32(w[(long long)co_l * Kred + kk]) : 0.0f;
        sB[tx][ty] = wv;

        __syncthreads();

        for (int j = 0; j < TS; ++j) acc += sA[ty][j] * sB[j][tx];

        __syncthreads();
    }

    if (m < M && n < p.K) {
        long long idx = m * p.K + n;               // NHWC output offset
        acc += to_f32(bias[n]);
        if (p.epi == Epi::AddRelu) acc += to_f32(skip[idx]);
        if (p.epi != Epi::None) acc = fmaxf(acc, 0.0f);
        out[idx] = from_f32<T>(acc);
    }
}

template <typename T, int BM, int BN, int BK, int TM>
__global__ void conv_direct_sharedmem_1DTiling_kernel_vishnu(
    ConvParams p, const T* __restrict__ in, const T* __restrict__ w,
    const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out) {

    __shared__ float tile_a[BM * BK];   // [pixel][k]
    __shared__ float tile_b[BK * BN];   // [k][channel]

    const int tid = threadIdx.x;
    const long long M = (long long)p.B * p.OH * p.OW;
    const int Kred = p.k * p.k * p.C;

    // compute mapping
    const int thread_col = tid % BN;
    const int thread_row = tid / BN;

    // A-load mapping: one gathered input element per thread
    const int a_row = tid / BK, a_col = tid % BK;
    const long long m_load = (long long)blockIdx.x * BM + a_row;
    int ox = (int)(m_load % p.OW);
    long long r = m_load / p.OW;
    int oy = (int)(r % p.OH);
    int b  = (int)(r / p.OH);

    // B-load mapping: one weight per thread
    const int b_row = tid / BN, b_col = tid % BN;
    const int co_load = blockIdx.y * BN + b_col;

    float acc[TM] = {0.0f};

    for (int k0 = 0; k0 < Kred; k0 += BK) {
        // A tile
        int kk = k0 + a_col;
        float a = 0.0f;
        if (m_load < M && kk < Kred) {
            int ci = kk % p.C;
            int t  = kk / p.C;
            int kw = t % p.k;
            int kh = t / p.k;
            int iy = oy * p.s + kh - p.p;
            int ix = ox * p.s + kw - p.p;
            if (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                a = to_f32(in[(((long long)b * p.H + iy) * p.W + ix) * p.C + ci]);
        }
        tile_a[a_row * BK + a_col] = a;

        // B tile
        int kb = k0 + b_row;
        tile_b[b_row * BN + b_col] =
            (co_load < p.K && kb < Kred) ? to_f32(w[(long long)co_load * Kred + kb]) : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int dot = 0; dot < BK; ++dot) {
            float bv = tile_b[dot * BN + thread_col];
            #pragma unroll
            for (int t = 0; t < TM; ++t)
                acc[t] += tile_a[(thread_row * TM + t) * BK + dot] * bv;
        }
        __syncthreads();
    }

    // epilogue
    const int n = blockIdx.y * BN + thread_col;
    #pragma unroll
    for (int t = 0; t < TM; ++t) {
        long long m = (long long)blockIdx.x * BM + thread_row * TM + t;
        if (m < M && n < p.K) {
            long long idx = m * p.K + n;
            float v = acc[t] + to_f32(bias[n]);
            if (p.epi == Epi::AddRelu) v += to_f32(skip[idx]);
            if (p.epi != Epi::None) v = fmaxf(v, 0.0f);
            out[idx] = from_f32<T>(v);
        }
    }
}

// one launch per Tier 2 tile size
template <typename T, int TS>
static void launch_t2_ts(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    long long M = (long long)p.B * p.OH * p.OW;
    dim3 block(TS, TS);
    dim3 grid((p.K + TS - 1) / TS, (unsigned)((M + TS - 1) / TS));
    conv_direct_sharedmem_kernel_vishnu<T, TS><<<grid, block>>>(p, in, w, bias, skip, out);
    CUDA_CHECK(cudaGetLastError());
}

// one launch per Tier 3 configuration
template <typename T, int BM, int BN, int BK, int TM>
static void launch_t3_cfg(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    static_assert(BM * BK == BM * BN / TM && BK * BN == BM * BN / TM, "load mapping needs BM*BK == BK*BN == threads");
    static_assert(BM * BN / TM <= 1024, "at most 1024 threads per block");
    long long M = (long long)p.B * p.OH * p.OW;
    dim3 block(BM * BN / TM);
    dim3 grid((unsigned)((M + BM - 1) / BM), (p.K + BN - 1) / BN);
    conv_direct_sharedmem_1DTiling_kernel_vishnu<T, BM, BN, BK, TM><<<grid, block>>>(p, in, w, bias, skip, out);
    CUDA_CHECK(cudaGetLastError());
}
#endif  // !CPU_EMULATION

template <typename T>
void launch_conv_direct(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    long long n = (long long)p.B * p.OH * p.OW * p.K;
    //LAUNCH(conv_direct_kernel<T>, grid1d(n), dim3(kDefaultBlock), p, in, w, bias, skip, out);
#ifdef CPU_EMULATION
    LAUNCH(conv_direct_kernel<T>, grid1d(n), dim3(kDefaultBlock), p, in, w, bias, skip, out);   // CPU reference build
#else
    static const int ts = [] {                         // read CONV_TS once
        const char* v = tune_env("CONV_TS");
        int t = v ? std::atoi(v) : 32;
        if (t != 8 && t != 16 && t != 32) { std::fprintf(stderr, "CONV_TS=%s not supported (8|16|32); using 32\n", v); t = 32; }
        if (v) std::fprintf(stderr, "[tune] Tier 2 direct: TS=%d, block %dx%d = %d threads\n", t, t, t, t * t);
        return t;
    }();
    switch (ts) {
        case 8:  launch_t2_ts<T, 8>(p, in, w, bias, skip, out); break;
        case 16: launch_t2_ts<T, 16>(p, in, w, bias, skip, out); break;
        default: launch_t2_ts<T, 32>(p, in, w, bias, skip, out); break;   // original configuration
    }
    // constexpr int BM = 96, BN = 96, BK = 4, TM = 24;
    //long long M = (long long)p.B * p.OH * p.OW;
    //dim3 block(BM * BN / TM);                                   // 96*96/24 = 384 threads
    //dim3 grid((unsigned)((M + BM - 1) / BM), (p.K + BN - 1) / BN);
    //conv_direct_sharedmem_1DTiling_kernel_vishnu<T, BM, BN, BK, TM><<<grid, block>>>(p, in, w, bias, skip, out);
    //CUDA_CHECK(cudaGetLastError());
#endif
}

// Tier-0 baseline launcher: the original naive starter kernel, unmodified (select with --conv direct_t0)
template <typename T>
void launch_conv_direct_t0(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    long long n = (long long)p.B * p.OH * p.OW * p.K;
    LAUNCH(conv_direct_kernel<T>, grid1d(n), dim3(kDefaultBlock), p, in, w, bias, skip, out);
}

template void launch_conv_direct_t0<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_direct_t0<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif

// Tier 3 launcher: SMEM tiling + 1D register tiling (select with --conv direct_t3)
// BM x BN output tile per block, BK-wide K phases, TM outputs per thread -> BM*BN/TM threads (96*96/24 = 384).
// The kernel's load mapping needs BM*BK == BK*BN == thread count, which 96/96/4/24 satisfies.
template <typename T>
void launch_conv_direct_t3(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
#ifdef CPU_EMULATION
    launch_conv_direct_t0<T>(p, in, w, bias, skip, out);   // SMEM kernels cannot run serially; CPU build uses T0
#else
    static const int cfg = [] {                        // read CONV_T3 once
        static const char* names[] = {"96x96x4x24", "32x32x4x8", "64x64x4x16", "64x64x8x8", "128x128x4x32"};
        static const int threads[] = {384, 128, 256, 512, 512};
        const char* v = tune_env("CONV_T3");
        if (!v) return 0;
        for (int i = 0; i < 5; ++i)
            if (std::strcmp(v, names[i]) == 0) {
                std::fprintf(stderr, "[tune] Tier 3 direct: BMxBNxBKxTM=%s, %d threads\n", names[i], threads[i]);
                return i;
            }
        std::fprintf(stderr, "CONV_T3=%s not supported (96x96x4x24|32x32x4x8|64x64x4x16|64x64x8x8|128x128x4x32); using 96x96x4x24\n", v);
        return 0;
    }();
    switch (cfg) {
        case 1:  launch_t3_cfg<T, 32, 32, 4, 8>(p, in, w, bias, skip, out); break;
        case 2:  launch_t3_cfg<T, 64, 64, 4, 16>(p, in, w, bias, skip, out); break;
        case 3:  launch_t3_cfg<T, 64, 64, 8, 8>(p, in, w, bias, skip, out); break;
        case 4:  launch_t3_cfg<T, 128, 128, 4, 32>(p, in, w, bias, skip, out); break;
        default: launch_t3_cfg<T, 96, 96, 4, 24>(p, in, w, bias, skip, out); break;   // original configuration
    }
#endif
}

template void launch_conv_direct_t3<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_direct_t3<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif

template void launch_conv_direct<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_direct<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif
