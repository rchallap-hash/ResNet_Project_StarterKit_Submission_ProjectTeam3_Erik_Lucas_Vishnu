// conv_im2col.cu - explicit im2col lowering followed by a naive GEMM with the fused epilogue (Tier 1 reference).
//   A[M][Kdim]  with M = B*OH*OW (one row per output pixel) and Kdim = k*k*C in (kh, kw, ci) order,
//   W[N][Kdim]  is the weight blob as stored ([co][kh][kw][ci]), so out[m][n] = sum_k A[m][k] * W[n][k].
// Both kernels are one-thread-per-element and read global memory only. The GEMM is MMULT v0 from L3;
// your SMEM-tiled / register-tiled GEMM drops in here first, and implicit GEMM (Tier 2) removes A altogether.
#include "kernels.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

// tuning-sweep knob (environment variable; unset = original configuration, so normal runs and the grader are unchanged)
//   CONV_TILE  Tier 1 (--conv im2col) GEMM tile edge: 8 | 16 | 32 (default 16) -> block TILE x TILE threads

template <typename T>
__global__ void im2col_kernel(ConvParams p, const T* __restrict__ in, T* __restrict__ A) {
    long long Kdim = (long long)p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= M * Kdim) return;
    long long m = i / Kdim, kk = i % Kdim;
    int ci = (int)(kk % p.C);
    int kw = (int)((kk / p.C) % p.k);
    int kh = (int)(kk / ((long long)p.C * p.k));
    int ox = (int)(m % p.OW);
    int oy = (int)((m / p.OW) % p.OH);
    int b = (int)(m / ((long long)p.OW * p.OH));
    int iy = oy * p.s + kh - p.p, ix = ox * p.s + kw - p.p;
    bool valid = (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W);
    A[i] = valid ? in[(((long long)b * p.H + iy) * p.W + ix) * p.C + ci] : from_f32<T>(0.0f);
}

template <typename T>
__global__ void gemm_naive_epilogue_kernel(long long M, int N, long long Kdim, const T* __restrict__ A, const T* __restrict__ W,
                                           const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out, Epi epi) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    int n = (int)(i % N);
    long long m = i / N;
    const T* a = A + m * Kdim;
    const T* w = W + (long long)n * Kdim;
    float acc = to_f32(bias[n]);
    for (long long kk = 0; kk < Kdim; ++kk) acc += to_f32(a[kk]) * to_f32(w[kk]);
    if (epi == Epi::AddRelu) acc += to_f32(skip[i]);
    if (epi != Epi::None) acc = fmaxf(acc, 0.0f);
    out[i] = from_f32<T>(acc); 
}

#ifndef CPU_EMULATION   // SMEM kernel needs __shared__/__syncthreads, which the serial CPU emulation cannot run
template <typename T, int TILE>   // TILE = tile edge = block edge (was a fixed constexpr 16)
__global__ void gemm_sharedmem_epilogue_kernel_Tier1_Vishnu(long long M, int N, long long Kdim, const T* __restrict__ A, const T* __restrict__ W,
    const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out, Epi epi) {
    __shared__ T sA[TILE][TILE];
    __shared__ T sW[TILE][TILE + 1];   // +1 avoids bank conflicts on the sW[tx][kk] read

    const int tx = threadIdx.x, ty = threadIdx.y;
    const long long m = (long long)blockIdx.y * TILE + ty;   
    const int       n = blockIdx.x * TILE + tx;              
    const long long nw = (long long)blockIdx.x * TILE + ty;   

    float acc = 0.0f;
    for (long long k0 = 0; k0 < Kdim; k0 += TILE) {
        long long k = k0 + tx;
        sA[ty][tx] = (m < M && k < Kdim) ? A[m * Kdim + k] : from_f32<T>(0.0f);
        sW[ty][tx] = (nw < N && k < Kdim) ? W[nw * Kdim + k] : from_f32<T>(0.0f);
        __syncthreads();
        for (int kk = 0; kk < TILE; ++kk)
            acc += to_f32(sA[ty][kk]) * to_f32(sW[tx][kk]);
        __syncthreads();
    }

    if (m < M && n < N) {
        long long idx = m * N + n;
        acc += to_f32(bias[n]);
        if (epi == Epi::AddRelu) acc += to_f32(skip[idx]);
        if (epi != Epi::None) acc = fmaxf(acc, 0.0f);
        out[idx] = from_f32<T>(acc);
    }
}

// one launch per Tier 1 tile size
template <typename T, int TILE>
static void launch_t1_tile(long long M, int N, long long Kdim, const T* A, const T* W, const T* bias, const T* skip, T* out, Epi epi) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (unsigned)((M + TILE - 1) / TILE));
    gemm_sharedmem_epilogue_kernel_Tier1_Vishnu<T, TILE><<<grid, block>>>(M, N, Kdim, A, W, bias, skip, out, epi);
}
#endif  // !CPU_EMULATION

template <typename T>
void launch_conv_im2col(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out, T* scratchA) {
    long long Kdim = (long long)p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    LAUNCH(im2col_kernel<T>, grid1d(M * Kdim), dim3(kDefaultBlock), p, in, scratchA);
    CUDA_CHECK(cudaGetLastError());
    //LAUNCH(gemm_naive_epilogue_kernel<T>, grid1d(M * p.K), dim3(kDefaultBlock), M, p.K, Kdim, (const T*)scratchA, w, bias, skip, out, p.epi);
#ifdef CPU_EMULATION
    LAUNCH(gemm_naive_epilogue_kernel<T>, grid1d(M * p.K), dim3(kDefaultBlock), M, p.K, Kdim, (const T*)scratchA, w, bias, skip, out, p.epi);   // CPU reference build
#else
    static const int tile = [] {                       // read CONV_TILE once
        const char* v = std::getenv("CONV_TILE");
        if (v && !*v) v = nullptr;
        int t = v ? std::atoi(v) : 16;
        if (t != 8 && t != 16 && t != 32) { std::fprintf(stderr, "CONV_TILE=%s not supported (8|16|32); using 16\n", v); t = 16; }
        if (v) std::fprintf(stderr, "[tune] Tier 1 im2col GEMM: TILE=%d, block %dx%d = %d threads\n", t, t, t, t * t);
        return t;
    }();
    switch (tile) {
        case 8:  launch_t1_tile<T, 8>(M, p.K, Kdim, (const T*)scratchA, w, bias, skip, out, p.epi); break;
        case 32: launch_t1_tile<T, 32>(M, p.K, Kdim, (const T*)scratchA, w, bias, skip, out, p.epi); break;
        default: launch_t1_tile<T, 16>(M, p.K, Kdim, (const T*)scratchA, w, bias, skip, out, p.epi); break;   // original configuration
    }
#endif
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaGetLastError());
}

// Tier-0 baseline launcher: original im2col + naive GEMM (MMULT v0), unmodified (select with --conv im2col_t0)
template <typename T>
void launch_conv_im2col_t0(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out, T* scratchA) {
    long long Kdim = (long long)p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    LAUNCH(im2col_kernel<T>, grid1d(M * Kdim), dim3(kDefaultBlock), p, in, scratchA);
    LAUNCH(gemm_naive_epilogue_kernel<T>, grid1d(M * p.K), dim3(kDefaultBlock), M, p.K, Kdim, (const T*)scratchA, w, bias, skip, out, p.epi);
}

template void launch_conv_im2col_t0<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_im2col_t0<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*, half*);
#endif

template void launch_conv_im2col<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_im2col<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*, half*);
#endif
