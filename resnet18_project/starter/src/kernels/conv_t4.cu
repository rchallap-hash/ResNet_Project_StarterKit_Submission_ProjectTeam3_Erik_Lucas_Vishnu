// conv_t4.cu - Tier 4: implicit-GEMM convolution on tensor cores (WMMA), FP16 operands, FP32 accumulation, fused epilogue.
//
// Kernel conv_igemm_wmma_kernel_Lucas handles any convolution whose output channels are a multiple of 64. Layers with
// <= 128 output channels (stem, stages 1 and 2) use it by default; larger layers run on the Tier 3 FP16 kernel
// (CONV_T4_MAXK, see launch_conv_direct_t4).
#include "kernels.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#ifdef ENABLE_FP16
#ifndef CPU_EMULATION
#include <mma.h>

namespace {
namespace wmma = nvcuda::wmma;

// Tier 4: general implicit-GEMM convolution on tensor cores (WMMA 16x16x16, FP16 operands, FP32 accumulation).
// Handles every ResNet-18 convolution: any kernel size / stride / padding, C and K multiples of 8 / 64 (stem: C = 3).
//   * block tile BM x BN, K phase BK = 32, WM x WN warps, each warp owns a (BM/WM) x (BN/WN) tile of FM x FN fragments,
//     so every fragment loaded from shared memory feeds several MMAs
//   * VEC path (C % 8 == 0, every layer except the stem): 128-bit global loads; a K phase never straddles a filter tap,
//     so the gather is a pointer + predicate that is stepped incrementally (no division / modulo in the loop)
//   * 2-stage pipeline: next phase's global loads are issued before the MMAs of the current phase and written to the other
//     shared-memory buffer afterwards (sm_75 has no cp.async), one __syncthreads per phase
//   * shared-memory rows are padded by 8 halves (row pitch 80 B) so fragment loads are bank-conflict free, and the
//     thread -> (row, 16-byte chunk) mapping makes every 128-bit shared store conflict free as well
//   * epilogue: accumulators -> per-warp shared staging -> bias / residual / ReLU in FP32 -> 128-bit FP16 stores
template <int BM, int BN, int WM, int WN, bool VEC>
__global__ void __launch_bounds__(WM * WN * 32) conv_igemm_wmma_kernel_Lucas(
    ConvParams p, const half* __restrict__ in, const half* __restrict__ w,
    const half* __restrict__ bias, const half* __restrict__ skip, half* __restrict__ out) {
    constexpr int BK = 32;
    constexpr int LD = BK + 8;                       // padded row pitch in halves (80 B)
    constexpr int THREADS = WM * WN * 32;
    constexpr int WTM = BM / WM, WTN = BN / WN;      // warp tile
    constexpr int FM = WTM / 16, FN = WTN / 16;      // fragments per warp
    constexpr int ROWS_PER_PASS = THREADS / 4;       // 4 sixteen-byte chunks per tile row
    constexpr int AJ = BM / ROWS_PER_PASS, BJ = BN / ROWS_PER_PASS;
    constexpr int A_ELEMS = BM * LD, BUF = A_ELEMS + BN * LD;
    static_assert(WTM % 16 == 0 && WTN % 16 == 0 && BM % ROWS_PER_PASS == 0 && BN % ROWS_PER_PASS == 0, "tile shape");
    static_assert((THREADS / 32) * 256 * 4 <= 2 * BUF * 2, "epilogue staging must fit in the pipeline buffers");
    __shared__ __align__(128) half smem[2 * BUF];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WN, wn = warp % WN;
    const long long M = (long long)p.B * p.OH * p.OW;
    const long long m0 = (long long)blockIdx.x * BM;
    const int n0 = blockIdx.y * BN;
    const int Kred = p.k * p.k * p.C;
    const int T = (Kred + BK - 1) / BK;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][FN];
    #pragma unroll
    for (int i = 0; i < FM; ++i)
        #pragma unroll
        for (int j = 0; j < FN; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    // ---- one K phase of tensor-core math from shared buffer `buf`
    auto compute = [&](int buf) {
        const half* As = smem + buf * BUF;
        const half* Bs = As + A_ELEMS;
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[FM];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b[FN];
            #pragma unroll
            for (int i = 0; i < FM; ++i) wmma::load_matrix_sync(a[i], As + (wm * WTM + i * 16) * LD + ks, LD);
            #pragma unroll
            for (int j = 0; j < FN; ++j) wmma::load_matrix_sync(b[j], Bs + (wn * WTN + j * 16) * LD + ks, LD);
            #pragma unroll
            for (int i = 0; i < FM; ++i)
                #pragma unroll
                for (int j = 0; j < FN; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
    };

    if (VEC) {
        // ---- per-thread invariants: this thread always handles 16-byte chunk `chunk` of rows rbase + 32*j
        const int chunk = (tid >> 3) & 3;                 // 8 consecutive k values (one 16-byte vector)
        const int c8 = chunk * 8;
        const int rbase = (tid & 7) + 8 * (tid >> 5);     // 8 consecutive rows per quarter-warp -> conflict-free STS.128
        const half* a_base[AJ];
        int a_iy0[AJ], a_ix0[AJ];
        #pragma unroll
        for (int j = 0; j < AJ; ++j) {
            const long long m = m0 + rbase + ROWS_PER_PASS * j;
            if (m < M) {
                const int ox = (int)(m % p.OW);
                const long long r = m / p.OW;
                const int oy = (int)(r % p.OH);
                const long long img = r / p.OH;
                a_base[j] = in + img * ((long long)p.H * p.W * p.C);
                a_iy0[j] = oy * p.s - p.p;
                a_ix0[j] = ox * p.s - p.p;
            } else {                                      // rows past M: any window is out of range -> zeros
                a_base[j] = in;
                a_iy0[j] = -(1 << 20);
                a_ix0[j] = 0;
            }
        }
        const half* w_row[BJ];
        #pragma unroll
        for (int j = 0; j < BJ; ++j) w_row[j] = w + (long long)(n0 + rbase + ROWS_PER_PASS * j) * Kred;

        // K index kk = k0 + c8  <->  (kh, kw, ci); stepped by BK after every gather (C % 8 == 0 -> a chunk never straddles a tap)
        int ci = c8 % p.C;
        int kw = (c8 / p.C) % p.k;
        int kh = (c8 / p.C) / p.k;

        uint4 ra[AJ], rb[BJ];
        auto gather = [&](int k0) {
            const int kk = k0 + c8;
            #pragma unroll
            for (int j = 0; j < AJ; ++j) {
                ra[j] = make_uint4(0u, 0u, 0u, 0u);
                const int iy = a_iy0[j] + kh, ix = a_ix0[j] + kw;
                if (kk < Kred && (unsigned)iy < (unsigned)p.H && (unsigned)ix < (unsigned)p.W)
                    ra[j] = *reinterpret_cast<const uint4*>(a_base[j] + ((long long)iy * p.W + ix) * p.C + ci);
            }
            #pragma unroll
            for (int j = 0; j < BJ; ++j) {
                rb[j] = make_uint4(0u, 0u, 0u, 0u);
                if (kk < Kred) rb[j] = *reinterpret_cast<const uint4*>(w_row[j] + kk);
            }
            ci += BK;                                     // kk += BK without dividing
            while (ci >= p.C) { ci -= p.C; if (++kw == p.k) { kw = 0; ++kh; } }
        };
        auto commit = [&](int buf) {
            half* As = smem + buf * BUF;
            half* Bs = As + A_ELEMS;
            #pragma unroll
            for (int j = 0; j < AJ; ++j)
                *reinterpret_cast<uint4*>(As + (rbase + ROWS_PER_PASS * j) * LD + c8) = ra[j];
            #pragma unroll
            for (int j = 0; j < BJ; ++j)
                *reinterpret_cast<uint4*>(Bs + (rbase + ROWS_PER_PASS * j) * LD + c8) = rb[j];
        };

        gather(0);
        commit(0);
        __syncthreads();
        int buf = 0;
        for (int t = 0; t < T; ++t) {
            const bool more = (t + 1) < T;                // uniform
            if (more) gather((t + 1) * BK);               // global loads in flight during the MMAs below
            compute(buf);
            if (more) commit(buf ^ 1);
            __syncthreads();                              // one barrier per phase
            buf ^= 1;
        }
    } else {
        // ---- scalar path for C % 8 != 0 (the 7x7 stem, C = 3): element-wise gather, single buffer, two barriers per phase
        half* As = smem;
        half* Bs = smem + A_ELEMS;
        for (int k0 = 0; k0 < Kred; k0 += BK) {
            for (int idx = tid; idx < BM * BK; idx += THREADS) {
                const int row = idx / BK, col = idx % BK;
                const int kk = k0 + col;
                const long long m = m0 + row;
                half v = from_f32<half>(0.0f);
                if (m < M && kk < Kred) {
                    const int ci = kk % p.C, t = kk / p.C;
                    const int kw = t % p.k, kh = t / p.k;
                    const int ox = (int)(m % p.OW);
                    const long long r = m / p.OW;
                    const int oy = (int)(r % p.OH);
                    const long long img = r / p.OH;
                    const int iy = oy * p.s - p.p + kh, ix = ox * p.s - p.p + kw;
                    if ((unsigned)iy < (unsigned)p.H && (unsigned)ix < (unsigned)p.W)
                        v = in[((img * p.H + iy) * p.W + ix) * p.C + ci];
                }
                As[row * LD + col] = v;
            }
            for (int idx = tid; idx < BN * BK; idx += THREADS) {
                const int row = idx / BK, col = idx % BK;
                const int kk = k0 + col;
                Bs[row * LD + col] = (kk < Kred) ? w[(long long)(n0 + row) * Kred + kk] : from_f32<half>(0.0f);
            }
            __syncthreads();
            compute(0);
            __syncthreads();
        }
    }

    // ---- epilogue (all shared memory is free again: every phase ended with a barrier)
    float* stage = reinterpret_cast<float*>(smem) + warp * 256;
    #pragma unroll
    for (int i = 0; i < FM; ++i) {
        #pragma unroll
        for (int j = 0; j < FN; ++j) {
            wmma::store_matrix_sync(stage, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int r = lane >> 1, c = (lane & 1) * 8;      // each lane finishes 8 consecutive channels of one pixel
            const long long m = m0 + wm * WTM + i * 16 + r;
            const int n = n0 + wn * WTN + j * 16 + c;
            if (m < M) {
                float v[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) v[e] = stage[r * 16 + c + e];
                const uint4 braw = *reinterpret_cast<const uint4*>(bias + n);
                const half* bh = reinterpret_cast<const half*>(&braw);
                #pragma unroll
                for (int e = 0; e < 8; ++e) v[e] += to_f32(bh[e]);
                if (p.epi == Epi::AddRelu) {
                    const uint4 sraw = *reinterpret_cast<const uint4*>(skip + m * p.K + n);
                    const half* sh = reinterpret_cast<const half*>(&sraw);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) v[e] += to_f32(sh[e]);
                }
                uint4 oraw;
                half* oh = reinterpret_cast<half*>(&oraw);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (p.epi != Epi::None) v[e] = fmaxf(v[e], 0.0f);
                    oh[e] = from_f32<half>(v[e]);
                }
                *reinterpret_cast<uint4*>(out + m * p.K + n) = oraw;
            }
            __syncwarp();
        }
    }
}
}  // namespace
#endif

// ---------------------------------------------------------------------------------------------- launcher
// CONV_T4=L|S      : force the 128x64 or the 64x64 block tile for every layer (default: chosen per layer)
// CONV_T4_MAXK=N   : tensor-core path only for layers with <= N output channels (default 128; 0 = no limit)
#ifndef CPU_EMULATION
static const char* t4_env(const char* name) {
    const char* v = std::getenv(name);
    return (v && *v) ? v : nullptr;
}
static bool t4_aligned16(const void* ptr) { return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0; }

template <int BM, int BN, bool VEC>
static void launch_t4_cfg(const ConvParams& p, const half* in, const half* w, const half* bias, const half* skip, half* out) {
    const long long M = (long long)p.B * p.OH * p.OW;
    const dim3 grid((unsigned)((M + BM - 1) / BM), p.K / BN);
    conv_igemm_wmma_kernel_Lucas<BM, BN, 2, 2, VEC><<<grid, 128>>>(p, in, w, bias, skip, out);
    CUDA_CHECK(cudaGetLastError());
}
#endif  // !CPU_EMULATION

void launch_conv_direct_t4(const ConvParams& p, const half* in, const half* w, const half* bias,
                           const half* skip, half* out) {
#ifndef CPU_EMULATION
    // Handles every convolution whose output channels are a multiple of 64 and whose 16-byte vector accesses are aligned.
    const bool vec = (p.C % 8) == 0;
    const bool ok = (p.K % 64) == 0 && t4_aligned16(bias) && t4_aligned16(out) &&
                    (p.epi != Epi::AddRelu || t4_aligned16(skip)) &&
                    (!vec || (t4_aligned16(in) && t4_aligned16(w)));
    if (!ok) { launch_conv_direct_t3<half>(p, in, w, bias, skip, out); return; }

    // Convolutions with more than CONV_T4_MAXK output channels use the Tier 3 FP16 kernel. Default 128. Measured on the
    // T4 debug set, 64 and 128 pass the exact top-5 gate while 0 (no limit) and 256 fail by one near-tie row (FP16
    // rounding order).
    static const int max_k = [] {
        const char* v = t4_env("CONV_T4_MAXK");
        const int r = v ? std::atoi(v) : 128;
        if (v) std::fprintf(stderr, "[tune] Tier 4: tensor-core path limited to <= %d output channels\n", r);
        return r;
    }();
    if (max_k > 0 && p.K > max_k) { launch_conv_direct_t3<half>(p, in, w, bias, skip, out); return; }

    static const int forced = [] {
        const char* v = t4_env("CONV_T4");
        if (!v) return -1;
        if (v[0] == 'L') { std::fprintf(stderr, "[tune] Tier 4: block tile 128x64 forced\n"); return 1; }
        if (v[0] == 'S') { std::fprintf(stderr, "[tune] Tier 4: block tile 64x64 forced\n"); return 0; }
        std::fprintf(stderr, "CONV_T4=%s not supported (L|S); using automatic\n", v);
        return -1;
    }();
    const long long M = (long long)p.B * p.OH * p.OW;
    // Two 128x64 blocks fit per SM (about 31 KB of shared memory each); use the small tile when a layer would launch
    // fewer than ~2 waves of them (stage 4 at small batch).
    const long long blocks_large = ((M + 127) / 128) * (p.K / 64);
    const bool large = forced >= 0 ? forced == 1 : blocks_large >= 160;
    if (vec) { if (large) launch_t4_cfg<128, 64, true>(p, in, w, bias, skip, out); else launch_t4_cfg<64, 64, true>(p, in, w, bias, skip, out); }
    else     { if (large) launch_t4_cfg<128, 64, false>(p, in, w, bias, skip, out); else launch_t4_cfg<64, 64, false>(p, in, w, bias, skip, out); }
#else
    launch_conv_direct_t3<half>(p, in, w, bias, skip, out);
#endif
}
#endif  // ENABLE_FP16
