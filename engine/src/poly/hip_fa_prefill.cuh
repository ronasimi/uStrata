// HIP only (gfx103x tuned): attend_batch() for a prompt batch over a q8_0 cache, heads of 128 values in groups of 8 (Mellum: 32 query heads over
// 4 KV heads) or 16 (MiniCPM5: 32 over 2), full layers and sliding-window rings alike.  STRATA_HIP_FA_PREFILL=1 turns it on.
//
// The default path makes the scores with rocBLAS (halves in, floats out: on gfx1034 an untuned generic kernel), a softmax pass over them in
// global memory and a second product for the values: at a 32K prompt it was 58% of the prompt's GPU time, about 1.1 TFLOPS.  This is one fused
// flash-attention kernel: a workgroup takes 8 tokens x the 8 query heads of one KV head (64 query rows) and walks the keys they see in tiles of
// 64, the q8 rows dequantized to halves into LDS as they arrive; the scores and the weighted values are v_dot2_f32_f16 (two half products into
// a float sum a lane a clock), the softmax is online (base 2) in registers.  Queries and weights are rounded to halves as the default path's
// cuBLAS products round them; the sums are floats.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace strata::poly::hip_fa_prefill {

constexpr int D = 128;      // values a head
constexpr int BR = 64;      // query rows a workgroup: TOK tokens x G query heads of one KV head
// G (query heads a KV head) is a template parameter: 8 (Mellum, 32 over 4: 8 tokens a workgroup) or 16 (MiniCPM5, 32 over 2: 4 tokens a
// workgroup).  The workgroup keeps its 64 rows, so its LDS and thread layout are the same for both.
template <int G> constexpr int kTok = BR / G;   // tokens a workgroup
constexpr int BC = 64;      // keys a tile
constexpr int NT = 256;     // threads: 16 row groups x 16 lanes
constexpr int QS = D / 2 + 2;   // a row of Qh / Kh in half pairs: 66 (8-byte aligned, the 16 lanes of a row group on distinct banks)
constexpr int PS = BC / 2 + 2;  // a row of Ph in half pairs: 34

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 h4 __attribute__((ext_vector_type(4)));

inline bool requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HIP_FA_PREFILL"); return v && v[0] == '1'; }();
    return on;
}

inline bool fits(int dim, int n_head, int kv_heads, bool kq, bool vq, bool whole, bool sinks, bool ml_out, bool bias) {
    return dim == D && kv_heads > 0 && (n_head == kv_heads * 8 || n_head == kv_heads * 16) && kq && vq && !whole && !sinks && !ml_out && !bias;
}

__device__ __forceinline__ float dot2(h2 a, h2 b, float c) {
#if defined(__GFX9__) && !defined(__gfx906__) && !defined(__gfx908__) && !defined(__gfx90a__) && !defined(__gfx942__)
    // gfx900/gfx90c (Vega10/Renoir) lack v_dot2_f32_f16; use exact FP32 FMA accumulation.
    return fmaf((float) a.x, (float) b.x, fmaf((float) a.y, (float) b.y, c));
#else
    return __builtin_amdgcn_fdot2(a, b, c, false);
#endif
}

__device__ __forceinline__ h2 pair(float a, float b) { h2 r; r.x = (_Float16) a; r.y = (_Float16) b; return r; }

// the cache row of an absolute key position: a ring's place, or the position itself
__device__ __forceinline__ long long cache_row(long long kpos, int ring) { return ring > 0 ? kpos % ring : kpos; }

// RT query rows a thread (4: 256 threads; 8: 128 threads): a thread's rows are 4 ty' .. of one token, its keys / dims tx + 16 k.  More rows a
// thread read fewer LDS bytes a product (the kernel is bound by them at RT 4).
template <int RT, int G>
__global__ void __launch_bounds__(16 * (BR / RT))
fa_q8(const float* __restrict__ q, const int8_t* __restrict__ kc, const uint16_t* __restrict__ ks, const int8_t* __restrict__ vc,
      const uint16_t* __restrict__ vs, long long krs, long long vrs, float* __restrict__ out, int rows, int n_head, int kv_heads, long long pos,
      float scale_log2, int window, int ring, const long long* __restrict__ at = nullptr, int first = 0, float* __restrict__ part = nullptr,
      int blocks = 0) {
    // part (split mode, a few tokens over a long full-layer cache): blockIdx.z takes the keys [512 z, 512 z + 512); the tile's unnormalized
    // sums, max (natural log) and sum of exponentials go to part as hip_split_attend::join<D> reads them
    constexpr int T = 16 * (BR / RT);   // threads
    constexpr int TOK = kTok<G>;
    static_assert(G % RT == 0, "a thread's rows are one token's");
    constexpr int KU = BC * (D / 16) / T;          // 16-byte K parts a thread loads (key row: 8 parts)
    constexpr int VU = (BC / 2) * (D / 16) / T;    // 16-byte V parts of each row of a pair a thread loads
    __shared__ __attribute__((aligned(16))) h2 Qh[BR * QS];
    __shared__ __attribute__((aligned(16))) h2 Kh[BC * QS];
    __shared__ __attribute__((aligned(16))) h2 Vh[(BC / 2) * D];
    h2* Ph = Kh;
    static_assert(BR * PS <= BC * QS, "the weights fit where the keys were");

    const int g = blockIdx.y, t0 = blockIdx.x * TOK, tid = threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    const int ntok = min(TOK, rows - t0);
    const long long p0 = (at ? *at : pos) + first + t0, plast = p0 + ntok - 1;
    long long lo = window > 0 && p0 - window + 1 > 0 ? p0 - window + 1 : 0;   // the first token sees the earliest key
    long long hi = p0 + ntok - 1;                                               // and the last the latest
    if (part) {
        lo = lo > 512LL * blockIdx.z ? lo : 512LL * blockIdx.z;
        hi = hi < 512LL * blockIdx.z + 511 ? hi : 512LL * blockIdx.z + 511;
    }
    const int my_t = (RT * ty) / G;                          // this thread's token (its RT rows are one token's heads or part of them)
    const long long my_pos = p0 + my_t;
    const bool my_live = my_t < ntok;
    const long long my_lo = window > 0 && my_pos - window + 1 > 0 ? my_pos - window + 1 : 0;

    // the queries: 64 rows x 8 parts of 16 values, a part a step
    for (int e = tid; e < BR * 8; e += T) {
        const int r = e >> 3, part = e & 7, t = r / G, h = r % G;
        h2* dst = Qh + r * QS + part * 8;
        if (t < ntok) {
            const float4* src = reinterpret_cast<const float4*>(q + ((size_t) (first + t0 + t) * n_head + g * G + h) * D + part * 16);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = src[i];
                dst[2 * i] = pair(v.x * scale_log2, v.y * scale_log2);
                dst[2 * i + 1] = pair(v.z * scale_log2, v.w * scale_log2);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = pair(0.f, 0.f);
        }
    }

    uint4 kr[KU], va[VU], vb[VU];
    float ksc[KU], vsa[VU], vsb[VU];
    const auto load = [&](long long kt) {
#pragma unroll
        for (int u = 0; u < KU; ++u) {
            const int e = tid + T * u, key = e >> 3, part = e & 7;   // 16 codes: dims part * 16
            const long long kpos = kt + key;
            if (kpos <= hi) {
                const long long row = cache_row(kpos, ring);
                kr[u] = *reinterpret_cast<const uint4*>(kc + row * krs + g * D + part * 16);
                ksc[u] = __half2float(__ushort_as_half(ks[row * (krs >> 5) + g * (D / 32) + (part >> 1)]));
            } else {
                kr[u] = make_uint4(0, 0, 0, 0); ksc[u] = 0.f;
            }
        }
#pragma unroll
        for (int u = 0; u < VU; ++u) {
            const int e = tid + T * u, jp = e >> 3, part = e & 7;
            const long long ka = kt + 2 * jp, kb = ka + 1;
            if (ka <= hi) {
                const long long row = cache_row(ka, ring);
                va[u] = *reinterpret_cast<const uint4*>(vc + row * vrs + g * D + part * 16);
                vsa[u] = __half2float(__ushort_as_half(vs[row * (vrs >> 5) + g * (D / 32) + (part >> 1)]));
            } else {
                va[u] = make_uint4(0, 0, 0, 0); vsa[u] = 0.f;
            }
            if (kb <= hi) {
                const long long row = cache_row(kb, ring);
                vb[u] = *reinterpret_cast<const uint4*>(vc + row * vrs + g * D + part * 16);
                vsb[u] = __half2float(__ushort_as_half(vs[row * (vrs >> 5) + g * (D / 32) + (part >> 1)]));
            } else {
                vb[u] = make_uint4(0, 0, 0, 0); vsb[u] = 0.f;
            }
        }
    };
    const auto code = [](uint32_t w, int e) { return (float) (int8_t) (w >> (8 * e)); };
    const auto put = [&]() {
#pragma unroll
        for (int u = 0; u < KU; ++u) {
            const int e = tid + T * u, key = e >> 3, part = e & 7;
            h2* dst = Kh + key * QS + part * 8;
            const uint32_t w[4] = {kr[u].x, kr[u].y, kr[u].z, kr[u].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dst[2 * i] = pair(code(w[i], 0) * ksc[u], code(w[i], 1) * ksc[u]);
                dst[2 * i + 1] = pair(code(w[i], 2) * ksc[u], code(w[i], 3) * ksc[u]);
            }
        }
#pragma unroll
        for (int u = 0; u < VU; ++u) {
            const int e = tid + T * u, jp = e >> 3, part = e & 7;
            h2* dst = Vh + jp * D + part * 16;
            const uint32_t wa[4] = {va[u].x, va[u].y, va[u].z, va[u].w}, wb[4] = {vb[u].x, vb[u].y, vb[u].z, vb[u].w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int k = 0; k < 4; ++k) dst[4 * i + k] = pair(code(wa[i], k) * vsa[u], code(wb[i], k) * vsb[u]);
        }
    };

    float O[RT][8];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int c = 0; c < 8; ++c) O[i][c] = 0.f;
    float m[RT], l[RT];
#pragma unroll
    for (int i = 0; i < RT; ++i) { m[i] = -INFINITY; l[i] = 0.f; }

    if (lo <= hi) load(lo);
    for (long long kt = lo; kt <= hi; kt += BC) {
        __syncthreads();
        put();
        __syncthreads();
        if (kt + BC <= hi) load(kt + BC);

        float s[RT][4];
#pragma unroll
        for (int i = 0; i < RT; ++i)
#pragma unroll
            for (int k = 0; k < 4; ++k) s[i][k] = 0.f;
#pragma unroll 2
        for (int d2 = 0; d2 < D / 2; d2 += 2) {
            h4 kb4[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) kb4[k] = *reinterpret_cast<const h4*>(Kh + (tx + 16 * k) * QS + d2);
#pragma unroll
            for (int i = 0; i < RT; ++i) {
                const h4 qa = *reinterpret_cast<const h4*>(Qh + (RT * ty + i) * QS + d2);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    s[i][k] = dot2(qa.xy, kb4[k].xy, s[i][k]);
                    s[i][k] = dot2(qa.zw, kb4[k].zw, s[i][k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const long long kpos = kt + tx + 16 * k;
            const bool ok = my_live && kpos >= my_lo && kpos <= my_pos;
#pragma unroll
            for (int i = 0; i < RT; ++i) if (!ok) s[i][k] = -INFINITY;
        }
        float alpha[RT];
#pragma unroll
        for (int i = 0; i < RT; ++i) {
            float mx = fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3]));
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
            const float mn = fmaxf(m[i], mx);
            alpha[i] = mn == -INFINITY ? 1.f : exp2f(m[i] - mn);
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                s[i][k] = mn == -INFINITY ? 0.f : exp2f(s[i][k] - mn);
                sum += s[i][k];
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
            l[i] = l[i] * alpha[i] + sum;
            m[i] = mn;
        }
        __syncthreads();
        {
            _Float16* ph = reinterpret_cast<_Float16*>(Ph);
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int k = 0; k < 4; ++k) ph[(RT * ty + i) * (2 * PS) + tx + 16 * k] = (_Float16) s[i][k];
        }
#pragma unroll
        for (int i = 0; i < RT; ++i)
#pragma unroll
            for (int c = 0; c < 8; ++c) O[i][c] *= alpha[i];
        __syncthreads();
#pragma unroll 2
        for (int jp = 0; jp < BC / 2; jp += 2) {
            h2 vv[2][8];
#pragma unroll
            for (int c = 0; c < 8; ++c) { vv[0][c] = Vh[jp * D + tx + 16 * c]; vv[1][c] = Vh[(jp + 1) * D + tx + 16 * c]; }
#pragma unroll
            for (int i = 0; i < RT; ++i) {
                const h4 pw = *reinterpret_cast<const h4*>(Ph + (RT * ty + i) * PS + jp);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    O[i][c] = dot2(pw.xy, vv[0][c], O[i][c]);
                    O[i][c] = dot2(pw.zw, vv[1][c], O[i][c]);
                }
            }
        }
    }
    if (!my_live) return;
    if (part) {
#pragma unroll
        for (int i = 0; i < RT; ++i) {
            const int r = RT * ty + i, t = r / G, h = r % G;
            float* dst = part + (((size_t) (t0 + t) * n_head + g * G + h) * blocks + blockIdx.z) * (D + 2);
#pragma unroll
            for (int c = 0; c < 8; ++c) dst[tx + 16 * c] = O[i][c];
            if (tx == 0) { dst[D] = m[i] == -INFINITY ? -INFINITY : m[i] * 0.69314718f; dst[D + 1] = l[i]; }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < RT; ++i) {
        const int r = RT * ty + i, t = r / G, h = r % G;
        const float inv = l[i] > 0.f ? 1.f / l[i] : 0.f;
        float* dst = out + ((size_t) (first + t0 + t) * n_head + g * G + h) * D;
#pragma unroll
        for (int c = 0; c < 8; ++c) dst[tx + 16 * c] = O[i][c] * inv;
    }
}

/// The whole batch: tokens [0, rows) at positions pos.. attend their rows of the q8 caches (`window`/`ring` as attend_batch()).
inline void run(const float* q, const int8_t* kc, const uint16_t* ks, size_t krs, const int8_t* vc, const uint16_t* vs, size_t vrs, float* out,
                int rows, int n_head, int kv_heads, long long pos, float scale, int window, int ring, hipStream_t stream) {
    const size_t width = (size_t) kv_heads * D;
    const long long kw = (long long) (krs ? krs : width), vw = (long long) (vrs ? vrs : width);
    static const int rt = [] { const char* v = std::getenv("STRATA_HIP_FA_RT"); return v && std::atoi(v) == 8 ? 8 : 4; }();   // RT 8 spills to 254 VGPRs and halves occupancy: slower on gfx1034
    if (n_head == kv_heads * 16) {
        const dim3 grid((rows + kTok<16> - 1) / kTok<16>, kv_heads);
        hipLaunchKernelGGL((fa_q8<4, 16>), grid, dim3(16 * (BR / 4)), 0, stream, q, kc, ks, vc, vs, kw, vw, out, rows, n_head, kv_heads, pos,
                           scale * 1.44269504f, window, ring);
        return;
    }
    const dim3 grid((rows + kTok<8> - 1) / kTok<8>, kv_heads);
    if (rt == 4)
        hipLaunchKernelGGL((fa_q8<4, 8>), grid, dim3(16 * (BR / 4)), 0, stream, q, kc, ks, vc, vs, kw, vw, out, rows, n_head, kv_heads, pos,
                           scale * 1.44269504f, window, ring);
    else
        hipLaunchKernelGGL((fa_q8<8, 8>), grid, dim3(16 * (BR / 8)), 0, stream, q, kc, ks, vc, vs, kw, vw, out, rows, n_head, kv_heads, pos,
                           scale * 1.44269504f, window, ring);
}

/// The tokens run_split() takes in one call: a workgroup's (8 with 8 query heads a KV head, 4 with 16).
inline int split_tokens(int n_head, int kv_heads) { return n_head == kv_heads * 16 ? kTok<16> : kTok<8>; }

/// A few tokens (up to TOK) over a long full-layer q8 cache, split over the keys in blocks of 512 (flash-decoding): `blocks` covers the longest
/// the call can attend (room with `at`); `part` holds tokens x n_head x blocks x (D + 2) floats; `join` adds them up (hip_split_attend::join<D>,
/// launched by the caller).  The verify step of MTP drafting: 2 to 4 tokens a call.
inline void run_split(const float* q, const int8_t* kc, const uint16_t* ks, const int8_t* vc, const uint16_t* vs, float* part, int tokens,
                      int n_head, int kv_heads, long long pos, int first, float scale, int blocks, const long long* at, hipStream_t stream) {
    const long long width = (long long) kv_heads * D;
    if (n_head == kv_heads * 16)
        hipLaunchKernelGGL((fa_q8<4, 16>), dim3(1, kv_heads, blocks), dim3(16 * (BR / 4)), 0, stream, q, kc, ks, vc, vs, width, width,
                           (float*) nullptr, tokens, n_head, kv_heads, pos, scale * 1.44269504f, 0, 0, at, first, part, blocks);
    else
        hipLaunchKernelGGL((fa_q8<4, 8>), dim3(1, kv_heads, blocks), dim3(16 * (BR / 4)), 0, stream, q, kc, ks, vc, vs, width, width,
                           (float*) nullptr, tokens, n_head, kv_heads, pos, scale * 1.44269504f, 0, 0, at, first, part, blocks);
}

}  // namespace strata::poly::hip_fa_prefill
