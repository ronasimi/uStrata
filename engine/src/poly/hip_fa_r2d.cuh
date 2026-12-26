// HIP RDNA2 (gfx103x) wave32 DPP16 FlashAttention over Gemma 4's split int8 KV cache (k_code/k_delta, v_code/v_delta).
// Ported RDNA2 wave32 16x16x16 FP16->FP32 matrix emulation (r2d_wmma_f16) from opengfx1030/radiance (libgfx1030/r2d_common.h):
//   A: lane l holds row (l & 15), k = 0..15 (replicated across both halves of wave32)
//   B: lane l holds col (l & 15), k = 0..15 (replicated across both halves of wave32)
//   D: lane l, element e = 0..7 -> D[2*e + (l >> 4)][l & 15]
//
// Supports:
//   - Gemma 4 SWA layers:  D = 256, G = 2 (n_head = 16, n_kv = 8, window = 1024, ring > 0, whole/sees_all for images)
//   - Gemma 4 Full layers: D = 512, G = 8 (n_head = 16, n_kv = 2, window = 0, ring = 0)
// Eliminates the FP16 twin buffer (sh_k_f16_/sh_v_f16_), dequant_int8_to_f16, materialized score_, and rocBLAS GEMMs.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace strata::poly::hip_fa_r2d {

typedef _Float16 v16hf __attribute__((ext_vector_type(16)));
typedef __fp16 v2hf __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));

inline bool requested() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GEMMA4_HIP_FA");
        return !v || v[0] != '0';   // ON by default on HIP RDNA2; STRATA_GEMMA4_HIP_FA=0 disables for A/B
    }();
    return on;
}

inline bool fits(int dim, int n_head, int kv_heads) {
    if (kv_heads <= 0 || n_head % kv_heads != 0) return false;
    const int g = n_head / kv_heads;
    return (dim == 256 && g == 2) || (dim == 512 && g == 8);
}

__device__ __forceinline__ uint32_t pk_f16(float x, float y) {
    union { v2hf h; uint32_t u; } q;
#if defined(__HIP_DEVICE_COMPILE__)
    q.h = __builtin_amdgcn_cvt_pkrtz(x, y);
#else
    q.h[0] = (_Float16) x;
    q.h[1] = (_Float16) y;
#endif
    return q.u;
}

__device__ __forceinline__ v8f r2d_wmma_f16(v16hf a, v16hf b, v8f c) {
    uint32_t au[8], bu[8];
    float acc[8];
    __builtin_memcpy(au, &a, 32);
    __builtin_memcpy(bu, &b, 32);
    __builtin_memcpy(acc, &c, 32);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX10__)
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t ak = au[k], bk = bu[k];
        uint32_t ash = ak;
        asm("v_mov_b32_dpp %0, %1 row_shl:1 row_mask:0x2 bank_mask:0xf bound_ctrl:1"
            : "+v"(ash) : "v"(ak));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:0  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[0]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:2  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[1]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:4  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[2]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:6  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[3]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:8  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[4]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[5]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[6]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[7]) : "v"(ash), "v"(bk));
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    const int half = (threadIdx.x & 31) >> 4;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v2hf b2;
        __builtin_memcpy(&b2, &bu[k], 4);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int src_lane = 2 * e + half;
            uint32_t a_u = __shfl(au[k], src_lane, 32);
            v2hf a2;
            __builtin_memcpy(&a2, &a_u, 4);
            acc[e] = fmaf((float) a2[0], (float) b2[0], fmaf((float) a2[1], (float) b2[1], acc[e]));
        }
    }
#endif
    v8f out;
    __builtin_memcpy(&out, acc, 32);
    return out;
}

__device__ __forceinline__ long long cache_row(long long kpos, int ring) {
    return ring > 0 ? kpos % ring : kpos;
}

// 2 waves = 64 threads per workgroup -> <= 32 KiB LDS -> 2 workgroups/CU occupancy on RDNA2 (64 KiB LDS/CU).
// D == 256, G == 2: QW = 2 query waves (BR = 32 query rows = 16 tokens), DW = 1 (256 dims/wave), 25 KiB LDS.
// D == 512, G == 8: QW = 1 query wave  (BR = 16 query rows = 2 tokens),  DW = 2 (256 dims/wave), 32 KiB LDS.
template <int D, int G>
__global__ void __launch_bounds__(64)
fa_q8_r2d_kernel(const float* __restrict__ q,
                 const int8_t* __restrict__ kc, const uint16_t* __restrict__ ks,
                 const int8_t* __restrict__ vc, const uint16_t* __restrict__ vs,
                 float* __restrict__ out,
                 int rows, int n_head, int kv_heads,
                 long long pos, float scale_log2, int window, int ring, bool whole) {
    constexpr int DW = D / 256;            // 1 for D=256, 2 for D=512
    constexpr int QW = 2 / DW;             // 2 for D=256, 1 for D=512
    constexpr int BR = QW * 16;            // 32 for D=256, 16 for D=512
    constexpr int TOK = BR / G;            // 16 for D=256/G=2, 2 for D=512/G=8
    constexpr int BC = 16;                 // keys per tile (matches r2d_wmma_f16)
    constexpr int VSTR = (D == 256) ? (BC + 2) : BC;  // 25 KiB LDS (D=256), 32 KiB exact (D=512)
    constexpr int D_SLICE = 256;
    constexpr int DC = D_SLICE / 16;       // 16 chunks of 16 dims per wave

    // Single shared LDS buffer reused between K_lds[16][D] and V_lds[D][VSTR],
    // plus Q_lds[BR][D] pre-converted to FP16 once per workgroup (16 KiB -> <= 32 KiB total).
    union SharedKV {
        _Float16 k[BC * D];
        _Float16 v[D * VSTR];
    };
    __shared__ __attribute__((aligned(16))) _Float16 Q_lds[BR * D];
    __shared__ __attribute__((aligned(16))) SharedKV smem;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half = lane >> 4;
    const int qw = wid / DW;
    const int dw = wid % DW;
    const int d_base = dw * D_SLICE;

    const int g = blockIdx.y;
    const int t0 = blockIdx.x * TOK;
    const int ntok = min(TOK, rows - t0);

    const int q_row = qw * 16 + l16;
    const int my_t = q_row / G;
    const int my_h = q_row % G;
    const bool my_live = my_t < ntok;
    const long long my_pos = pos + t0 + my_t;
    const long long my_lo = (window > 0 && my_pos - window + 1 > 0) ? (my_pos - window + 1) : 0LL;
    const long long my_hi = whole ? (pos + rows - 1) : my_pos;

    const long long blk_lo = (window > 0 && pos + t0 - window + 1 > 0) ? (pos + t0 - window + 1) : 0LL;
    const long long blk_hi = whole ? (pos + rows - 1) : (pos + t0 + ntok - 1);

    const long long row_stride = (long long) kv_heads * D;
    const long long sc_stride = row_stride >> 5;   // D / 32 per kv head

    // Pre-load and convert Q[0..BR-1][0..D-1] to FP16 * scale_log2 ONCE into Q_lds (64 threads, 16 elems/step).
    constexpr int Q_CHUNKS = BR * (D / 16);
    for (int idx = tid; idx < Q_CHUNKS; idx += 64) {
        const int r = idx / (D / 16);
        const int blk16 = idx % (D / 16);
        const int t = r / G;
        const int h = r % G;
        uint32_t* dst = reinterpret_cast<uint32_t*>(Q_lds + r * D + blk16 * 16);
        if (t < ntok) {
            const float4* qp = reinterpret_cast<const float4*>(q + ((size_t) (t0 + t) * n_head + g * G + h) * D + blk16 * 16);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 fv = qp[i];
                dst[2 * i + 0] = pk_f16(fv.x * scale_log2, fv.y * scale_log2);
                dst[2 * i + 1] = pk_f16(fv.z * scale_log2, fv.w * scale_log2);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = 0u;
        }
    }

    v8f O[DC];
#pragma unroll
    for (int dc = 0; dc < DC; ++dc) {
        O[dc] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    float m_run = -INFINITY;
    float l_run = 0.f;

    // 64 threads cooperatively load 16 keys x (D/16) chunks of 16 int8s = 16*(D/16) items
    // For D=256: 256 items -> 4 per thread. For D=512: 512 items -> 8 per thread.
    constexpr int K_ITEMS = BC * (D / 16);
    constexpr int K_PER_T = K_ITEMS / 64;

    for (long long kt = blk_lo; kt <= blk_hi; kt += BC) {
        // ---- 1. Load & dequantize 16 K rows into smem.k[key][d] ----
        __syncthreads();
#pragma unroll
        for (int u = 0; u < K_PER_T; ++u) {
            const int idx = tid + u * 64;
            const int key = idx / (D / 16);
            const int blk16 = idx % (D / 16);
            const long long kpos = kt + key;
            _Float16* dst = smem.k + key * D + blk16 * 16;
            if (kpos <= blk_hi) {
                const long long r = cache_row(kpos, ring);
                const uint4 q4 = *reinterpret_cast<const uint4*>(kc + r * row_stride + g * D + blk16 * 16);
                const float sc = __half2float(__ushort_as_half(ks[r * sc_stride + g * (D / 32) + (blk16 >> 1)]));
                const uint32_t w[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t wi = w[i];
                    dst[4 * i + 0] = (_Float16) ((float) (int8_t) (wi) * sc);
                    dst[4 * i + 1] = (_Float16) ((float) (int8_t) (wi >> 8) * sc);
                    dst[4 * i + 2] = (_Float16) ((float) (int8_t) (wi >> 16) * sc);
                    dst[4 * i + 3] = (_Float16) ((float) (int8_t) (wi >> 24) * sc);
                }
            } else {
                uint4 zero = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst) = zero;
                *reinterpret_cast<uint4*>(dst + 8) = zero;
            }
        }
        __syncthreads();

        // ---- 2. Q x K^T via r2d_wmma_f16 (full D) ----
        v8f s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int dc = 0; dc < D / 16; ++dc) {
            const int d0 = dc * 16;
            v16hf k_frag;
            {
                const uint4* kp = reinterpret_cast<const uint4*>(smem.k + l16 * D + d0);
                uint4 tmp[2] = {kp[0], kp[1]};
                __builtin_memcpy(&k_frag, tmp, 32);
            }
            v16hf q_frag;
            {
                const uint4* qp = reinterpret_cast<const uint4*>(Q_lds + q_row * D + d0);
                uint4 tmp[2] = {qp[0], qp[1]};
                __builtin_memcpy(&q_frag, tmp, 32);
            }
            s_acc = r2d_wmma_f16(k_frag, q_frag, s_acc);
        }

        // ---- 3. Online softmax in registers (1 swap16, zero LDS) ----
        float s[8];
        __builtin_memcpy(s, &s_acc, 32);
        float mx = -INFINITY;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const long long kpos = kt + 2 * e + half;
            if (!my_live || kpos < my_lo || kpos > my_hi) s[e] = -INFINITY;
            mx = fmaxf(mx, s[e]);
        }
        mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
        const float mn = fmaxf(m_run, mx);
        const float alpha = (mn == -INFINITY) ? 1.f : exp2f(m_run - mn);
        float p_loc[8];
        float p_sum = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            p_loc[e] = (mn == -INFINITY) ? 0.f : exp2f(s[e] - mn);
            p_sum += p_loc[e];
        }
        p_sum += __shfl_xor(p_sum, 16, 32);
        l_run = l_run * alpha + p_sum;
        m_run = mn;

        // Rescale O accumulators
#pragma unroll
        for (int dc = 0; dc < DC; ++dc) {
            float oc[8];
            __builtin_memcpy(oc, &O[dc], 32);
#pragma unroll
            for (int e = 0; e < 8; ++e) oc[e] *= alpha;
            __builtin_memcpy(&O[dc], oc, 32);
        }

        // Pack P[0..15, q_row] into replicated-half v16hf p_frag
        uint32_t pu[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float other = __shfl_xor(p_loc[e], 16, 32);
            const float pe = (half == 0) ? p_loc[e] : other;
            const float po = (half == 0) ? other : p_loc[e];
            pu[e] = pk_f16(pe, po);
        }
        v16hf p_frag;
        __builtin_memcpy(&p_frag, pu, 32);

        // ---- 4. Load & dequantize 16 V rows transposed into smem.v[d][key] ----
        __syncthreads();
#pragma unroll
        for (int u = 0; u < K_PER_T; ++u) {
            const int idx = tid + u * 64;
            const int key = idx / (D / 16);
            const int blk16 = idx % (D / 16);
            const int d0 = blk16 * 16;
            const long long kpos = kt + key;
            if (kpos <= blk_hi) {
                const long long r = cache_row(kpos, ring);
                const uint4 q4 = *reinterpret_cast<const uint4*>(vc + r * row_stride + g * D + d0);
                const float sc = __half2float(__ushort_as_half(vs[r * sc_stride + g * (D / 32) + (blk16 >> 1)]));
                const uint32_t w[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t wi = w[i];
                    smem.v[(d0 + 4 * i + 0) * VSTR + key] = (_Float16) ((float) (int8_t) (wi) * sc);
                    smem.v[(d0 + 4 * i + 1) * VSTR + key] = (_Float16) ((float) (int8_t) (wi >> 8) * sc);
                    smem.v[(d0 + 4 * i + 2) * VSTR + key] = (_Float16) ((float) (int8_t) (wi >> 16) * sc);
                    smem.v[(d0 + 4 * i + 3) * VSTR + key] = (_Float16) ((float) (int8_t) (wi >> 24) * sc);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) smem.v[(d0 + i) * VSTR + key] = (_Float16) 0.f;
            }
        }
        __syncthreads();

        // ---- 5. P x V via r2d_wmma_f16 (this wave's D_SLICE = 256 dims) ----
#pragma unroll 4
        for (int dc = 0; dc < DC; ++dc) {
            const int d0 = d_base + dc * 16;
            v16hf v_frag;
            {
                const _Float16* vp = smem.v + (d0 + l16) * VSTR;
                uint32_t vu[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    vu[i] = *reinterpret_cast<const uint32_t*>(vp + 2 * i);
                }
                __builtin_memcpy(&v_frag, vu, 32);
            }
            O[dc] = r2d_wmma_f16(v_frag, p_frag, O[dc]);
        }
    }

    if (!my_live) return;
    const float inv_l = l_run > 0.f ? (1.f / l_run) : 0.f;
    float* dst = out + ((size_t) (t0 + my_t) * n_head + g * G + my_h) * D;
#pragma unroll
    for (int dc = 0; dc < DC; ++dc) {
        float oc[8];
        __builtin_memcpy(oc, &O[dc], 32);
        const int d0 = d_base + dc * 16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            dst[d0 + 2 * e + half] = oc[e] * inv_l;
        }
    }
}

inline bool run(const float* q, const int8_t* kc, const uint16_t* ks, const int8_t* vc, const uint16_t* vs,
                float* out, int rows, int n_head, int kv_heads, long long pos, float scale, int window, int ring,
                bool whole, hipStream_t stream) {
    if (!requested()) return false;
    if (kv_heads <= 0 || n_head % kv_heads != 0) return false;
    const int g = n_head / kv_heads;
    const float scale_log2 = scale * 1.44269504f;
    if (g == 2 && n_head == 16) {
        // D = 256, G = 2 -> TOK = 16, 64 threads, 25 KiB LDS (2 WG/CU)
        const dim3 grid((rows + 15) / 16, kv_heads);
        hipLaunchKernelGGL((fa_q8_r2d_kernel<256, 2>), grid, dim3(64), 0, stream,
                           q, kc, ks, vc, vs, out, rows, n_head, kv_heads, pos, scale_log2, window, ring, whole);
        return true;
    }
    if (g == 8 && n_head == 16) {
        // D = 512, G = 8 -> TOK = 2, 64 threads, 32 KiB LDS (2 WG/CU)
        const dim3 grid((rows + 1) / 2, kv_heads);
        hipLaunchKernelGGL((fa_q8_r2d_kernel<512, 8>), grid, dim3(64), 0, stream,
                           q, kc, ks, vc, vs, out, rows, n_head, kv_heads, pos, scale_log2, window, ring, whole);
        return true;
    }
    return false;
}

}  // namespace strata::poly::hip_fa_r2d
