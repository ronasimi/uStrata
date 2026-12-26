// src/poly/cpu_iq_avx2_8row.inc - 8-token AVX2 / AVX-VNNI IQ weight-reuse dot kernels.
//
// Included by cpu_iq_avx2_8row.cpp (STRATA_POLY_IQ8_VNNI = 0) and cpu_iq_avxvnni_8row.cpp (STRATA_POLY_IQ8_VNNI = 1).
// ZERO runtime static constructors: every lookup table is constexpr or plain C POD static const from strata-quant-common.h.
// Formats: Q3_K (11), Q4_K (12), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23).

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly::detail {
namespace {

inline float h2f(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline uint16_t u16_le(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t u32_le(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint64_t u64_le(const uint8_t* p) noexcept {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// 32 sign bits -> 32 bytes of -1 (bit set) / +1, computed once per 32-value half and shared across all NT tokens.
// Direct memory vbroadcastss executes on Haswell Load Ports 2/3 (0 Port-5 uops, matching commit 4116b49).
inline __m256i sgn_vec_mem(const uint8_t* p) noexcept {
    const __m256i bits = _mm256_shuffle_epi8(
        _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(p))),
        _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                         1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                         1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                         1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}

// Compile-time 16-lane int16 scale tables: loaded on Haswell Load Ports 2/3 (0 Port-5 vpbroadcastw uops).
struct OddScaleTable {
    alignas(32) int16_t v[16][16];
    constexpr OddScaleTable() : v{} {
        for (int i = 0; i < 16; ++i)
            for (int k = 0; k < 16; ++k) v[i][k] = static_cast<int16_t>(2 * i + 1);
    }
};
static constexpr OddScaleTable kOddScales{};

struct Signed64ScaleTable {
    alignas(32) int16_t v[64][16];
    constexpr Signed64ScaleTable() : v{} {
        for (int i = 0; i < 64; ++i)
            for (int k = 0; k < 16; ++k) v[i][k] = static_cast<int16_t>(i - 32);
    }
};
static constexpr Signed64ScaleTable kSigned64Scales{};

// Two 16-value odd scales (2*a+1, 2*b+1) for one 32-value half (IQ2_S): int16 lanes 0..7 = 2*a+1, 8..15 = 2*b+1.
inline __m256i sc16_odd(uint32_t a, uint32_t b) noexcept {
    const __m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kOddScales.v[a & 15u]));
    const __m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kOddScales.v[b & 15u]));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

inline __m256i sc32_odd(uint32_t idx) noexcept {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(kOddScales.v[idx & 15u]));
}

inline __m256i sc32_signed64(uint32_t idx) noexcept {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(kSigned64Scales.v[idx & 63u]));
}

// Compile-time even-parity 8-byte sign table (identical to ggml's keven_signs_q2xs). Zero runtime constructor!
struct EvenSignsTable {
    uint64_t v[128];
    constexpr EvenSignsTable() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const int s = i | (par << 7);
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) {
                r |= static_cast<uint64_t>(((s >> k) & 1) ? 0xFF : 0x01) << (8 * k);
            }
            v[i] = r;
        }
    }
};
static constexpr EvenSignsTable kEvenSigns{};
static_assert(kEvenSigns.v[0] == 0x0101010101010101ull && kEvenSigns.v[1] == 0xFF010101010101FFull,
              "kEvenSigns parity table mismatch");

inline float hsum8(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline __m256i iq_acc(__m256i acc, __m256i prod16, __m256i scale16) noexcept {
#if STRATA_POLY_IQ8_VNNI
    return _mm256_dpwssd_avx_epi32(acc, prod16, scale16);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, scale16));
#endif
}

constexpr int kPrefetchAhead = 2048;

inline void prefetch_ahead(const uint8_t* p) noexcept {
    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(p + 64), _MM_HINT_T0);
}

// ---- Per-format 32-value half decoders (values 64*j + 32*half .. +31) ----
template <int TY> struct Fmt32;

template <> struct Fmt32<16> {  // IQ2_XXS (66 B)
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) noexcept {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t w0 = u32_le(q);
        const uint32_t w1 = u32_le(q + 4);
        g = _mm256_set_epi64x(static_cast<long long>(iq2xxs_grid[w0 >> 24]),
                              static_cast<long long>(iq2xxs_grid[(w0 >> 16) & 255u]),
                              static_cast<long long>(iq2xxs_grid[(w0 >> 8) & 255u]),
                              static_cast<long long>(iq2xxs_grid[w0 & 255u]));
        sgn = _mm256_set_epi64x(static_cast<long long>(kEvenSigns.v[(w1 >> 21) & 127u]),
                                static_cast<long long>(kEvenSigns.v[(w1 >> 14) & 127u]),
                                static_cast<long long>(kEvenSigns.v[(w1 >> 7) & 127u]),
                                static_cast<long long>(kEvenSigns.v[w1 & 127u]));
        sc = sc32_odd(w1 >> 28);
    }
};

template <> struct Fmt32<22> {  // IQ2_S (82 B)
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) noexcept {
        const uint8_t* qs = b + 2 + 8 * j + 4 * half;
        const uint8_t h = b[66 + 2 * j + half];
        g = _mm256_set_epi64x(
            static_cast<long long>(iq2s_grid[qs[3] | ((h << 2) & 0x300)]),
            static_cast<long long>(iq2s_grid[qs[2] | ((h << 4) & 0x300)]),
            static_cast<long long>(iq2s_grid[qs[1] | ((h << 6) & 0x300)]),
            static_cast<long long>(iq2s_grid[qs[0] | ((h << 8) & 0x300)]));
        sgn = sgn_vec_mem(b + 2 + 32 + 8 * j + 4 * half);
        const uint8_t sb = b[74 + 2 * j + half];
        sc = sc16_odd(sb & 15u, sb >> 4);
    }
};

template <> struct Fmt32<18> {  // IQ3_XXS (98 B)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) noexcept {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        g = _mm256_set_epi32(static_cast<int>(iq3xxs_grid[q[7]]), static_cast<int>(iq3xxs_grid[q[6]]),
                             static_cast<int>(iq3xxs_grid[q[5]]), static_cast<int>(iq3xxs_grid[q[4]]),
                             static_cast<int>(iq3xxs_grid[q[3]]), static_cast<int>(iq3xxs_grid[q[2]]),
                             static_cast<int>(iq3xxs_grid[q[1]]), static_cast<int>(iq3xxs_grid[q[0]]));
        const uint32_t w = u32_le(b + 2 + 64 + 8 * j + 4 * half);
        sgn = _mm256_set_epi64x(static_cast<long long>(kEvenSigns.v[(w >> 21) & 127u]),
                                static_cast<long long>(kEvenSigns.v[(w >> 14) & 127u]),
                                static_cast<long long>(kEvenSigns.v[(w >> 7) & 127u]),
                                static_cast<long long>(kEvenSigns.v[w & 127u]));
        sc = sc32_odd(w >> 28);
    }
};

template <> struct Fmt32<21> {  // IQ3_S (110 B)
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) noexcept {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t h = b[66 + 2 * j + half];
#define G3(k) static_cast<int>(iq3s_grid[q[k] | ((h << (8 - (k))) & 0x100u)])
        g = _mm256_set_epi32(G3(7), G3(6), G3(5), G3(4), G3(3), G3(2), G3(1), G3(0));
#undef G3
        sgn = sgn_vec_mem(b + 74 + 8 * j + 4 * half);
        const uint8_t s = b[106 + j];
        sc = sc32_odd(half ? (s >> 4) : (s & 15u));
    }
};

template <> struct Fmt32<23> {  // IQ4_XS (136 B)
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) noexcept {
        const int H = 2 * j + half;
        const __m128i values = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
        const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8 + 16 * H));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const __m256i q4 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(values, _mm_and_si128(bits, m4))),
            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)), 1);
        g = _mm256_sign_epi8(q4, q4);
        sgn = _mm256_sign_epi8(_mm256_set1_epi8(1), q4);
        const uint32_t ls = ((b[4 + (H >> 1)] >> (4 * (H & 1))) & 0xfu) | (((u16_le(b + 2) >> (2 * H)) & 3u) << 4);
        sc = sc32_signed64(ls);
    }
};

template <int TY, int NT>
inline void row_dot_generic(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + static_cast<size_t>(i) * Fmt32<TY>::bytes;
        prefetch_ahead(blk + kPrefetchAhead);
        __m256i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                __m256i g, sgn, sc;
                Fmt32<TY>::decode(blk, j, half, g, sgn, sc);
                const int off = 64 * j + 32 * half;
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs + off));
                    const __m256i ys = _mm256_sign_epi8(yv, sgn);
                    acci[t] = iq_acc(acci[t], _mm256_maddubs_epi16(g, ys), sc);
                }
            }
        }
        const float dx = h2f(u16_le(blk)) * Fmt32<TY>::K;
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(acci[t]), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

// IQ2_XS (17) vectorized sign/scale decode (uses single int32 accumulator at NT >= 3 to stay inside 16 YMM registers).
static constexpr uint8_t kIq2xsBitSel[32] = {
    1, 2, 4, 8, 16, 32, 64, 0x80u, 1, 2, 4, 8, 16, 32, 64, 0x80u,
    1, 2, 4, 8, 16, 32, 64, 0x80u, 1, 2, 4, 8, 16, 32, 64, 0x80u};
static constexpr int8_t kIq2xsShufEven[32] = {
    0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2,
    4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6};
static constexpr int8_t kIq2xsShufOdd[32] = {
    8, 8, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 10, 10,
    12, 12, 12, 12, 12, 12, 12, 12, 14, 14, 14, 14, 14, 14, 14, 14};
static constexpr uint8_t kIq2xsBitHelp[32] = {
    0x00u, 0x80u, 0x80u, 0x00u, 0x80u, 0x00u, 0x00u, 0x80u,
    0x80u, 0x00u, 0x00u, 0x80u, 0x00u, 0x80u, 0x80u, 0x00u,
    0x00u, 0x80u, 0x80u, 0x00u, 0x80u, 0x00u, 0x00u, 0x80u,
    0x80u, 0x00u, 0x00u, 0x80u, 0x00u, 0x80u, 0x80u, 0x00u};
static constexpr uint8_t kIq2xsScShuffle[128] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
    8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
    10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
    12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
    14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15};

template <int NT>
inline void row_dot_iq2xs(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    const __m256i bsel = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kIq2xsBitSel));
    const __m256i shev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kIq2xsShufEven));
    const __m256i shod = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kIq2xsShufOdd));
    const __m256i bhelp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kIq2xsBitHelp));
    const __m256i m511 = _mm256_set1_epi16(511);
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);
    const __m256i one8 = _mm256_set1_epi8(1);

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + static_cast<size_t>(i) * 74;
        prefetch_ahead(blk + kPrefetchAhead);
        __m128i st = _mm_set1_epi64x(static_cast<long long>(u64_le(blk + 66)));
        st = _mm_unpacklo_epi8(_mm_and_si128(st, m4), _mm_and_si128(_mm_srli_epi16(st, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(st, 1), m1);

        constexpr int kAccs = (NT <= 2) ? 2 : 1;
        __m256i acc[NT][kAccs];
        for (int t = 0; t < NT; ++t) {
            acc[t][0] = _mm256_setzero_si256();
            if constexpr (kAccs == 2) acc[t][1] = _mm256_setzero_si256();
        }
        for (int jj = 0; jj < 2; ++jj) {
            const __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2 + 32 * jj));
            const __m256i p7 = _mm256_srli_epi16(q2, 9);
            const __m256i p3 = _mm256_srli_epi16(q2, 13);
            const __m256i fsb = _mm256_or_si256(p7, _mm256_shuffle_epi8(bhelp, _mm256_xor_si256(p7, p3)));
            const __m256i s01 = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(fsb));
            const __m256i s23 = _mm256_broadcastsi128_si256(_mm256_extracti128_si256(fsb, 1));
            alignas(32) uint16_t gi[16];
            _mm256_store_si256(reinterpret_cast<__m256i*>(gi), _mm256_and_si256(q2, m511));
            for (int h = 0; h < 4; ++h) {
                const int H = 4 * jj + h;
                const __m256i g = _mm256_set_epi64x(static_cast<long long>(iq2xs_grid[gi[4 * h + 3]]),
                                                    static_cast<long long>(iq2xs_grid[gi[4 * h + 2]]),
                                                    static_cast<long long>(iq2xs_grid[gi[4 * h + 1]]),
                                                    static_cast<long long>(iq2xs_grid[gi[4 * h + 0]]));
                const __m256i sb = _mm256_shuffle_epi8(h < 2 ? s01 : s23, (h & 1) ? shod : shev);
                const __m256i sgn = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, bsel), bsel), one8);
                const __m256i sc = _mm256_cvtepi8_epi16(
                    _mm_shuffle_epi8(scales, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq2xsScShuffle) + H)));
                const int off = 128 * jj + 32 * h;
                const int ai = (kAccs == 2) ? (h & 1) : 0;
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs + off));
                    const __m256i ys = _mm256_sign_epi8(yv, sgn);
                    acc[t][ai] = iq_acc(acc[t][ai], _mm256_maddubs_epi16(g, ys), sc);
                }
            }
        }
        const float dx = h2f(u16_le(blk)) * 0.125f;
        for (int t = 0; t < NT; ++t) {
            const __m256i tot = (kAccs == 2) ? _mm256_add_epi32(acc[t][0], acc[t][1]) : acc[t][0];
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(tot), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

// Q3_K (11, 110 B) & Q4_K (12, 144 B) 8-token weight-reuse kernels (1 DDR5 weight read for up to 8 tokens + AVX-VNNI).
static constexpr uint8_t kQ3kScaleShuf[128] = {
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,   2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
    4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,   6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
    8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,  10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
   12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,  14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};

static constexpr uint8_t kQ4kScaleShuf[256] = {
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
    4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
    6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
    8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
   10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
   12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
   14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};

template <int NT>
inline void row_dot_q3k(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i mone = _mm256_set1_epi8(1);
    const __m128i m32 = _mm_set1_epi8(32);

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const block_q3_K* blk = reinterpret_cast<const block_q3_K*>(row) + i;
        prefetch_ahead(reinterpret_cast<const uint8_t*>(blk) + kPrefetchAhead);
        const float dw = h2f(blk->d);
        uint32_t aux[3];
        std::memcpy(aux, blk->scales, 12);
        __m128i scales128 = _mm_set_epi32(
            static_cast<int>(((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
            static_cast<int>(((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
            static_cast<int>((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
            static_cast<int>((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
        const __m128i ls = _mm256_castsi256_si128(all_scales);
        const __m128i hs = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = {
            _mm256_inserti128_si256(_mm256_castsi128_si256(ls), ls, 1),
            _mm256_inserti128_si256(_mm256_castsi128_si256(hs), hs, 1)};
        const __m256i hbits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->hmask));

        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        int bit = 0;
        for (int j = 0; j < 2; ++j) {
            const __m256i q3bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->qs + 32 * j));
            for (int sub = 0; sub < 4; ++sub, ++bit) {
                const __m256i q3l = (sub == 0) ? _mm256_and_si256(q3bits, m3)
                                               : _mm256_and_si256(_mm256_srli_epi16(q3bits, 2 * sub), m3);
                const __m256i q3h = _mm256_slli_epi16(
                    _mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
                const __m256i sc = _mm256_shuffle_epi8(
                    scales[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kQ3kScaleShuf) + sub));
                const int off = 128 * j + 32 * sub;
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs + off));
                    const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(q3l, q8), _mm256_maddubs_epi16(q3h, q8));
                    sumi[t] = iq_acc(sumi[t], p16, sc);
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * dw), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

template <int NT>
inline void row_dot_q4k(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    constexpr uint32_t kmask3 = 0x03030303u;
    const __m256i m4 = _mm256_set1_epi8(0x0F);

    __m256 accf[NT];
    __m128 accm[NT];
    for (int t = 0; t < NT; ++t) {
        accf[t] = _mm256_setzero_ps();
        accm[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nblocks; ++i) {
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(row) + i;
        prefetch_ahead(reinterpret_cast<const uint8_t*>(blk) + kPrefetchAhead);
        const float dx = h2f(blk->d);
        const float dminx = h2f(blk->dmin);
        uint32_t utmp[4];
        std::memcpy(utmp, blk->scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            static_cast<int>(utmp[3]), static_cast<int>(utmp[2]), static_cast<int>(utmp[1]), static_cast<int>(utmp[0])));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);
        const __m256i scales = _mm256_inserti128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        for (int t = 0; t < NT; ++t) {
            const float dmin = -y[t][i].d * dminx;
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].bsums));
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            accm[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s)), accm[t]);
        }

        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->qs + 32 * j));
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i scale_l = _mm256_shuffle_epi8(
                scales, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kQ4kScaleShuf) + (2 * j + 0)));
            const int off = 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m256i q8l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs + off));
                sumi[t] = iq_acc(sumi[t], _mm256_maddubs_epi16(q4l, q8l), scale_l);
            }
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            const __m256i scale_h = _mm256_shuffle_epi8(
                scales, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kQ4kScaleShuf) + (2 * j + 1)));
            for (int t = 0; t < NT; ++t) {
                const __m256i q8h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs + off + 32));
                sumi[t] = iq_acc(sumi[t], _mm256_maddubs_epi16(q4h, q8h), scale_h);
            }
        }
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * dx), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = _mm_add_ps(accm[t], _mm_movehl_ps(accm[t], accm[t]));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum8(accf[t]) + _mm_cvtss_f32(m);
    }
}

template <int NT>
inline void row_dot_q5k(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    constexpr uint32_t kmask3 = 0x03030303u;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m16 = _mm256_set1_epi8(0x10);

    __m256 accf[NT];
    __m128 accm[NT];
    for (int t = 0; t < NT; ++t) {
        accf[t] = _mm256_setzero_ps();
        accm[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nblocks; ++i) {
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(row) + i;
        prefetch_ahead(reinterpret_cast<const uint8_t*>(blk) + kPrefetchAhead);
        _mm_prefetch(reinterpret_cast<const char*>(blk) + kPrefetchAhead + 128, _MM_HINT_T0);
        const float dx = h2f(blk->d);
        const float dminx = h2f(blk->dmin);
        uint32_t utmp[4];
        std::memcpy(utmp, blk->scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            static_cast<int>(utmp[3]), static_cast<int>(utmp[2]), static_cast<int>(utmp[1]), static_cast<int>(utmp[0])));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);
        const __m256i scales = _mm256_inserti128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        for (int t = 0; t < NT; ++t) {
            const float dmin = -y[t][i].d * dminx;
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].bsums));
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            accm[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s)), accm[t]);
        }

        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->qh));
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->qs + 32 * j));
            const __m256i bm1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * j)));
            const __m256i bm2 = _mm256_set1_epi8(static_cast<char>(1u << (2 * j + 1)));
            const __m256i hl = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bm1), bm1), m16);
            const __m256i hh = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bm2), bm2), m16);
            const __m256i q5l = _mm256_or_si256(_mm256_and_si256(q4bits, m4), hl);
            const __m256i scale_l = _mm256_shuffle_epi8(
                scales, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kQ4kScaleShuf) + (2 * j + 0)));
            const int off = 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m256i q8l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs + off));
                sumi[t] = iq_acc(sumi[t], _mm256_maddubs_epi16(q5l, q8l), scale_l);
            }
            const __m256i q5h = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4), hh);
            const __m256i scale_h = _mm256_shuffle_epi8(
                scales, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kQ4kScaleShuf) + (2 * j + 1)));
            for (int t = 0; t < NT; ++t) {
                const __m256i q8h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs + off + 32));
                sumi[t] = iq_acc(sumi[t], _mm256_maddubs_epi16(q5h, q8h), scale_h);
            }
        }
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * dx), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = _mm_add_ps(accm[t], _mm_movehl_ps(accm[t], accm[t]));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum8(accf[t]) + _mm_cvtss_f32(m);
    }
}

template <int NT>
inline void row_dot_q6k(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(row) + i;
        prefetch_ahead(reinterpret_cast<const uint8_t*>(blk) + kPrefetchAhead);
        _mm_prefetch(reinterpret_cast<const char*>(blk) + kPrefetchAhead + 128, _MM_HINT_T0);
        const float dx = h2f(blk->d);
        const __m128i sc8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk->scales));
        const __m256i all_scales = _mm256_cvtepi8_epi16(sc8);
        const __m128i ls = _mm256_castsi256_si128(all_scales);
        const __m128i hs = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = {
            _mm256_inserti128_si256(_mm256_castsi128_si256(ls), ls, 1),
            _mm256_inserti128_si256(_mm256_castsi128_si256(hs), hs, 1)};

        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const __m256i bsums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].bsums));
            sumi[t] = _mm256_sub_epi32(_mm256_setzero_si256(),
                                       _mm256_slli_epi32(_mm256_madd_epi16(all_scales, bsums), 5));
        }
        for (int j = 0; j < 2; ++j) {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->ql + 64 * j));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->ql + 64 * j + 32));
            const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->qh + 32 * j));

            const __m256i q[4] = {
                _mm256_or_si256(_mm256_and_si256(ql0, m4),
                                _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4)),
                _mm256_or_si256(_mm256_and_si256(ql1, m4),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 4))};

            for (int sub = 0; sub < 4; ++sub) {
                const __m256i sc = _mm256_shuffle_epi8(
                    scales[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kQ3kScaleShuf) + sub));
                const int off = 128 * j + 32 * sub;
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs + off));
                    sumi[t] = iq_acc(sumi[t], _mm256_maddubs_epi16(q[sub], q8), sc);
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * dx), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

template <int NT>
inline void row_dot_iq4nl(const uint8_t* row, int nblocks, const block_q8_0* const* y, float* res) noexcept {
    // kvalues_iq4nl is defined in strata-quant-common.h (16 signed int8 values).
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();

    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + static_cast<size_t>(i) * sizeof(block_iq4_nl);
        if ((i & 3) == 0) prefetch_ahead(blk + kPrefetchAhead);
        const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2)));
        const __m256i q4 = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b));
        const __m256i aq = _mm256_sign_epi8(q4, q4);
        const __m256 dx = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk))));
        for (int t = 0; t < NT; ++t) {
            const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs));
            const __m256 dy = _mm256_broadcastss_ps(
                _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&y[t][i].d))));
            const __m256i p16 = _mm256_maddubs_epi16(aq, _mm256_sign_epi8(q8, q4));
            const __m256i p32 = iq_acc(_mm256_setzero_si256(), p16, ones16);
            accf[t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dy), _mm256_cvtepi32_ps(p32), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

template <int NT>
inline void row_dot_q4_0(const uint8_t* row, int nblocks, const block_q8_0* const* y, float* res) noexcept {
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i off8 = _mm256_set1_epi8(8);
    const __m256i nibble = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();

    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + static_cast<size_t>(i) * sizeof(block_q4_0);
        if ((i & 3) == 0) prefetch_ahead(blk + kPrefetchAhead);
        const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2)));
        const __m256i q4 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b), off8);
        const __m256i aq = _mm256_sign_epi8(q4, q4);
        const __m256 dx = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk))));
        for (int t = 0; t < NT; ++t) {
            const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs));
            const __m256 dy = _mm256_broadcastss_ps(
                _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&y[t][i].d))));
            const __m256i p16 = _mm256_maddubs_epi16(aq, _mm256_sign_epi8(q8, q4));
            const __m256i p32 = iq_acc(_mm256_setzero_si256(), p16, ones16);
            accf[t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dy), _mm256_cvtepi32_ps(p32), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

template <int NT>
inline void row_dot_q2k(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    const __m128i m3 = _mm_set1_epi8(0x03);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i m2 = _mm_set1_epi16(0x0202);
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();

    for (int i = 0; i < nblocks; ++i) {
        const block_q2_K* blk = reinterpret_cast<const block_q2_K*>(row) + i;
        if ((i & 1) == 0) prefetch_ahead(reinterpret_cast<const uint8_t*>(blk) + kPrefetchAhead);
        const float dx = h2f(blk->d);
        const float dmin = -h2f(blk->dmin);

        const __m128i ms = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk->scales));
        const __m128i sc16 = _mm_and_si128(ms, m4);
        const __m128i mn16 = _mm_and_si128(_mm_srli_epi16(ms, 4), m4);
        const __m128i mins_0 = _mm_cvtepi8_epi16(mn16);
        const __m128i mins_1 = _mm_cvtepi8_epi16(_mm_unpackhi_epi64(mn16, mn16));
        const __m128i scales[2] = {
            _mm_cvtepi8_epi16(sc16),
            _mm_cvtepi8_epi16(_mm_unpackhi_epi64(sc16, sc16)),
        };

        __m128i sumi0[NT], sumi1[NT];
        for (int t = 0; t < NT; ++t) {
            const __m128i sm0 = _mm_madd_epi16(mins_0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&y[t][i].bsums[0])));
            const __m128i sm1 = _mm_madd_epi16(mins_1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&y[t][i].bsums[8])));
            const __m256i sm = _mm256_insertf128_si256(_mm256_castsi128_si256(sm0), sm1, 1);
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * dmin), _mm256_cvtepi32_ps(sm), accf[t]);
            sumi0[t] = _mm_setzero_si128();
            sumi1[t] = _mm_setzero_si128();
        }

        const uint8_t* q2 = blk->qs;
        for (int j = 0; j < 2; ++j) {
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q2));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q2 + 16));
            q2 += 32;
            const __m128i q[8] = {
                _mm_and_si128(b0, m3),
                _mm_and_si128(b1, m3),
                _mm_and_si128(_mm_srli_epi16(b0, 2), m3),
                _mm_and_si128(_mm_srli_epi16(b1, 2), m3),
                _mm_and_si128(_mm_srli_epi16(b0, 4), m3),
                _mm_and_si128(_mm_srli_epi16(b1, 4), m3),
                _mm_and_si128(_mm_srli_epi16(b0, 6), m3),
                _mm_and_si128(_mm_srli_epi16(b1, 6), m3),
            };
            __m128i shuf = _mm_set1_epi16(0x0100);
            for (int k = 0; k < 8; ++k) {
                const __m128i sc = _mm_shuffle_epi8(scales[j], shuf);
                shuf = _mm_add_epi16(shuf, m2);
                const int off = 128 * j + 16 * k;
                for (int t = 0; t < NT; ++t) {
                    const __m128i q8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y[t][i].qs + off));
                    const __m128i p32 = _mm_madd_epi16(sc, _mm_maddubs_epi16(q[k], q8));
                    if (k & 1) sumi1[t] = _mm_add_epi32(sumi1[t], p32);
                    else       sumi0[t] = _mm_add_epi32(sumi0[t], p32);
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            const __m256i si = _mm256_insertf128_si256(_mm256_castsi128_si256(sumi0[t]), sumi1[t], 1);
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * dx), _mm256_cvtepi32_ps(si), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

template <int TY, int NT>
inline void row_dot_nt(const uint8_t* row, int nblocks, const void* const* act_rows, float* res) noexcept {
    if constexpr (TY == 2) {
        const block_q8_0* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = static_cast<const block_q8_0*>(act_rows[t]);
        row_dot_q4_0<NT>(row, nblocks, y, res);
    } else if constexpr (TY == 20) {
        const block_q8_0* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = static_cast<const block_q8_0*>(act_rows[t]);
        row_dot_iq4nl<NT>(row, nblocks, y, res);
    } else {
        const block_q8_K* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = static_cast<const block_q8_K*>(act_rows[t]);
        if constexpr (TY == 10)      row_dot_q2k<NT>(row, nblocks, y, res);
        else if constexpr (TY == 11) row_dot_q3k<NT>(row, nblocks, y, res);
        else if constexpr (TY == 12) row_dot_q4k<NT>(row, nblocks, y, res);
        else if constexpr (TY == 13) row_dot_q5k<NT>(row, nblocks, y, res);
        else if constexpr (TY == 14) row_dot_q6k<NT>(row, nblocks, y, res);
        else if constexpr (TY == 17) row_dot_iq2xs<NT>(row, nblocks, y, res);
        else                         row_dot_generic<TY, NT>(row, nblocks, y, res);
    }
}

template <int TY>
void dot_rows_tiled8(int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept {
    const int nblocks = (TY == 2 || TY == 20) ? (n / 32) : (n / QK_K);
    for (int t0 = 0; t0 < m;) {
        const int k = (m - t0) < 8 ? (m - t0) : 8;
        switch (k) {
            case 1: row_dot_nt<TY, 1>(w_row, nblocks, act_rows + t0, out + t0); break;
            case 2: row_dot_nt<TY, 2>(w_row, nblocks, act_rows + t0, out + t0); break;
            case 3: row_dot_nt<TY, 3>(w_row, nblocks, act_rows + t0, out + t0); break;
            case 4: row_dot_nt<TY, 4>(w_row, nblocks, act_rows + t0, out + t0); break;
            case 5: row_dot_nt<TY, 5>(w_row, nblocks, act_rows + t0, out + t0); break;
            case 6: row_dot_nt<TY, 6>(w_row, nblocks, act_rows + t0, out + t0); break;
            case 7: row_dot_nt<TY, 7>(w_row, nblocks, act_rows + t0, out + t0); break;
            default: row_dot_nt<TY, 8>(w_row, nblocks, act_rows + t0, out + t0); break;
        }
        t0 += k;
    }
}

}  // namespace

void STRATA_POLY_IQ8_FN(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept {
    if (m <= 0 || n <= 0) return;
    switch (type) {
        case 2:  dot_rows_tiled8<2>(n, m, out, w_row, act_rows); break;
        case 10: dot_rows_tiled8<10>(n, m, out, w_row, act_rows); break;
        case 11: dot_rows_tiled8<11>(n, m, out, w_row, act_rows); break;
        case 12: dot_rows_tiled8<12>(n, m, out, w_row, act_rows); break;
        case 13: dot_rows_tiled8<13>(n, m, out, w_row, act_rows); break;
        case 14: dot_rows_tiled8<14>(n, m, out, w_row, act_rows); break;
        case 16: dot_rows_tiled8<16>(n, m, out, w_row, act_rows); break;
        case 17: dot_rows_tiled8<17>(n, m, out, w_row, act_rows); break;
        case 18: dot_rows_tiled8<18>(n, m, out, w_row, act_rows); break;
        case 20: dot_rows_tiled8<20>(n, m, out, w_row, act_rows); break;
        case 21: dot_rows_tiled8<21>(n, m, out, w_row, act_rows); break;
        case 22: dot_rows_tiled8<22>(n, m, out, w_row, act_rows); break;
        case 23: dot_rows_tiled8<23>(n, m, out, w_row, act_rows); break;
        default: break;
    }
}

}  // namespace strata::poly::detail
