// IQ3_S lanes in native block order. Unpack 8 low bytes alongside the spread high bits.
// Preserve vpsignb wrap at -128 and the original per-block FMA chain.
namespace iq3s_avx2 {
struct Tables {
    uint64_t high[256]{};
    short sc[16][16]{};
    constexpr Tables() {
        for (int h = 0; h < 256; h++)
            for (int k = 0; k < 8; k++) high[h] |= uint64_t((h >> k) & 1) << (8 * k);
        for (int h = 0; h < 16; h++)
            for (int k = 0; k < 16; k++) sc[h][k] = short(2 * h + 1);
    }
};
alignas(64) static constexpr Tables tab{};
static inline void decode(const uint8_t* b, int h, __m256i& w, __m256i& signs, __m256i& scale) {
    const auto low = _mm_loadl_epi64((const __m128i*) (b + 2 + 8 * h));
    const auto id = _mm_unpacklo_epi8(low, _mm_cvtsi64_si128((long long) tab.high[b[66 + h]]));
#define IQ3S_LANE(i) int(iq3s_grid[_mm_extract_epi16(id, i)])
    w = _mm256_setr_epi32(IQ3S_LANE(0), IQ3S_LANE(1), IQ3S_LANE(2), IQ3S_LANE(3),
                          IQ3S_LANE(4), IQ3S_LANE(5), IQ3S_LANE(6), IQ3S_LANE(7));
#undef IQ3S_LANE
    uint32_t word_bits;
    std::memcpy(&word_bits, b + 74 + 4 * h, sizeof(word_bits));
    const auto word = _mm_cvtsi32_si128(static_cast<int>(word_bits));
    const auto select = _mm256_set1_epi64x(0x0101010101010101LL);
    const auto bits = _mm256_shuffle_epi8(
        _mm256_broadcastd_epi32(word),
        _mm256_set_epi64x(3 * 0x0101010101010101LL, 2 * 0x0101010101010101LL, 0x0101010101010101LL, 0));
    const auto mask = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    signs = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, mask), mask), select);
    scale = _mm256_load_si256((const __m256i*) tab.sc[(b[106 + h / 2] >> (4 * (h & 1))) & 15]);
}
static inline __m256 dot(const uint8_t* b, int nb, const block_q8_K* y) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++, b += 110) {
        __m256i sum[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
        for (int j = 0; j < 8; j += 2) {
            for (int t = 0; t < 2; t++) {
                __m256i w, s, a;
                decode(b, j + t, w, s, a);
                const auto q = _mm256_loadu_si256((const __m256i*) (y[i].qs + 32 * (j + t)));
                const auto p = _mm256_maddubs_epi16(w, _mm256_sign_epi8(q, s));
                sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(p, a));
            }
        }
        uint16_t d;
        std::memcpy(&d, b, 2);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(h2f(d) * y[i].d),
                              _mm256_cvtepi32_ps(_mm256_add_epi32(sum[0], sum[1])), acc);
    }
    return acc;
}
}  // namespace iq3s_avx2
