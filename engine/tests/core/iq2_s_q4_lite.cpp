// Model-free IQ2_S gate/up microbenchmark, no ggml oracle or AVX-VNNI needed.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    using namespace strata::kernels::cpu;
    if (!cpu_avx2_ok()) return 77;
    constexpr int n = 2048, ff = 512, row = n/256*82, experts = 32;
    std::vector<uint8_t> w(2 * ff * row * experts);
    std::mt19937 rng(37);
    for (auto& b : w) b = uint8_t(rng());
    for (size_t i = 0; i < w.size(); i += 82) { w[i] = 0; w[i+1] = 0x10; }
    const void* act[8];
    float* dst[8];
    alignas(64) uint8_t a[8][n/256*292];
    float x[n], y[8][ff], ref[8][ff];
    for (int t = 0; t < 8; ++t) {
        for (float& v : x) v = (int(rng()%2048) - 1024) / 1024.f;
        q8k_quant_avx2(x, a[t], n);
        act[t] = a[t];
        dst[t] = y[t];
    }
    for (int nt : {1, 2, 4, 8}) {
        auto run = [&](int mode, int e) {
            iq256_gu_rows_v(mode, 22, w.data() + e*2*ff*row, row, ff*row, n, act, nt, dst, 0, ff);
        };
        for (int e = 0; e < experts; ++e) {
            run(0, e);
            std::memcpy(ref, y, nt*sizeof(y[0]));
            run(kIq256Gather, e);
            if (std::memcmp(y, ref, nt*sizeof(y[0]))) return 1;
            for (int t = 0; t < nt; ++t) for (float v : y[t]) if (!std::isfinite(v)) return 2;
        }
        double us[2][7];
        for (int r = 0; r < 7; ++r) for (int j = 0; j < 2; ++j) {
            const int mode = j ^ (r & 1);
            const auto begin = std::chrono::steady_clock::now();
            for (int e = 0; e < experts; ++e) run(mode, e);
            us[mode][r] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-begin).count()/experts;
        }
        for (auto& times : us) std::sort(times,times+7);
        std::printf("IQ2_S nt=%d load=%.2f gather=%.2f us/gate+up; bitwise equal\n", nt, us[0][3], us[1][3]);
    }
}
