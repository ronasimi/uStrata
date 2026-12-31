// adapt_hysteresis_test: proportional + additive LFU hysteresis for VRAM expert promotion.
#include "strata/core/adapt_hysteresis.hpp"

#include <cmath>
#include <cstdio>

namespace {
int g_fail = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}
bool near(float a, float b) { return std::fabs(a - b) < 1e-5f; }
}  // namespace

int main() {
    using namespace strata::core;

    // Cold victims stay governed by the additive floor (min_gain = 1.5)
    check(near(adapt_swap_margin(0.0f, 1.5f, 0.25f), 1.5f), "cold victim (0.0) uses min_gain floor");
    check(near(adapt_swap_margin(2.0f, 1.5f, 0.25f), 1.5f), "low victim (2.0 * 0.25 = 0.5) uses min_gain floor");
    check(near(adapt_swap_margin(6.0f, 1.5f, 0.25f), 1.5f), "crossover at victim == 6.0 (6 * 0.25 == 1.5)");

    // Warm victims require proportional +25% lead to prevent ping-pong thrashing
    check(near(adapt_swap_margin(20.0f, 1.5f, 0.25f), 5.0f), "warm victim (20.0) requires +5.0 (+25%)");
    check(!adapt_swap_worth(21.6f, 20.0f, 1.5f, 0.25f), "warm victim (20.0 vs 21.6) rejects +8% ping-pong swap");
    check(adapt_swap_worth(25.0f, 20.0f, 1.5f, 0.25f), "warm victim (20.0 vs 25.0) admits +25% swap");

    // Cold victim still admits immediately at +1.5
    check(adapt_swap_worth(2.0f, 0.5f, 1.5f, 0.25f), "cold victim (0.5 vs 2.0) admits at +1.5");
    check(!adapt_swap_worth(1.9f, 0.5f, 1.5f, 0.25f), "cold victim (0.5 vs 1.9) rejects below +1.5");

    // hyst_frac == 0.0 restores legacy flat additive behavior
    check(near(adapt_swap_margin(20.0f, 1.5f, 0.0f), 1.5f), "hyst_frac=0 restores flat min_gain");
    check(adapt_swap_worth(21.6f, 20.0f, 1.5f, 0.0f), "hyst_frac=0 admits 21.6 over 20.0");

    // Checked bounds
    check(near(adapt_hyst_frac_checked(-0.5), kDefaultAdaptHystFrac), "negative hyst_frac falls back to default");
    check(near(adapt_hyst_frac_checked(9.0), kDefaultAdaptHystFrac), "excessive hyst_frac falls back to default");
    check(near(adapt_hyst_frac_checked(0.0), 0.0f), "zero hyst_frac allowed");
    check(near(adapt_hyst_frac_checked(0.5), 0.5f), "0.5 hyst_frac allowed");

    if (g_fail == 0) std::printf("adapt_hysteresis_test: OK\n");
    return g_fail == 0 ? 0 : 1;
}
