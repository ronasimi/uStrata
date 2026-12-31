#pragma once
// Adaptive LFU hysteresis for VRAM expert cache promotion.
//
// A candidate expert replaces a resident victim only when its decayed routing count beats the
// victim by at least max(min_gain, victim * hyst_frac).  When hyst_frac == 0.0f this reduces
// to the flat additive threshold (cand >= victim + min_gain); with hyst_frac = 0.25f, warm
// victims require a +25% proportional lead before paying a PCIe swap, preventing warm-expert
// ping-pong on multi-topic sessions while preserving cold-victim eviction at the min_gain floor.
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace strata::core {

constexpr float kDefaultAdaptHystFrac = 0.25f;

inline float adapt_hyst_frac_checked(double v) {
    if (!std::isfinite(v) || v < 0.0 || v > 4.0) return kDefaultAdaptHystFrac;
    return (float) v;
}

inline float adapt_hyst_frac_effective(float cli_frac, bool cli_given) {
    if (cli_given) return adapt_hyst_frac_checked(cli_frac);
    const char* env = std::getenv("STRATA_ADAPT_HYST_FRAC");
    if (env != nullptr && env[0] != '\0') {
        char* end = nullptr;
        const double v = std::strtod(env, &end);
        if (end != env && *end == '\0' && std::isfinite(v) && v >= 0.0 && v <= 4.0) return (float) v;
    }
    return adapt_hyst_frac_checked(cli_frac);
}

inline float adapt_swap_margin(float victim_usage, float min_gain, float hyst_frac) {
    const float floor_gain = min_gain > 0.0f ? min_gain : 0.0f;
    if (hyst_frac <= 0.0f || victim_usage <= 0.0f) return floor_gain;
    return std::max(floor_gain, victim_usage * hyst_frac);
}

inline bool adapt_swap_worth(float cand_usage, float victim_usage, float min_gain, float hyst_frac) {
    return cand_usage >= victim_usage + adapt_swap_margin(victim_usage, min_gain, hyst_frac);
}

}  // namespace strata::core
