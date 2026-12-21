#pragma once
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::prefill {
// Work proxy: a pass over a blob per MAXT job plus activation work per row.
inline double share_work(int64_t jobs, int64_t rows, int max_t) {
    return double(jobs) + double(rows) / max_t;
}
inline size_t return_cost_cap(const std::vector<std::pair<int32_t,int32_t>>& sorted, size_t cap,
                              int64_t misses, int max_t, double cpu_ms, double gpu_ms, double return_ms) {
    if (cap < 2 || cpu_ms <= 0 || gpu_ms <= 0 || return_ms <= 0) return cap;
    // Preserve auto-share's probes, never increase its budget or eliminate its last job.
    int64_t rows = 0, jobs = 0;
    size_t best = 1;
    double best_ms = 0;
    for (size_t i = 0; i < cap; ++i) {
        const int64_t n = sorted[i].first;
        rows += n;
        jobs += (n + max_t - 1) / max_t;
        const double cost = std::max(cpu_ms * share_work(jobs, rows, max_t),
                                     gpu_ms * (misses - int64_t(i) - 1)) + return_ms * rows;
        if (!i || cost < best_ms) { best = i + 1; best_ms = cost; }
    }
    return best;
}
} // namespace strata::prefill
