#pragma once
// Cross-session VRAM expert residency tracker (<profile_path>.history).
//
// Records which (layer, expert) pairs survive in VRAM at the end of each session (and updates
// idempotently on periodic saves within the same session so a long session counts once).
// Ranks learned profiles by cross-session survival count + cumulative heat so experts that
// stay hot across many sessions are selectively pre-loaded first on every model load.
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

struct ExpertSurvival {
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    uint64_t sessions = 0;
    std::vector<uint32_t> survived;    // [n_layers * n_expert]: number of sessions where expert stayed in VRAM
    std::vector<double> total_heat;    // [n_layers * n_expert]: cumulative heat across sessions
    std::vector<double> last_heat;     // [n_layers * n_expert]: heat from most recent session

    void init(int64_t nl, int64_t ne) {
        n_layers = nl;
        n_expert = ne;
        sessions = 0;
        const size_t n = (size_t) (nl * ne);
        survived.assign(n, 0);
        total_heat.assign(n, 0.0);
        last_heat.assign(n, 0.0);
    }

    // Apply a session snapshot. Pass `prev_resident` / `prev_heat` (empty on first save in this process)
    // so periodic saves within the same session replace this session's contribution instead of double-counting.
    void record_session(const std::vector<uint8_t>& resident, const std::vector<double>& heat,
                        std::vector<uint8_t>& prev_resident, std::vector<double>& prev_heat,
                        bool& session_counted) {
        const size_t n = (size_t) (n_layers * n_expert);
        if (survived.size() != n) init(n_layers, n_expert);
        if (!session_counted) {
            ++sessions;
            session_counted = true;
            prev_resident.assign(n, 0);
            prev_heat.assign(n, 0.0);
        }
        for (size_t i = 0; i < n; ++i) {
            const uint8_t cur_r = (i < resident.size() && resident[i] != 0) ? 1u : 0u;
            const double cur_h = (i < heat.size() && heat[i] > 0.0) ? heat[i] : 0.0;
            if (cur_r != prev_resident[i]) {
                if (cur_r) ++survived[i];
                else if (survived[i] > 0) --survived[i];
                prev_resident[i] = cur_r;
            }
            total_heat[i] = std::max(0.0, total_heat[i] - prev_heat[i] + cur_h);
            prev_heat[i] = cur_h;
            if (cur_h > 0.0 || cur_r) last_heat[i] = cur_h;
        }
    }

    // Rank all (layer, expert) pairs for pre-loading on the next model load:
    //   1. Higher cross-session VRAM survival count (persistently hot experts first)
    //   2. Currently resident in VRAM (tie-break on first session or equal survival)
    //   3. Higher cumulative heat across sessions
    //   4. Prior profile rank
    std::vector<std::pair<int32_t, int32_t>> rank(const std::vector<uint8_t>& resident,
                                                  const std::vector<std::pair<int32_t, int32_t>>& prior) const {
        const size_t n = (size_t) (n_layers * n_expert);
        std::vector<int64_t> prior_rank(n, INT64_MAX);
        for (size_t r = 0; r < prior.size(); ++r) {
            const auto [l, e] = prior[r];
            if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) {
                int64_t& pr = prior_rank[(size_t) (l * n_expert + e)];
                if (pr == INT64_MAX) pr = (int64_t) r;
            }
        }
        std::vector<int64_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = (int64_t) i;
        auto surv = [&](int64_t i) { return (size_t) i < survived.size() ? survived[(size_t) i] : 0u; };
        auto res = [&](int64_t i) { return (size_t) i < resident.size() && resident[(size_t) i] != 0; };
        auto th = [&](int64_t i) { return (size_t) i < total_heat.size() ? total_heat[(size_t) i] : 0.0; };
        std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
            if (surv(a) != surv(b)) return surv(a) > surv(b);
            if (res(a) != res(b)) return res(a);
            if (th(a) != th(b)) return th(a) > th(b);
            if (prior_rank[(size_t) a] != prior_rank[(size_t) b]) return prior_rank[(size_t) a] < prior_rank[(size_t) b];
            return a < b;
        });
        std::vector<std::pair<int32_t, int32_t>> ranked(n);
        for (size_t r = 0; r < n; ++r)
            ranked[r] = {(int32_t) (order[r] / n_expert), (int32_t) (order[r] % n_expert)};
        return ranked;
    }

    bool load(const std::string& path, int64_t nl, int64_t ne) {
        init(nl, ne);
        std::FILE* f = std::fopen(path.c_str(), "r");
        if (f == nullptr) return false;
        char line[256];
        unsigned long long s = 0;
        long long fl = 0, fe = 0;
        if (!std::fgets(line, sizeof line, f) ||
            std::sscanf(line, "# sessions=%llu n_layers=%lld n_expert=%lld", &s, &fl, &fe) != 3 ||
            fl != nl || fe != ne) {
            std::fclose(f);
            return false;
        }
        sessions = (uint64_t) s;
        while (std::fgets(line, sizeof line, f)) {
            if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
            long long l = 0, e = 0;
            unsigned long long sv = 0;
            double th = 0.0, lh = 0.0;
            if (std::sscanf(line, "%lld\t%lld\t%llu\t%lf\t%lf", &l, &e, &sv, &th, &lh) >= 4 &&
                l >= 0 && l < nl && e >= 0 && e < ne) {
                const size_t idx = (size_t) (l * ne + e);
                survived[idx] = (uint32_t) sv;
                total_heat[idx] = th;
                last_heat[idx] = lh;
            }
        }
        std::fclose(f);
        return true;
    }

    bool save(const std::string& path) const {
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "w");
        if (f == nullptr) return false;
        bool ok = std::fprintf(f, "# sessions=%llu n_layers=%lld n_expert=%lld\n# layer\texpert\tsurvived\ttotal_heat\tlast_heat\n",
                               (unsigned long long) sessions, (long long) n_layers, (long long) n_expert) > 0;
        const size_t n = (size_t) (n_layers * n_expert);
        for (size_t i = 0; ok && i < n; ++i) {
            if (survived[i] == 0 && total_heat[i] <= 0.0) continue;
            const int64_t l = (int64_t) (i / (size_t) n_expert);
            const int64_t e = (int64_t) (i % (size_t) n_expert);
            ok = std::fprintf(f, "%lld\t%lld\t%u\t%.4f\t%.4f\n",
                              (long long) l, (long long) e, survived[i], total_heat[i], last_heat[i]) > 0;
        }
        ok = (std::fclose(f) == 0) && ok;
        std::error_code ec;
        if (ok) std::filesystem::rename(tmp, path, ec);
        if (!ok || ec) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
        return true;
    }
};

}  // namespace strata::core
