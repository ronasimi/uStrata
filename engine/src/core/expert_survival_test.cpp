// expert_survival_test: cross-session VRAM residency tracker and persistent hot-expert ranking.
#include "strata/core/expert_survival.hpp"

#include <cstdio>
#include <filesystem>

namespace {
int g_fail = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}
}  // namespace

int main() {
    using namespace strata::core;

    ExpertSurvival sv;
    sv.init(2, 4);   // 2 layers x 4 experts = 8 total

    // Session 1: periodic save #1 has (0,1) and (1,2) resident; periodic save #2 swaps (1,2) -> (1,3)
    std::vector<uint8_t> prev_r;
    std::vector<double> prev_h;
    bool counted = false;

    std::vector<uint8_t> r1 = {0, 1, 0, 0, 0, 0, 1, 0};
    std::vector<double> h1 = {0, 10, 0, 0, 0, 0, 5, 0};
    sv.record_session(r1, h1, prev_r, prev_h, counted);
    check(sv.sessions == 1, "first save increments session count to 1");
    check(sv.survived[1] == 1 && sv.survived[6] == 1, "periodic save #1 marks (0,1) and (1,2)");

    // Second save in SAME session must NOT double-count sessions or stale experts
    std::vector<uint8_t> r1b = {0, 1, 0, 0, 0, 0, 0, 1};
    std::vector<double> h1b = {0, 18, 0, 0, 0, 0, 5, 9};
    sv.record_session(r1b, h1b, prev_r, prev_h, counted);
    check(sv.sessions == 1, "periodic save #2 in same session keeps sessions == 1");
    check(sv.survived[1] == 1 && sv.survived[6] == 0 && sv.survived[7] == 1,
          "periodic save #2 replaces session 1 resident set cleanly");
    check(sv.total_heat[1] > 17.9 && sv.total_heat[1] < 18.1, "periodic save #2 replaces session 1 heat");

    // Round-trip save/load to disk
    const std::string path = (std::filesystem::temp_directory_path() / "strata_expert_survival_test.history").string();
    check(sv.save(path), "save history TSV");
    ExpertSurvival sv2;
    check(sv2.load(path, 2, 4), "load history TSV");
    std::filesystem::remove(path);
    check(sv2.sessions == 1 && sv2.survived[1] == 1 && sv2.survived[7] == 1 && sv2.survived[6] == 0,
          "round-trip preserves session count and survived counts");

    // Session 2: (0,1) survives again (2/2), (0,2) is new (1/2) with high single-session heat
    prev_r.clear();
    prev_h.clear();
    counted = false;
    std::vector<uint8_t> r2 = {0, 1, 1, 0, 0, 0, 0, 0};
    std::vector<double> h2 = {0, 12, 50, 0, 0, 0, 0, 0};
    sv2.record_session(r2, h2, prev_r, prev_h, counted);
    check(sv2.sessions == 2, "session 2 increments sessions to 2");
    check(sv2.survived[1] == 2 && sv2.survived[2] == 1 && sv2.survived[7] == 1,
          "survival counts accumulate across sessions");

    // Ranking must put always-hot (0,1) [2/2] ahead of 1-session (0,2) [1/2]
    const auto ranked = sv2.rank(r2, {});
    check(ranked[0].first == 0 && ranked[0].second == 1, "2/2 always-hot expert (0,1) ranks #1");
    check(ranked[1].first == 0 && ranked[1].second == 2, "1/2 currently-resident expert (0,2) ranks #2");
    check(ranked[2].first == 1 && ranked[2].second == 3, "1/2 prior-session expert (1,3) ranks #3");

    if (g_fail == 0) std::printf("expert_survival_test: OK\n");
    return g_fail == 0 ? 0 : 1;
}
