// CPU only. No HIP initialization, allocation, or command submission.
#include "strata/core/vega_admission.hpp"
#include <cstdio>
#include <filesystem>
#include <random>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main(int argc, char** argv) {
    using namespace strata::core::vega;
    CHECK(applies("gfx90c", true));
    CHECK(applies("gfx900:xnack-", true));
    CHECK(!applies("gfx900", false));
    CHECK(!applies("gfx9000", true));
    CHECK(!applies("gfx1034", false));
    CHECK(!applies("gfx1103", true));
    const auto ample = 12 * 1024 * MiB;
    // Replay the failed B start with deliberately optimistic GTT and host readings.
    const auto b = budget({ample, 5704 * MiB, ample}, 1024 * MiB, late + 7 * MiB);
    CHECK(b.fits && b.cap == 3072 * MiB && b.cap < 4413 * MiB);
    CHECK(budget({5000 * MiB, ample, ample}, 1024 * MiB, late).cap == 2376 * MiB);
    CHECK(budget({ample, 5000 * MiB, ample}, 2048 * MiB, late).cap == 1864 * MiB);
    CHECK(budget({ample, ample, 5000 * MiB}, 0, late).cap == 840 * MiB);
    CHECK(!budget({695 * MiB, ample, ample}, 0, 0).fits);
    CHECK(!budget({ample, 601 * MiB, ample}, 0, 0).fits);
    CHECK(!budget({ample, ample, host_floor - 1}, 0, 0).fits);
    CHECK(!budget({ample, ample, ample}, UINT64_MAX, 1).fits);
    CHECK(!budget({ample, ample, ample}, 0, UINT64_MAX).fits);
    const Reading edge{desktop + late, desktop + late, host_floor + late};
    CHECK(budget(edge, 0, late).fits && budget(edge, 0, late).cap == 0);
    CHECK(!budget(edge, 0, late + 1).fits);
    CHECK(budget(edge, 0, late - 64 * MiB).cap == 0);
    CHECK(budget(edge, 0, late - 64 * MiB - 1).cap == 1);
    CHECK(budget({4326 * MiB, 4365 * MiB, ample}, 2048 * MiB, 1031 * MiB).cap == 1183 * MiB);
    CHECK(fresh_bytes(12, 13, 2 * MiB) == 0);
    CHECK(fresh_bytes(12, 5, 2 * MiB) == 14 * MiB);
    CHECK(fresh_bytes(UINT64_MAX, 0, 2) == UINT64_MAX);

    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("strata-gtt-" + std::to_string(std::random_device{}()));
    CHECK(fs::create_directory(dir));
    uint64_t free = 0;
    CHECK(!gtt_free(dir.string(), free));
    std::ofstream(dir / "mem_info_gtt_total") << "7968702464\n";
    for (const char* invalid : {"", "-1", "123x", "0\n1\n", "7968702465", "18446744073709551616"}) {
        std::ofstream(dir / "mem_info_gtt_used") << invalid;
        CHECK(!gtt_free(dir.string(), free));
    }
    std::ofstream(dir / "mem_info_gtt_used") << "7240302592\n";
    CHECK(gtt_free(dir.string(), free) && free == 728399872);
    CHECK(!budget({free, ample, ample}, 0, late).fits);
    fs::remove_all(dir);
    if (argc == 2) { // optional read-only live sysfs check; no GPU API calls
        CHECK(gtt_free(argv[1], free));
        std::printf("GTT free %llu MiB; GTT-only startup decision: %s\n", (unsigned long long) (free >> 20),
                    budget({free, ample, ample}, 0, late).fits ? "check remaining pools" : "refuse");
    }
    return 0;
}
