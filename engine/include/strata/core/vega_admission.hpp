// Linux Renoir: a healthy MemAvailable does not imply amdgpu can submit a desktop command.
#pragma once

#include "strata/kernels/gfx_arch.hpp"
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <string>

namespace strata::core::vega {

constexpr uint64_t MiB = 1ull << 20;
// Conservative startup limits, not measured safe maxima. The failing 16 GiB machine
// filled a 4.31 GiB cache; even 3.62 GiB left only 601 MiB after startup.
constexpr uint64_t cache_limit = 3072 * MiB;
constexpr uint64_t desktop = 1536 * MiB;
constexpr uint64_t host_floor = 3072 * MiB;
constexpr uint64_t late = 1024 * MiB; // GEMM handles, lazy modules, verifier and staging

inline bool applies(const char* arch, bool integrated) {
    return kernels::gfx_arch_is(arch, "gfx90c") || (integrated && kernels::gfx_arch_is(arch, "gfx900"));
}

inline bool counter(const std::string& path, uint64_t& value) {
    std::ifstream file(path);
    std::string line;
    if (!std::getline(file, line) || line.empty() || file.peek() != std::char_traits<char>::eof()) return false;
    const auto end = line.data() + line.size();
    const auto parsed = std::from_chars(line.data(), end, value);
    return parsed.ec == std::errc{} && parsed.ptr == end;
}

inline bool gtt_free(const std::string& pci_dir, uint64_t& bytes) {
    uint64_t total = 0, used = 0;
    if (!counter(pci_dir + "/mem_info_gtt_total", total) || !counter(pci_dir + "/mem_info_gtt_used", used) ||
        !total || used > total) return false;
    bytes = total - used;
    return true;
}

// K/V borrows VMM pages from the expert cache before requesting any fresh ones.
inline uint64_t fresh_bytes(uint64_t need, uint64_t reusable, uint64_t granularity) {
    if (need <= reusable) return 0;
    if (!granularity || need - reusable > UINT64_MAX / granularity) return UINT64_MAX;
    return (need - reusable) * granularity;
}

struct Reading {
    uint64_t gtt, hip, host;
};
struct Budget {
    bool fits;       // false even for a zero-byte cache if the reserves cannot be kept
    uint64_t cap;
};

// The pools overlap: take the minimum, never their sum. Charge pending allocations
// against all three. Compare before subtracting, including at the exact boundary.
inline Budget budget(Reading free, uint64_t reserve, uint64_t pending) {
    const uint64_t gpu = std::min(free.gtt, free.hip);
    const uint64_t keep = std::max(desktop, reserve);
    if (gpu < keep || free.host < host_floor) return {false, 0};
    const uint64_t room = std::min(gpu - keep, free.host - host_floor);
    if (room < pending) return {false, 0};
    // Allow for VMM granularity and changes between the query and first touch.
    // Only reduce new cache allocations; keep post-allocation admission strict.
    constexpr uint64_t margin = 64 * MiB;
    return {true, room - pending > margin ? std::min(cache_limit, room - pending - margin) : 0};
}

} // namespace strata::core::vega
