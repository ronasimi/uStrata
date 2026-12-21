#pragma once
#include <cstdint>
#include <cstring>

namespace strata::prefill::stage_policy {
// A medium, single-chunk file-backed prompt does not need the deep SSD pipeline.
// Only select a subset of the existing ring; do not allocate a second set of buffers.
constexpr int workers = 8;
constexpr int depth = 32;
inline bool enabled(const char* option, bool vega, bool files, const char* threads,
                    const char* ring, const char* batch, const char* ssd) {
    return option && std::strcmp(option, "1") == 0 && vega && files &&
           !threads && !ring && !batch && !ssd;
}
inline bool medium(bool on, int64_t tokens, int64_t chunk, int ring, int pool) {
    return on && tokens >= 128 && tokens <= 512 && chunk == tokens && ring >= depth && pool >= workers;
}
} // namespace strata::prefill::stage_policy
