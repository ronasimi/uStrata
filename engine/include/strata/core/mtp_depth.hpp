#pragma once
#include <cstdlib>

namespace strata::core {
// 0: legacy device-record loop; 1: mapped records with a fence every group;
// 2/4: device records with a bounded number of outstanding graph replays.
inline int mtp_depth(const char* legacy, const char* depth, bool hip_default) {
    if (legacy) return std::atoi(legacy) ? 1 : 0;
    if (depth && depth[0] && !depth[1] && (depth[0] == '1' || depth[0] == '2' || depth[0] == '4'))
        return depth[0] - '0';
    return hip_default ? 1 : 0;
}
} // namespace strata::core
