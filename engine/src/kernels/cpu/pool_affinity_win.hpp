#pragma once

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cstdio>
#include <vector>

namespace strata::kernels::cpu::detail {

inline bool set_thread_group_affinity(int core, int worker = -1) {
    if (core < 0) return false;
    GROUP_AFFINITY ga{};
    ga.Group = static_cast<WORD>(core / 64);
    ga.Mask = static_cast<KAFFINITY>(KAFFINITY(1) << (core & 63));
    if (!SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr)) {
        std::fprintf(stderr, "strata cpu pool: affinity for worker %d (CPU %d) failed: %lu; previous affinity kept\n",
                     worker, core, static_cast<unsigned long>(GetLastError()));
        return false;
    }
    return true;
}

inline bool get_thread_cpu_sets(std::vector<ULONG>& ids) {
    ULONG count = 0;
    if (!GetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0, &count)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) return false;
    }
    if (count == 0) {
        ids.clear();
        return true;
    }
    ids.resize(count);
    ULONG required = 0;
    if (!GetThreadSelectedCpuSets(GetCurrentThread(), ids.data(), count, &required)) {
        ids.clear();
        return false;
    }
    ids.resize(required);
    return true;
}

inline bool cpu_set_for_core(int core, ULONG& id) {
    if (core < 0) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }
    const WORD want_group = static_cast<WORD>(core / 64);
    const BYTE want_num = static_cast<BYTE>(core & 63);
    ULONG len = 0;
    if (!GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) return false;
    }
    if (len == 0) {
        SetLastError(ERROR_NOT_FOUND);
        return false;
    }
    std::vector<unsigned char> buf(len);
    if (!GetSystemCpuSetInformation(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data()), len, &len,
                                    GetCurrentProcess(), 0)) {
        return false;
    }
    ULONG offset = 0;
    while (offset + sizeof(ULONG) <= len) {
        const auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + offset);
        if (info->Size == 0 || offset + info->Size > len) break;
        if (info->Type == CpuSetInformation && info->CpuSet.Group == want_group &&
            info->CpuSet.LogicalProcessorIndex == want_num) {
            id = info->CpuSet.Id;
            return true;
        }
        offset += info->Size;
    }
    SetLastError(ERROR_NOT_FOUND);
    return false;
}

}  // namespace strata::kernels::cpu::detail
#endif
