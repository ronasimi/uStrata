#pragma once
// strata/platform/commit.hpp - the Windows commit limit (RAM + page file) and the room the page
// files may still grow by (#1607, #5742).
//
// On Windows the commit limit is what ends a run silently: the commit refuses an allocation while
// physical RAM is still free, and the process dies at the limit with no message (exit code
// 0xC0000409, #1607).  The engine compares what a run plans to allocate on the host (the
// conversation cache, checkpoints, expert staging - expert_source.cpp, generate.cpp,
// conversation_memory.cpp) with the commit that is left, and warns when it will not fit.
//
// A page file still below its maximum grows when more is committed; that room counts as headroom
// too (#5742 - a file at 8 of its 32 GB has 24 GB of room).  commit_growth() reads the machine's
// paging-file settings for that room; STRATA_COMMIT_GROWTH=0 turns it off (the room is then 0 and
// commit_available() is the commit left alone).  Off Windows there is no commit limit, and
// commit_growth() is 0.
//
// This header was missing from the tree when the Windows port began: the five files that include
// it (conversation_memory.cpp, expert_source.cpp, generate.cpp and the two tests under
// engine/tests) had never compiled on Windows.  The reconstruction is pinned by
// engine/tests/platform/host_limits_test.cpp - commit_available() saturates at UINT64_MAX and
// never goes below its first argument; commit_growth() is the page files' room to grow.  Only
// explicitly sized files contribute that room: a system-managed page file ("?\pagefile.sys",
// "0 0") has no ceiling user mode can read, and an estimate that overstates the headroom could
// turn the #1607 warning into a false negative - the one failure mode that matters here - so a
// system-managed file counts as no room.
#include <cstdint>
#include <cstdlib>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cwchar>
#endif

namespace strata::platform {

/// The commit available for new allocations: what is left now (`avail`, typically
/// MEMORYSTATUSEX::ullAvailPageFile - or ullTotalPageFile for the limit itself) plus the room the
/// page files may still grow by.  Saturating at UINT64_MAX; never below `avail` (host_limits_test).
inline uint64_t commit_available(uint64_t avail, uint64_t growth) {
    const uint64_t sum = avail + growth;
    return (sum < avail || sum < growth) ? UINT64_MAX : sum;
}

#ifdef _WIN32
/// The room the machine's page files may still grow by (#5742), in bytes.  Explicitly sized files
/// contribute their maximum minus what the page files occupy now; a system-managed file has no
/// ceiling user mode can read, so it contributes nothing (see the header comment).  The current
/// occupancy comes from the commit limit (RAM + page files, ullTotalPageFile) less `total_phys`
/// (ullTotalPhys).  STRATA_COMMIT_GROWTH=0 turns the whole thing off.
inline uint64_t commit_growth(uint64_t total_phys) {
    static const bool off = [] {
        const char* v = std::getenv("STRATA_COMMIT_GROWTH");
        return v != nullptr && v[0] == '0';
    }();
    if (off) return 0;

    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return 0;
    const uint64_t limit = ms.ullTotalPageFile;                  // RAM + the page files now
    const uint64_t cur_pf = limit > total_phys ? limit - total_phys : 0;

    // The paging-file settings: REG_MULTI_SZ of "<path> <initialMB> <maxMB>" entries; no numbers
    // or "0 0" is system managed (no readable ceiling).  Only explicit maxima add room.
    uint64_t max_pf = 0;
    HKEY k = nullptr;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE,
                      L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management",
                      0, KEY_READ, &k) == ERROR_SUCCESS) {
        wchar_t buf[2048];
        DWORD type = 0, len = 0;
        if (RegQueryValueExW(k, L"PagingFiles", nullptr, &type,
                             reinterpret_cast<BYTE*>(buf), &len) == ERROR_SUCCESS &&
            type == REG_MULTI_SZ && len > 0 && len <= sizeof buf) {
            // Tokens are scanned, not NUL-split in place: the outer loop advances by wcslen(e)+1
            // and would walk into a half-split entry otherwise.
            for (wchar_t* e = buf; *e != L'\0'; e += wcslen(e) + 1) {
                wchar_t* tok[3] = {nullptr, nullptr, nullptr};
                int nt = 0;
                for (wchar_t* p = e; nt < 3;) {
                    while (*p == L' ' || *p == L'\t') ++p;
                    if (*p == L'\0') break;
                    tok[nt++] = p;
                    while (*p != L'\0' && *p != L' ' && *p != L'\t') ++p;
                    if (*p == L'\0') break;                       // the token ended the entry
                }
                if (nt == 3) {                                    // "<path> <init> <max>"
                    uint64_t mx = 0;
                    bool digits = false;
                    for (const wchar_t* q = tok[2]; *q >= L'0' && *q <= L'9'; ++q) {
                        if (mx > (UINT64_MAX - 9) / 10) { digits = false; break; }
                        mx = mx * 10 + static_cast<uint64_t>(*q - L'0');
                        digits = true;
                    }
                    if (digits && mx > 0 && mx <= (UINT64_MAX >> 20)) max_pf += mx << 20;   // MB -> bytes
                }
            }
        }
        RegCloseKey(k);
    }
    return max_pf > cur_pf ? max_pf - cur_pf : 0;
}
#else
/// Off Windows there is no commit limit: no page-file room, ever (host_limits_test).
inline uint64_t commit_growth(uint64_t /*total_phys*/) { return 0; }
#endif

}  // namespace strata::platform