#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-only
# Read-only verification of Linux /dev/kfd host tuning for 100% expert DMA pin on 16 GB RAM + 4 GB gfx1034.
# Does NOT modify any system setting.
set -uo pipefail

PASS=0
WARN=0
FAIL=0

ok()   { echo "[PASS] $*"; PASS=$((PASS+1)); }
warn() { echo "[WARN] $*"; WARN=$((WARN+1)); }
fail() { echo "[FAIL] $*"; FAIL=$((FAIL+1)); }

echo "=== uStrata Linux /dev/kfd Host Tuning Verification ==="

# 1. Kernel cmdline (GTT / TTM / ASPM / THP)
CMDLINE="$(cat /proc/cmdline 2>/dev/null || true)"
for param in "amdgpu.gttsize=" "ttm.pages_limit=" "ttm.page_pool_size="; do
  if grep -q "$param" <<<"$CMDLINE"; then
    val=$(grep -oE "${param}[^ ]+" <<<"$CMDLINE" | head -n1)
    ok "Kernel cmdline has $val"
  else
    fail "Kernel cmdline missing $param (required for 100% 9.39 GiB pinned DMA on 16 GB RAM)"
  fi
done

if grep -q "pcie_aspm=off" <<<"$CMDLINE"; then
  ok "Kernel cmdline has pcie_aspm=off"
else
  warn "Kernel cmdline missing pcie_aspm=off (PCIe link may enter L0s/L1 and add DMA latency)"
fi

THP="$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || true)"
if grep -q '\[madvise\]' <<<"$THP"; then
  ok "Transparent HugePages set to [madvise]"
else
  warn "Transparent HugePages is '$THP' (recommended: [madvise])"
fi

# 2. Memlock limit
MEMLOCK="$(ulimit -l 2>/dev/null || echo 0)"
if [ "$MEMLOCK" = "unlimited" ]; then
  ok "ulimit -l (memlock) is unlimited"
else
  fail "ulimit -l is '$MEMLOCK' (need unlimited via /etc/security/limits.d/99-inference-memlock.conf & DefaultLimitMEMLOCK=infinity in /etc/systemd/user.conf.d/)"
fi

# 3. Device permissions (/dev/kfd and /dev/dri/renderD*)
if [ -r /dev/kfd ] && [ -w /dev/kfd ]; then
  ok "/dev/kfd is readable and writable by $(whoami)"
else
  fail "/dev/kfd is not RW by $(whoami) (add user to 'render' and 'video' groups)"
fi
if ls /dev/dri/renderD* >/dev/null 2>&1 && [ -r /dev/dri/renderD128 ] && [ -w /dev/dri/renderD128 ]; then
  ok "/dev/dri/renderD128 is readable and writable"
else
  warn "/dev/dri/renderD128 not RW (check 'render' group membership)"
fi

# 4. CPU governor & GPU DPM
GOV="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
if [ "$GOV" = "performance" ]; then
  ok "CPU0 governor is performance"
else
  warn "CPU0 governor is '$GOV' (recommended: performance)"
fi

DPM_FILE=$(ls /sys/class/drm/card*/device/power_dpm_force_performance_level 2>/dev/null | head -n1 || true)
if [ -n "$DPM_FILE" ]; then
  DPM=$(cat "$DPM_FILE" 2>/dev/null || echo unknown)
  if [ "$DPM" = "high" ]; then
    ok "GPU DPM ($DPM_FILE) is high"
  else
    warn "GPU DPM ($DPM_FILE) is '$DPM' (recommended: high)"
  fi
fi

# 5. rocBLAS table duplicate-key check
for tbl in /usr/share/ustrata/hip/*-rocblas-*.txt "$HOME/.cache/ustrata/hip"/*-rocblas-*.txt "$(dirname "$0")/../../terminal/tools/hip"/*-rocblas-*.txt; do
  [ -f "$tbl" ] || continue
  dups=$(awk '!/^#/ && NF>=8 {k=$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8; c[k]++} END {d=0; for(k in c) if(c[k]>1) d+=c[k]-1; print d}' "$tbl")
  if [ "$dups" = "0" ]; then
    ok "rocBLAS table $(basename "$tbl") has 0 duplicate keys"
  else
    fail "rocBLAS table $tbl has $dups duplicate key(s) — engine will silently reject it!"
  fi
done

echo "=== Summary: $PASS PASS, $WARN WARN, $FAIL FAIL ==="
[ "$FAIL" -eq 0 ]
