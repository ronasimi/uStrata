# SPDX-License-Identifier: GPL-2.0-only
"""Phase 4.4 Linux /dev/kfd startup self-check for thin VRAM and pinned-RAM margins.

Thresholds (documented in AGENTS.md Section 3):
  - RLIMIT_MEMLOCK: require unlimited (or >= 12,288 MiB) for 100% expert DMA pinning.
  - ttm.pages_limit: warn if headroom below estimated pinned footprint is < 512 MiB
    (hard-fail under STRATA_STRICT_SELFCHECK=1 if < 256 MiB).
  - Pre-load VRAM usage on <= 4,096 MiB cards: warn if > 256 MiB is already occupied.
"""
from __future__ import annotations

import os
import resource
import sys
from pathlib import Path

MIN_TTM_HEADROOM_WARN_MIB = 512.0
MIN_TTM_HEADROOM_HARD_MIB = 256.0
MAX_PRELOAD_VRAM_USED_MIB = 256.0
MIN_MEMLOCK_MIB = 12288.0


def _estimate_pinned_mib(cfg: dict) -> float:
    args = cfg.get("args") or []
    kv_mode = "q4_0"
    max_ctx = 131072
    for i, a in enumerate(args):
        if a == "--kv" and i + 1 < len(args):
            kv_mode = str(args[i + 1])
        elif a == "--max-context" and i + 1 < len(args):
            try:
                max_ctx = int(args[i + 1])
            except ValueError:
                pass
    # Base Qwen4-35B-A3B IQ2_S pinned arena (~9,612 MiB) + staging (~128 MiB)
    base_mib = 9612.0 + 128.0
    # 10 QSA layers: int8 = 1056 B/cell, k8v4 = 816 B/cell, q4_0 = 576 B/cell, fp16 = 2048 B/cell
    b_per_cell = {"int8": 1056, "k8v4": 816, "q4_0": 576, "fp16": 2048}.get(kv_mode, 576)
    kv_mib = (10.0 * b_per_cell * max_ctx) / 1048576.0
    return round(base_mib + kv_mib, 1)


def run_startup_selfcheck(cfg: dict | None = None, *, stream=None) -> tuple[bool, list[str]]:
    """Check Linux memlock, TTM pages_limit headroom, and pre-load VRAM on 4 GB cards.
    Returns (ok_for_strict, messages).
    """
    if sys.platform != "linux":
        return True, []
    out = stream or sys.stderr
    cfg = cfg or {}
    msgs: list[str] = []
    hard_fail = False

    # 1. RLIMIT_MEMLOCK
    soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft != resource.RLIM_INFINITY:
        soft_mib = soft / 1048576.0
        if soft_mib < MIN_MEMLOCK_MIB:
            msgs.append(
                f"[ustrata self-check] WARNING: RLIMIT_MEMLOCK is {soft_mib:.0f} MiB (< {MIN_MEMLOCK_MIB:.0f} MiB). "
                "100% expert DMA pin requires unlimited memlock (/etc/security/limits.d/99-inference-memlock.conf "
                "and DefaultLimitMEMLOCK=infinity in /etc/systemd/user.conf.d/)."
            )
            hard_fail = True

    # 2. TTM pages_limit headroom
    ttm_p = Path("/sys/module/ttm/parameters/pages_limit")
    if ttm_p.exists():
        try:
            pages = int(ttm_p.read_text().strip())
            if pages > 0:
                ttm_mib = pages * 4.0 / 1024.0
                est_mib = _estimate_pinned_mib(cfg)
                headroom = ttm_mib - est_mib
                if headroom < MIN_TTM_HEADROOM_WARN_MIB:
                    msgs.append(
                        f"[ustrata self-check] WARNING: ttm.pages_limit={pages} ({ttm_mib:.0f} MiB) leaves only "
                        f"{headroom:.0f} MiB headroom above estimated pinned footprint ({est_mib:.0f} MiB). "
                        "Recommend amdgpu.gttsize=12288 ttm.pages_limit=3145728 ttm.page_pool_size=3145728."
                    )
                    if headroom < MIN_TTM_HEADROOM_HARD_MIB:
                        hard_fail = True
        except Exception:
            pass

    # 3. Pre-load VRAM usage on <= 4 GB discrete card
    for card in sorted(Path("/sys/class/drm").glob("card*/device")):
        tot_p, used_p = card / "mem_info_vram_total", card / "mem_info_vram_used"
        if tot_p.exists() and used_p.exists():
            try:
                tot_mib = int(tot_p.read_text().strip()) / 1048576.0
                used_mib = int(used_p.read_text().strip()) / 1048576.0
                if tot_mib <= 4200.0 and used_mib > MAX_PRELOAD_VRAM_USED_MIB:
                    msgs.append(
                        f"[ustrata self-check] WARNING: {card.parent.name} ({tot_mib:.0f} MiB VRAM) already has "
                        f"{used_mib:.0f} MiB used before engine load (> {MAX_PRELOAD_VRAM_USED_MIB:.0f} MiB); "
                        "thin --vram-reserve-mib 128 margin may OOM or drop expert slots."
                    )
            except Exception:
                pass

    for m in msgs:
        print(m, file=out, flush=True)

    strict = os.environ.get("STRATA_STRICT_SELFCHECK", "0") == "1"
    return (not hard_fail if strict else True), msgs
