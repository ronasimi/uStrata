# SPDX-License-Identifier: GPL-2.0-only
"""Linux /dev/kfd startup self-check for VRAM/pinned-RAM margins (dGPU & UMA) and rocBLAS tables.

Thresholds (documented in AGENTS.md Section 3):
  - Discrete GPU 100% pin mode (no --mmap-experts, STRATA_ARENA_PIN_GIB != none):
      * RLIMIT_MEMLOCK: require unlimited (or >= 12,288 MiB).
      * ttm.pages_limit: warn if headroom below estimated pinned footprint is < 512 MiB
        (hard-fail under STRATA_STRICT_SELFCHECK=1 if < 256 MiB).
      * Pre-load VRAM usage on <= 4,200 MiB discrete cards (tot > 1,024 MiB): warn if > 256 MiB.
  - UMA / APU or --mmap-experts mode (e.g. Vega gfx90c iGPU with 512 MiB carve-out + GTT):
      * Skip 12 GiB memlock and 9.6 GiB TTM pin checks (experts are mmap'd, not KFD-pinned).
      * Check GTT free headroom instead of 512 MiB carve-out VRAM usage (warn if < 2,048 MiB free GTT).
  - STRATA_ROCBLAS_TUNING: validate that the configured table exists, has zero duplicate
    (type, N, K, ldy, T) keys, and matches the installed rocBLAS version & effective GPU arch
    (respecting HSA_OVERRIDE_GFX_VERSION and cfg["lib_dirs"]). Duplicate keys or version/arch
    mismatches emit a loud ERROR and refuse startup unless STRATA_ALLOW_BROKEN_ROCBLAS=1.
"""
from __future__ import annotations

import ctypes
import os
import resource
import sys
from pathlib import Path

MIN_TTM_HEADROOM_WARN_MIB = 512.0
MIN_TTM_HEADROOM_HARD_MIB = 256.0
MIN_UMA_GTT_FREE_WARN_MIB = 2048.0
MAX_PRELOAD_VRAM_USED_MIB = 256.0
MIN_MEMLOCK_MIB = 12288.0


def _is_mmap_or_unpinned(cfg: dict, merged_env: dict[str, str]) -> bool:
    args = [str(a) for a in (cfg.get("args") or [])]
    if "--mmap-experts" in args:
        return True
    pin_env = merged_env.get("STRATA_ARENA_PIN_GIB", "").strip().lower()
    if pin_env in ("none", "0", "off", "false"):
        return True
    return False


def _is_uma_card(tot_vram_mib: float, tot_gtt_mib: float | None) -> bool:
    return tot_vram_mib <= 1024.0 and tot_gtt_mib is not None and tot_gtt_mib >= 2.0 * tot_vram_mib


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
    base_mib = 9612.0 + 128.0
    b_per_cell = {"int8": 1056, "k8v4": 816, "q4_0": 576, "fp16": 2048}.get(kv_mode, 576)
    kv_mib = (10.0 * b_per_cell * max_ctx) / 1048576.0
    return round(base_mib + kv_mib, 1)


def _arch_from_hsa_override(val: str) -> str | None:
    parts = [p.strip() for p in val.strip().split(".")]
    if len(parts) != 3:
        return None
    try:
        major, minor, step = int(parts[0]), int(parts[1]), int(parts[2])
        return f"gfx{major}{minor}{step:x}"
    except ValueError:
        return None


def _detect_rocblas_version(lib_dirs: list[str] | None = None) -> str | None:
    candidates: list[str] = []
    for d in lib_dirs or []:
        candidates.append(str(Path(d) / "librocblas.so"))
    candidates.extend(["/opt/rocm/lib/librocblas.so", "/usr/lib/librocblas.so", "librocblas.so"])
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            buf = ctypes.create_string_buffer(128)
            if lib.rocblas_get_version_string(buf, 128) == 0:
                val = buf.value.decode("utf-8", errors="ignore").strip()
                if val:
                    return val
        except Exception:
            continue
    return None


def _detect_kfd_gfx_arch(merged_env: dict[str, str] | None = None) -> str | None:
    if merged_env:
        ovr = merged_env.get("HSA_OVERRIDE_GFX_VERSION", "").strip()
        if ovr:
            arch = _arch_from_hsa_override(ovr)
            if arch:
                return arch
    topo = Path("/sys/class/kfd/kfd/topology/nodes")
    if not topo.exists():
        return None
    for node in sorted(topo.glob("*/properties")):
        try:
            txt = node.read_text()
            for line in txt.splitlines():
                if line.startswith("gfx_target_version "):
                    ver = int(line.split()[1])
                    if ver > 0:
                        major = ver // 10000
                        minor = (ver // 100) % 100
                        step = ver % 100
                        return f"gfx{major}{minor}{step:x}"
        except Exception:
            continue
    return None


def validate_rocblas_tuning(
    tuning_path: str | Path,
    *,
    expected_version: str | None = None,
    expected_arch: str | None = None,
) -> tuple[bool, list[str]]:
    errs: list[str] = []
    p = Path(tuning_path)
    if not p.exists():
        return False, [f"rocBLAS tuning path does not exist: {p}"]

    target = p
    if p.is_dir():
        if expected_version and expected_arch:
            tag = expected_version.rstrip(".")
            cand = p / f"{expected_arch}-rocblas-{tag}.txt"
            if not cand.exists():
                avail = sorted(f.name for f in p.glob("*-rocblas-*.txt"))
                return False, [
                    f"no rocBLAS tuning table matching {expected_arch} / rocBLAS {expected_version} "
                    f"(expected {cand.name} in {p}; found: {avail or 'none'}). "
                    "Regenerate with terminal/tools/hip/auto_tune_rocblas.py --force."
                ]
            target = cand
        elif expected_version:
            tag = expected_version.rstrip(".")
            matches = sorted(p.glob(f"*-rocblas-{tag}.txt"))
            if not matches:
                return False, [
                    f"no rocBLAS tuning table matching rocBLAS {expected_version} in {p}. "
                    "Regenerate with terminal/tools/hip/auto_tune_rocblas.py --force."
                ]
            target = matches[0]
        else:
            matches = sorted(p.glob("*-rocblas-*.txt"))
            if not matches:
                return False, [f"no *-rocblas-*.txt tuning tables found in {p}"]
            target = matches[0]

    header_arch: str | None = None
    header_ver: str | None = None
    seen: dict[tuple[str, str, str, str, str], int] = {}
    dups: list[tuple[int, int, tuple[str, ...]]] = []

    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        return False, [f"cannot read rocBLAS tuning file {target}: {e}"]

    for lineno, raw in enumerate(lines, 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if header_ver is None:
            if len(parts) != 3 or parts[0] != "STRATA_ROCBLAS_TUNING_V1":
                return False, [
                    f"invalid rocBLAS tuning header at {target}:{lineno}: {raw!r} "
                    "(expected 'STRATA_ROCBLAS_TUNING_V1 <arch> <version>')"
                ]
            header_arch, header_ver = parts[1], parts[2]
            continue
        if len(parts) < 6:
            errs.append(f"malformed rocBLAS row at {target}:{lineno}: {raw!r}")
            continue
        key = (parts[0], parts[1], parts[2], parts[3], parts[4])
        if key in seen:
            dups.append((lineno, seen[key], key))
        else:
            seen[key] = lineno

    if header_ver is None:
        errs.append(f"empty rocBLAS tuning file (missing STRATA_ROCBLAS_TUNING_V1 header): {target}")

    if expected_arch and header_arch and header_arch != expected_arch:
        errs.append(
            f"rocBLAS tuning arch mismatch in {target.name}: table is for {header_arch}, "
            f"GPU is {expected_arch}"
        )

    if expected_version and header_ver and header_ver.rstrip(".") != expected_version.rstrip("."):
        errs.append(
            f"rocBLAS tuning version mismatch in {target.name}: table header has {header_ver!r}, "
            f"installed rocBLAS is {expected_version!r}. Regenerate with auto_tune_rocblas.py --force."
        )

    if dups:
        sample = ", ".join(f"line {ln} (dup of {first}: {' '.join(k)})" for ln, first, k in dups[:3])
        errs.append(
            f"rocBLAS tuning file {target.name} has {len(dups)} duplicate key(s) ({sample}); "
            "strata rejects tables with duplicate keys and would silently fall back to untuned kernels (-16..19% PP)."
        )

    return len(errs) == 0, errs


def run_startup_selfcheck(
    cfg: dict | None = None,
    *,
    stream=None,
    env: dict[str, str] | None = None,
    rocblas_version: str | None = None,
    gfx_arch: str | None = None,
) -> tuple[bool, list[str]]:
    if sys.platform != "linux":
        return True, []
    out = stream or sys.stderr
    cfg = cfg or {}
    merged_env = dict(os.environ)
    if isinstance(cfg.get("env"), dict):
        merged_env.update({str(k): str(v) for k, v in cfg["env"].items()})
    if env is not None:
        merged_env.update(env)

    msgs: list[str] = []
    hard_fail = False
    rocblas_fail = False
    mmap_mode = _is_mmap_or_unpinned(cfg, merged_env)

    any_uma = False
    for card in sorted(Path("/sys/class/drm").glob("card*/device")):
        tot_p, used_p = card / "mem_info_vram_total", card / "mem_info_vram_used"
        gtt_tot_p, gtt_used_p = card / "mem_info_gtt_total", card / "mem_info_gtt_used"
        if tot_p.exists() and used_p.exists():
            try:
                tot_mib = int(tot_p.read_text().strip()) / 1048576.0
                used_mib = int(used_p.read_text().strip()) / 1048576.0
                gtt_tot_mib = int(gtt_tot_p.read_text().strip()) / 1048576.0 if gtt_tot_p.exists() else None
                gtt_used_mib = int(gtt_used_p.read_text().strip()) / 1048576.0 if gtt_used_p.exists() else None
                if _is_uma_card(tot_mib, gtt_tot_mib):
                    any_uma = True
                    if gtt_tot_mib is not None and gtt_used_mib is not None:
                        gtt_free = gtt_tot_mib - gtt_used_mib
                        if gtt_free < MIN_UMA_GTT_FREE_WARN_MIB:
                            msgs.append(
                                f"[ustrata self-check] WARNING: UMA {card.parent.name} has only {gtt_free:.0f} MiB "
                                f"free GTT (< {MIN_UMA_GTT_FREE_WARN_MIB:.0f} MiB); desktop compositor may face OOM."
                            )
                elif 1024.0 < tot_mib <= 4200.0 and used_mib > MAX_PRELOAD_VRAM_USED_MIB:
                    msgs.append(
                        f"[ustrata self-check] WARNING: {card.parent.name} ({tot_mib:.0f} MiB VRAM) already has "
                        f"{used_mib:.0f} MiB used before engine load (> {MAX_PRELOAD_VRAM_USED_MIB:.0f} MiB); "
                        "thin --vram-reserve-mib 128 margin may OOM or drop expert slots."
                    )
            except Exception:
                pass

    if not mmap_mode and not any_uma:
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

    tuning_path = merged_env.get("STRATA_ROCBLAS_TUNING", "").strip()
    if tuning_path:
        lib_dirs = cfg.get("lib_dirs") if isinstance(cfg.get("lib_dirs"), list) else None
        det_ver = rocblas_version if rocblas_version is not None else _detect_rocblas_version(lib_dirs)
        det_arch = gfx_arch if gfx_arch is not None else _detect_kfd_gfx_arch(merged_env)
        ok_rb, rb_errs = validate_rocblas_tuning(
            tuning_path, expected_version=det_ver, expected_arch=det_arch
        )
        if not ok_rb:
            for e in rb_errs:
                msgs.append(f"[ustrata self-check] ERROR: {e}")
            rocblas_fail = True

    for m in msgs:
        print(m, file=out, flush=True)

    strict = merged_env.get("STRATA_STRICT_SELFCHECK", "0") == "1"
    allow_broken_rb = merged_env.get("STRATA_ALLOW_BROKEN_ROCBLAS", "0") == "1"
    if rocblas_fail and not allow_broken_rb:
        return False, msgs
    return (not hard_fail if strict else True), msgs
