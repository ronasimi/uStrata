#!/usr/bin/env python3
"""win_rewrite_configs.py - point the run configs (terminal/strata-<name>.json) at this Windows checkout.

The Windows port of install.sh's step 6.  The committed configs carry the checkout they were written in
(/home/jerr/mellum1034) and Linux ROCm paths; this rewrites them for Windows:

  exe          the engine built here (terminal\\build-tune\\strata-poly.exe, terminal\\build-q4lite\\strata.exe)
  cwd / log    this checkout
  tokenizer    models\\packs\\<pack>\\tokenizer (extracted by tools/strata_tokenizer.py)
  lib_dirs     the ROCm SDK's bin + lib (the server puts lib_dirs first on the engine's PATH - package_windows.py
               documents that layout: the ROCm DLLs live in rocm\\bin, rocBLAS's kernel files under rocm\\bin\\*)
  --model      the GGUF this machine runs (from --models name=path;...); --draft-vocab is dropped when the
               file carries no MTP layer (no nextn/mtp tensors), so a non-MTP quant runs without drafting
  env          STRATA_ROCBLAS_TUNING points at terminal\\tools\\hip.  The tables there were made against the
               Linux rocBLAS build; the engine skips a table whose rocBLAS version does not match (the README).
"""
from __future__ import annotations
import argparse
import json
import pathlib
import sys

OLD = "/home/jerr/mellum1034"          # the checkout the committed configs were written in
POLY = ("build-tune", "strata-poly.exe")
Q4LITE = ("build-q4lite", "strata.exe")
# WDDM headroom floor (port checklist item 4): on a 4 GB card the desktop compositor + driver hold
# ~500-768 MiB, and a hipMalloc past physical VRAM silently spills to shared system RAM over PCIe
# instead of failing.  The committed configs carry Linux-tuned values; on Windows keep at least this
# much --vram-reserve-mib so KV cache, dense weights and hot experts stay in physical GDDR6.
VRAM_RESERVE_FLOOR_MIB = 640
# name -> (engine build dir + exe, the pack dir under models/packs the config's tokenizer lives in)
PROFILES = {
    "mellum-instruct": (POLY, "instruct"),
    "mellum-think": (POLY, "think"),
    "minicpm5": (POLY, "minicpm5"),
    "minicpm5-nothink": (POLY, "minicpm5"),
    "qwen4": (Q4LITE, "qwen4"),
    "qwen4-nothink": (Q4LITE, "qwen4"),
    "qwen4-64k": (Q4LITE, "qwen4"),
}


def fix(v, old, new):
    if isinstance(v, str):
        if v.startswith(old):
            out = new + v[len(old):]
            return out.replace("/", "\\") if "\\" in new else out
        return v
    if isinstance(v, list):
        return [fix(x, old, new) for x in v]
    if isinstance(v, dict):
        return {k: fix(x, old, new) for k, x in v.items()}
    return v


def has_mtp(gguf: pathlib.Path) -> bool:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from gguf_reader import GGUFFile
    g = GGUFFile(gguf)
    return bool(g.find("nextn")) or bool(g.find("mtp"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="this checkout (the repo root)")
    ap.add_argument("--rocm", required=True, help="the ROCm SDK root (rocm_sdk path --root)")
    ap.add_argument("--profiles", required=True, help="comma list of profile names to rewrite")
    ap.add_argument("--models", default="", help="name=path;name=path - the GGUF each profile runs")
    a = ap.parse_args()

    root = pathlib.Path(a.root)
    models = {}
    for pair in filter(None, a.models.split(";")):
        n, _sep, p = pair.partition("=")
        models[n] = p

    for name in [s.strip() for s in a.profiles.split(",") if s.strip()]:
        if name not in PROFILES:
            print(f"  {name}: unknown profile (skip)")
            continue
        (builddir, exe), pack = PROFILES[name]
        p = root / "terminal" / f"strata-{name}.json"
        if not p.exists():
            print(f"  {name}: {p} missing (skip)")
            continue
        d = json.load(open(p, encoding="utf-8"))
        # Apply explicit oldPath=newPath replacements in args before OLD->root rewrite
        raw_args = d.get("args") or []
        for idx, val in enumerate(raw_args):
            if val in models:
                raw_args[idx] = models[val]
        d = fix(d, OLD, str(root))
        d["exe"] = str(root / "terminal" / builddir / exe)
        d["cwd"] = str(root / "terminal")
        d["tokenizer"] = str(root / "models" / "packs" / pack / "tokenizer")
        d["log"] = str(root / "terminal" / f"strata-{name}.log")
        d["lib_dirs"] = [str(pathlib.Path(a.rocm) / "bin"), str(pathlib.Path(a.rocm) / "lib")]
        args = d.get("args") or []
        if name in models and "--model" in args:
            args[args.index("--model") + 1] = models[name]
        if name in models and "--native" in args:
            args[args.index("--native") + 1] = models[name]
        if f"{name}-ple" in models and "--ple-gguf" in args:
            args[args.index("--ple-gguf") + 1] = models[f"{name}-ple"]
        if "--vram-reserve-mib" in args:
            i = args.index("--vram-reserve-mib") + 1
            try:
                cur = int(args[i])
            except ValueError:
                cur = None
            if cur is not None and cur < VRAM_RESERVE_FLOOR_MIB:
                print(f"  {name}: --vram-reserve-mib {cur} -> {VRAM_RESERVE_FLOOR_MIB} (WDDM floor)")
                args[i] = str(VRAM_RESERVE_FLOOR_MIB)
        else:
            args.extend(["--vram-reserve-mib", "768"])
            print(f"  {name}: added --vram-reserve-mib 768 (WDDM floor)")
        if "--draft-vocab" in args and "--model" in args:
            gguf = pathlib.Path(args[args.index("--model") + 1])
            if gguf.exists() and not has_mtp(gguf):
                i = args.index("--draft-vocab")
                del args[i:i + 2]
                print(f"  {name}: no MTP layer in {gguf.name} - --draft-vocab dropped")
        env = d.get("env") or {}
        if "STRATA_ROCBLAS_TUNING" in env:
            env["STRATA_ROCBLAS_TUNING"] = str(root / "terminal" / "tools" / "hip")
        json.dump(d, open(p, "w", encoding="utf-8"), indent=1)
        print(f"ok {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())