#!/usr/bin/env python3
"""win_launcher_check.py - the ministrata launcher's pre-flight: missing files + a one-look summary.

The Windows port of the summary block inside the bash `ministrata` launcher (same output contract: lines
starting with MISSING mean a file the run needs is not there; exit 1 then).
"""
from __future__ import annotations
import json
import os
import pathlib
import sys


def main() -> int:
    cfg_path = pathlib.Path(sys.argv[1])
    d = json.load(open(cfg_path, encoding="utf-8"))
    a = d.get("args") or []

    def opt(k, dflt="-"):
        return a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else dflt

    missing = [p for p in [d.get("exe")] + [opt(k, "") for k in ("--model", "--native", "--ple-gguf", "--pack", "--mtp")]
               if p and not os.path.exists(p)]
    for p in missing:
        print(f"MISSING {p}")
    print(f"  {d.get('display_name', '')}")
    print(f"  engine   {d.get('exe')}")
    print(f"  context  {opt('--max-context')}   kv {opt('--kv')}"
          + ("   kv-grow" if "--kv-grow" in a else "")
          + (f"   vram-reserve {opt('--vram-reserve-mib')} MiB" if "--vram-reserve-mib" in a else ""))
    if "--mtp" in a:
        print(f"  drafter  MTP ({'4-bit' if opt('--mtp-q4', '') in ('proj', 'all') else '8-bit'} projections), window {opt('--spec')}")
    env = d.get("env") or {}
    if env:
        print("  env      " + " ".join(
            f"{k}={pathlib.Path(v).name if ('/' in v or '\\' in v) else v}" for k, v in env.items()))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())