#!/usr/bin/env python3
"""Inspect cross-session VRAM hot-expert survival history (<pack>/expert-profile.bin.history)."""
import argparse
import glob
import os
import sys
from collections import Counter


def load_history(path: str):
    sessions = 0
    n_layers = 0
    n_expert = 0
    rows = []
    with open(path) as f:
        hdr = f.readline().strip()
        for part in hdr.lstrip("#").split():
            k, _, v = part.partition("=")
            if k == "sessions":
                sessions = int(v)
            elif k == "n_layers":
                n_layers = int(v)
            elif k == "n_expert":
                n_expert = int(v)
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                l, e, sv = int(parts[0]), int(parts[1]), int(parts[2])
                th = float(parts[3])
                lh = float(parts[4]) if len(parts) >= 5 else 0.0
                rows.append((l, e, sv, th, lh))
    return sessions, n_layers, n_expert, rows


def main():
    ap = argparse.ArgumentParser(description="Inspect persistent VRAM hot-expert survival stats")
    ap.add_argument("path", nargs="?", help="Path to expert-profile.bin.history (default: scan ~/.models/packs/*/)")
    ap.add_argument("--top", type=int, default=25, help="Show top N hottest experts")
    ap.add_argument("--min-rate", type=float, default=0.80, help="Threshold for 'always-hot' summary (default: 0.80)")
    args = ap.parse_args()

    paths = [args.path] if args.path else sorted(glob.glob(os.path.expanduser("~/.models/packs/*/expert-profile.bin.history")))
    if not paths:
        print("No expert-profile.bin.history files found yet (run a session with --expert-profile-save).")
        return 0

    for p in paths:
        sessions, nl, ne, rows = load_history(p)
        print(f"=== {p} ===")
        print(f"Sessions tracked: {sessions} | Geometry: {nl} layers x {ne} experts ({nl * ne} total) | Seen: {len(rows)}")
        if sessions == 0 or not rows:
            continue
        rows.sort(key=lambda r: (r[2], r[3]), reverse=True)
        always_hot = [r for r in rows if r[2] / sessions >= args.min_rate]
        print(f"Always-hot (>= {args.min_rate*100:.0f}% of sessions): {len(always_hot)} experts")
        if always_hot:
            per_layer = Counter(r[0] for r in always_hot)
            top_layers = ", ".join(f"L{l}:{c}" for l, c in per_layer.most_common(8))
            print(f"  Busiest layers: {top_layers}")
        print(f"Top {min(args.top, len(rows))} experts:")
        print(f"  {'Layer':>5}  {'Expert':>6}  {'Survived':>10}  {'Rate':>6}  {'TotalHeat':>10}  {'LastHeat':>9}")
        for l, e, sv, th, lh in rows[:args.top]:
            print(f"  {l:5d}  {e:6d}  {sv:4d}/{sessions:<5d}  {100.0*sv/sessions:5.1f}%  {th:10.1f}  {lh:9.1f}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
