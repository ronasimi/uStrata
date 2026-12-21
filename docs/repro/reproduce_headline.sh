#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-only
# Re-run uStrata headline benchmarks (mixed-20 decode + 128/4k/8k/16k prefill/decode)
# and compare medians against docs/repro/headline_results.json.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PY:-$REPO_ROOT/terminal/.venv/bin/python}"
OUT_DIR="${OUT_DIR:-/tmp/ustrata-repro-$(date +%Y%m%d-%H%M%S)}"
RUNS="${RUNS:-3}"
mkdir -p "$OUT_DIR"

echo "=== uStrata Headline Reproducibility Runner ==="
echo "Repo: $REPO_ROOT"
echo "Out:  $OUT_DIR"
echo "Runs: $RUNS"

# 1. Host self-check (memlock, TTM headroom, VRAM, rocBLAS table integrity)
PYTHONPATH="$REPO_ROOT/terminal" "$PY" - << 'PY'
import json, sys
from pathlib import Path
from serve.host_selfcheck import run_startup_selfcheck
cfg_path = Path("terminal/strata-qwen4-linux-optimal.json")
cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
ok, _ = run_startup_selfcheck(cfg)
if not ok:
    print("FAIL: startup self-check failed.", file=sys.stderr)
    sys.exit(2)
print("PASS: startup self-check (memlock, TTM, VRAM, rocBLAS table)")
PY

# 2. Verify build
"$REPO_ROOT/build.sh" q4lite >/dev/null

# 3. Run headline suite (128, R0/R1/R2 4k, 8k, 16k) using eval_harness or bench_deterministic
if [[ -f "$HOME/ustrata-logs/r4-phase0/eval_harness_r4.py" ]]; then
  "$PY" "$HOME/ustrata-logs/r4-phase0/eval_harness_r4.py" \
    --out "$OUT_DIR/headline_live.json" \
    --log "$OUT_DIR/headline_live.log" \
    --prompts short_128,R0_4k,R1_4k,R2_4k,R1_8192,R1_16384 \
    --runs "$RUNS" --gen 64 --req-timeout 240 \
    --extra-arg=--kv --extra-arg=int8 \
    --extra-arg=--pcie-frac --extra-arg=0.25 \
    --extra-arg=--vram-reserve-mib --extra-arg=128 \
    --extra-arg=--prefill-mode --extra-arg=auto
else
  echo "Running terminal/bench_deterministic.py (R0/R1/R2 4k)..."
  "$PY" "$REPO_ROOT/terminal/bench_deterministic.py" \
    --runs "$RUNS" --gen 64 --out "$OUT_DIR/headline_live.json"
fi

# 4. Compare against documented figures in docs/repro/headline_results.json (5% tolerance)
"$PY" - "$REPO_ROOT/docs/repro/headline_results.json" "$OUT_DIR/headline_live.json" << 'PY'
import json, sys
ref = json.load(open(sys.argv[1]))["prefill_and_r0_r1_r2_3run"]["summary"]
cur_raw = json.load(open(sys.argv[2]))
cur = cur_raw.get("summary") or cur_raw.get("medians") or cur_raw.get("results") or {}
bad = 0
print(f"\n{'Prompt':<12} {'Ref PP':>8} {'Cur PP':>8} {'dPP%':>7} | {'Ref TG':>7} {'Cur TG':>7} {'dTG%':>7}")
print("-" * 68)
for k, rv in ref.items():
    if k not in cur:
        continue
    cv = cur[k]
    dpp = 100.0 * (cv["median_pp_tps"] - rv["median_pp_tps"]) / rv["median_pp_tps"]
    dtg = 100.0 * (cv["median_tg_tps"] - rv["median_tg_tps"]) / rv["median_tg_tps"]
    flag = ""
    if abs(dpp) > 5.0 or abs(dtg) > 5.0:
        flag = "  <-- >5% DELTA"
        bad += 1
    print(f"{k:<12} {rv['median_pp_tps']:>8.1f} {cv['median_pp_tps']:>8.1f} {dpp:>+6.2f}% | {rv['median_tg_tps']:>7.2f} {cv['median_tg_tps']:>7.2f} {dtg:>+6.2f}%{flag}")
sys.exit(1 if bad else 0)
PY
