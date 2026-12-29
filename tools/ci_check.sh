#!/usr/bin/env bash
# tools/ci_check.sh - Offline regression & hygiene check for uStrata.
set -euo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"

echo "== 1. Shell script syntax checks =="
for f in build.sh install.sh install-linux.sh packaging/arch/check-host-tuning.sh packaging/arch/PKGBUILD tools/ci_check.sh; do
  [ -f "$f" ] || continue
  bash -n "$f"
  echo "  OK  $f"
done

echo "== 2. Tracked terminal/strata-*.json validation =="
python3 - << 'PY'
import json, subprocess, sys
files = subprocess.check_output(["git", "ls-files", "terminal/strata-*.json"], text=True).splitlines()
assert files, "No tracked strata-*.json configs found"
for f in files:
    d = json.load(open(f))
    assert "model_name" in d, f"{f}: missing key 'model_name'"
    if d.get("protocol") != "http":
        assert "args" in d and isinstance(d["args"], list), f"{f}: missing args list"
print(f"  OK  {len(files)} tracked JSON configs valid")
PY

echo "== 3. Fast C++ unit tests (build-q4lite) =="
BUILD_DIR="$ROOT/terminal/build-q4lite"
if [ -d "$BUILD_DIR" ]; then
  export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  TEST_RE="^(platform_memory_test|auto_cache_test|poly_cpu_iq8_test)$"
  if ! pgrep -f "build-q4lite/strata" >/dev/null 2>&1; then
    TEST_RE="^(platform_memory_test|conversation_copy_streams_test|auto_cache_test|poly_cpu_iq8_test)$"
  fi
  ctest --test-dir "$BUILD_DIR" --output-on-failure -R "$TEST_RE"
else
  echo "  SKIP  $BUILD_DIR not built yet"
fi

echo "== ALL CI CHECKS PASSED =="
