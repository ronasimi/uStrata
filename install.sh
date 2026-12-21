#!/usr/bin/env bash
# install.sh - set up ministrata-1034 on Linux (ROCm /dev/kfd, RX 6400 / RX 6500M / gfx1034 class GPU).
#
#   ./install.sh                         everything: venv, engines, auto rocBLAS tuning, all models (~54 GB)
#   ./install.sh --models qwen4          only some models: mellum-instruct, mellum-think, minicpm5, qwen4
#                                        (comma list; "mellum" = both Mellums; "none" = skip downloads)
#   ./install.sh --no-build              skip engine builds (e.g. already built)
#   ./install.sh --skip-tune             skip automatic rocBLAS GEMM tuning
#   ./install.sh --force-tune            re-run rocBLAS tuning even if a matching table exists
#   ./install.sh --with-vision           also build CPU on-demand vision encoder (strata-vision)
#   ./install.sh --no-link               do not symlink `ministrata` into ~/.local/bin
#
# Safe to re-run: finished steps are skipped (downloads resume & verify, builds are incremental).
# Prerequisites: Linux + ROCm (HIP + rocBLAS), python3 (3.10+) with venv, curl, cmake + ninja, ~16 GB RAM.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
T="$ROOT/terminal"; M="$ROOT/models"; PY="$T/.venv/bin/python"
MODELS="all"; BUILD=1; LINK=1; TUNE=1; FORCE_TUNE=0; VISION=0
while [ $# -gt 0 ]; do
  case "$1" in
    --models) MODELS="$2"; shift 2 ;;
    --no-build) BUILD=0; shift ;;
    --no-link) LINK=0; shift ;;
    --skip-tune) TUNE=0; shift ;;
    --force-tune) FORCE_TUNE=1; shift ;;
    --with-vision) VISION=1; shift ;;
    -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "install.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
warn() { printf '\033[33m!! %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[31mxx %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- 1. checks
step "checks"
command -v python3 >/dev/null || die "python3 missing (apt/pacman install python3 python3-venv)"
command -v curl >/dev/null || die "curl missing"
ROCM="${ROCM_PATH:-}"
if [ -z "$ROCM" ]; then
  for d in /opt/rocm $(ls -d /opt/rocm-* /usr/lib/rocm 2>/dev/null | sort -r); do
    [ -d "$d/lib/cmake/hip" ] && { ROCM="$d"; break; }
  done
fi
[ -n "$ROCM" ] || die "ROCm not found (set ROCM_PATH). Needs HIP + rocBLAS."
export ROCM_PATH="$ROCM"
echo "ROCm: $ROCM"
GPU="$("$ROCM/bin/rocminfo" 2>/dev/null | grep -m1 -oE 'gfx(90[0-9a-z]|10[0-9][0-9]|11[0-9][0-9]|12[0-9][0-9])' || true)"
echo "GPU:  ${GPU:-not seen by rocminfo}"
case "$GPU" in
  gfx1034) ;;
  "") warn "rocminfo shows no GPU - check that you are in the 'render' and 'video' groups, then log in again" ;;
  *) warn "this build is tuned for gfx1034; building for $GPU instead (GPU_ARCH=$GPU)"; export GPU_ARCH="$GPU" ;;
esac
id -nG | grep -qw render || warn "you are not in the 'render' group: sudo usermod -aG render,video \$USER (then log in again)"
UL="$(ulimit -l 2>/dev/null || echo 0)"
if [ "$UL" != "unlimited" ] && [ "${UL:-0}" -lt 10485760 ]; then
  warn "ulimit -l is ${UL} KiB (< 10 GiB); full expert DMA pinning needs unlimited memlock (/etc/security/limits.d/)"
fi

# ---------------------------------------------------------------- 2. python venv
step "python venv (terminal/.venv)"
if [ ! -x "$PY" ]; then python3 -m venv "$T/.venv" || die "python3 -m venv failed"; fi
"$T/.venv/bin/pip" install -q --upgrade pip
"$T/.venv/bin/pip" install -q -r "$T/requirements.txt"
echo "ok: $("$PY" --version)"

# ---------------------------------------------------------------- 3. engines
if [ "$BUILD" = 1 ]; then
  step "build engines (10-30 min the first time)"
  "$ROOT/build.sh" all
  if [ "$VISION" = 1 ]; then
    "$ROOT/build.sh" vision || warn "strata-vision build failed (install stb headers, e.g. pacman -S stb / apt install libstb-dev)"
  fi
fi

# ---------------------------------------------------------------- 4. automatic rocBLAS tuning
if [ "$TUNE" = 1 ] && [ -x "$T/build-q4lite/tune_rocblas" ]; then
  step "automatic rocBLAS tuning (gfx1034 + Qwen4 shapes)"
  TUNE_ARGS=(--tune-bin "$T/build-q4lite/tune_rocblas" --out-dir "$T/tools/hip" --rocm-lib "$ROCM/lib")
  [ "$FORCE_TUNE" = 1 ] && TUNE_ARGS+=(--force)
  "$PY" "$T/tools/hip/auto_tune_rocblas.py" "${TUNE_ARGS[@]}" || warn "rocBLAS auto-tuning failed (continuing with default rocBLAS)"
fi

# ---------------------------------------------------------------- 5. models
want() {
  [ "$MODELS" = all ] && return 0
  local m; IFS=',' read -ra L <<<"$MODELS"
  for m in "${L[@]}"; do
    case "$m" in "$1") return 0 ;; mellum) case "$1" in mellum-*) return 0 ;; esac ;; esac
  done; return 1
}
fetch() {
  local repo="$1" file="$2" dst="$M/$3" sha="$4" size="$5"
  mkdir -p "$(dirname "$dst")"
  if [ -f "$dst" ]; then
    if [ "$sha" != - ] && [ -f "$dst.ok" ]; then echo "have $3"; return; fi
    if [ "$sha" != - ]; then
      echo "     checking sha256 of existing $3..."
      if echo "$sha  $dst" | sha256sum -c --quiet - 2>/dev/null; then touch "$dst.ok"; echo "have $3"; return; fi
    fi
    if [ "$sha" = - ] && [ "$(stat -c %s "$dst")" = "$size" ]; then echo "have $3"; return; fi
  fi
  echo "get  $repo/$file -> models/$3"
  local auth=(); [ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $HF_TOKEN")
  [ -f "$dst" ] && mv "$dst" "$dst.part"
  curl -fL --retry 5 -C - "${auth[@]}" -o "$dst.part" "https://huggingface.co/$repo/resolve/main/$file"
  if [ "$size" != - ] && [ "$(stat -c %s "$dst.part")" != "$size" ]; then die "$3: size mismatch (expected $size)"; fi
  if [ "$sha" != - ]; then
    echo "     checking sha256..."
    echo "$sha  $dst.part" | sha256sum -c --quiet - || die "$3: sha256 mismatch - delete $dst.part and retry"
    touch "$dst.ok"
  fi
  mv "$dst.part" "$dst"
}
if [ "$MODELS" != none ]; then
  step "models (see models.manifest.json)"
  FREE_GB=$(( $(df --output=avail -k "$ROOT" | tail -1) / 1024 / 1024 ))
  echo "free disk: ${FREE_GB} GB (all models need ~54 GB + ~2 GB for the Qwen4 pack)"
  while IFS=$'\t' read -r key repo file local sha size; do
    want "$key" && fetch "$repo" "$file" "$local" "$sha" "$size"
  done < <("$PY" - "$ROOT/models.manifest.json" <<'PYEOF'
import json, sys
for key, files in json.load(open(sys.argv[1])).items():
    if key.startswith("_"): continue
    for f in files:
        print("\t".join([key, f["repo"], f["file"], f["local"], f.get("sha256", "-"), str(f.get("size", "-"))]))
PYEOF
)
fi

# ---------------------------------------------------------------- 6. qwen4 pack (dense tensors + MTP drafter)
Q1="$M/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
if [ -f "$Q1" ]; then
  step "qwen4 pack"
  cd "$T"
  if [ ! -f "$M/packs/qwen4/dense.bin" ]; then
    echo "iq_pack (a few minutes)..."
    "$PY" tools/iq_pack.py --gguf "$Q1" --out "$M/packs/qwen4" --compat-bf16
  else echo "have dense.bin"; fi
  if [ ! -d "$M/packs/qwen4/mtp" ] || [ -z "$(ls -A "$M/packs/qwen4/mtp")" ]; then
    echo "MTP drafter (~30 s)..."
    "$PY" tools/mtp_rt_gguf.py --gguf "$Q1" --out "$M/packs/qwen4/mtp"
  else echo "have mtp drafter"; fi
  cd "$ROOT"
fi

# ---------------------------------------------------------------- 7. point the run configs at this checkout
step "run configs"
"$PY" - "$ROOT" "$ROCM" <<'PYEOF'
import json, os, sys
root, rocm = sys.argv[1], sys.argv[2]
names = ["mellum-instruct", "mellum-think", "minicpm5", "minicpm5-nothink", "qwen4", "qwen4-nothink", "qwen4-64k", "qwen4-linux-optimal"]
def fix(v, old):
    if isinstance(v, str): return root + v[len(old):] if v == old or v.startswith(old + "/") else v
    if isinstance(v, list): return [fix(x, old) for x in v]
    if isinstance(v, dict): return {k: fix(x, old) for k, x in v.items()}
    return v
for n in names:
    p = os.path.join(root, "terminal", f"strata-{n}.json")
    if not os.path.exists(p): continue
    d = json.load(open(p))
    old = os.path.dirname(d["cwd"].rstrip("/"))
    d = fix(d, old)
    d["lib_dirs"] = [os.path.join(rocm, "lib")]
    json.dump(d, open(p, "w"), indent=1)
    print(f"ok {os.path.basename(p)}" + (f"  (was {old})" if old != root else ""))
PYEOF

# ---------------------------------------------------------------- 8. launcher
if [ "$LINK" = 1 ]; then
  step "launcher"
  mkdir -p "$HOME/.local/bin"
  ln -sf "$ROOT/ministrata" "$HOME/.local/bin/ministrata"
  echo "ministrata -> ~/.local/bin/ministrata"
  case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) warn "~/.local/bin is not on PATH; add it or run $ROOT/ministrata" ;; esac
fi

step "done"
"$ROOT/ministrata" --list
echo
echo "start one:  ministrata qwen4                (OpenAI API on http://0.0.0.0:8080/v1)"
