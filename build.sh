#!/usr/bin/env bash
# build.sh - build the ministrata engines for gfx1034 (RX 6400 / RX 6500M / RX 6500 XT) against system ROCm.
#
#   ./build.sh            all engines (strata-poly, strata, tune_rocblas)
#   ./build.sh poly       strata-poly  (Mellum 2.1, MiniCPM5)   -> terminal/build-tune/strata-poly
#   ./build.sh q4lite     strata + tune_rocblas (Qwen4 35B-A3B) -> terminal/build-q4lite/
#   ./build.sh vision     strata-vision (CPU on-demand encoder) -> terminal/build-vision/bin/strata-vision
#
# Env: ROCM_PATH (else /opt/rocm, /opt/rocm-*, /usr/lib/rocm), GPU_ARCH (default gfx1034), JOBS (default nproc/2).
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
ARCH="${GPU_ARCH:-gfx1034}"
[ "$ARCH" = "gfx90c" ] && ARCH="gfx900"
case "$ARCH" in
  gfx90*) HIP_BACKEND_FLAGS=(-DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF -DSTRATA_HIP_GFX906=ON) ;;
  *)      HIP_BACKEND_FLAGS=(-DSTRATA_ENABLE_HIP=ON) ;;
esac
JOBS="${JOBS:-$(( $(nproc) / 2 > 1 ? $(nproc) / 2 : 1 ))}"
WHAT="${1:-all}"

VENV_BIN="$ROOT/terminal/.venv/bin"
CMAKE="$(command -v cmake || true)"; NINJA="$(command -v ninja || command -v ninja-build || true)"
if [ -z "$CMAKE" ] || [ -z "$NINJA" ]; then
  [ -x "$VENV_BIN/pip" ] || { echo "build.sh: need cmake + ninja (apt/pacman install cmake ninja), or run install.sh first" >&2; exit 1; }
  "$VENV_BIN/pip" install -q -r "$ROOT/terminal/requirements-build.txt"
  CMAKE="${CMAKE:-$VENV_BIN/cmake}"; NINJA="${NINJA:-$VENV_BIN/ninja}"
fi

build_vision() {
  echo "== strata-vision (CPU on-demand vision projector)"
  local STB_INC=""
  for d in /usr/include/stb "$ROOT/engine/third_party/stb"; do
    [ -f "$d/stb_image.h" ] && { STB_INC="-DCMAKE_CXX_FLAGS=-I$d"; break; }
  done
  "$CMAKE" -S "$ROOT/terminal/tools/vision" -B "$ROOT/terminal/build-vision" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release ${STB_INC:+"$STB_INC"}
  nice -n 5 "$CMAKE" --build "$ROOT/terminal/build-vision" --target strata-vision -j "$JOBS"
  ls -la "$ROOT/terminal/build-vision/bin/strata-vision"
}

if [ "$WHAT" = vision ]; then build_vision; exit 0; fi

# ---- ROCm
ROCM="${ROCM_PATH:-}"
if [ -z "$ROCM" ]; then
  for d in /opt/rocm $(ls -d /opt/rocm-* /usr/lib/rocm 2>/dev/null | sort -r); do
    [ -d "$d/lib/cmake/hip" ] && { ROCM="$d"; break; }
  done
fi
HIPCC=""
for c in "$ROCM/llvm/bin/clang++" "$ROCM/lib/llvm/bin/clang++" "$ROCM/bin/hipcc"; do
  [ -n "$ROCM" ] && [ -x "$c" ] && { HIPCC="$c"; break; }
done
if [ -z "$ROCM" ] || [ -z "$HIPCC" ]; then
  echo "build.sh: ROCm not found (looked in /opt/rocm, /opt/rocm-*, /usr/lib/rocm). Set ROCM_PATH." >&2; exit 1
fi
DEVLIB="$ROCM/lib/llvm/amdgcn/bitcode"; [ -d "$DEVLIB" ] || DEVLIB="$ROCM/amdgcn/bitcode"

echo "ROCm $ROCM | compiler $HIPCC | arch $ARCH | jobs $JOBS"
export PATH="$ROCM/bin:$PATH"

configure_and_build() {  # <build dir> <targets...> -- <extra cmake args...>
  local B="$1"; shift
  local TARGETS=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do TARGETS+=("$1"); shift; done
  [ "${1:-}" = "--" ] && shift
  local CCACHE_FLAGS=()
  if command -v ccache >/dev/null 2>&1; then
    CCACHE_FLAGS=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
  fi
  "$CMAKE" -S "$ROOT/engine" -B "$B" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release \
    "${CCACHE_FLAGS[@]}" \
    -DCMAKE_HIP_COMPILER="$HIPCC" -DCMAKE_HIP_ARCHITECTURES="$ARCH" -DGPU_TARGETS="$ARCH" \
    "-DCMAKE_HIP_FLAGS=-isystem $ROCM/include --rocm-path=$ROCM --rocm-device-lib-path=$DEVLIB" \
    -DCMAKE_PREFIX_PATH="$ROCM" -Dhip_DIR="$ROCM/lib/cmake/hip" \
    ${HIP_BACKEND_FLAGS[@]} -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_SYCL=OFF \
    -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=OFF \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_AMD_COMMUNITY_TUNING=ON \
    -DSTRATA_PORTABLE=OFF -DSTRATA_WERROR=OFF -DSTRATA_WINDOW_MAX_T=auto -DSTRATA_POLY_MMQ=OFF \
    "$@"
  nice -n 5 "$CMAKE" --build "$B" --target "${TARGETS[@]}" -j "$JOBS"
}

case "$WHAT" in poly)
  echo "== strata-poly (standalone compatibility build)"
  configure_and_build "$ROOT/terminal/build-tune" strata-poly -- -DSTRATA_BUILD_POLY=ON -DSTRATA_GEOMETRY=flash_next
  ls -la "$ROOT/terminal/build-tune/strata-poly" ;; esac
case "$WHAT" in all|q4lite|qwen4)
  echo "== unified strata (q4_lite + poly) + tune_rocblas"
  configure_and_build "$ROOT/terminal/build-q4lite" strata tune_rocblas -- -DSTRATA_BUILD_POLY=ON -DSTRATA_GEOMETRY=q4_lite
  ls -la "$ROOT/terminal/build-q4lite/strata" "$ROOT/terminal/build-q4lite/tune_rocblas" ;; esac
case "$WHAT" in all|poly|q4lite|qwen4|vision) ;; *) echo "build.sh: unknown target '$WHAT' (all|poly|q4lite|vision)" >&2; exit 2 ;; esac
