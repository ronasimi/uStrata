#!/usr/bin/env bash
# install-linux.sh - Distro-aware Linux installer for uStrata (Ubuntu, Debian, Fedora, openSUSE, and generic Linux).
#
# Usage:
#   ./install-linux.sh [options]
#
# Options:
#   --install-deps      Install build/runtime prerequisites via apt, dnf, or zypper (uses sudo)
#   --models LIST       Models to download: qwen4, mellum, minicpm5, all, or none (default: qwen4)
#   --no-vision         Skip building the on-demand CPU vision encoder (strata-vision)
#   --no-build          Skip compiling engines
#   --skip-tune         Skip automatic rocBLAS GEMM tuning
#   --force-tune        Regenerate rocBLAS tuning table even if one exists
#   --no-link           Do not symlink ministrata into ~/.local/bin
#   --install-service   Install a localhost-only systemd --user unit (~/.config/systemd/user/ustrata.service)
#   --service-config F  Config file for --install-service (default: terminal/strata-qwen4-linux-optimal.json)
#   -h, --help          Show this help message
set -euo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
INSTALL_DEPS=0
MODELS="qwen4"
VISION=1
BUILD=1
SKIP_TUNE=0
FORCE_TUNE=0
LINK=1
INSTALL_SERVICE=0
SERVICE_CONFIG="$ROOT/terminal/strata-qwen4-linux-optimal.json"

while [ $# -gt 0 ]; do
  case "$1" in
    --install-deps) INSTALL_DEPS=1; shift ;;
    --models) MODELS="$2"; shift 2 ;;
    --no-vision) VISION=0; shift ;;
    --with-vision) VISION=1; shift ;;
    --no-build) BUILD=0; shift ;;
    --skip-tune) SKIP_TUNE=1; shift ;;
    --force-tune) FORCE_TUNE=1; shift ;;
    --no-link) LINK=0; shift ;;
    --install-service) INSTALL_SERVICE=1; shift ;;
    --service-config) SERVICE_CONFIG="$2"; shift 2 ;;
    -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "install-linux.sh: unknown option '$1' (see --help)" >&2; exit 2 ;;
  esac
done

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
warn() { printf '\033[33m!! %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[31mxx %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- 1. Distro detection
DISTRO_ID="unknown"
DISTRO_LIKE=""
if [ -r /etc/os-release ]; then
  # shellcheck disable=SC1091
  . /etc/os-release
  DISTRO_ID="${ID:-unknown}"
  DISTRO_LIKE="${ID_LIKE:-}"
fi

PKG_MGR="unknown"
case "$DISTRO_ID $DISTRO_LIKE" in
  *arch*)   PKG_MGR="pacman" ;;
  *debian*|*ubuntu*) PKG_MGR="apt" ;;
  *fedora*|*rhel*|*centos*|*rocky*|*almalinux*) PKG_MGR="dnf" ;;
  *suse*|*opensuse*) PKG_MGR="zypper" ;;
esac

step "detected Linux distribution: ${PRETTY_NAME:-$DISTRO_ID} (package manager: $PKG_MGR)"
if [ "$PKG_MGR" = "pacman" ]; then
  warn "Arch Linux detected — you can also build the native package via: cd packaging/arch && makepkg -si"
fi

# ---------------------------------------------------------------- 2. System dependencies
install_distro_deps() {
  case "$PKG_MGR" in
    apt)
      sudo apt-get update
      sudo apt-get install -y build-essential cmake ninja-build python3 python3-venv python3-pip curl git libstb-dev
      ;;
    dnf)
      sudo dnf install -y gcc-c++ cmake ninja-build python3 python3-pip curl git stb-devel
      ;;
    zypper)
      sudo zypper --non-interactive install -y gcc-c++ cmake ninja python3 python3-pip curl git stb-devel
      ;;
    pacman)
      sudo pacman -S --needed --noconfirm base-devel cmake ninja python curl git stb
      ;;
    *)
      die "Unsupported package manager ($DISTRO_ID). Install manually: g++, cmake, ninja, python3 (+ venv), curl, git, stb headers, and ROCm (HIP + rocBLAS)."
      ;;
  esac
}

if [ "$INSTALL_DEPS" = 1 ]; then
  step "installing build & runtime prerequisites ($PKG_MGR)"
  install_distro_deps
else
  missing=()
  for cmd in python3 curl git cmake; do
    command -v "$cmd" >/dev/null 2>&1 || missing+=("$cmd")
  done
  command -v ninja >/dev/null 2>&1 || command -v ninja-build >/dev/null 2>&1 || missing+=("ninja")
  if [ "${#missing[@]}" -gt 0 ]; then
    warn "Missing tools: ${missing[*]}"
    case "$PKG_MGR" in
      apt)    echo "  Run: sudo apt-get install -y build-essential cmake ninja-build python3 python3-venv curl git libstb-dev" ;;
      dnf)    echo "  Run: sudo dnf install -y gcc-c++ cmake ninja-build python3 curl git stb-devel" ;;
      zypper) echo "  Run: sudo zypper install -y gcc-c++ cmake ninja python3 curl git stb-devel" ;;
    esac
    die "Install missing tools or re-run with --install-deps"
  fi
fi

# ---------------------------------------------------------------- 3. ROCm sanity check
ROCM="${ROCM_PATH:-}"
if [ -z "$ROCM" ]; then
  for d in /opt/rocm $(ls -d /opt/rocm-* /usr/lib/rocm 2>/dev/null | sort -r); do
    [ -d "$d/lib/cmake/hip" ] && { ROCM="$d"; break; }
  done
fi
if [ -z "$ROCM" ]; then
  warn "ROCm (HIP + rocBLAS) not found in /opt/rocm, /opt/rocm-*, or /usr/lib/rocm."
  echo "  Install AMD ROCm for your distro first (https://rocm.docs.amd.com/), or export ROCM_PATH=/path/to/rocm." >&2
  exit 1
fi
export ROCM_PATH="$ROCM"

# ---------------------------------------------------------------- 4. Run core installer
step "running uStrata build, tuning, and model setup"
ARGS=(--models "$MODELS")
[ "$VISION" = 1 ] && ARGS+=(--with-vision)
[ "$BUILD" = 0 ] && ARGS+=(--no-build)
[ "$SKIP_TUNE" = 1 ] && ARGS+=(--skip-tune)
[ "$FORCE_TUNE" = 1 ] && ARGS+=(--force-tune)
[ "$LINK" = 0 ] && ARGS+=(--no-link)

"$ROOT/install.sh" "${ARGS[@]}"

# ---------------------------------------------------------------- 5. Optional systemd --user unit
if [ "$INSTALL_SERVICE" = 1 ]; then
  step "installing localhost-only systemd --user service (ustrata.service)"
  UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
  mkdir -p "$UNIT_DIR"
  cat > "$UNIT_DIR/ustrata.service" << UNIT
[Unit]
Description=uStrata Local Inference Server (ROCm)
After=network-online.target

[Service]
Type=simple
WorkingDirectory=$ROOT/terminal
Environment=LD_LIBRARY_PATH=$ROCM/lib
ExecStart=$ROOT/terminal/.venv/bin/python $ROOT/terminal/serve/server.py --engine strata --config $SERVICE_CONFIG --port 8080 --host 127.0.0.1
LimitMEMLOCK=infinity
Restart=on-failure
RestartSec=10
TimeoutStopSec=30

[Install]
WantedBy=default.target
UNIT
  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload || true
  fi
  echo "Installed: $UNIT_DIR/ustrata.service"
  echo "Enable & start with: systemctl --user enable --now ustrata.service"
fi

# ---------------------------------------------------------------- 6. Host checks summary
step "host tuning reminder"
id -nG | grep -qw render || warn "Add yourself to GPU groups: sudo usermod -aG render,video \$USER (then log out/in)"
UL="$(ulimit -l 2>/dev/null || echo 0)"
if [ "$UL" != "unlimited" ] && [ "${UL:-0}" -lt 10485760 ]; then
  warn "Set unlimited memlock in /etc/security/limits.d/99-ustrata-memlock.conf (* soft/hard memlock unlimited)"
fi
echo "Done! Start serving with: ministrata qwen4   (or visit http://127.0.0.1:8080/)"
