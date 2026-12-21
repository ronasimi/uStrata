#!/usr/bin/env bash
# Tune all 14 Qwen4-35B-A3B (q4_lite, n_embd=2048) FP16-out (f16o) GEMM shapes for gfx90c
# running under HSA_OVERRIDE_GFX_VERSION=9.0.0 (Vega10 Tensile logic).
#
# Covers 14 shapes x 12 token buckets (168 rows):
#   T in {1, 2, 3, 4, 35, 64, 128, 248, 256, 512, 1024, 2048}
#
# Usage:
#   ./terminal/tools/hip/tune_qwen4_gfx900.sh [output_path]
#   MIN_GAIN=1.03 ./terminal/tools/hip/tune_qwen4_gfx900.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
TUNE_BIN="${TUNE_BIN:-${REPO_ROOT}/terminal/build-q4lite/tune_rocblas}"
ROCM_LIB="${ROCM_LIB:-${REPO_ROOT}/terminal/.venv/lib/python3.14/site-packages/_rocm_sdk_devel/lib}"
OUT_PATH="${1:-${SCRIPT_DIR}/gfx900-rocblas-5.7.0.416eae89.txt}"
MIN_GAIN="${MIN_GAIN:-1.05}"

if [[ ! -x "${TUNE_BIN}" ]]; then
    echo "error: tune_rocblas binary not found at ${TUNE_BIN}" >&2
    echo "build it with: cmake --build ${REPO_ROOT}/terminal/build-q4lite --target tune_rocblas" >&2
    exit 1
fi

export HSA_OVERRIDE_GFX_VERSION=9.0.0
if [[ -d "${ROCM_LIB}" ]]; then
    export LD_LIBRARY_PATH="${ROCM_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

# 14 active Qwen4-35B-A3B (q4_lite) f16o shapes: "N,K,ldy"
SHAPES=(
    "8192,2048,8192"   # attn_qkv, attn_q, ple_key
    "4096,2048,4096"   # attn_gate
    "2048,4096,2048"   # ssm_out, attn_output
    "32,2048,64"       # ssm_alpha, ssm_beta (ldy=64)
    "512,2048,512"     # attn_k/v, idx_q, shexp_g/u, mtp_kv
    "128,2048,128"     # indexer.k_proj
    "256,8192,256"     # hc_*_down
    "8192,256,8192"    # hc_*_up
    "4,8192,4"         # hc_*_inject
    "2048,2048,2048"   # ple_value, mtp_fc_emb/hid
    "256,2048,256"     # ffn_gate_inp (router)
    "1,2048,1"         # ffn_gate_inp_shexp
    "2048,512,2048"    # ffn_down_shexp, moe_down
    "1024,2048,1024"   # moe_gate_up (FP16 fallback)
)

# Decode/MTP (1..4), warm/cold short prompts (35, 248), and standard prefill buckets (64..2048)
TOKENS=(1 2 3 4 35 64 128 248 256 512 1024 2048)

ARGS=(--min-gain "${MIN_GAIN}" --tuning-out "${OUT_PATH}")
for shape in "${SHAPES[@]}"; do
    for t in "${TOKENS[@]}"; do
        ARGS+=(--case "${t},${shape}")
    done
done

if [[ -f "${OUT_PATH}" ]]; then
    cp -a "${OUT_PATH}" "${OUT_PATH}.bak"
    echo "Backed up existing table to ${OUT_PATH}.bak"
fi

echo "Running tune_rocblas (${#SHAPES[@]} shapes x ${#TOKENS[@]} T buckets = $((${#SHAPES[@]} * ${#TOKENS[@]})) cases)..."
echo "  HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION}"
echo "  OUT_PATH=${OUT_PATH}"
exec "${TUNE_BIN}" "${ARGS[@]}"
