#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Hardware headroom model for uStrata on 4 GB RDNA2 (gfx1034 / RX 6400).

Calibrated from Round 1-3 measured per-layer timelines (STRATA_PREFILL_TIMING=1,
HOST_STRAGGLER, --pcie-frac sweep, slot-count sweep, and Port-5 IPC uplift).
Predicts PP (4k/8k) and TG (mixed-20) as a function of:
  - PCIe H2D DMA bandwidth (3.2 to 7.0 GB/s)
  - Effective CPU expert pool throughput (GB/s)
  - GPU expert cache slot count

Usage:
  python3 tools/headroom_model.py [--json]
"""
import argparse
import json
import math
from dataclasses import dataclass

# ── Fixed model constants (Qwen4-35B-A3B-GSQ-RCO-IQ2_S, 40 layers, 256 experts/layer) ──
N_LAYERS = 40
TOTAL_EXPERTS = 10240
BYTES_PER_EXPERT_GB = 9.39 * (1024**3) / TOTAL_EXPERTS / 1e9  # ~0.000984 GB (~984 KB decimal)
MTP_TOKS_PER_WINDOW = 1.76  # --spec 2 with ~76% MTP acceptance on mixed-20
UNIQUE_EXP_PER_LAYER_WIN = 15.2  # routed expert evaluations per layer in a --spec 2 verify window (2x8 with ~5% overlap)

# Per-layer baseline timelines calibrated from Round 3 HOST_STRAGGLER (mixed-20, 811 slots, pcie_frac=0.25):
#   mean_gpu_wait_ms = 0.758 ms, mean_cpu_pool_ms = 1.075 ms, CPU > GPU in 66.9% of layers
#   Total window time at 23.05 tok/s = 1.76 / 23.05 = 76.36 ms -> 1.909 ms/layer
#   Dense GPU + attention + GDN + router + head + MTP amortized per layer = ~0.68 ms/layer
T_DENSE_FIXED_MS = 0.700        # dense QSA/GDN/HC/router + lm_head + MTP drafter + PLE I/O amortized per layer
T_GPU_HIT_PER_EXP_MS = 0.012    # incremental GPU compute per resident hit expert
T_PCIE_OVERHEAD_MS = 0.250      # per-layer DMA launch/sync + eviction overhead
T_CPU_SYNC_OVERHEAD_MS = 0.245  # per-layer CPU pool wakeup + activation q8_K quantize
STRAGGLER_SIGMA_MS = 0.240      # per-layer routing variance smoothing E[max(A, B)]


def smooth_max(a: float, b: float, sigma: float = STRAGGLER_SIGMA_MS) -> float:
    """Approximate E[max(A, B)] for two correlated layer-level random times with std ~sigma."""
    diff = a - b
    return 0.5 * (a + b) + 0.5 * math.sqrt(diff * diff + sigma * sigma)


def predict_hit_rate(slots: int, pcie_frac: float = 0.25) -> float:
    """Empirical power-law Zipf hit-rate curve calibrated to mixed-20 & slot-count sweeps.

    Observed anchors (mixed-20 / 4k):
      213 slots -> ~0.270
      675 slots -> ~0.468
      777 slots -> ~0.4975
      811 slots -> ~0.5035
      844 slots -> ~0.511
    Also includes the observed slight hit-rate boost from higher pcie_frac (more online swaps):
      pcie_frac=0.15 -> 45.6%, 0.20 -> 47.4%, 0.25 -> 49.8%, 0.35 -> 52.6%
    """
    frac = max(1e-4, min(1.0, slots / TOTAL_EXPERTS))
    # Power-law CDF: hit_base(slots) = 0.96 * (slots / 10240)^0.254  (777 -> 0.4975, 213 -> 0.359 -> use shifted form)
    # Better 2-parameter Zipf fit matching 213->0.28, 675->0.468, 777->0.4975, 811->0.506:
    base = 0.5035 * ((slots / 811.0) ** 0.42)
    base = min(0.98, max(0.05, base))
    # Online swap-rate effect on hit rate (measured in Round 1 Phase 3 mixed-20 sweep)
    pcie_adj = 0.34 * (pcie_frac - 0.25)
    return min(0.98, max(0.05, base + pcie_adj))


@dataclass
class HWConfig:
    name: str
    pcie_gb_s: float = 3.192       # Measured pinned H2D DMA on PCIe 3.0 x4
    cpu_pool_gb_s: float = 8.07    # Post-Port-5 effective CPU pool (7.3 * 1.106 IPC)
    slots: int = 811               # VRAM expert cache slots at --vram-reserve-mib 128
    pcie_frac: float = 0.25        # Fraction of misses sent over PCIe
    gpu_tflops_scale: float = 1.0  # Relative GPU FP16 compute speed (1.0 = RX 6400)


def predict_tg(cfg: HWConfig) -> dict:
    hit = predict_hit_rate(cfg.slots, cfg.pcie_frac)
    miss = 1.0 - hit

    # Effective fraction of misses routed to PCIe vs CPU pool.
    # Observed in Round 1 mixed-20 sweep: at pcie_frac=0.25, pcie_pct=9.6% of total (19.1% of misses)
    # because small-miss layers round down; effective share ~ 0.78 * pcie_frac.
    eff_pcie_share = min(0.95, max(0.0, 0.88 * cfg.pcie_frac))
    n_hits = UNIQUE_EXP_PER_LAYER_WIN * hit
    n_pcie = UNIQUE_EXP_PER_LAYER_WIN * miss * eff_pcie_share
    n_cpu = UNIQUE_EXP_PER_LAYER_WIN * miss * (1.0 - eff_pcie_share)

    # Time for PCIe DMA + GPU miss compute path (ms/layer)
    t_pcie_dma_ms = (n_pcie * BYTES_PER_EXPERT_GB / cfg.pcie_gb_s) * 1000.0
    # When pcie_frac > 0.30, DMA contention + eviction sync adds non-linear overhead
    t_pcie_path_ms = T_PCIE_OVERHEAD_MS + t_pcie_dma_ms + (n_pcie * 0.140 / cfg.gpu_tflops_scale)

    # Time for CPU expert pool path (ms/layer)
    t_cpu_path_ms = T_CPU_SYNC_OVERHEAD_MS + (n_cpu * BYTES_PER_EXPERT_GB / cfg.cpu_pool_gb_s) * 1000.0

    # Fixed dense + GPU-hit compute per layer
    t_fixed_ms = (T_DENSE_FIXED_MS + n_hits * T_GPU_HIT_PER_EXP_MS) / cfg.gpu_tflops_scale

    # Overlapped layer time
    t_miss_overlap_ms = smooth_max(t_pcie_path_ms, t_cpu_path_ms)
    t_layer_ms = t_fixed_ms + t_miss_overlap_ms
    t_window_ms = N_LAYERS * t_layer_ms
    tg_tps = (MTP_TOKS_PER_WINDOW / t_window_ms) * 1000.0

    return {
        "tg_tps": round(tg_tps, 2),
        "hit_pct": round(hit * 100.0, 2),
        "t_layer_ms": round(t_layer_ms, 3),
        "t_pcie_ms": round(t_pcie_path_ms, 3),
        "t_cpu_ms": round(t_cpu_path_ms, 3),
        "bottleneck": "CPU" if t_cpu_path_ms > t_pcie_path_ms else "PCIe",
    }


def predict_pp(cfg: HWConfig, prompt_tokens: int = 4096) -> dict:
    """Predict layer-major prefill tok/s for 4k or 8k prompt.

    Calibrated from Round 2 Phase 2 STRATA_PREFILL_TIMING=1:
      4096 LM: GPU compute = 13,000 ms, PCIe streamed = 8.35 GB, wait_copy = 153 ms -> 311.4 tok/s
      8192 LM: GPU compute = 23,867 ms, PCIe streamed = 8.58 GB, wait_copy = 148 ms -> 343.7 tok/s
    """
    if prompt_tokens <= 4096:
        t_gpu_ms = 13000.0 / cfg.gpu_tflops_scale
        gb_stream = 8.35 * (1.0 - 0.5 * (cfg.slots / TOTAL_EXPERTS))
        base_exposed_ms = 153.0
    else:
        t_gpu_ms = 23867.0 / cfg.gpu_tflops_scale
        gb_stream = 8.58 * (1.0 - 0.5 * (cfg.slots / TOTAL_EXPERTS))
        base_exposed_ms = 148.0

    t_dma_ms = (gb_stream / cfg.pcie_gb_s) * 1000.0
    # Exposed copy tail scales inversely with PCIe bandwidth
    t_exposed_ms = base_exposed_ms * (3.192 / cfg.pcie_gb_s)
    t_total_ms = max(t_gpu_ms + t_exposed_ms, t_dma_ms + 800.0)
    pp_tps = prompt_tokens / (t_total_ms / 1000.0)
    return {
        "pp_tps": round(pp_tps, 1),
        "t_total_ms": round(t_total_ms, 1),
        "t_dma_ms": round(t_dma_ms, 1),
        "bottleneck": "GPU-compute" if t_gpu_ms >= t_dma_ms else "PCIe-DMA",
    }


def best_pcie_frac(cfg: HWConfig) -> tuple[float, dict]:
    best_f, best_r = 0.25, None
    for step in range(5, 85, 5):
        f = step / 100.0
        c = HWConfig(cfg.name, cfg.pcie_gb_s, cfg.cpu_pool_gb_s, cfg.slots, f, cfg.gpu_tflops_scale)
        r = predict_tg(c)
        if best_r is None or r["tg_tps"] > best_r["tg_tps"]:
            best_f, best_r = f, r
    return best_f, best_r


def validate() -> list[dict]:
    """Validate model against Round 1-3 measured data points."""
    # Pre-Port-5 CPU pool = 7.30 GB/s; Post-Port-5 (+10.6% IPC) = 8.07 GB/s
    cases = [
        ("R1 mixed-20 pcie_frac=0.15 (786 slots, pre-P5)",  HWConfig("", 3.192, 7.30, 786, 0.15), 21.50),
        ("R1 mixed-20 pcie_frac=0.20 (786 slots, pre-P5)",  HWConfig("", 3.192, 7.30, 786, 0.20), 21.70),
        ("R1 mixed-20 pcie_frac=0.25 (786 slots, pre-P5)",  HWConfig("", 3.192, 7.30, 786, 0.25), 22.40),
        ("R1 mixed-20 pcie_frac=0.35 (786 slots, pre-P5)",  HWConfig("", 3.192, 7.30, 786, 0.35), 21.50),
        ("R1 mixed-20 pcie_frac=0.45 (786 slots, pre-P5)",  HWConfig("", 3.192, 7.30, 786, 0.45), 19.70),
        ("R3 res=160 (777 slots, pre-P5)",                  HWConfig("", 3.192, 7.30, 777, 0.25), 22.45),
        ("R3 res=128 (811 slots, pre-P5)",                  HWConfig("", 3.192, 7.30, 811, 0.25), 22.70),
        ("R3 Port-5 (777 slots, post-P5)",                  HWConfig("", 3.192, 8.07, 777, 0.25), 22.85),
        ("R4 main (811 slots, post-P5)",                    HWConfig("", 3.192, 8.07, 811, 0.25), 23.05),
    ]
    rows = []
    for label, cfg, meas in cases:
        pred = predict_tg(cfg)["tg_tps"]
        err_pct = 100.0 * (pred - meas) / meas
        rows.append({"case": label, "measured_tg": meas, "predicted_tg": pred, "error_pct": round(err_pct, 2)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    val = validate()
    mape = sum(abs(r["error_pct"]) for r in val) / len(val)
    max_err = max(abs(r["error_pct"]) for r in val)

    base = HWConfig("Baseline (ratatoskr: PCIe 3.0 x4, i7-4790, 811 slots)", 3.192, 8.07, 811, 0.25)
    base_tg = predict_tg(base)["tg_tps"]

    scenarios = [
        base,
        HWConfig("+50 VRAM slots (861 slots)", 3.192, 8.07, 861, 0.25),
        HWConfig("+200 VRAM slots (1,011 slots)", 3.192, 8.07, 1011, 0.25),
        HWConfig("PCIe 4.0 x4 host (6.4 GB/s, retuned pcie-frac)", 6.40, 8.07, 811, 0.25),
        HWConfig("PCIe 4.0 x4 peak (7.0 GB/s, retuned pcie-frac)", 7.00, 8.07, 811, 0.25),
        HWConfig("Faster CPU/DDR (+50% pool: 12.1 GB/s)", 3.192, 12.10, 811, 0.25),
        HWConfig("Modern CPU/DDR5 (+100% pool: 16.1 GB/s)", 3.192, 16.14, 811, 0.25),
        HWConfig("Gen4 x4 (6.4 GB/s) + Modern CPU (16.1 GB/s)", 6.40, 16.14, 811, 0.25),
        HWConfig("Gen4 x4 (7.0 GB/s) + Modern CPU + 1,011 slots", 7.00, 16.14, 1011, 0.25),
    ]

    proj = []
    for sc in scenarios:
        opt_f, tg_r = best_pcie_frac(sc)
        pp4 = predict_pp(sc, 4096)
        pp8 = predict_pp(sc, 8192)
        proj.append({
            "scenario": sc.name,
            "pcie_gb_s": sc.pcie_gb_s,
            "cpu_gb_s": sc.cpu_pool_gb_s,
            "slots": sc.slots,
            "opt_pcie_frac": opt_f,
            "tg_tps": tg_r["tg_tps"],
            "tg_gain_pct": round(100.0 * (tg_r["tg_tps"] - base_tg) / base_tg, 1),
            "pp4k_tps": pp4["pp_tps"],
            "pp8k_tps": pp8["pp_tps"],
            "decode_bottleneck": tg_r["bottleneck"],
            "prefill_bottleneck": pp4["bottleneck"],
        })

    if args.json:
        print(json.dumps({"validation": val, "mape_pct": round(mape, 2), "max_err_pct": round(max_err, 2), "projections": proj}, indent=2))
        return

    print("=== Validation against Round 1-4 Measured mixed-20 TG ===")
    print(f"{'Case':<50} {'Meas':>7} {'Pred':>7} {'Err%':>7}")
    for r in val:
        print(f"{r['case']:<50} {r['measured_tg']:>7.2f} {r['predicted_tg']:>7.2f} {r['error_pct']:>+6.2f}%")
    print(f"MAPE: {mape:.2f}% | Max Abs Error: {max_err:.2f}%\n")

    print("=== Counterfactual Hardware Projections (retuned --pcie-frac) ===")
    print(f"{'Scenario':<48} {'frac':>5} {'TG':>6} {'dTG':>7} {'4kPP':>6} {'8kPP':>6} {'DecBN':>6}")
    for p in proj:
        print(f"{p['scenario']:<48} {p['opt_pcie_frac']:>5.2f} {p['tg_tps']:>6.2f} {p['tg_gain_pct']:>+6.1f}% {p['pp4k_tps']:>6.1f} {p['pp8k_tps']:>6.1f} {p['decode_bottleneck']:>6}")



    print("\n=== Model Limits ===")
    print("  1. Assumes single-request (batch=1) decode with --spec 2 (~76% MTP acceptance).")
    print("  2. Hit-rate curve is an empirical Zipf fit over 213..844 slots; extrapolating >1,500 slots is approximate.")
    print("  3. Ignores KV-cache paging overhead above --kv-resident (20,480 tokens) and PLE SSD I/O stalls.")
    print("  4. Prefill assumes layer-major super-chunking (>=3072 tokens); short prompts (<3072) use chunked prefill.")

if __name__ == "__main__":
    main()
