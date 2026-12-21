#!/usr/bin/env python3
"""
Deterministic, routing-entropy-controlled benchmark for ministrata1034 (gfx90c & gfx1034).

Eliminates the two main sources of MoE benchmark noise:
  1. First-request cold-start distortion (runs a throwaway warm-up request first so
     lazy graph capture is warmed; per-request swaps still count).
  2. Prompt routing entropy drift (uses frozen, SHA-256-pinned prompts across three
     explicit routing regimes instead of mutable workspace files):
       - R0 (minimal-entropy repeat): isolates dense GEMM / GDN / attention throughput
       - R1 (realistic prose, ~250 / ~8,192 tok): realistic mixed routing
       - R2 (high-entropy saturation, ~8,192 tok): diverse multi-domain text that pins
         every chunk near 256/256 experts/layer (zero routing variance)

Usage:
  python3 terminal/tools/bench_deterministic.py --url http://192.168.1.101:8080 --label gfx1034
  python3 terminal/tools/bench_deterministic.py --url http://127.0.0.1:8080 --label gfx90c --json out.json
"""
import argparse
import hashlib
import json
import math
import sys
import time
import urllib.request

# Frozen, deterministic corpus blocks (never read from mutable workspace files).
WARMUP_PROMPT = "Reply with the single word OK."

WARM_SHORT_PROMPT = (
    "Explain in three concise bullet points how wavefront DPP quad_perm reductions "
    "avoid LDS bank conflicts on AMD GPUs."
)

# R0: Minimal-entropy repeated clause (isolates dense GEMM + GDN + QSA from expert variance)
R0_UNIT = "The quick brown fox jumps over the lazy dog near the quiet river bank. "

# R1: Realistic technical prose (moderate, realistic MoE routing entropy)
R1_PARAGRAPHS = [
    "In modern GPU architectures, memory bandwidth is often the primary bottleneck for autoregressive language model decoding. Each generated token requires streaming active weights from high-bandwidth memory or host RAM across PCIe while performing relatively few floating-point operations per byte.",
    "Mixture-of-Experts models decouple total parameter count from per-token compute by routing each token to a small subset of specialized feed-forward networks. During single-token decode, only a handful of experts are active per layer, keeping compute low while challenging cache residency.",
    "During long-prompt prefill, batching hundreds or thousands of tokens transforms the workload from memory-bound matrix-vector products into compute-bound matrix-matrix multiplications. When batch size is large enough, nearly every expert receives tokens, saturating both compute and streaming pipelines.",
    "Virtual memory management and elastic KV caching allow inference engines to reserve large virtual address ranges for long contexts while committing physical pages only as the sequence grows, preserving scarce GPU memory for hot expert weights.",
    "Speculative decoding with multi-token prediction heads amortizes weight transfers across multiple candidate tokens per verification step. When draft acceptance rates exceed seventy percent, effective decode throughput scales substantially even over narrow PCIe links.",
    "Wavefront-level primitives such as data-parallel primitives and lane permutations reduce intra-wave reduction latency by exchanging register values directly inside the ALU pipeline without round-tripping through local data share memory.",
]

# R2: High-entropy multi-domain blocks (code, math, SQL, JSON, prose, tables) to saturate ~256/256 experts/layer
R2_BLOCKS = [
    "```python\ndef lru_cache_get(nodes: dict[int, list], key: int, head: list) -> int:\n    if key not in nodes: return -1\n    node = nodes[key]; prev_n, next_n = node[2], node[3]\n    prev_n[3], next_n[2] = next_n, prev_n\n    node[2], node[3] = head, head[3]; head[3][2] = node; head[3] = node\n    return node[1]\n```",
    "SELECT region, COUNT(*) AS orders, SUM(amount_cents) / 100.0 AS revenue_usd, PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms FROM billing.invoices WHERE created_at >= '2026-01-01' GROUP BY region HAVING COUNT(*) > 50 ORDER BY revenue_usd DESC;",
    "Theorem (Cauchy-Schwarz in L2): For measurable functions f, g in L2(Omega, mu), |integral f(x)g(x) dmu|^2 <= (integral |f(x)|^2 dmu)(integral |g(x)|^2 dmu). Equality holds iff f and g are linearly dependent almost everywhere.",
    '{"telemetry":{"node":"rx6400-win11","pcie":"gen3x4","vram_mib":4080,"wddm_cap_mib":3444,"kv_cells":20480,"quant":"IQ2_S","mtp_k":2,"accept_rate":0.824,"temp_c":64.5}}',
    "| Layer | Kind | HeadDim | KV_Heads | ActiveExperts | QuantGateUp | QuantDown | Footprint_MB |\n|---|---|---|---|---|---|---|---|\n| 0..23 | GDN/QSA | 128 | 2 | 8/256 | IQ2_XXS | IQ2_XS | 5540 |\n| 24..31 | GDN/QSA | 128 | 2 | 8/256 | IQ2_XS | IQ2_S | 1920 |\n| 32..39 | GDN/QSA | 128 | 2 | 8/256 | IQ2_S | IQ3_XXS | 1930 |",
    "Clinical pharmacology note: Hepatic cytochrome P450 3A4 mediates oxidative metabolism of midazolam, cyclosporine, and statins; co-administration with strong inhibitors (ketoconazole, clarithromycin) elevates plasma AUC by 4- to 12-fold.",
    "Recipe: Toast 12g coriander seeds, 8g cumin, 4g black peppercorns, and 3 green cardamom pods in a dry cast-iron skillet at 160C for 90 seconds until aromatic, then grind finely and bloom in 30ml clarified butter with minced shallots and ginger.",
    "Constitutional law analysis: Under strict scrutiny, a statutory classification burdening a fundamental right survives judicial review only if the government demonstrates a compelling state interest and narrow tailoring via the least restrictive means.",
]


def build_prompt(blocks: list[str], target_chars: int, suffix: str) -> str:
    out, i = [], 0
    total = 0
    while total < target_chars:
        piece = f"[{i:04d}] " + blocks[i % len(blocks)] + "\n"
        out.append(piece)
        total += len(piece)
        i += 1
    return "".join(out) + "\n" + suffix


def make_suite() -> list[tuple[str, str, int]]:
    return [
        ("warm-short-35", WARM_SHORT_PROMPT, 128),
        ("R1-prose-256", build_prompt(R1_PARAGRAPHS, 950, "Summarize the key hardware trade-off in two sentences."), 128),
        ("R0-repeat-8k", build_prompt([R0_UNIT * 4], 34000, "State how many sentences appear above in one short line."), 64),
        ("R1-prose-8k", build_prompt(R1_PARAGRAPHS, 34000, "List the three main inference bottlenecks described above."), 128),
        ("R2-sat-8k", build_prompt(R2_BLOCKS, 31000, "Identify the five distinct domains covered in the text above."), 128),
    ]


def post_chat(url: str, model: str, content: str, max_tokens: int, timeout: int = 600) -> dict:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
    }).encode()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read())
    resp["_wall_s"] = time.monotonic() - t0
    return resp


def validate(resp, audit=False):
    tm = resp["timings"]
    for key in ("prompt_n", "predicted_n", "prompt_per_second", "predicted_per_second"):
        value = tm.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid {key}: {value!r}")
    if resp["choices"][0]["finish_reason"] not in ("stop", "length"):
        raise ValueError("abnormal finish")
    if tm.get("bad_logits", 0) != 0:
        raise ValueError("non-finite raw logits")
    checked = (tm.get("target_rows", 0) > 0 and tm.get("draft_rows", 0) > 0
               and tm.get("bad_logits") == 0)
    if audit and (not checked or not tm.get("token_sha256")):
        raise ValueError("need STRATA_AUDIT_LOGITS=1 on a single-slot HIP server with MTP and token hashes")
    return True if checked else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic routing-entropy-controlled benchmark")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Server base URL")
    ap.add_argument("--model", default="qwen4", help="Model name")
    ap.add_argument("--label", default="run", help="Run label")
    ap.add_argument("--json", dest="json_out", default="", help="Optional JSON output path")
    ap.add_argument("--only", help="Comma-separated subset of case names (default: all)")
    ap.add_argument("--require-audit", action="store_true", help="Require raw target + MTP checks and generated ID hash")
    ap.add_argument("--require-zero-reads", action="store_true", help="Require Linux STRATA_BENCH_IO=1 and zero measured storage reads")
    args = ap.parse_args()
    suite = make_suite()
    if args.only is not None:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        suite = [c for c in suite if c[0] in wanted]
        if not suite or wanted != {c[0] for c in suite}:
            ap.error("unknown or empty --only selection")

    # Check server health
    with urllib.request.urlopen(f"{args.url.rstrip('/')}/v1/models", timeout=5) as r:
        if r.status != 200:
            print(f"Server unhealthy: HTTP {r.status}", file=sys.stderr)
            return 1

    # 1. Warm-up discard (pays lazy graph capture, rocBLAS init, and --prefill-head-alias restore)
    print(f"[{args.label}] Warm-up discard...", flush=True)
    validate(post_chat(args.url, args.model, WARMUP_PROMPT, max_tokens=8), args.require_audit)

    results = []
    print(f"\n| Case | SHA256[:8] | Prompt Tok | PP (tok/s) | Gen Tok | Dec (tok/s) | Wall (s) | Finite |", flush=True)
    print("|---|---|---:|---:|---:|---:|---:|---|", flush=True)
    for name, prompt, max_tok in suite:
        h = hashlib.sha256(prompt.encode()).hexdigest()[:8]
        resp = post_chat(args.url, args.model, prompt, max_tokens=max_tok)
        tm = resp.get("timings", {})
        finite_ok = validate(resp, args.require_audit)
        if args.require_zero_reads and tm.get("storage_read_bytes") != 0:
            raise SystemExit(f"{name}: storage reads nonzero or unmeasured: {tm.get('storage_read_bytes')}")
        blobs, issue = tm.get("experts_streamed"), tm.get("experts_host_us")
        row = {
            "label": args.label,
            "case": name,
            "sha256_8": h,
            "prompt_n": tm.get("prompt_n", 0),
            "pp_tps": round(tm.get("prompt_per_second", 0.0), 2),
            "pred_n": tm.get("predicted_n", 0),
            "dec_tps": round(tm.get("predicted_per_second", 0.0), 2),
            "wall_s": round(resp["_wall_s"], 2),
            "finite_ok": finite_ok,
            "finish": resp["choices"][0]["finish_reason"],
            "host_us_per_blob": issue / blobs if blobs and issue is not None else None,
            **{k: tm.get(k) for k in ("token_sha256", "cache_n", "draft_n", "draft_n_accepted", "file_blobs",
                                      "experts_streamed", "experts_host_us", "target_rows", "draft_rows", "bad_logits", "storage_read_bytes")},
        }
        results.append(row)
        print(
            f"| `{name}` | `{h}` | {row['prompt_n']} | **{row['pp_tps']:.2f}** | "
            f"{row['pred_n']} | **{row['dec_tps']:.2f}** | {row['wall_s']:.1f} | {row['finite_ok']} |",
            flush=True,
        )

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nWrote {len(results)} results to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
