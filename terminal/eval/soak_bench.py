#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Reusable mixed-traffic soak test for uStrata (Phase 2.3).
Tracks RSS, pinned bytes (VmLck), VRAM free, expert-cache hit rate, TG drift, and dmesg faults.
"""
import argparse, json, re, statistics, subprocess, sys, threading, time
from pathlib import Path
from urllib import request as urlreq

MIXED_20 = [
    "Write a Python function to merge two sorted linked lists in-place and explain its space complexity.",
    "Explain the difference between PCIe 3.0 x4 and PCIe 4.0 x4 bandwidth and latency for small DMA transfers.",
    "Write a PostgreSQL query to find the top 3 customers by total spend in each region for 2026.",
    "Solve step by step: If 3x + 7 = 22 and y = x^2 - 4x + 1, what is the value of y?",
    "Summarize the causes of the 1973 oil crisis in four bullet points.",
    "Debug this C++ snippet: std::vector<int> v = {1,2,3}; for (auto it = v.begin(); it != v.end(); ++it) if (*it == 2) v.erase(it);",
    "Translate to French and Spanish: The server will undergo scheduled maintenance tonight at midnight.",
    "Give a concise bash one-liner to find the 10 largest files under /var/log without crossing filesystem boundaries.",
    "Explain how RoPE (Rotary Position Embeddings) encodes relative token distances in transformer attention.",
    "Write a valid JSON schema for a user profile with id (integer), email (string), and roles (non-empty array of strings).",
    "Compare B-trees and LSM-trees for write-heavy time-series workloads.",
    "Provide a simple recipe for roasted garlic hummus with exact ingredient measurements.",
    "What is the difference between TCP_NODELAY and TCP_CORK in Linux sockets?",
    "Explain the biochemical role of ATP synthase in mitochondrial oxidative phosphorylation.",
    "Write a Rust function that safely parses a comma-separated list of i64 values and returns Result<Vec<i64>, String>.",
    "Draft a polite 3-sentence email declining a meeting invite due to a scheduling conflict and proposing two alternatives.",
    "Explain why speculative decoding can regress throughput on MoE models when the verify window is too wide.",
    "Convert the IPv4 CIDR 192.168.42.0/26 to subnet mask, network address, broadcast address, and usable host count.",
    "Compare Arch Linux pacman with Debian apt in terms of rolling release tradeoffs and package management.",
    "State the Cauchy-Schwarz inequality and give a short proof for real Euclidean vectors.",
]

GPU_DIR = Path("/sys/class/drm/card1/device")

def read_vram():
    used = int((GPU_DIR / "mem_info_vram_used").read_text().strip()) / 1048576.0
    tot = int((GPU_DIR / "mem_info_vram_total").read_text().strip()) / 1048576.0
    return round(used, 1), round(tot - used, 1)

def read_proc_mem(pid: int):
    rss_kb, lck_kb = 0, 0
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"): rss_kb = int(line.split()[1])
            elif line.startswith("VmLck:"): lck_kb = int(line.split()[1])
    except Exception:
        pass
    return round(rss_kb / 1024.0, 1), round(lck_kb / 1024.0, 1)

def count_dmesg_faults():
    try:
        out = subprocess.check_output(
            ["sudo", "dmesg", "-T"], text=True, stderr=subprocess.DEVNULL, timeout=10
        )
        return sum(1 for l in out.splitlines() if re.search(r"amdgpu.*(fault|hang|reset|oom|evict)|kfd.*(fault|hang|reset|oom|evict)", l, re.I))
    except Exception:
        return -1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-s", type=int, default=7200)
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--config", default="strata-qwen4-linux-optimal.json")
    ap.add_argument("--out-dir", default="/home/ron/ustrata-logs/r4-phase2/soak_2h")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    srv_log = out_dir / "server.log"
    jsonl_p = out_dir / "samples.jsonl"
    summary_p = out_dir / "summary.json"

    repo_term = Path("/home/ron/repos/ministrata1034/terminal")
    log_fp = open(srv_log, "w")
    srv = subprocess.Popen(
        [str(repo_term / ".venv/bin/python"), "serve/server.py",
         "--engine", "strata", "--config", args.config,
         "--port", str(args.port), "--host", "127.0.0.1"],
        cwd=str(repo_term), stdout=log_fp, stderr=subprocess.STDOUT,
    )

    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 180:
            try:
                with urlreq.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as r:
                    if r.status == 200: break
            except Exception:
                time.sleep(1.0)
        else:
            raise TimeoutError("server.py did not become healthy")
        time.sleep(1.0)

        def get_strata_pid():
            p = subprocess.run(["pgrep", "-P", str(srv.pid), "strata"], capture_output=True, text=True)
            pids = [int(x) for x in p.stdout.split() if x.isdigit()]
            return pids[0] if pids else srv.pid

        spid = get_strata_pid()
        faults_start = count_dmesg_faults()
        soak_start = time.monotonic()
        samples = []
        errors = 0
        req_idx = 0
        log_pos = 0

        def read_latest_stats():
            nonlocal log_pos
            try:
                with open(srv_log, "r", errors="replace") as f:
                    f.seek(log_pos)
                    chunk = f.read()
                    log_pos = f.tell()
            except Exception:
                return None, None
            hits = re.findall(r"decode expert cache hit rate:\s*([\d.]+)%", chunk)
            tgs = re.findall(r"generated in \d+ ms \(([\d.]+) tok/s\)", chunk)
            return (float(hits[-1]) if hits else None), (float(tgs[-1]) if tgs else None)

        with open(jsonl_p, "w") as jf:
            while time.monotonic() - soak_start < args.duration_s:
                prompt = MIXED_20[req_idx % len(MIXED_20)]
                body = json.dumps({
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "stream": False,
                }).encode()
                req = urlreq.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
                rt0 = time.monotonic()
                try:
                    with urlreq.urlopen(req, timeout=120) as resp:
                        data = json.loads(resp.read().decode())
                        wall_s = round(time.monotonic() - rt0, 3)
                        comp_toks = data.get("usage", {}).get("completion_tokens", 0)
                except Exception as e:
                    errors += 1
                    wall_s = round(time.monotonic() - rt0, 3)
                    comp_toks = 0
                elapsed = round(time.monotonic() - soak_start, 1)
                hit_pct, eng_tg = read_latest_stats()
                vused, vfree = read_vram()
                rss, vmlck = read_proc_mem(spid)
                rec = {
                    "elapsed_s": elapsed, "req_idx": req_idx, "wall_s": wall_s,
                    "comp_toks": comp_toks, "eng_tg_tps": eng_tg, "hit_pct": hit_pct,
                    "rss_mib": rss, "vmlck_mib": vmlck, "vram_used_mib": vused, "vram_free_mib": vfree,
                }
                samples.append(rec)
                jf.write(json.dumps(rec) + "\n")
                jf.flush()
                req_idx += 1
                if req_idx % 50 == 0:
                    print(f"[soak {elapsed:.0f}s/{args.duration_s}s] req={req_idx} tg={eng_tg} hit={hit_pct}% rss={rss}MiB vfree={vfree}MiB errs={errors}", flush=True)

        faults_end = count_dmesg_faults()
        n = len(samples)
        q1 = samples[: max(1, n // 4)]
        q4 = samples[-max(1, n // 4):]
        def med(xs):
            vals = [x for x in xs if x is not None]
            return round(statistics.median(vals), 2) if vals else None
        summary = {
            "duration_s": round(time.monotonic() - soak_start, 1),
            "total_requests": n,
            "errors": errors,
            "dmesg_fault_delta": (faults_end - faults_start) if (faults_start >= 0 and faults_end >= 0) else -1,
            "first_quarter": {
                "med_tg_tps": med([r["eng_tg_tps"] for r in q1]),
                "med_hit_pct": med([r["hit_pct"] for r in q1]),
                "med_rss_mib": med([r["rss_mib"] for r in q1]),
                "med_vram_free_mib": med([r["vram_free_mib"] for r in q1]),
            },
            "last_quarter": {
                "med_tg_tps": med([r["eng_tg_tps"] for r in q4]),
                "med_hit_pct": med([r["hit_pct"] for r in q4]),
                "med_rss_mib": med([r["rss_mib"] for r in q4]),
                "med_vram_free_mib": med([r["vram_free_mib"] for r in q4]),
            },
            "rss_drift_mib": round((med([r["rss_mib"] for r in q4]) or 0) - (med([r["rss_mib"] for r in q1]) or 0), 1),
            "tg_drift_pct": round(100.0 * ((med([r["eng_tg_tps"] for r in q4]) or 1) - (med([r["eng_tg_tps"] for r in q1]) or 1)) / max(0.1, (med([r["eng_tg_tps"] for r in q1]) or 1)), 2),
        }
        summary_p.write_text(json.dumps(summary, indent=2))
        print("=== SOAK_2H_COMPLETE ===")
        print(json.dumps(summary, indent=2))
    finally:
        srv.terminate()
        try: srv.wait(timeout=20)
        except Exception: srv.kill()
        log_fp.close()

if __name__ == "__main__":
    main()
