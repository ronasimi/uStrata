# `μStrata` (`uStrata`) Release Notes — Rounds 1–6 Summary (Draft)

## Headline Verified Performance (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S`, 128k, `--kv int8`, RX 6400 4 GB)

| Workload (`--prompt-cache 0`, `--prefill-mode auto`, `--vram-reserve-mib 128`, `--pcie-frac 0.25`) | Prefill (tok/s) | Decode (tok/s) | TTFT | Hit Rate / MTP |
|---|---:|---:|---:|---:|
| **`mixed-20` (7-run median, `--kv int8`)** | — | **`22.70`** *(spread `3.74%`, σ `1.47%`; `23.05` on `q4_0`)* | — | `46.95%` / `80.28%` |
| `short_128` (3-run median) | `112.7` | `28.4` | `1.18 s` | `66.7%` / `90.91%` |
| `R0_4k` (3-run median) | **`333.6`** | **`29.7`** | `12.33 s` | `61.3%` / `92.86%` |
| `R1_4k` (3-run median) | **`320.1`** | `23.2` | `12.85 s` | `44.8%` / `84.21%` |
| `R2_4k` (3-run median) | **`312.9`** | `27.2` | `13.15 s` | `48.8%` / `95.24%` |
| `R1_8192` (3-run median) | **`346.5`** | `26.3` | `23.70 s` | `51.5%` / `95.24%` |
| `R1_16384` (3-run median) | **`342.1`** | `27.6` | `47.96 s` | `50.6%` / `95.24%` |

- **Uplift vs. initial Linux baseline (`168.6` 4k PP / `18.0–19.3` TG):** **`+90%` to `+105%` prefill** (`168.6 -> 320–347 tok/s`), **`+19%` to `+28%` mixed-chat decode**, **`0` `dmesg` GPU faults**, `37.3 MiB` free VRAM (`4,042.7 / 4,080 MiB`), and `1,227 MiB` (`1.20 GiB`) TTM pinned-RAM headroom (`11,061 MiB` = `10.80 GiB` vs `12,288 MiB`).

## Quality Gate Results (`terminal/eval/run_eval.py`)
- **Teacher-forced NLL & top-1 parity vs pre-optimization `5c1bae1`:** `0.0000%` NLL delta, `100.0%` top-1 agreement across English, Python/C++, and Multilingual (`0` NaN/Inf).
- **Layer-major (`auto`) vs `chunked`:** Bit-identical short NLL (`2.027139`), `100%` top-1 on 3.2k LM prefill, `100%` NIAH (`4k / 8k / 16k / 32k`), `70%` vs `65%` tool-call JSON validity, `--vision` PASS (`0.0 MiB` VRAM delta).
- **Stability:** 4-hour soak + concurrency (2 & 4 simultaneous requests) + mid-prefill/mid-decode cancellation + 16k/32k LM + model-switch stress matrix: `0` GPU faults, `0` memory leaks, `-0.39%` TG drift.

## Known Limits
- **Single-host measurements:** All Round 1–6 numbers were collected on one headless Linux host (`ratatoskr`: i7-4790 Haswell 4C/8T, 16 GB DDR3, RX 6400 `gfx1034`, PCIe 3.0 ×4, ROCm 10.2 / rocBLAS 5.8.0).
- **Hardware-specific optimizations:** The Round 3 Port-5 AVX2 rebalancing (`4116b49`) specifically targets Intel Haswell's single-port shuffle bottleneck and should be re-evaluated on newer x86 microarchitectures (Zen 4/5, Golden Cove+).
- **16 GB RAM floor:** 128k `--kv int8` requires `11,061 MiB` (`10.80 GiB`) of pinned KFD RAM (`amdgpu.gttsize=12288 ttm.pages_limit=3145728` and `RLIMIT_MEMLOCK=unlimited`). Systems with `<16 GB` RAM must reduce `--max-context` or use `--kv q4_0` / `--mmap-experts`.
- **Single-request decode ceiling:** At batch=1 on this hardware, decode is CPU-straggler-bound in `66.9%` of layers (`97.01%` 4-core parallel efficiency) and prefill is `99.4%` GPU compute-bound under the RX 6400's 43 W VBIOS cap.
