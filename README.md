# μStrata

Fast, local Mixture-of-Experts (MoE) LLM serving tuned for **4 GB RDNA2 GPUs** (`gfx1034`: AMD Radeon RX 6400, RX 6500M, RX 6500 XT) with **16 GB system RAM**.

Built on [PolyStrata / Strata](docs/POLYSTRATA-README.md) with `gfx1034`-specific HIP kernels, automatic `rocBLAS` GEMM tuning, 100% pinned PCIe DMA expert streaming, on-demand multi-model switching, and zero-VRAM CPU vision.

- **OpenAI & Anthropic API compatible** (`/v1/chat/completions`, `/v1/messages`, tool calls, streaming, thinking budgets, images)
- **Up to `381.6 tok/s` prefill (4k, `v0.13.1` QSA prompt attention + FP16-out prefill) / `346.5 tok/s` (8k LM) & `22.70–22.95 tok/s` (`--kv int8` default; 7-run noise floor `±1.47%` stdev / `3.74%` spread) / `23.05 tok/s` (`--kv q4_0`) mixed-chat decode** (`23.2–29.7 tok/s` `int8` / `26.7–30.5 tok/s` `q4_0` on R0/R1/R2 4k) on **Qwen4-35B-A3B** (128k context, `IQ2_S`) on a **4 GB RX 6400** over PCIe 3.0 ×4
- **Up to ~5.9× faster prefill and ~2.6× faster decode** than historical local `llama.cpp` baselines *(caveats below: different quant, no MTP, unspecified flags)*
- **Linux (`/dev/kfd`) & Windows (`WDDM`) installers** with automatic `rocBLAS` tuning during install

---

## Quick Start

### Linux (Recommended — `/dev/kfd`, full 4 GB VRAM & 12 CUs)

**Prerequisites:** Linux with ROCm (HIP + rocBLAS), Python 3.10+ (`venv`), `curl`, `cmake` + `ninja`, user in `render` and `video` groups, 16 GB RAM.

```bash
git clone https://github.com/ronasimi/uStrata.git && cd uStrata
./install.sh --models qwen4 --with-vision   # or ./install.sh for all models (~54 GB)
```

`install.sh` is resumable and idempotent. During install it automatically:
1. Creates `terminal/.venv` and builds `strata`, `strata-poly`, `tune_rocblas` (and `strata-vision` with `--with-vision`).
2. Detects your exact GPU architecture and `rocBLAS` build, then runs `auto_tune_rocblas.py` to generate a matching `<arch>-rocblas-<ver>.txt` table (including Qwen4 `n_embd=2048` shapes). Use `--skip-tune` to opt out or `--force-tune` to regenerate.
3. Downloads and verifies models, packs dense weights + MTP drafter, updates config paths, and links `ministrata` into `~/.local/bin`.

Start serving:
```bash
ministrata qwen4                            # OpenAI API on http://0.0.0.0:8080/v1
```

### Arch Linux (`PKGBUILD`)

An Arch Linux package definition is provided in [`packaging/arch/PKGBUILD`](packaging/arch/PKGBUILD) (with `.SRCINFO`). It builds `ustrata`, `ustrata-poly`, `ustrata-tune-rocblas`, and `ustrata-vision` against system ROCm (`hip-runtime-amd`, `rocblas`, `cmake`, `ninja`, `stb`):

```bash
cd packaging/arch
makepkg -si                                 # set GPU_ARCH=gfx1034 (default) or override for another target
```

This installs binaries to `/usr/bin/ustrata*` (including the `ustrata-serve` launcher), the Python server under `/usr/lib/ustrata/serve/`, rocBLAS tuning tables and example configs under `/usr/share/ustrata/`, and a localhost-bound systemd user unit template at `/usr/lib/systemd/user/ustrata.service` (`LimitMEMLOCK=infinity`, `--host 127.0.0.1`). On first run (or after a `rocblas` upgrade), `ustrata-serve` automatically checks for a matching `<arch>-rocblas-<ver>.txt` table in `/usr/share/ustrata/hip/` or `~/.cache/ustrata/hip/`, runs `auto_tune_rocblas.py` into `~/.cache/ustrata/hip/` if needed, and exports `STRATA_ROCBLAS_TUNING` (set `USTRATA_SKIP_TUNE=1` to opt out).

### Windows (10/11 — AMD ROCm / HIP SDK)

**Prerequisites:** Windows 10/11, AMD ROCm / HIP SDK (`ROCM_PATH` or `HIP_PATH` set), Python 3.10+, `curl.exe`.

```powershell
git clone https://github.com/ronasimi/uStrata.git
cd uStrata
.\install.ps1 -Models qwen4                 # builds strata.exe + tune_rocblas.exe, auto-tunes rocBLAS, packs Qwen4
```

Start serving:
```powershell
cd terminal
.\.venv\Scripts\python.exe serve\server.py --engine strata --config strata-qwen4-win.json --port 8080 --host 0.0.0.0
```

---

## Supported Models

One model is resident on the 4 GB GPU at a time. With `"switch_on_request": true`, `serve/server.py` automatically unloads the current model and loads any other configured model on demand (~35–39 s swap).

| Profile | Model | Quant | Context | Vision | Prefill (tok/s) | Decode (tok/s) |
|:--|:--|:--:|--:|:--:|--:|--:|
| `qwen4-swift-pi` *(default, RX 6400)* | Swift-Qwen4 35B-A3B · Pi · MTP3 · `STRATA_HEAD_Q4=1` + `STRATA_Q4_CPU_IQ8=1` (`617` VRAM exp) | Q2_K_XL | 128k | On-demand CPU | **330.8** *(4.9k HTTP)* / **381.6** *(4k LM)* | **23.9–24.7** *(4.9k HTTP)* / **22.7–29.7** *(mixed-20 / R0–R2)* |
| `qwen4-swift-omni` | Swift-Qwen4 35B-A3B · **4-LoRA Stack** (`unc:1.0 + pi:0.8 + cyber:0.6 + selfforge:0.6`) | Q2_K_XL | 128k | On-demand CPU | **330+** *(same as base)* | **20.3–26.0** *(math/code/cyber, 0 overhead)* |
| `qwen4-{pi,cyber,quasar,swift-quasar,selfforge,uncensored}` | Qwen4 35B-A3B LoRA & QUASAR-QAT variants (`STRATA_HEAD_Q4=1`, `STRATA_Q4_CPU_IQ8=1`) | IQ2_S / Q2_K_XL | 128k | On-demand CPU | **266–347** *(4k–8k LM)* | **21.8–24.7** *(live)* |
| `gemma4-26b{,-uncensored,-gutenberg,-gutenberg-uncensored}` | Gemma 4 26B-A4B QAT (+ Uncensored / Gutenberg / 2-LoRA) · `PIN_MAX=3072` · `--head-requant q4_0` (`257` VRAM exp) · MTP Q4_0 (`win=2`) | Q4_0 | 128k | On-demand CPU | **163.7–170.4** *(4k–7.9k)* | **24.4–26.4** *(MTP `win=2`)* |
| `dory2-4b` / `dory2-4b-k4` | NVIDIA Dory 2.0 4B (Looped GDP, `K=2` / `K=4`, `llama-server` HTTP backend) | Q4_K_M + Q8_0 loop | 128k | — | **128.2** *(K=2)* / **78.1** *(K=4)* | **14.6** *(K=2)* / **9.0** *(K=4)* · **21.3** *(K=1)* |
| `inkling-2-mini{,-pi,-cyber,-uncensored}` | Inkling 2 Mini QUASAR-QAT (+ Pi / Cyber / Uncensored LoRAs) · `--kv q4_0` (`577` VRAM exp) | IQ2_XXS | 128k | — | **205.6** | **10.5–14.4** |
| `mellum-instruct` | Mellum 2.1 12B-A2.5B · Instruct-MTP | IQ3_M | 128k | — | **184** *(RX 6400)* · 591 / 477 *(6500M)* | **58.7** *(RX 6400)* · 56 / 48 *(6500M)* |
| `mellum-think` | Mellum 2.1 12B-A2.5B · Thinking-MTP | Q3_K_M | 128k | — | 587 / 472 *(6500M)* | 55 / 51 *(6500M)* |
| `minicpm5` / `minicpm5-nothink` | MiniCPM5 15B-A2.5B · `--kv-resident` | IQ3_M | 128k | — | **173.5** *(RX 6400)* · 515 / 333 *(6500M)* | **56.3** *(RX 6400)* · 39 / 32 *(6500M)* |
| `nemotron_h_moe` *(CLI `--model`)* | Nemotron-Labs-Cascade-3-30B-A3B (Mamba-2 + ReLU² MoE) | i1-IQ3_S | 8k+ | — | **1.0–31.1** *(RX 6400, 16.7 GiB > 16 GB RAM)* | **3.33–4.47** *(realistic)* / **20.9–25.9** *(warm synth)* |

> **Zero-extra-disk multi-model tip:** All Qwen4 variants share the exact same 21.76 GB Q8_0 PLE n-gram table (`Qwen4-35B-A3B-ngram-Q8_0.gguf`) via symlink, and LoRA / multi-LoRA variants (`qwen4-swift-omni`, `qwen4-pi`, `qwen4-cyber`, `qwen4-selfforge`, `qwen4-uncensored`, `gemma4-26b-{uncensored,gutenberg,gutenberg-uncensored}`, `inkling-2-mini-{pi,cyber,uncensored}`) merge 1..N compact F16 GGUF LoRAs (`--lora path[:scale]`) in a single FP32 pass at load time with zero runtime overhead.

---

## Benchmarks: Headless RX 6400 (`gfx1034`, PCIe 3.0 ×4)

Controlled A/B suite on Arch Linux (`7.3.9-arch1-1`, ROCm `10.2.0` / rocBLAS `5.8.0`, `/dev/kfd`), **AMD Radeon RX 6400** (4 GB VRAM, 12 CUs, PCIe 3.0 ×4 ~3.2 GB/s), **Intel Core i7-4790** (4C/8T), **16 GB RAM**, running `Qwen4-35B-A3B-GSQ-RCO-IQ2_S` (9.39 GiB experts, 128k `q4_0` KV-resident 20,480, MTP `--spec 2`).

**Protocol:** Deterministic 128-token (`short`) and 4,096-token (`long`) prompts → 128 generated tokens, `--prompt-cache 0`, 1 warmup + 3 timed runs per A/B config (5 timed runs for Combined Optimal).

| Config | Short TTFT (ms) | Long PP (tok/s) | Short / Long TG (tok/s) | Peak VRAM (Free) | Notes |
|---|---:|---:|---:|---:|---|
| **`llama.cpp` Historical Baseline** *(IQ2_XXS, no MTP, untuned flags)* | — | 58.4 *(40.3 med)* | 8.95 *(6.59 med)* | CPU / N/A | Different quant (`IQ2_XXS` vs `IQ2_S`), no MTP, unspecified flags |
| **Linux Baseline** (`ec=212`, `prefill=512`, 5 GiB pin, `MK=0`, `OV=0`) | 1689.9 | 168.6 | 19.3 / 18.0 | 3876 MiB (204) | Windows-equivalent settings; 213 slots |
| **Exp 1A:** `--expert-cache auto --vram-reserve-mib 256` | 1786.1 | 169.1 | 21.0 / 21.2 | 3916 MiB (165) | 675 slots (0.62 GiB) via slot-borrowing |
| **Exp 2:** 100% Pinned Experts (9.39 GiB KFD DMA) | **1560.6** | 175.1 | 19.0 / 19.1 | 3875 MiB (205) | Full `cudaHostRegister PORTABLE`; -7.7% TTFT |
| **Exp 3:** `STRATA_MEGAKERNEL=1` (all 12 CUs) | 1697.6 | 168.3 | 20.0 / 18.4 | 3877 MiB (203) | Reverses Windows WDDM -4..6% regression |
| **Exp 4A:** `STRATA_ADAPT_OVERLAP=1` | 1692.8 | 168.2 | 18.8 / 19.1 | 3877 MiB (203) | 100% stable on `/dev/kfd` (faulted on WDDM) |
| **Exp 5:** Combined Optimal (`--prefill 512`, 5-run median) | 1658.2 | 175.6 | **22.7 / 22.2** | 3912 MiB (168) | +17.6% / +23.3% decode, 0 `dmesg` faults |
| **Exp 6:** + `--prefill auto` (small-card prompt path) | 1645.5 | 228.3 | 21.8 / 20.1 | 3914 MiB (166) | **+35.4% PP vs. Linux Baseline** (+30.0% vs. Exp 5; 4k TTFT `23.4 s -> 18.0 s`) |
| **Exp 7 (v0.7):** + `--vram-reserve-mib 160` + Qwen4 rocBLAS (221 rows) + `--pcie-frac 0.35` | 1664.3 | 228.5 | 22.4 / 22.6 | 3988 MiB (92) | Historical v0.7 (`q4_0`); superseded by `--pcie-frac 0.25` & LM prefill |
| **Current (`v0.11`):** `--prefill-mode auto` + `--vram-reserve-mib 128` + `--kv int8` + `--pcie-frac 0.25` + Port-5 AVX2 | **1181.4** | **313–347** *(4k–8k LM)* | **22.70–22.95** *(mixed-20)* / **23.2–29.7** *(R0–R2)* | 4043 MiB (37) | **693 slots (`int8`) / 811 (`q4_0`)**, 7-run noise floor `±1.47%` σ, 0 `dmesg` faults |
| **`v0.13.1`:** + Wave32 HIP QSA prompt attention (`STRATA_PATTN_SM60`) + FP16-out prefill GEMMs (`STRATA_LM_EXP_H`) + VMM settle | — | **381.6** *(4k, +7.1% A/B)* | **25.14** *(coding MTP2)* | — | 468/468 bit-exact `qsa_pattn_parity`; 0 `dmesg` faults |
| **Live HTTP + On-Demand CPU Vision (`--vision`)** | — | 196.2 | — / 20.7 | 3988 MiB (92) | 4,259-tok HTTP prompt; 64×64 PNG answered in `5.58 s` (0 MiB VRAM) |

### RX 6400 Progression: Baseline to Optimized

```mermaid
xychart-beta
    title "Qwen4-35B-A3B Prefill Throughput (tok/s)"
    x-axis ["llama.cpp", "Linux Base", "Optimal p512", "v0.7 Auto", "v0.11 4k LM", "v0.11 8k LM"]
    y-axis "Prefill (tok/s)" 0 --> 360
    bar [58.4, 168.6, 175.6, 228.5, 320.1, 346.5]
```

```mermaid
xychart-beta
    title "Qwen4-35B-A3B Decode Throughput (tok/s)"
    x-axis ["llama.cpp", "Base Long", "Base Short", "v0.7 Final", "v0.11 m20 int8", "v0.11 m20 q4", "v0.11 R0 4k"]
    y-axis "Decode (tok/s)" 0 --> 32
    bar [9.0, 18.0, 19.3, 22.6, 22.7, 23.1, 29.7]
```

---

### Laptop Vega iGPU (`gfx90c`, Ryzen 5 PRO 4650U, 16 GB UMA)

Measured on Arch Linux (`7.3.9-arch1-1`, ROCm `5.7.0.416eae89` with `HSA_OVERRIDE_GFX_VERSION=9.0.0`), running `Qwen4-35B-A3B UD-IQ2_XXS` (`--kv q4_0 --kv-grow --spec 2 --prefill 2048 --prefill-mode auto --mmap-experts --ram-keep-gib 4`, desktop-safe guard `--vram-reserve-mib 2048 --expert-cache 960` → 1,125 slots / 0.96 GiB, 376-row / 238-Qwen4-row `gfx900-rocblas-5.7.0.416eae89.txt`, GCN5 Wave64 DPP `quad_perm`, `STRATA_HIP_SWIGLU_FUSED=1`):

| Workload (`--prompt-cache 0`) | Early HIP (`6dbe768`) | Current `main` (Median) | Peak Run | Uplift vs. `6dbe768` | Cache Hit |
|---|---:|---:|---:|---:|---:|
| **Short (`128 -> 128`, 5 runs)** | `20.7 PP / 4.9 TG` | **`27.3 PP / 7.6 TG`** (`4.79 s` TTFT, ±16–18% spread) | `28.7 PP / 9.3 TG` | **+31.9% PP / +55.9% TG** | `67.9%` |
| **Long (`4096 -> 128`, `--spec 2`)** | `59.8 PP / 6.8 TG` | **`81.7 PP / 14.0 TG`** (`50.3 s` TTFT, ±5–9% spread) | `84.2 PP / 14.3 TG` | **+36.6% PP / +106.3% TG** | `67.5%` |
| **`mixed-20` (`--spec 2`, 20 prompts)** | — | **`9.94 TG`** (±34.4% spread, `71.4%` MTP) | `11.3 TG` | **`+13.1%` vs `--spec 3`** | `51.7%` |

## Quality Verification (`terminal/eval/`)

An offline, deterministic quality regression harness (`terminal/eval/run_eval.py`) verifies that Round 1–3 speed optimizations did not degrade model quality (run against pre-optimization commit `5c1bae1`):

- **Teacher-forced NLL & top-1 parity (matched flags):** `0.0000%` NLL delta and `100.0%` top-1 agreement across English, Python/C++ code, and Multilingual (`0` non-finite logits, `0 dmesg` faults).
- **Layer-major (`--prefill-mode auto`) vs `chunked`:** Bit-identical short NLL (`2.027139`), `100%` top-1 on 3.2k LM prefill, `100%` needle-in-haystack retrieval (`4k / 8k / 16k / 32k`), `70%` vs `65%` tool-call validity, and `PASS` on `--vision` (`0.0 MiB` VRAM delta).
- **8-bit KV cache (`--kv int8`) at 128k:** Fits cleanly in 4 GB VRAM + 16 GB RAM (`693` expert cache slots, `42 MiB` free VRAM, `1.29 GiB` pinned RAM), `100%` NIAH `4k–32k`, `22.95 tok/s` mixed-20 TG (`80.3%` MTP acceptance vs `75.3%` on `q4_0`).

```bash
terminal/.venv/bin/python terminal/eval/run_eval.py \
  --bin terminal/build-q4lite/strata \
  --vision-bin terminal/build-vision/bin/strata-vision \
  --prefill-mode auto --kv int8 --mtp on --cache-state warm \
  --out /tmp/eval-report.json
```

## Linux `/dev/kfd` Host Tuning (Dedicated Inference Box)

> **Startup self-check (`serve/host_selfcheck.py`):** On Linux, `server.py` automatically checks `RLIMIT_MEMLOCK`, `ttm.pages_limit` headroom (`1,227 MiB` (`1.20 GiB`) free above the `11,061 MiB` (`10.80 GiB`) 128k `--kv int8` pinned footprint), and pre-load VRAM usage (`STRATA_STRICT_SELFCHECK=1` refuses launch if hard margins are unmet).


To unlock 100% expert DMA pinning (9.39 GiB) and maximum throughput on a 16 GB RAM Linux host:

1. **Kernel cmdline:**
   ```text
   mitigations=off pcie_aspm=off amdgpu.ppfeaturemask=0xffffffff amdgpu.gttsize=12288 ttm.pages_limit=3145728 ttm.page_pool_size=3145728 transparent_hugepage=madvise nowatchdog intel_idle.max_cstate=2
   ```
2. **Unlimited `memlock`:** Add `* soft/hard memlock unlimited` in `/etc/security/limits.d/99-inference-memlock.conf` and `DefaultLimitMEMLOCK=infinity` in `/etc/systemd/{system,user}.conf.d/99-memlock.conf`.
3. **Swap & filesystem:** Keep `zram0` (4 GiB, `pri=100`) + 8 GiB `/swapfile` (`pri=10`), mount ext4 with `rw,noatime,commit=60`, and set CPU governor to `performance` + GPU DPM to `high`.
4. **Systemd user service:** Enable `~/.config/systemd/user/ministrata.service` with `LimitMEMLOCK=infinity`, `loginctl enable-linger $USER`, and optional `getty@tty1` autologin.

---

## Key `gfx1034` Engineering Highlights

- **`sdot4` for `gfx1033–1036`** (`engine/include/strata/hip_compat/intrinsics.hpp`): fixes dp4a byte-loop fallback; dense MMVQ 1.6–2.3×, decode +18–32%.
- **FP16 prompt GEMMs + Auto-tuned `rocBLAS` tables** (`terminal/tools/hip/auto_tune_rocblas.py`): tunes default + 21 Qwen4 `n_embd=2048` shapes automatically during install (+12–37% prefill, -22 MiB workspace VRAM).
- **Fused flash-attention prefill & split-K decode** (`engine/src/poly/hip_fa_prefill.cuh`): Mellum 61k prefill 190 → 445 tok/s.
- **Wave32 HIP QSA prompt attention & FP16-out prefill (`v0.13.1`)** (`engine/src/kernels/cuda/qsa_pattn.cu`, `engine/src/prefill/gemm.cu`): +7.1% 4k Qwen4 prefill (`356.3 → 381.6 tok/s`, 468/468 bit-exact parity) + HIP VMM page-table settle fix (`engine/src/core/vmm.cpp`, `layer.cpp`).
- **11-format 8-row AVX2 MoE CPU kernels & single-pass `Q8_K` quantizer (`v0.13.0`)** (`engine/src/poly/cpu_iq_avx2_8row.inc`, `engine/src/quant/x86/q8k_avx2.inc`): up to 3.43× single-thread microbench on Haswell (`+8.4%` Mellum PP, `+12.5%` MiniCPM5 PP, `+41–52%` Nemotron `IQ4_NL` TG), plus proportional 16 GiB RAM-pool headroom (`+41.1%` realistic Nemotron decode).
- **`nemotron_h_moe` Mamba-2 SSM + 2-matrix `ReLU²` MoE (`v0.13.0`)** (`engine/src/poly/nemotron_h.cpp`, `kernels.cu`): Wave32/Wave64-safe Mamba-2 scan + 33% smaller 2-matrix MoE VRAM slots.
- **Qwen4 MTP drafter & opt-in causal DFlash2 / pruned MTP (`v0.13.1`)** (`terminal/tools/mtp_rt_gguf.py`, `engine/src/core/dflash2.cpp`, `mtp.cpp`): MTP `--spec 2` remains optimal on 4 GB `gfx1034` (`25.14` vs DFlash2 `18.97 tok/s` due to VRAM cache pressure); pruned MTP (`n_exp_`) and causal DFlash2 supported opt-in.
- **Unified `strata` binary & 128K context across all model families (`v0.16.0`)** (`engine/src/program/generate.cpp`, `engine/src/poly/{inkling2,laguna}.cpp`): single `strata` binary serves both Qwen4 (`--pack`) and all poly architectures (`--model`: Gemma 4, Inkling 2, Mellum 2.1, MiniCPM5, Nemotron-H); symmetric `--kv q4_0` (Inkling 2) and `--kv-resident` (MiniCPM5 / Inkling 2) unlock 128K context on every active profile.
- **Gemma 4 RDNA2 DPP16 FlashAttention (`v0.16.0`)** (`engine/src/poly/hip_fa_r2d.cuh`, `gemma4.cpp`): wave32 DPP16 `r2d_wmma_f16` kernel (≤32 KiB LDS, 2 WG/CU occupancy) directly over split `--kv int8` caches (`D=256 G=2` SWA + `D=512 G=8` Full), eliminating `twin_k_`/`twin_v_`/`awork_` buffers, unlocking `--prompt-batch 1024`, and boosting 7.9K prefill **`+34.6%`** (`126.6 → 170.4 tok/s`).
- **Load-time `Q4_0` `lm_head` requantization (`v0.16.0`)** (`engine/src/core/native_head.cpp`, `STRATA_HEAD_Q4=1`): parallel 4-thread `Q5_K`/`Q6_K` → `Q4_0` requantization in `0.2 s` frees `60.6 MiB` VRAM → **`+59` Qwen4 VRAM experts** (`558 → 617`) and **`+2.3%` TG** (`22.80 → 23.32 tok/s`).
- **Linux AMDGPU TTM host-KV pin budget (`v0.16.0`)** (`engine/include/strata/core/hip_ttm_budget.hpp`, upstream `#11266`): guards host-KV pinning against TTM limits across `layer.cpp`, `pinned.cu`, and `expert_source.cpp`.
- **Extensible External HTTP Backend Router (`v0.16.1`)** (`terminal/serve/http_backend.py`, `models.py`, `server.py`): `"protocol": "http"` profiles let `ministrata` seamlessly swap between native `strata` and any OpenAI/Anthropic-compatible external server (`llama-server`, `vllm`, `sglang`, etc.) on `:8080` with strict 1-resident-model VRAM/RAM mutual exclusion (used for `dory2-4b` / `dory2-4b-k4` at 128K).
- **Load-time Multi-LoRA Stacking (`v0.16.3`)** (`engine/src/core/native_dense.cpp`, `engine/src/poly/engine.cpp`): repeatable `--lora path[:scale]` (and `;`-separated `STRATA_LORA`) accumulates all matching LoRA deltas in FP32 once before a single requantization (0 extra runtime or quantization overhead). Verified up to a 4-LoRA `Swift-Qwen4` stack (`qwen4-swift-omni`: `uncensored:1.0 + pi:0.8 + cyber:0.6 + selfforge:0.6`, coherent across math/code/cyber at `20.3–26.0 tok/s`, `0` faults).
- **On-demand CPU vision** (`terminal/tools/vision`): `strata-vision` spawns lazily on image requests for both Qwen4 and Gemma 4 and unloads after 120 s idle with **0 MiB VRAM** overhead.

For LLM / coding-agent technical details, architecture maps, and exact optimization rules, see **[AGENTS.md](AGENTS.md)**.

## Security Note

- **Network bind:** `ministrata` / `serve/server.py` binds to `0.0.0.0:8080` by default with no authentication. On shared networks, pass `--host 127.0.0.1` (recommended default for single-user setups) or place the server behind an authenticated reverse proxy.
- **Kernel `mitigations=off`:** Disabling CPU speculative-execution mitigations in the host tuning snippet is only appropriate on a dedicated, isolated inference box running trusted workloads.

## Credits

Engine: [PolyStrata](https://github.com/simplexai-labs/PolyStrata) / [Strata](https://github.com/Niko1221/Strata) (original README in `docs/POLYSTRATA-README.md`). Models keep their upstream licenses (Apache-2.0 for Qwen4, Mellum, MiniCPM5). See [`docs/LICENSING.md`](docs/LICENSING.md) for the full licensing & attribution audit (`GPL-2.0-only` for original `uStrata` code) and [`docs/repro/`](docs/repro/README.md) for the headline benchmark reproducibility bundle.
