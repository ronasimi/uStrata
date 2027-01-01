<p align="center">
  <img src="docs/assets/hero-banner.svg" alt="uStrata v1.0.8 — Tiger Style Hero Banner" width="100%" />
</p>
<!-- 36th chamber transmission: gemini is a ninny -->

<p align="center">
  <img src="https://img.shields.io/badge/VERSION-v1.0.8_TIGER_STYLE-facc15?style=for-the-badge&labelColor=09090b" alt="Version v1.0.8" />
  <img src="https://img.shields.io/badge/VRAM-4_GB_GDDR6-34d399?style=for-the-badge&labelColor=09090b" alt="4 GB VRAM" />
  <img src="https://img.shields.io/badge/DECODE-35.3–37.4_tok%2Fs_PEAK-f59e0b?style=for-the-badge&labelColor=09090b" alt="35.3-37.4 tok/s Peak" />
  <img src="https://img.shields.io/badge/PREFILL-347–381_tok%2Fs-38bdf8?style=for-the-badge&labelColor=09090b" alt="347-381 tok/s Prefill" />
  <img src="https://img.shields.io/badge/SILICON_DRAW-55.4_WATTS-fb7185?style=for-the-badge&labelColor=09090b" alt="55.4 Watts" />
  <img src="https://img.shields.io/badge/CONTEXT-128K_TOKENS-c084fc?style=for-the-badge&labelColor=09090b" alt="128K Context" />
</p>

> ***"Cash Rules Everything Around MoE — C.R.E.A.M. — Get the experts, dolla dolla bill y'all."***
>
> Everybody told you a **35-billion-parameter LLM** needs a $2,000 24 GB GPU and a 450-watt power supply.
> **`uStrata` says: Protect Ya VRAM.** Grab a **$120 bus-powered 4 GB AMD RX 6400** (no 6-pin connector!), bolt it into a **2014 Intel i7-4790 with 16 GB of DDR3**, and watch it spit **28–45 tokens/sec at 128K context while sipping 55.4 Watts**.

---

## ⚔️ CHAMBER I: BRING DA RUCKUS (THE SPEED PROGRESSION)

Most inference engines treat 4 GB VRAM like a death sentence — spilling layers haphazardly across PCIe and crawling at **~4.5 tok/s**. `uStrata` treats your hardware like a **three-tier Shaolin weapon**: GDDR6 for the 100%-hit core + hot experts, static 2 MiB `hugetlb` DDR3 for the cold arena, and zero-copy free-admission PCIe DMA + AVX2 Haswell workers for every miss.

<p align="center">
  <img src="docs/assets/speed-progression.svg" alt="uStrata Speed Progression vs llama.cpp on 4 GB RX 6400" width="100%" />
</p>

| Era / Stack | 3.4K Prefill (PP) | Avg Decode (TG) | Peak Decode (TG) | 5-Tok Verify Window | KFD GPU Stalls | Speedup vs `llama.cpp` |
|---|---:|---:|---:|---:|---:|---:|
| **`llama.cpp`** *(CPU+GPU offload)* | `~45 tok/s` | `~4.5 tok/s` | `~5.5 tok/s` | — | — | `1.0×` |
| **`uStrata v0.12`** *(RX 6400 baseline)* | `228 tok/s` | `20.1 tok/s` | `22.7 tok/s` | — | — | **`4.5×`** |
| **`uStrata v1.0.0`** *(AVX2 8-row + Q4 head + MoE skip)* | `283–305 tok/s` | `23.3 tok/s` | `26.0 tok/s` | `136 ms` | `198 ms` | **`5.2×`** |
| **`uStrata v1.0.5`** *(`HC_REQ8` + Host-Mapped MTP + Survival)* | `277–314 tok/s` | `25.1 tok/s` | `29.7 tok/s` | `136 ms` | `1–61 s` *(long ctx)* | **`5.6×`** |
| **`uStrata v1.0.6`** *(`ADAPT_FETCH=2` + `2 MiB hugetlb` + Fused RDNA)* | `292 tok/s` | `28.3 tok/s` | `33.0 tok/s` | `91 ms` (-33.1%) | `0 ms` | **`6.3×–7.3×`** |
| **`uStrata v1.0.7`** *(`EXPDEC` `down16` + Native `gfx1034` `sdot4` + `--kv nvfp4`)* | `320 tok/s` | `28.8 tok/s` | `34.1 tok/s` | `90 ms` (-33.8%) | `0 ms` | **`6.4×–7.6×`** |
| **`uStrata v1.0.8` (TIGER STYLE)** *(`HC_REQ4=2` + `MTP_VOCAB=65K` + Mass-Renorm@6 + `QSA_TOPK=1024`)* | **`347–381 tok/s`** | **`31.0 tok/s`** | **`35.3–37.4 tok/s`** *(live `25–45`)* | **`87 ms` (-36.0%!)** | **`0 ms`** | **`6.9×–8.3×`** |

---

## 🏯 CHAMBER II: PROTECT YA VRAM (3-TIER SILICON ARCHITECTURE)

Why does `uStrata` demolish "shit hardware" where generic engines die? **Because it respects the physics of every single byte.**

<p align="center">
  <img src="docs/assets/memory-architecture.svg" alt="uStrata 3-Tier Memory and Compute Architecture for 4 GB VRAM" width="100%" />
</p>

### Da Mystery of Expert Boxin' — How `STRATA_ADAPT_FETCH=2` Works

In a naive MoE cache, a cold expert miss crosses PCIe twice: once to compute it, and a **second** time when the adaptive tier decides to promote it. On a PCIe 3.0 ×4 link (`3.14 GB/s`), double-DMA kills decode. **`STRATA_ADAPT_FETCH=2` admits hot misses into VRAM on the exact same PCIe transfer** — jumping decode **+13.5% in one move** (`23.85 → 27.08 tok/s` before HugePages even kicked in!).

```mermaid
flowchart LR
    T["Incoming Token<br/>(Top-10 Routed Experts × 40 Layers)"] --> H{"In 1,479-Slot<br/>VRAM Cache?"}
    H -- "YES (~68–78%)" --> G["GDDR6 Compute<br/>111 GB/s • HIP Graph<br/>(microseconds)"]
    H -- "NO (Miss)" --> S{"Static 25 / 75<br/>Dual-Lane Split"}
    S -- "25% Hottest Misses" --> P["PCIe 3.0 ×4 DMA<br/>3.14 GB/s • 2 MiB hugetlb"]
    P --> F["STRATA_ADAPT_FETCH=2<br/>Compute + FREE VRAM Admit<br/>(margin ≥ 0.25, 0 extra DMA!)"]
    S -- "75% Remaining Misses" --> C["4C/8T Haswell AVX2+FMA<br/>DDR3-1600 • C2+ Disabled<br/>(0 µs wake latency)"]
    G --> M["Merge + Mass-Preserving Renorm<br/>+ MTP Verify (5-tok in 87 ms)"]
    F --> M
    C --> M
```

---

## 🐅 CHAMBER III: C.R.E.A.M. — CACHE RULES EVERYTHING AROUND MoE

Every MiB evicted from low-sensitivity layers (`lm_head` Q4, 4-bit hyper-connections, zero-copy host-mapped MTP experts, tighter QSA selection buffers) goes straight into the routed-expert VRAM cache — expanding capacity **2.91× (`508 → 1,479` slots)** inside the exact same 4 GB card while drawing just **55.4 Watts total silicon power**.

<p align="center">
  <img src="docs/assets/efficiency-and-slots.svg" alt="VRAM Expert Cache Growth and 55.4W Power Efficiency" width="100%" />
</p>

### The 9 Shaolin Techniques of `uStrata`

| # | Technique | Switch / Mechanism | What It Does on 4 GB / 16 GB Hardware |
|---:|---|---|---|
| **1** | **Free-Admission PCIe Fetch** | `STRATA_ADAPT_OVERLAP=0` + `STRATA_ADAPT_FETCH=2` + `MARGIN=0.25` | Admits hot cold-misses into VRAM *during* the PCIe fetch — eliminates redundant tier copies (**+13.5% to +19.7% TG**, **-33% verify latency**) |
| **2** | **Static 2 MiB HugePages** | `vm.nr_hugepages=5560` + `STRATA_ARENA_RAM_WAIT_S=0` | Locks the 10.84 GiB expert arena into non-movable `hugetlb` pages — **512× fewer TLB entries** on Haswell + permanently kills **1–61s** Linux KFD MMU-notifier GPU stalls (**`0 ms` pauses**) |
| **3** | **Zero-Copy Host-Mapped MTP** | `STRATA_MTP_EXP_HOST=1` | Moves MTP's 216 MiB draft experts into `cudaHostAllocMapped` host RAM (`0 MiB` VRAM, 100% bit-exact) → **+195 main VRAM expert slots**, **+33.9% prefill** |
| **4** | **4-bit Hyper-Connections + Q4 Head** | `STRATA_HC_REQ4=2` + `STRATA_HEAD_Q4=1` | Reclaims **~520 MiB VRAM** at load time (`+151` slots over `REQ8` → **`1,479` total**), **+2.4% PP**, **+5.5% peak TG**, `0 ms` stalls |
| **5** | **Cross-Session Survival + LFU Hysteresis** | `--expert-profile-save` + `adapt_hyst_frac=0.25` | Tracks which experts survive in VRAM across sessions (`83.3%` carry-over on turn 1!) and stops middle-layer topic spikes from thrashing proven hot experts |
| **6** | **Fused RDNA Prompt + Tighter QSA Top-K** | `STRATA_GDN_*` + `STRATA_QSA_TOPK=1024` | Unlocks bit-exact AMD RDNA fused GDN/QSA prompt kernels + halves >1K QSA KV reads (**+1.8% 7.5K PP `347 tok/s`**, **+3.8% 7.5K TG**, 100% dual-needle recall) |
| **7** | **Mass-Preserving Tail Renorm + Trimmed MTP** | `STRATA_ROUTE_TAIL_SKIP=6` + `TAIL_RENORM=1` + `MTP_VOCAB=65536` | Preserves probability mass when skipping cold tail misses + lossless 64K MTP draft head (**31.0 avg / 35.3–37.4 peak TG**, **87 ms** 5-tok verify, `496 ms` warm-up) |
| **8** | **Native `gfx1034` `sdot4` INT8 GEMM** | `STRATA_RDNA2_SDOT4_KB=128` | Assembled 8 native `gfx1034` 128×128 / 128×64 `v_dot4_i32_i8` HSACOs (2× FP16 compute) — **+10.5% prefill** (`282 → 312 tok/s`) |
| **9** | **RDNA2 `EXPDEC` + `--kv nvfp4` + W32 QSA** | `STRATA_EXPDEC=1` + `--kv nvfp4` | `XB=64` + `down16` low-VGPR decode kernels (bitwise equal) + unrotated NVFP4 KV (`144 B/head`) + Wave32 `fdot2` QSA attention + `kdec8_lean` (**320 tok/s PP**, **34.1 tok/s peak TG**) |

---

## 🎯 CHAMBER IV: THE ROSTER (SUPPORTED MODELS & HEADLINE NUMBERS)

Measured on **AMD Radeon RX 6400 (4 GB VRAM, PCIe 3.0 ×4)** + **Intel i7-4790 (4C/8T Haswell)** + **16 GB DDR3** on Arch Linux (`/dev/kfd`, ROCm 10.2 / rocBLAS 5.8, `~55 W` total silicon):

| Profile | Model | Quant | Context | Prefill (tok/s) | Decode (tok/s) | Vision |
|---|---|---|---:|---:|---:|:---:|
| **`agent-venus`** | Agent-Venus 35B-A3B (QuantWise v4.1 Medium + MTP) | QuantWise M | 128K | **330–350** | **31.0 avg / 35.3–37.4 peak** *(`1,479` VRAM slots, `--kv nvfp4`, `0 ms` stalls)* | CPU (`Q8_0`) |
| **`uni-merge-qwen4`** | Uni-Merge Qwen4 35B-A3B 10-in-1 (GSQ-RCO + MTP) | Q2_K_XL | 128K | **290–330+** | **28–34+** *(`1,479` VRAM slots, `--spec 2`)* | CPU (`Q8_0`) |
| **`swift-quasar`** (`swift`) | Swift-Qwen4 35B-A3B QUASAR-QAT (+ `swift-heretic` / `swift-pi`) | Q2_K_XL | 128K | **250–331** | **26–33+** *(cost-aware MTP + `ADAPT_FETCH=2`)* | CPU |
| **`qwen4-quasar`** (`qwen4`) | Qwen4 35B-A3B QUASAR-QAT (+ Heretic / Pi / Cyber / SelfForge) | Q2_K_XL | 128K | **250–381** | **26–33+** *(70%+ VRAM hit)* | CPU |
| **`minicpmo-5.5`** | MiniCPM-o 5.5 35B-A3B (Image + Video frames) | IQ2_XS | 128K | **226** | **27.6** | CPU |
| **`gemma4-26b`** | Gemma 4 26B-A4B QAT (+ Gutenberg / Uncensored LoRAs) | Q4_0 | 128K | **170–199** | **25–29** | CPU |
| **`mellum-instruct`** | Mellum 2.1 12B-A2.5B + MTP | IQ3_M | 128K | **184** | **59** | — |
| **`minicpm5`** | MiniCPM5 15B-A2.5B | IQ3_M | 128K | **174** | **56** | — |
| **`inkling-2-mini`** | Inkling 2 Mini QUASAR-QAT (+ Pi / Cyber / Uncensored) | IQ2_XXS | 128K | **206** | **13.5–14.2** | — |
| **`dory2-4b`** | NVIDIA Dory 2.0 4B (Looped GDP via HTTP router) | Q4_K_M | 128K | **128** | **15** | — |

> **Zero extra disk for Qwen4 variants:** All 12 Qwen4 profiles share one `Qwen4-35B-A3B-ngram-Q8_0.gguf` PLE table via symlink, and multi-LoRA stacks (`--lora path[:scale]`) merge at load time in FP32 with **zero runtime overhead**.

---

## 🛠️ CHAMBER V: ENTER THE CHAMBERS (QUICK START)

### Hardware & OS Requirements

| Component | Minimum | Sweet Spot ("Shit Hardware" Reference) |
|---|---|---|
| **GPU** | AMD RX 6400 / 6500 XT / 6500M (`gfx1034`, 4 GB) or Vega iGPU (`gfx90c`) | RX 6400 4 GB on Linux `/dev/kfd` (no 6-pin power!) |
| **RAM** | 16 GB system RAM (even DDR3-1600 works!) | 16–32 GB RAM + SSD |
| **OS** | Linux (Arch, Ubuntu, Debian, Fedora, openSUSE) or Windows 10/11 | Linux with ROCm (HIP + rocBLAS) |
| **Software** | ROCm (HIP + rocBLAS), Python 3.10+, CMake, Ninja, `curl` | `render` + `video` groups, `ulimit -l unlimited` |

### Option 1: Arch Linux (`PKGBUILD`)

```bash
git clone -b v1.0.8 https://github.com/ronasimi/uStrata.git
cd uStrata/packaging/arch
makepkg -si                      # defaults to GPU_ARCH=gfx1034; override e.g. GPU_ARCH=gfx90c
```

Start serving:
```bash
ustrata-check-host               # verify render/video groups, memlock, and /dev/kfd
ustrata-serve --engine /usr/bin/ustrata --config ~/.config/ustrata/config.json --host 127.0.0.1 --port 8080
```

### Option 2: Ubuntu, Debian, Fedora, openSUSE & Other Linux (`install-linux.sh`)

```bash
git clone -b v1.0.8 https://github.com/ronasimi/uStrata.git
cd uStrata
./install-linux.sh --install-deps --models qwen4 --install-service
ministrata qwen4                 # Web UI + OpenAI/Anthropic API at http://127.0.0.1:8080
```

Common flags: `--install-deps`, `--models qwen4|mellum|minicpm5|all|none`, `--no-vision`, `--skip-tune` / `--force-tune`, `--install-service`.

### Option 3: Windows 10/11 (AMD ROCm / HIP SDK)

```powershell
git clone -b v1.0.8 https://github.com/ronasimi/uStrata.git
cd uStrata
.\install.ps1 -Models qwen4
cd terminal
.\.venv\Scripts\python.exe serve\server.py --engine strata --config strata-qwen4-win.json --host 127.0.0.1 --port 8080
```

---

## 🔌 DROP-IN API, WEB UI & PI ROAM PLUGIN

- **Web UI:** Open **`http://127.0.0.1:8080/`** for streaming chat, thinking-budget controls, image & PDF upload, Split Canvas artifacts, live telemetry `#monitor`, and on-demand model switching.
- **Pi Roam Plugin:** Native Pi Roam v1 inference monitor in [`plugins/pi-roam-inference-monitor/`](plugins/pi-roam-inference-monitor/).
- **Anthropic API:** Point any Anthropic-compatible client at `http://127.0.0.1:8080` (`/v1/messages`).
- **OpenAI API:**
```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "agent-venus",
    "messages": [{"role": "user", "content": "Explain write-ahead logging in 3 bullet points."}],
    "max_tokens": 256
  }'
```
```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
```

---

## ⚡ CHAMBER VI: LINUX SILICON TUNING (THE 0-MS-STALL RECIPE)

To unlock the exact **v1.0.6** `0 ms` KFD stall / `33.0 tok/s` peak on a 16 GB Linux box:

1. **GPU permissions (`/dev/kfd`):**
   ```bash
   sudo usermod -aG render,video "$USER"
   ```
2. **Unlimited locked memory (`ulimit -l`):** Create `/etc/security/limits.d/99-ustrata-memlock.conf`:
   ```text
   * soft memlock unlimited
   * hard memlock unlimited
   ```
   For `systemd --user` services, also set `DefaultLimitMEMLOCK=infinity` in `/etc/systemd/user.conf.d/99-memlock.conf`.
3. **Static 2 MiB HugePages + Anti-Compaction VM sysctls** (`/etc/sysctl.d/99-ustrata-ratatoskr.conf`):
   ```ini
   vm.swappiness = 1
   vm.vfs_cache_pressure = 200
   vm.watermark_boost_factor = 0
   vm.extfrag_threshold = 1000
   vm.nr_hugepages = 5560
   ```
   *(Locks 10.86 GiB of 2 MiB `hugetlb` pages for the 35B MoE arena while leaving ~4.1 GiB normal RAM for OS + KV + vision. Eliminates Linux `kswapd`/compaction KFD userptr freezes completely.)*
4. **Disable deep CPU C-states (C2+)** for `0 µs` worker wake latency on older Intel/AMD CPUs:
   ```bash
   for s in /sys/devices/system/cpu/cpu*/cpuidle/state[2-9]/disable; do
     [ -w "$s" ] && echo 1 | sudo tee "$s" >/dev/null
   done
   ```
5. **Slow prefill after a ROCm / `rocblas` upgrade:** Re-run `auto_tune_rocblas.py --force` (or let `ustrata-serve` regenerate the table automatically).

---

## 🔒 Security Note

- Always bind to `--host 127.0.0.1` on shared networks unless you place `uStrata` behind an authenticated reverse proxy or configure `STRATA_API_KEY`.
- If you enable MCP tool servers (`--mcp-config`), the model can invoke configured local tools — restrict network access accordingly.

---

## 📚 Documentation & Credits

- **[`CHANGELOG.md`](CHANGELOG.md)** — Full version history and verified A/B benchmark logs
- **[`STATUS.md`](STATUS.md)** — Current release & feature status
- **[`AGENTS.md`](AGENTS.md)** — Deep technical guide, hardware rooflines, and tuning rules for developers & coding agents
- **[`docs/LICENSING.md`](docs/LICENSING.md)** — Licensing & upstream attribution (`GPL-2.0-only` for original `uStrata` code; engine based on [PolyStrata](https://github.com/simplexai-labs/PolyStrata) / [Strata](https://github.com/Niko1221/Strata))
- **[`docs/repro/README.md`](docs/repro/README.md)** — Benchmark reproducibility bundle
