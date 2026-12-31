# μStrata (`uStrata`) — `v1.0.5`

**Run 12B–35B Mixture-of-Experts LLMs at 128K context on a 4 GB AMD GPU.**

`uStrata` is a local LLM inference server and web UI tuned specifically for **4 GB RDNA2 GPUs** (`gfx1034`: AMD Radeon RX 6400, RX 6500 XT, RX 6500M) and **AMD Vega iGPUs** (`gfx90c`) on systems with **16 GB RAM**. It streams MoE experts over PCIe DMA, keeps hot experts in VRAM, accelerates decode with speculative MTP drafting, and includes a built-in Web UI plus OpenAI- and Anthropic-compatible APIs.

---

## Highlights

- **Built for small GPUs:** Runs 35B MoE models (`Qwen4-35B-A3B`, `Agent-Venus`, `Uni-Merge`, `MiniCPM-o 5.5`, `Gemma 4 26B-A4B`, `Mellum 2.1`, `MiniCPM5`, `Inkling 2 Mini`) at **128K context** on a 4 GB RX 6400 with **16 GB RAM**.
- **Fast out of the box:** Automatic `rocBLAS` GEMM tuning, cost-aware MTP speculative decoding (`STRATA_SPEC_COST=1`), `STRATA_HC_REQ8=1` + zero-copy host-mapped MTP experts (`STRATA_MTP_EXP_HOST=1`, `~1,340` VRAM expert slots / `73.7%` hit rate), proportional LFU hysteresis + cross-session VRAM expert survival tracking (`--expert-profile-save` + `tools/hot_experts.py`), `Q4_0` KV cache streaming, direct-to-SSD conversation caching, and AVX2 CPU expert kernels.
- **Drop-in API, Web UI & Pi Roam Plugin:** Built-in browser chat UI (`http://127.0.0.1:8080/`), **OpenAI** (`/v1/chat/completions`) and **Anthropic** (`/v1/messages`) endpoints, plus a native Pi Roam inference monitor plugin in [`plugins/pi-roam-inference-monitor/`](plugins/pi-roam-inference-monitor/).
- **On-demand vision & multi-model switching:** Automatic model switching on request (`switch_on_request`), load-time multi-LoRA stacking (`--lora path[:scale]`), and zero-VRAM CPU vision (`--vision`).

---

## Requirements

| Component | Minimum | Recommended |
|---|---|---|
| **GPU** | AMD Radeon RX 6400 / 6500 XT / 6500M (`gfx1034`, 4 GB VRAM) or Vega iGPU (`gfx90c`) | RX 6400 / 6500 XT on Linux `/dev/kfd` |
| **RAM** | 16 GB system RAM | 16–32 GB system RAM + NVMe SSD |
| **OS** | Linux (Arch, Ubuntu, Debian, Fedora, openSUSE) or Windows 10/11 | Linux with ROCm (HIP + rocBLAS) |
| **Software** | ROCm (HIP + rocBLAS), Python 3.10+, CMake, Ninja, `curl` | User in `render` and `video` groups, `ulimit -l unlimited` |

---

## Quick Start

### Option 1: Arch Linux (`PKGBUILD`)

Arch Linux users can build and install `uStrata` as a native package via [`packaging/arch/PKGBUILD`](packaging/arch/PKGBUILD):

```bash
git clone -b v1.0.5 https://github.com/ronasimi/uStrata.git
cd uStrata/packaging/arch
makepkg -si                      # defaults to GPU_ARCH=gfx1034; override e.g. GPU_ARCH=gfx90c
```

This installs:
- Binaries in `/usr/bin/`: `ustrata`, `ustrata-serve`, `ustrata-tune-rocblas`, `ustrata-vision`, `ustrata-check-host`
- Server & tuning tables in `/usr/lib/ustrata/serve/` and `/usr/share/ustrata/`
- A localhost-only systemd user unit at `/usr/lib/systemd/user/ustrata.service`
- A pacman hook that warns when `rocblas` upgrades so tuning tables stay in sync

Start the server:
```bash
ustrata-check-host               # verify render/video groups, memlock, and /dev/kfd
ustrata-serve --engine /usr/bin/ustrata --config ~/.config/ustrata/config.json --host 127.0.0.1 --port 8080
```

### Option 2: Ubuntu, Debian, Fedora, openSUSE & Other Linux (`install-linux.sh`)

Use the distro-aware installer [`install-linux.sh`](install-linux.sh). It detects your distribution, installs build/runtime prerequisites (with `--install-deps`), checks ROCm and GPU group permissions, compiles the unified engine, auto-tunes `rocBLAS`, downloads your chosen model(s), and optionally installs a `systemd --user` service:

```bash
git clone -b v1.0.5 https://github.com/ronasimi/uStrata.git
cd uStrata
./install-linux.sh --install-deps --models qwen4 --install-service
```

Common flags:
- `--install-deps` — automatically install system dependencies (`apt`, `dnf`, or `zypper`)
- `--models qwen4` — download a specific model (`qwen4`, `mellum`, `minicpm5`, `all`, or `none`)
- `--no-vision` — skip building the CPU vision encoder (`strata-vision`)
- `--skip-tune` / `--force-tune` — skip or force regenerating the `rocBLAS` tuning table
- `--install-service` — install a localhost-only `systemd --user` service (`ustrata.service`)

Start serving:
```bash
ministrata qwen4                 # Web UI + API at http://127.0.0.1:8080
```

### Option 3: Windows 10/11 (AMD ROCm / HIP SDK)

**Prerequisites:** AMD ROCm / HIP SDK (`ROCM_PATH` or `HIP_PATH` set), Python 3.10+, `curl.exe`.

```powershell
git clone -b v1.0.5 https://github.com/ronasimi/uStrata.git
cd uStrata
.\install.ps1 -Models qwen4
cd terminal
.\.venv\Scripts\python.exe serve\server.py --engine strata --config strata-qwen4-win.json --host 127.0.0.1 --port 8080
```

---

## Using uStrata

### Web UI
Open **`http://127.0.0.1:8080/`** in your browser for the built-in chat interface (streaming, thinking-budget controls, image upload, PDF attachments, split canvas, and model switching).

### OpenAI-Compatible API
```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "agent-venus",
    "messages": [{"role": "user", "content": "Explain write-ahead logging in 3 bullet points."}],
    "max_tokens": 256
  }'
```

### Anthropic-Compatible API
Point any Anthropic-compatible client at `http://127.0.0.1:8080` (endpoint `/v1/messages`).

### Check Server Health & Available Models
```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
```

---

## Supported Models & Headline Performance

Measured on **AMD Radeon RX 6400 (4 GB VRAM, PCIe 3.0 ×4)** + **Intel i7-4790 (4C/8T)** + **16 GB DDR3** on Arch Linux (`/dev/kfd`, ROCm 10.2 / rocBLAS 5.8):

| Profile | Model | Quant | Context | Prefill (tok/s) | Decode (tok/s) | Vision |
|---|---|---|---:|---:|---:|:---:|
| `agent-venus` | Agent-Venus 35B-A3B (QuantWise v4.1 Medium + MTP) | QuantWise M | 128K | **314** | **25–29+** *(`HC_REQ8=1` + `MTP_EXP_HOST=1`, 73.7% hit)* | CPU (`Q8_0`) |
| `uni-merge-qwen4` | Uni-Merge Qwen4 35B-A3B 10-in-1 (GSQ-RCO + MTP) | Q2_K_XL | 128K | **253** | **25–28** *(`1,039` VRAM slots, `--spec 2`)* | CPU (`Q8_0`) |
| `swift-quasar` (`swift`) | Swift-Qwen4 35B-A3B QUASAR-QAT (+ `swift-heretic` / `swift-pi`) | Q2_K_XL | 128K | **250–331** | **26–30.6** *(`HC_REQ8=1` + cost-aware MTP)* | CPU |
| `qwen4-quasar` (`qwen4`) | Qwen4 35B-A3B QUASAR-QAT (+ Heretic / Pi / Cyber / SelfForge) | Q2_K_XL | 128K | **250–347** | **26–29.2** *(`HC_REQ8=1`, 63%+ VRAM hit)* | CPU |
| `minicpmo-5.5` | MiniCPM-o 5.5 35B-A3B (Image + Video frames) | IQ2_XS | 128K | **226** | **27.6** | CPU |
| `gemma4-26b` | Gemma 4 26B-A4B QAT (+ Gutenberg / Uncensored LoRAs) | Q4_0 | 128K | **170–199** | **25–29** | CPU |
| `mellum-instruct` | Mellum 2.1 12B-A2.5B + MTP | IQ3_M | 128K | **184** | **59** | — |
| `minicpm5` | MiniCPM5 15B-A2.5B | IQ3_M | 128K | **174** | **56** | — |
| `inkling-2-mini` | Inkling 2 Mini QUASAR-QAT (+ Pi / Cyber / Uncensored) | IQ2_XXS | 128K | **206** | **13.5–14.2** | — |
| `dory2-4b` | NVIDIA Dory 2.0 4B (Looped GDP via HTTP router) | Q4_K_M | 128K | **128** | **15** | — |

> **Tip — Zero extra disk for Qwen4 variants:** All Qwen4 profiles share the same `Qwen4-35B-A3B-ngram-Q8_0.gguf` PLE table via symlink, and LoRA variants merge at load time in FP32 with zero runtime overhead.

For complete A/B benchmarks, hardware logs, and reproducibility scripts, see [`CHANGELOG.md`](CHANGELOG.md), [`STATUS.md`](STATUS.md), and [`docs/repro/README.md`](docs/repro/README.md).

---

## Linux Host Tuning & Troubleshooting

1. **GPU permissions (`/dev/kfd`):** Add your user to `render` and `video`, then log out and back in:
   ```bash
   sudo usermod -aG render,video "$USER"
   ```
2. **Locked memory (`ulimit -l`):** Pinning MoE experts for DMA requires unlimited memlock. Create `/etc/security/limits.d/99-ustrata-memlock.conf`:
   ```text
   * soft memlock unlimited
   * hard memlock unlimited
   ```
   For `systemd --user` services, also set `DefaultLimitMEMLOCK=infinity` in `/etc/systemd/user.conf.d/99-memlock.conf`.
3. **16 GB RAM hosts with larger quants (`VAL-APEX`):** If free RAM drops below ~1.5 GB, keep `STRATA_PREFILL_CPU_SHARE=0` and `--vram-reserve-mib 256` (already configured in `terminal/strata-agent-venus.json`) to prevent AMDGPU TTM eviction stalls.
4. **Slow prefill after a ROCm / `rocblas` upgrade:** Re-run `auto_tune_rocblas.py --force` (or let `ustrata-serve` regenerate the table automatically).

---

## Security Note

- Always bind to `--host 127.0.0.1` on shared networks unless you place `uStrata` behind an authenticated reverse proxy or configure `STRATA_API_KEY`.
- If you enable MCP tool servers (`--mcp-config`), the model can invoke configured local tools — restrict network access accordingly.

---

## Documentation & Credits

- **[`CHANGELOG.md`](CHANGELOG.md)** — Full version history and verified benchmark numbers
- **[`STATUS.md`](STATUS.md)** — Current release & feature status
- **[`AGENTS.md`](AGENTS.md)** — Deep technical guide, architecture map, and tuning rules for developers & coding agents
- **[`docs/LICENSING.md`](docs/LICENSING.md)** — Licensing & upstream attribution (`GPL-2.0-only` for original `uStrata` code; engine based on [PolyStrata](https://github.com/simplexai-labs/PolyStrata) / [Strata](https://github.com/Niko1221/Strata))
- **[`docs/repro/README.md`](docs/repro/README.md)** — Benchmark reproducibility bundle
