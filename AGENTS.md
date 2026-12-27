# AGENTS.md — Technical & Optimization Reference for `μStrata` (`uStrata`)

Concise, machine-oriented guide for coding agents and LLMs working on `μStrata` (`uStrata`) (PolyStrata/Strata fork tuned for 4 GB AMD RDNA2 `gfx1034` GPUs: RX 6400, RX 6500M, RX 6500 XT).

---

## 1. Repository Layout

- `engine/` — Unified C++/HIP inference engine (`terminal/build-q4lite/strata` handles both Qwen4-35B-A3B via `--pack` and all poly architectures — Gemma 4, Inkling 2, Mellum 2.1, MiniCPM5, Nemotron-H MoE — via `--model` dispatch into `strata_poly_lib`; standalone `strata-poly` also builds via `./build.sh poly`).
  - `engine/include/strata/hip_compat/intrinsics.hpp` — `sdot4` / RDNA2 Wave32 & Vega Wave64 intrinsics (full-rate `vcmpne4`/`vsubss4`, 1-cycle `__builtin_amdgcn_perm`).
  - `engine/include/strata/core/hip_ttm_budget.hpp` — Linux AMDGPU TTM host-KV pin budget (`#11266`) shared across `layer.cpp`, `pinned.cu`, and `expert_source.cpp`.
  - `engine/src/core/pinned.cu` — Expert arena host-memory pinning (`STRATA_ARENA_PIN_GIB`).
  - `engine/src/core/vmm.cpp`, `engine/src/core/layer.cpp` — HIP VMM chunk mapping with `settle()` page-table barrier and clear-after-map `pool_grow()`.
  - `engine/src/core/expert_source.cpp` — File-backed expert streaming (`STRATA_PARTIAL_PIN_GIB`).
  - `engine/src/core/verify.cpp` — Speculative verify loop (including solo-`STOP` `drop_window()` `#8765`) & persistent GDN megakernel (`STRATA_MEGAKERNEL`).
  - `engine/src/core/mtp.cpp`, `engine/src/core/dflash2.cpp` — MTP drafter (with pruned `n_exp_` support & `STRATA_MTP_DUMP`) and opt-in causal Qwen4 DFlash2 drafter (`--draft dflash2`).
  - `engine/src/core/native_dense.cpp` — Native GPU dense projection loader + load-time multi-LoRA GGUF adapter stacking (repeatable `--lora path[:scale]`, `--lora-scale`, `;`-separated `STRATA_LORA`, `STRATA_LORA_SCALE`) across all GGUF quant types, accumulating all matching deltas in FP32 once before a single requantization (`Q8_0` for 6/8/16-bit base weights, `Q4_0` for 4/5-bit base weights to preserve VRAM headroom; 0 extra runtime or quantization overhead).
  - `engine/src/core/native_head.cpp` — GPU `lm_head` loader with opt-in `STRATA_HEAD_Q4=1` parallel 4-thread load-time `Q5_K`/`Q6_K` → `Q4_0` requantization (`-60.6 MiB` VRAM in `0.2 s`, `+59` Qwen4 VRAM experts).
  - `engine/src/kernels/cuda/iq_kernels.cu` — RDNA2 Wave32 quantized MoE kernels including native GPU `Q2_K` gate/up (`Fmt<10>`) and `Q3_K` down (`Fmt<11>`) for `QUASAR-QAT Q2_K_XL`.
  - `engine/src/kernels/cuda/qsa_pattn.cu` — Wave32 HIP QSA prompt attention (`STRATA_PATTN_SM60`, default ON on `gfx103x` for 8 Q/KV heads, `int8`/`q4_0` KV).
  - `engine/src/prefill/gemm.cu`, `kernels.cu`, `prefill.cpp` — Batched prompt prefill, FP16-output GEMMs (`bf16_f16_out`/`f16_f16_out`, `STRATA_LM_EXP_H=1`), PLE `ple_copy` sync & `ple_raw_dev` accounting, event cadence (`STRATA_PREFILL_COPY_EVENT_EVERY`), CPU share (`STRATA_PREFILL_CPU_SHARE`), rocBLAS tuning.
  - `engine/src/poly/engine.{hpp,cpp}` — Multi-architecture `strata_poly_lib` engine with universal load-time multi-LoRA stacking (repeatable `--lora path[:scale]`, `--lora-scale`, `;`-separated `STRATA_LORA`, single-pass FP32 accumulation), in-place pinned `mmap` (`STRATA_POLY_PIN_MMAP`), parallel mmap readahead, looped-core cold weighting, short-prompt VMM bypass, `--head-requant`, and online `pick_way()` split-halves CPU/GPU overlap.
  - `engine/src/poly/hip_fa_r2d.cuh`, `engine/src/poly/gemma4.{hpp,cpp}` — Gemma 4 26B-A4B engine with RDNA2 wave32 DPP16 `r2d_wmma_f16` FlashAttention directly over split `--kv int8` caches (`D=256 G=2` SWA + `D=512 G=8` Full, ≤32 KiB LDS / 2 WG/CU occupancy, `STRATA_GEMMA4_HIP_FA=1` default).
  - `engine/src/poly/inkling2.{cpp,cu}`, `engine/src/poly/laguna.{hpp,cpp}` — Inkling 2 Mini (RDNA2 `fdot2` FlashAttn, symmetric per-32 `--kv q4_0` & `--kv fp8`, `--kv-resident` host-RAM KV streaming) and Laguna/MiniCPM5 (`--kv-resident` 128K KV streaming).
  - `engine/src/poly/nemotron_h.{hpp,cpp}`, `engine/src/poly/kernels.cu` — `nemotron_h_moe` adapter (Mamba-2 SSM + 2-matrix `ReLU²` MoE + GQA, Wave32/Wave64 safe).
  - `engine/src/poly/cpu_experts.cpp`, `engine/src/poly/cpu_iq_avx2_8row.{hpp,inc,cpp}` — 11-format 8-row AVX2/AVX-VNNI CPU expert dot kernels (`STRATA_POLY_CPU_IQ8=1` default, Haswell Port-5 stall fixes) and opt-in hybrid spin-wait (`STRATA_POLY_CPU_SPIN_US`).
  - `engine/src/quant/x86/q8k_avx2.inc` — Single-pass dual-max + SIMD-`bsums` `quantize_q8_K_avx2` (bit-exact vs `q8_K_ref`).
  - `engine/src/program/generate.cpp` — Unified CLI & serve loop (`--pack` Qwen4 and `--model` poly dispatch), small-card prompt path (`--prefill auto`), adaptive overlap (`STRATA_ADAPT_OVERLAP`).
- `terminal/` — Python server (`serve/server.py`, `serve/models.py`, `serve/http_backend.py`), run configs (`strata-*.json`), packing & tuning tools:
  - `terminal/serve/http_backend.py` — Generic extensible external HTTP server backend (`ExternalHttpEngine`, `"protocol": "http"`): manages any OpenAI/Anthropic-compatible subprocess (`llama-server`, `vllm`, `sglang`, `ik_llama.cpp`, etc.) under `Service.switch_model()` single-resident mutual exclusion (tested by `terminal/serve/test_http_backend.py`).
  - `terminal/tools/iq_pack.py` — Packs dense tensors + tokenizer from GSQ-RCO / QUASAR-QAT GGUF shard 1 (`--compat-bf16`).
  - `terminal/tools/mtp_rt_gguf.py` — Extracts `blk.40` MTP drafter from shard 1.
  - `terminal/tools/peft_lora_to_gguf.py` — NumPy-only HuggingFace PEFT safetensors → GGUF v3 LoRA converter for `--lora`.
  - `tools/mcp/strata_local_mcp.py` — Opt-in local Streamable-HTTP MCP server (`~/workspace` Pi-like tools, Exa web search/fetch, offline Kiwix Wikipedia, Google Cast / YouTube Music, cross-chat memory, document extraction).
  - `terminal/serve/web/{visuals,frontier}.js` — Offline inline Chart.js / Mermaid / infographic cards, Split Canvas artifacts, PDF upload, personas, voice I/O, syntax highlighting, and cached `/web/vendor/` assets (`max-age=86400`).
  - `terminal/tools/hip/auto_tune_rocblas.py` — Cross-platform auto-tuner for `tune_rocblas` (default + Qwen4 `n_embd=2048` shapes).
  - `terminal/tools/hip/gfx1034-rocblas-*.txt` — Version-pinned `STRATA_ROCBLAS_TUNING_V1` tables.
  - `terminal/tools/vision/` — Standalone CPU/GPU `strata-vision` Qwen vision tower (zero llama.cpp/ggml deps; needs `stb_image.h`).
  - `terminal/bench_deterministic.py` — Routing-entropy-controlled benchmark (R0/R1/R2).
- `build.sh`, `install.sh`, `install.ps1` — Linux and Windows build/install automation (with automatic rocBLAS tuning).
- `packaging/arch/PKGBUILD`, `packaging/arch/.SRCINFO` — Arch Linux package definition (builds `ustrata`, `ustrata-poly`, `ustrata-tune-rocblas`, `ustrata-vision`, installs `ustrata-serve` with automatic first-run/post-upgrade rocBLAS tuning into `~/.cache/ustrata/hip/` [`USTRATA_SKIP_TUNE=1` to skip], bundled rocBLAS tables, configs, and localhost-bound `ustrata.service` user unit).
- `models.manifest.json` — Model download manifest (SHA-256 + byte sizes).

---

## 2. Build Targets & Commands

| Target | Build Command (Linux) | Output Binary |
|---|---|---|
| Unified engine (Qwen4 + Gemma 4 / Inkling 2 / Mellum / MiniCPM5 / Nemotron-H) + rocBLAS tuner | `./build.sh q4lite` | `terminal/build-q4lite/strata`, `terminal/build-q4lite/tune_rocblas` |
| Standalone poly engine (optional) | `./build.sh poly` | `terminal/build-tune/strata-poly` |
| CPU on-demand vision encoder | `./build.sh vision` | `terminal/build-vision/bin/strata-vision` |
| Windows Qwen4 + tuner | `.\install.ps1 -Models none` | `terminal\build-q4lite\strata.exe`, `tune_rocblas.exe` |
| Arch Linux package | `cd packaging/arch && makepkg -si` | `/usr/bin/ustrata{,-poly,-tune-rocblas,-vision,-serve}`, `/usr/share/ustrata/`, `/usr/lib/systemd/user/ustrata.service` |

**Note for `strata-vision`:** `terminal/tools/vision/own/CMakeLists.txt` expects `stb_image.h`; on Arch/Debian install `stb` / `libstb-dev` and pass `-DCMAKE_CXX_FLAGS="-I/usr/include/stb"` (handled automatically by `./build.sh vision`).

---

## 3. Hardware Rooflines (`gfx1034` RX 6400 + 16 GB RAM)

- **GPU:** 4,080 MiB VRAM (`4,056 MiB` usable on Linux `/dev/kfd` vs. `~3,523 MiB` on Windows WDDM), 12 CUs (all 12 available on `/dev/kfd`; 4 reserved on WDDM), PCIe 3.0 ×4 (~3.2 GB/s real DMA).
- **CPU:** Intel i7-4790 (4C/8T Haswell; CPUs `0–3` = physical cores, `4–7` = HT siblings; ~7.3 GB/s pre-Port-5 / ~8.1 GB/s post-Port-5 CPU expert pool). `strata` pins host thread to CPU 0 and 3 pool workers to CPUs `1,2,3` automatically — **do NOT restrict the systemd unit with `CPUAffinity=0-3`** (let aux/IO/vision threads use `4–7`).
- **Prefill roofline:** Chunk-major `--prefill auto` (1024-tok chunks) with deduplicated rocBLAS reaches `247–313 tok/s` at 4k (`285 tok/s` at 8k). Layer-major prefill (`--prefill-mode auto` / `STRATA_LM_BORROW=1`, 1 super-chunk pass at `>=3072` tokens) is **99.4% compute-bound** (`wait copy` `0.6–1.2%`), reaching `304–326 tok/s` at 4k (`344` at 8k, `339` at 16k). In **`v0.13.1`**, Wave32 HIP QSA prompt attention (`STRATA_PATTN_SM60=1`) + FP16-out prefill GEMMs (`STRATA_LM_EXP_H=1`) push 4k Qwen4 prefill to **`381.6 tok/s`** (`+7.1%` interleaved A/B vs `356.3 tok/s`, 468/468 bit-exact parity).
- **Safe margins (`--vram-reserve-mib 128 --kv int8`, 128k):** Free VRAM holds at `35.4–42 MiB` through 16k/32k LM prefill, KV streaming, vision, and model switches (`0` faults). Pinned KFD RAM is `11,061 MiB` (`10.80 GiB`: `9,612 MiB` experts + `1,321 MiB` 128k INT8 KV + `128 MiB` staging) vs `ttm.pages_limit = 12,288 MiB` (`12.00 GiB`; `1,227 MiB` / `1.20 GiB` headroom). `serve/host_selfcheck.py` warns at startup if `RLIMIT_MEMLOCK < 12 GiB`, TTM headroom `< 512 MiB`, or pre-load VRAM usage `> 256 MiB` (`STRATA_STRICT_SELFCHECK=1` refuses launch if `< 256 MiB` TTM headroom), and fails loudly (refusing startup unless `STRATA_ALLOW_BROKEN_ROCBLAS=1`) if `STRATA_ROCBLAS_TUNING` has duplicate keys or a version/arch mismatch.
- **Decode roofline:** Achievable i7-4790 DDR3 read ceiling is `23.3 GB/s` (3T), so the ~8.1 GB/s CPU expert pool (after Round 3 Haswell Port-5 rebalancing `4116b49`, +10.6% IPC) is **compute/Port-5 shuffle bound** and is the straggler in 66.9% of layers (`HOST_STRAGGLER`: 1.075 ms CPU vs 0.758 ms GPU wait; see `docs/experiments/gfx1034-round3-2026-12-19.md` and `tools/headroom_model.py`). With `--pcie-frac 0.25` and `--vram-reserve-mib 128` (`811` slots at `q4_0` / `693` slots at `--kv int8`), decode reaches **`23.05 tok/s`** (`--kv q4_0`) / **`22.70–22.95 tok/s`** (`--kv int8` default, `80.3%` MTP; 7-run noise floor: median `22.70 tok/s`, stdev `1.47%`, full spread `3.74%`) on 20-prompt mixed chat and **`23.2–29.7 tok/s`** (`int8`) / **`26.7–30.5 tok/s`** (`q4_0`) on R0/R1/R2 4k.

---

## 4. Verified Optimization Knobs (Linux `/dev/kfd` vs. Windows WDDM)

| Knob | Linux `/dev/kfd` | Windows WDDM | Impact & Reason |
|---|---|---|---|
| `--expert-cache auto` | **ON** | **ON** | Lets prefill borrow expert cache slots instead of allocating separate ~292 MiB buffers. |
| `--kv` | **`k8v4`** *(QUASAR Q2_K_XL)* / **`int8`** *(IQ2_S, 128k fits)* | `q4_0` | `k8v4` on `QUASAR-QAT Q2_K_XL` (128k) gives 8-bit K + 4-bit V with >500 VRAM expert cache slots; `int8` at 128k fits `IQ2_S` (693 slots, 100% NIAH 4k–32k). |
| `--vram-reserve-mib` | **`128`** (811 slots `q4_0` / 693 slots `int8`, 38–42 MiB free) | **`256`** | Round 3 (`3e2e03b`) removed the Linux HIP `+256 MiB` `late_priced` cliff for explicit reserves; `128` recovers +34 slots safely (0 faults). |
| `--prefill` / `--prefill-mode` | **`auto` / `auto`** | `512` / `chunked` *(pass explicitly; `auto` is default on HIP)* | Chunk-major `--prefill auto` reaches `247–313 tok/s` (4k) with deduped rocBLAS; `--prefill-mode auto` (default in `v0.9`, zero LM env vars required) enables HIP layer-major borrow at `>=3072` tokens (`304–326` 4k, `344` 8k, `339` 16k). |
| `--pcie-frac` | **`0.25`** *(was `0.35`)* | auto | Beats `0.35` by +4.2% (mixed-20) to +15.8% (R2_4k) TG on PCIe 3.0 ×4 + i7-4790; avoids PCIe straggler. |
| `STRATA_LM_BORROW` | **auto via `--prefill-mode auto`** | — | Automatic in `v0.9` (override with `--prefill-mode chunked` or `STRATA_LM_BORROW=0`). See `docs/experiments/gfx1034-round3-2026-12-19.md`. |
| `STRATA_ARENA_PIN_GIB` | **UNSET** (100% pin, 9.39 GiB) | `5` (WDDM cap) | Requires Linux `ulimit -l unlimited`, `amdgpu.gttsize=12288`, `ttm.pages_limit=3145728`. Note: Qwen4's resident arena reads `STRATA_ARENA_PIN_GIB`, while `FileExpertSource` reads `STRATA_PARTIAL_PIN_GIB`. |
| `STRATA_MEGAKERNEL` | **`1`** | **`0`** | +2–4% decode on all 12 CUs (`/dev/kfd`); regresses -4–6% under WDDM. |
| `STRATA_ADAPT_OVERLAP` | **`1`** | **`0`** | +6% long decode on `/dev/kfd`; refused/faults under Windows HIP WDDM. |
| `STRATA_PREFILL_COPY_EVENT_EVERY` | **`1`** (default) | `1` | KFD event overhead is negligible; `4/8/16` are flat. |
| `--spec` | **`3`** *(Dec-7 MTP + QUASAR Q2_K_XL)* / **`2`** *(older MTP)* | **`2`** | `--spec 1` is CLI-rejected with `--mtp`; with the built-in Dec-7 MTP drafter on `QUASAR-QAT Q2_K_XL`, `--spec 3` gains `+14%` to `+21%` TG (`38.5 tok/s` greedy, `24–28 tok/s` live, `83–94%` accept). Older MTP drafters peak at `--spec 2`. |
| `--lora` / `--lora-scale` | **repeatable** (`--lora path[:scale]`, `;`-sep `STRATA_LORA`) | repeatable | Stacks 1..N GGUF v3 LoRAs (`F16`/`BF16`/`F32`) into GPU-resident `NativeDense` / `strata_poly_lib` projections at load time, accumulating all deltas in FP32 once before a single requantization (0 extra runtime/quantization overhead; `Q8_0` for 6/8/16-bit, `Q4_0` for 4/5-bit). Verified up to 4-LoRA stacks (`qwen4-swift-omni`: `20.3–26.0 tok/s`, `0` faults). |
| `STRATA_ROCBLAS_TUNING` | `terminal/tools/hip` | `terminal\tools\hip` | **Must match exact `rocBLAS` version**, have **zero duplicate keys** (`serve/host_selfcheck.py` now fails loudly at startup on mismatch or duplicate keys; `STRATA_ALLOW_BROKEN_ROCBLAS=1` to bypass), and contain Qwen4 `n_embd=2048` rows (+15.9–19.5% 4k PP). |
| `STRATA_PATTN_SM60` | **`1`** *(default ON on `gfx103x`)* | **`1`** | Wave32 HIP QSA prompt attention (8 Q/KV heads, `int8`/`q4_0` KV); combined with `STRATA_LM_EXP_H=1` gives **+7.1% 4k Qwen4 prefill** (`356.3 → 381.6 tok/s`, 468/468 bit-exact). |
| `STRATA_LM_EXP_H` | **`1`** *(default ON on FP16 prompt path)* | **`1`** | Keeps layer-major MoE `GU` and `gr_mix` outputs in FP16 without widening to FP32; halves VRAM traffic on `gfx1034`. |
| `STRATA_POLY_CPU_IQ8` | **`1`** *(default ON on AVX2)* | **`1`** | 11-format 8-row AVX2/VNNI CPU expert kernels in `strata-poly` (`+8.4%` Mellum PP, `+12.5%` MiniCPM5 PP, `+41–52%` Nemotron `IQ4_NL` TG; up to `3.43×` microbench on Haswell). |
| `STRATA_POLY_RAM_HEADROOM_MIB` | **auto (`clamp(avail/6, 2G, 4G)`)** | auto | Expands `strata-poly` VRAM-complement RAM pool on 16 GiB hosts (`10,733 → 12,355 MiB`, `+41.1%` realistic Nemotron decode vs mmap-all). |
| `STRATA_POLY_PIN_MMAP` / `STRATA_POLY_PIN_MAX_MIB` | **`1` + `3072 MiB`** *(enabled on all 4 Gemma 4 profiles)* | — | In-place `hipHostRegister(Portable\|Mapped\|ReadOnly)` on `MAP_SHARED` expert tensor spans (0 extra RAM copy). `STRATA_POLY_PIN_MAX_MIB=3072` on `gemma4-26b` boosts cold 4k PP **`3.0×` (`54.7 → 163.7 tok/s`)** and TG **`+72%` (`12.20 → 21.00 tok/s`)** while keeping CPU vision at `21–39s` with `0` swap thrash and `0` faults. |
| `--head-requant q4_0` *(poly)* | **`q4_0`** *(enabled on all 4 Gemma 4 profiles; skipped on Inkling 2)* | optional | Requantizes `output.weight` (`lm_head`) to `Q4_0` at load in `strata-poly`. On `gemma4-26b`: **`+57` VRAM experts (`200 → 257`, `+0.2 GiB` freed)**, **`+46.2%` short PP (`14.3 → 20.9`)**, **`+8.0%` TG (`22.60 → 24.40`)**, bit-exact math, `0` faults. Skipped on `inkling-2-mini` (`IQ2_XXS` head is already smaller: `-6` experts, `-1.9%` TG). |
| `STRATA_CPU_SORT_EXPERTS` | **`1`** *(default ON in `cpu/pool.cpp`; `=0` rollback)* | **`1`** | Sorts `ExpertJobMulti` by weight `blob` address before CPU pool dispatch on Haswell DDR3 (`100%` bit-exact): **`+7.8%` `short` TG (`21.80 → 23.50`)**, **`+5.1%` `long4k` PP (`296.1 → 311.2`) / `+1.9%` TG (`21.20 → 21.60`)**, `0` faults. |
| `STRATA_Q4_CPU_IQ8` | **`1`** *(enabled on all 7 Qwen4 profiles)* | optional | Dispatches Qwen4 CPU experts (`nt >= 2` across `split_gu`, `gu`, and **`down`** projections) through `strata_poly_cpu_iq8` (`cpu_iq8_dot_rows_avx2` with Haswell Port-5 fixes, `13/13` parity PASS). Eliminates single-token `down` fallback on `QUASAR-QAT Q2_K_XL` (`--spec 3`), delivering **`+14.35%` TG (`20.90 → 23.90 tok/s`, peak `24.70`)** and **`+5.69%` PP (`313.0 → 330.8 tok/s`)** on `qwen4-swift-pi` (`0` faults; `STRATA_Q4_CPU_IQ8=0` rollback). |
| `STRATA_POLY_BLAS_H16` | **`16`** *(poly profiles)* | — | Enables FP16 rocBLAS GEMM path in `strata_poly_lib` for batch sizes `>= 16` (used on `gemma4-26b`, `mellum-*`, `minicpm5*`, `inkling-2-mini*`). |
| `STRATA_GEMMA4_HIP_FA` | **`1`** *(default ON on HIP)* | — | RDNA2 wave32 DPP16 `r2d_wmma_f16` FlashAttention (`hip_fa_r2d.cuh`, ≤32 KiB LDS / 2 WG/CU) directly over Gemma 4's split `--kv int8` caches (`D=256 G=2` SWA + `D=512 G=8` Full). Eliminates `twin_k_`/`twin_v_`/`awork_` buffers, unlocks `--prompt-batch 1024`, and delivers **`+34.6%` 7.9K PP** (`126.6 → 170.4 tok/s`) + **`+2.9%` TG** (`22.46 → 23.11 tok/s`; `26.39` with MTP `win=2`). Set `0` to roll back. |
| `STRATA_HEAD_Q4` | **`1`** *(enabled on all 7 Qwen4 profiles)* | optional | Parallel 4-thread load-time `Q5_K`/`Q6_K` → `Q4_0` `lm_head` requantization (`engine/src/core/native_head.cpp`, `0.2 s`). Frees **`60.6 MiB`** VRAM → **`+59` Qwen4 VRAM experts** (`558 → 617`) and delivers **`+1.0%` PP (`132.8 → 134.1`) / `+2.3%` TG (`22.80 → 23.32 tok/s`)** on `qwen4-swift-pi` (4.6k→256, 128K, `0` faults). |
| `--kv q4_0` / `--kv-resident` *(poly)* | **`q4_0`** *(Inkling 2)* / **`--kv-resident`** *(MiniCPM5 & Inkling 2)* | optional | Symmetric per-32 `--kv q4_0` fits Inkling 2 Mini's full 128K context in VRAM (`185–223 PP / 10.9–14.4 TG` with `--expert-swaps 32`); `--kv-resident` enables host-RAM KV streaming for 128K on MiniCPM5 (`laguna.cpp`) and Inkling 2. |
| `STRATA_POLY_CPU_SPIN_US` | **`0`** *(default on Linux)* | **`2500`** | Hybrid worker spin-wait; bridges Windows `WaitOnAddress` jitter, measured flat on Linux Haswell. |

### Ruled-Out / Do-Not-Enable Settings on `gfx1034`
- **Static 2 MiB hugepages (`vm.nr_hugepages=4850`):** Measured completely flat vs. `transparent_hugepage=madvise` (`228.4` vs `228.3` PP; `20.1` vs `20.1` TG) while permanently locking 9.5 GiB RAM. **Do not enable.**
- **RDNA3 DPP `row_xmask` (`0x160..0x16f`):** RDNA3+ (`gfx11+`) only; produces NaN/non-finite logits on RDNA2 `gfx1034`. Always use RDNA2 `quad_perm`/`row_bcast`/`permlanex16` + `__shfl_xor_sync`.
- **`--kv-resident > 20480` on 4 GB VRAM:** Fits up to `49152` without OOM, but trades down expert cache slots (`213 -> 41`), dropping decode by `-13%`.
- **Larger Qwen4 quants (`IQ3_M` / `Q3_K_M` / `Q4_K_M`) on 16 GB RAM:** Exceed 15.5 GiB usable RAM and spill to SATA SSD (`<80 PP / 4–8 TG`). `IQ2_S` is the sweet spot.
- *(Full raw data for all ruled-out items: `docs/experiments/gfx1034-uplift-2026-12-19.md`, `docs/experiments/gfx1034-round2-2026-12-19.md`, `docs/experiments/gfx1034-round3-2026-12-19.md`, `docs/experiments/gfx1034-round4-2026-12-20.md`, `docs/experiments/gfx1034-round5-2026-12-20.md`, and `docs/experiments/gfx1034-closeout-2026-12-20.md`.)*
- **`HSA_ENABLE_SDMA=0` on `gfx1034`:** Standalone H2D is flat (`3.211` vs `3.192 GB/s`), but end-to-end regresses heavily (`-8.9%` short PP, `-13.3%` 4k PP, `-7.7%` TG) because compute blit shaders contend with the 12 CUs. Keep SDMA enabled (default).
- **`--adapt-swaps 0` (static offline profile):** Collapses mixed-chat hit rate from `52.6%` to `13.5%` (`-9.5%` TG). Keep online adaptation (`--adapt-swaps 96`) on top of `--expert-profile`.
- **`STRATA_IQ_MT_MIN=1` / `STRATA_IQ256_GATHER=1` on Haswell (i7-4790):** Regresses decode `-1.5%` to `-1.9%`; Haswell `vpgatherqq` is slower than scalar loads.
- **`--spec 3 --spec-min-p <P>` dynamic depth:** Removes fixed `--spec 3` regression (`-4.4%`) but peaks at only `+1.4%` median (`p=0.50`, below 3% bar). Keep `--spec 2` default.
- **`--pool-workers > 3` (HT siblings on i7-4790):** Only `+1.0–1.5%` end-to-end TG (`59.5%` of 4-core cycles are spinning on GPU/PCIe). Keep default 3 physical workers (cores 1–3).
- **`STRATA_PCIE_BALANCE=1` on HIP:** Functional (`wall_clock64() * 10ns` verified to `-0.04%`, requires omitting `--pcie-frac`), but regresses `mixed-20` by `-4.4%` (`22.75 -> 21.75 tok/s`) because `m_bal_` disables `fuse_wait`/`fuse_rows` (`143-amdk`) and adds 120 stamp launches/window (see `docs/experiments/gfx1034-round5-2026-12-20.md`). Keep OFF with `--pcie-frac 0.25`.
- **Router lookahead prefetch (`l -> l+1`):** Measured precision/recall is only `48.6–51.9%` across R0/R1/R2 (`exp/r4-router-lookahead`), which doubles PCIe 3.0 x4 traffic on a 66.9% CPU-straggler-bound loop.
- **Per-expert mixed precision requantization:** Shard 1 (`GSQ-RCO-IQ2_S`) is already mixed-precision across layers (`IQ1_S`–`Q4_K`); up-quantizing hot experts shrinks the VRAM cache while down-quantizing cold experts in pinned RAM saves 0 VRAM slots and `<2.4%` decode time.
- **Host-timed per-layer adaptive PCIe/CPU split:** Integer-expert oracle upper bound across measured per-layer timelines is only `+0.66%` (moving 1 expert from CPU to PCIe requires `cpu_ms - gpu_wait_ms > 0.448 ms`; only 1/10 sampled layers qualifies; below 3% bar and below the `3.74%` 7-run noise floor; see `docs/experiments/gfx1034-closeout-2026-12-20.md`). Keep static `--pcie-frac 0.25`.
- **DFlash2 (`--draft dflash2`) vs MTP (`--spec 2`) on 4 GB `gfx1034`:** Measured on `Swift-Qwen4-35B-A3B-IQ2_S` (`RadixArk/Qwen4-35B-A3B-Dflash2` Q4_0): regresses TG by **`-24.5%` to `-60.3%`** (`18.97` at `--spec 4`, `16.27` at `--spec 6`, `9.98` at `--spec 8` vs MTP `--spec 2` **`25.14 tok/s`**) because DFlash2 takes `~525 MiB` VRAM (`-138` expert cache slots: `1,015 → 877`) and wider verify windows increase unique cold experts on Haswell DDR3. Keep MTP `--spec 2` as default.
- **`STRATA_POLY_CPU_SPIN_US=2000` on Linux Haswell:** Measured flat (`58.2–59.5` vs `58.7 tok/s` at `0`, `3.3 ms/tok` CPU experts) because Linux `futex` wake is already fast. Keep default `0` on Linux (`2500` on Windows).
- **Haswell Port-5 AVX2 `vpbroadcast`/`vpblendd` & `iq2_xs` table-lookup micro-opts (Round 6, `docs/experiments/gfx1034-round6-2026.md`):** Cut single-core L3-resident Port-5 uops by `-23%` to `-40%` (`iq2_xs` NT=1 `-17.0%`, `iq2_xxs` NT=2 `-8.2%`, `iq3_s` NT=2 `-8.2%`, `117,936/117,936` parity pass), **but netted `-0.35%` E2E (`23.09 → 23.01 tok/s` `mixed-20`, 3× interleaved)** and reverted. Under 4-thread cold-DDR3 streaming (`3 workers + 1 host`, `97.4%` busy, ~8.1 GB/s across ~8.5 GB weights), `vpbroadcast`/`vpblendd` increased L1 fill-buffer pressure and regressed cold-DRAM bandwidth (`iq3_s` NT=1 `10.24 → 6.71 GB/s`, `iq2_xxs` NT=2 `7.13 → 6.51 GB/s`); `STRATA_IQ256_GATHER=1` also regressed Haswell (`-4%` to `-50%`). Keep baseline `iq_avx2.cpp` / `iq_avx2_rows.inl` and `STRATA_IQ_PREFETCH=2048`.
- **Haswell LFB prefetch-hint (`T0`/`T1`/`NTA`) & `gu_tile` (`1`/`64`) sweep:** Flat `9.2 GB/s` / `119.5–119.9 μs/exp` plateau on i7-4790 DDR3; reverted.
- **Bounce-copy PCIe cold-expert split (`--pcie-frac` on `strata-poly` HIP with unpinned mmap experts):** Tested `0.25`/`0.35` vs `0.0` interleaved on `Mellum2.1` (`50.2 → 45.0 / 40.5 tok/s`, `-10.5%` / `-19.2%`) and `MiniCPM5` (`59.5 → 56.7 tok/s`, `-4.2%`). Unlike `strata` (where the entire expert arena is pre-pinned via `cudaHostRegister`), bounce-copying unpinned mmap experts into a pinned buffer steals Haswell DDR3 bandwidth and increases `router wait`; reverted. `strata-poly`'s existing `aside_` launch thread + `pick_way()` split-halves bandit + HIP graphs already keep GPU/CPU overlap tight.
- **`vram_ahead()` PCIe lookahead over pinned `mmap` (`STRATA_POLY_AHEAD=1` on `gfx1034` PCIe 3.0 ×4):** Tested interleaved on top of `STRATA_POLY_PIN_MMAP=1`: regressed `MiniCPM5` (`50.3 → 41.1 tok/s`, `-18%`) and `Mellum2.1` (`48.4 → 37.6 tok/s`, `-22%`) because speculative PCIe uploads saturate PCIe 3.0 ×4 (`router wait 2.4 → 3.5 ms`) and disable `halves_` overlap; reverted. Keep pinned `mmap` for `follow_loop()` swaps and `stage()` only.
- **Oversized `15+ GiB` shard-1 quants (e.g. `UD-Q2_K_XL` `15.05 GiB`) on 16 GB RAM + 4 GB VRAM:** Pushes host RAM to `15.5 / 15.9 GiB` and triggers `amdgpu: SVM mapping failed, exceeds resident system memory limit` + GPU command-stream fault (`0x1010`) on 4k prompts. Stay within `<=13.5 GiB` shard-1 (`QUASAR-QAT Q2_K_XL` `13.04 GiB`, `GSQ-RCO-IQ2_S` `12.46 GiB`).
- **Pruned 128-expert Qwen4 MTP (`mtp-p128`) on `qwen4-swift-pi`:** Frees `+105` VRAM expert slots (`558 → 663`, or `721` combined with `STRATA_HEAD_Q4=1`), but the acceptance drop (`70.3% → 66.1%` / `55.1%`) outweighs the extra slots (`22.53` / `21.96` vs **`23.32 tok/s`** with full 256-expert MTP + `STRATA_HEAD_Q4=1`). Keep full 256-expert MTP.
- **Gemma 4 `bartowski` Q4_0/Q8_0 MTP drafters & `--draft-vocab` cap:** Both `bartowski` drafters ran slower than base decode (`<22.16 tok/s`) and `--draft-vocab` cap hurt acceptance; use `ggml-org` `mtp-gemma-4-26B-A4B-it-Q4_0-ggml.gguf` with `--window 2 --lookup 3` (`26.39 tok/s`, `81.2%` accept).
- **`STRATA_POLY_PIN_MMAP=1` on 14 GB+ models with CPU vision on 16 GB RAM:** On `gemma4-26b` (`14.44 GB` GGUF + `1.19 GB` `mmproj`), uncapped pinning overflows 15.5 GiB usable RAM and triggers an `amdgpu` `svm_range_restore_work` `D`-state deadlock; budgeted `STRATA_POLY_PIN_MAX_MIB=6144` is fault-free and lifts text TG `+72.5%` (`13.1 → 22.6 tok/s`) but slows CPU vision (`21s → 143s`), so keep `"STRATA_POLY_PIN_MMAP": "0"` in `terminal/strata-gemma4-26b.json`.
- **`--kv-grow` vs `--kv-resident 20480` on Qwen4 `gfx1034`:** VMM unmapped-hole fault in `STRATA_LM_BORROW` is **fixed** (`5108d3b`, clamping `first >= kvg.top` and `lm_end <= min(first, kvg.lo)` + per-chunk `vr.mapped(c)` check; 4k/18k/34k/48k all PASS with `360–365 PP / 22.0–24.9 TG` and `0` faults). Default 128K JSON profiles keep `--kv-resident 20480` because it beats `--kv-grow` on `short` (`23.70` vs `22.20 TG`) and supports full 128K context via host-KV streaming.
- **`Q4_0` multi-token `cpu_iq8` at `m = 2..3` decode on Haswell:** Microbenches `1.81×` at `m = 8` (prefill), but regresses `gemma4-26b` decode by `-3.2%` (`25.0 → 24.2 tok/s`) at `m = 2..3` on Haswell DDR3; restricted to `m >= 5` in `cpu_experts.cpp`.
- **`strata-relic` per-token PLE partial-prefetch reuse (`ple_reader::retire` + per-token `issue` in `ngram.cpp`):** Regressed all 3 Qwen4 workloads (`-1.7%` to `-3.3%` TG: `short` `23.20 → 22.80`, `long4k` `22.10 → 21.40`, `copy` `27.00 → 26.10`) because per-token `issue()` broke cross-token SSD page deduplication/sorting on `--spec 3`; reverted.
- **Wide suffix copy windows (`--lookup-max-t 12`) on 4 GB `gfx1034`:** Lifted verbatim `copy` (`27.00 → 28.00`, `+3.7%`), but regressed `long4k` TG by `-5.0%` (`22.10 → 21.00`) because capturing the extra `T=12` HIP graph steals `~30–35 MiB` of VRAM expert slots (`--lookup-max-t 8` was flat/noise); keep default `--lookup-max-t 0` (`T <= 5`).
- **Rounds 7–9 `gfx1034` validation (`docs/experiments/gfx1034-round{7,8,9}-2026.md`, *`v0.13.1` checkpoint — not a hard stop*):** Re-confirmed `--pcie-frac 0.25` as the sharp concave optimum (`23.55` vs `22.37` at `0.15` and `21.84` at `0.35` `mixed-20` mean TG; `CPU host = 0.858 ms/L`, `GPU-reach wait = 0.713 ms/L`, `48.4%` hit, `24.6 swaps/win`). Audited all `2,534` compiled `gfx1034` HSACO kernels (`0` register spills across `megakernel_gdn`, `native_mmvq`, `qsa_decode_attn`, `qsa_pattn`; `37.4%` of GPU decode window is pure PCIe/CPU idle wait `waitB`/`waitCPU`). Final `v0.13.1` 7-run `mixed-20` (`--prompt-cache 0`): **`22.95 ± 0.11` tok/s** (`[22.91, 23.16]`), `R0_4k/R1_4k/R2_4k/R1_8k` TG `23.40 / 21.50 / 21.90 / 21.60`, `run_eval.py` PASS (`0` non-finite logits, `100%` 4k–32k NIAH, vision PASS), `0` `dmesg` GPU/KFD/OOM faults. Subsequent `v0.13.2`–`v0.16.1` work continued to unlock gains beyond Round 9 (`STRATA_HEAD_Q4=1` `+59` VRAM experts / `+2.3%` Qwen4 TG, Gemma 4 `hip_fa_r2d.cuh` `+34.6%` PP, poly Port-5 fixes, 128K across all families, and Dory 2.0 4B via `http_backend.py`).

---

### Vega iGPU (`gfx90c`, Ryzen 5 PRO 4650U, 16 GB UMA) Notes *(re-verified 2026-12-21 on `main`, Hyprland active, AC `performance`)*
- **Verified config (`terminal/strata-qwen4-gfx90c.json`):** `HSA_OVERRIDE_GFX_VERSION=9.0.0`, `--kv q4_0 --kv-grow --spec 2 --prefill 2048 --prefill-mode auto --mmap-experts --ram-keep-gib 4`, `STRATA_UMA_HEADROOM_GIB=3`, `STRATA_HIP_SWIGLU_FUSED=1`, `STRATA_TSUM=1`, `STRATA_HIP_PROMPT_F16=1`, 376-row (`364` tuned, `0` dups) `gfx900-rocblas-5.7.0.416eae89.txt`. Build with `-DCMAKE_HIP_ARCHITECTURES=gfx900 -DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF`.
- **Desktop safety guard (Hyprland/Wayland):** Always keep `--vram-reserve-mib 2048 --expert-cache 960` (`1,125` slots / `0.96 GiB`, `3,433 MiB` free GTT, peak `~4,308 MiB` GTT) and `kNoLendMinKeepMib = 1024` (`kfd_quiet.hpp`). `serve/host_selfcheck.py` auto-detects UMA (`512 MiB` carve-out + GTT), `--mmap-experts`, `HSA_OVERRIDE_GFX_VERSION`, and `cfg["lib_dirs"]`. Verified stable across a 2-hour active-desktop soak (`454` reqs, `+1.59%` TG drift, `4,310–4,315 MiB` flat GTT, `0` kernel faults).
- **Verified throughput (`Qwen4-35B-A3B UD-IQ2_XXS`, `--prompt-cache 0`, 60s cooldown, 22 W sustained PPT, see `docs/experiments/gfx90c-2026-12-21.md`):**
  - Short (`128->128`, 5 runs): **`27.3 PP` (±16.4%) / `7.64 TG` (±18.2%)** (`4.79 s` TTFT)
  - Long (`4096->128`, `--spec 2`): **`81.7 PP` (±5.1%) / `14.03 TG` (±8.8%)** (`+23.2%` TG vs `v0.6` `11.39`, `93.2%` MTP, `67.5%` hit)
  - `mixed-20` (`--spec 2`): **`9.94 TG` (±34.4%)** (`+13.1%` vs `--spec 3` `8.79`, `71.4%` MTP)
  - Prefill `2k / 3k / 4k / 8k` (`--prefill-mode auto`): `81.0 / 78.1 (+7.8% vs chunked) / 80.6 / 80.1 PP` (6-CU compute-bound)
- **Measured UMA roofline (`uma_bw`):** CPU solo (6T) `39.77 GB/s`, GPU solo `47.36 GB/s`, GPU zero-copy (`hipHostMallocMapped`) `47.74 GB/s`, concurrent CPU+GPU `49.48 GB/s` (`22.39 + 27.09`). Decode (`9.9–14.0 tok/s`) is 6-CU Wave64 ALU-bound (SDWA 6-inst `dp4a`, no hardware `sdot4`) + Zen 2 AVX2 CPU pool (`11.2 GB/s`, `+5.7%` from `4116b49`) + NVMe page-cache misses.
- **Ruled out on `gfx90c`:** `STRATA_EXP_MODE=8` (`7.2 -> 6.4 TG`), `STRATA_MEGAKERNEL` (Wave32-only, compiled out on `STRATA_HIP_GFX906`), `STRATA_ADAPT_OVERLAP=1` (`-0.5%` to `-2.1%`), `--spec 3/4` (`12.94 / 12.06` vs `--spec 2` `14.03`), `--pool-workers 6/8` (`-4.1% / -6.8%` on 22 W shared TDP), `STRATA_IQ256_GATHER=1` (`-21.0%`, `97°C`), `STRATA_IQ_MT_MIN=1` (`-4.6%`).

## 5. Multi-Model Switching & On-Demand Vision

- **On-demand switching (22 live 128K profiles across native `strata` + extensible HTTP backends):** Set `"switch_on_request": true` in each `terminal/strata-*.json`. `serve/models.py` auto-discovers all `strata-*.json` files and `Service.switch_model` enforces strictly **one resident model at a time** (cleanly stopping the previous `strata` or external HTTP server to free 100% VRAM/RAM before starting the target). All 22 active `turing` profiles run at **128K (`131072`) context**:
  - **Qwen4-35B-A3B (8 profiles, unified `strata`, all with `STRATA_HEAD_Q4=1`, `STRATA_Q4_CPU_IQ8=1`, `617` VRAM experts, shared `21.76 GB` `Q8_0` PLE symlink):** `qwen4-swift-pi` [default], `qwen4-swift-omni` (**4-LoRA stack**: `uncensored:1.0 + pi:0.8 + cyber:0.6 + selfforge:0.6`, aliases `swift-omni`/`qwen4-swift-stack`, verified coherent on math/code/cyber at `20.3–26.0 tok/s` with `0` faults), `qwen4-pi` (`13.1 MiB` F16 LoRA), `qwen4-cyber` (`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF` LoRA), `qwen4-quasar`, `qwen4-swift-quasar`, `qwen4-selfforge` (`250 MiB` Gen6 F16 LoRA), `qwen4-uncensored` (`0.91 MB` F16 LoRA).
  - **Gemma 4 26B-A4B (4 profiles, unified `strata`, `257` VRAM experts via `--head-requant q4_0` + `STRATA_POLY_PIN_MAX_MIB=3072`):** `gemma4-26b` (`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`, `ggml-org` Q4_0 MTP `--window 2 --lookup 3`, `--kv int8`, `--prompt-batch 1024`, `--vram-reserve-mib 256`, CPU vision), `gemma4-26b-uncensored` (`11 MB` abliterated/uncensored LoRA), `gemma4-26b-gutenberg` (`142 MiB` `jir88/Gemma4-Gutenberg-26B-A4B-lora-F16-GGUF`, `205/205` tensors), and `gemma4-26b-gutenberg-uncensored` (**2-LoRA stack**: Gutenberg + Uncensored).
  - **Inkling 2 Mini (4 profiles, unified `strata`, `QUASAR-QAT` `IQ2_XXS` `7.90 GiB`, `577` VRAM experts, `205.6 PP`):** `inkling-2-mini`, `inkling-2-mini-pi` (`harness-hub/Inkling-2-Mini-pi-adapted-GGUF` LoRA), `inkling-2-mini-cyber` (`3.3 MB` Cyber LoRA), `inkling-2-mini-uncensored` (`423 KB` Uncensored LoRA), `--kv q4_0 --expert-swaps 32`, sampling `temp=1.0, top_p=1.0, top_k=64, min_p=0.0`.
  - **Mellum 2.1 (2 profiles, unified `strata`):** `mellum-think`, `mellum-instruct` (`128K`).
  - **MiniCPM5 (2 profiles, unified `strata`):** `minicpm5`, `minicpm5-nothink` (`128K` via `--kv-resident`).
  - **Dory 2.0 4B (2 profiles, `"protocol": "http"` via `llama-server` `shan18/llama.cpp` `nemotron-academia` HIP `gfx1034`):** `dory2-4b` (`K=2` recommended default, aliases `dory2`/`dory`) and `dory2-4b-k4` (`K=4` max reasoning, aliases `dory2-k4`/`dory-k4`); custom `Q4_K_M` + `Q8_0` loop/SSM + `Q6_K` `output`/`token_embd` (`2.69 GiB`, `-ot token_embd.weight=CPU`), `last_loop` + `q4_0` KV (`128K` 100% GPU-resident: `188.7/21.3` `K=1`, `128.2/14.6` `K=2`, `78.1/9.0` `K=4`).
- **On-demand CPU vision (Qwen4 & Gemma 4):** Add `"--vision"` to `args` and a `"vision"` block with `"gpu": false, "idle_s": 120, "max_tokens": 512`. `strata-vision` spawns lazily on image requests and unloads after idle timeout with **0 MiB VRAM** usage.

---

## 6. Testing & Verification Protocol

- Wrap every automated benchmark run in `timeout 180` so a GPU fault cannot stall sessions.
- Use `--prompt-cache 0` for clean A/B measurements (0 reused tokens), 1 warmup + >=3 timed runs, reporting medians.
- Always check `dmesg -T | grep -iE 'amdgpu|kfd|fault|hang|reset|oom|evict'` after kernel/flag changes.
- Verify rocBLAS table activation in stderr: `prefill gemm: rocBLAS tuning enabled (N rows, M with a solution, gfx1034, rocBLAS X.Y.Z)`.
- Run the offline quality regression harness (`terminal/eval/run_eval.py`) to verify teacher-forced NLL, 30-prompt greedy parity, 20-schema tool-call JSON validity, 4k–32k NIAH, and `--vision`:
  ```bash
  terminal/.venv/bin/python terminal/eval/run_eval.py \
    --bin terminal/build-q4lite/strata \
    --vision-bin terminal/build-vision/bin/strata-vision \
    --prefill-mode auto --kv int8 --mtp on --cache-state warm \
    --out /tmp/eval-main.json
  ```
- To regenerate rocBLAS tuning after a ROCm upgrade:
  ```bash
  terminal/.venv/bin/python terminal/tools/hip/auto_tune_rocblas.py \
    --tune-bin terminal/build-q4lite/tune_rocblas \
    --out-dir terminal/tools/hip \
    --rocm-lib /opt/rocm/lib --force
  ```
