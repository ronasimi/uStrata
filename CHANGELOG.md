# Changelog (`μStrata` / `uStrata`)

All notable changes across Rounds 1–9 and beyond on `gfx1034` (AMD Radeon RX 6400 4 GB GDDR6, PCIe 3.0 ×4, Intel i7-4790 4C/8T Haswell, 16 GB DDR3, Arch Linux `/dev/kfd`, ROCm 10.2 / rocBLAS 5.8.0) are documented here.

## [1.0.8] - 2027-01-01 (Shifter-Inspired Algorithmic Uplift: 4-bit HC Projections, Trimmed MTP Vocab, Mass-Preserving MoE Tail Renorm & Tighter QSA Top-K — `1,479` VRAM Slots, `347 tok/s` 7.5K PP, `31.0 avg / 35.3–37.4 peak` TG)

### Added & Regression-Gated (Inspired by `noguerol/shifter-gfx11`, Gated on Math + Dual-Needle Recall + Live A/B)
- **4-bit Hyper-Connection Projections (`STRATA_HC_REQ4=1/2`, `e2f3e22`, `weights.{hpp,cpp}`, `fused_gr.{hpp,cu}`, `layer.cpp`, `verify.cpp`, `prefill.cpp`, `generate.cpp`):**
  - Symmetric 4-bit nibble packing (`d = amax / 7`, `q ∈ [-8, 7]` per 32 values) for `blk.*.hc_{attn,ffn}_{down,up}.weight` (`=1` up-only, `=2` all down+up), with inline `dot8q4` in `fused_gr.cu` and `hc_q4_to_bf16` for prefill.
  - Verified live A/B on `agent-venus` (`math=True, needle=True`): expanded resident VRAM experts **`1,326 → 1,477` (`+151` slots!)**, 3.1K PP **`322.7 → 330.3 tok/s` (`+2.4%`)**, peak TG **`31.0 → 32.7 tok/s` (`+5.5%`)**, draft acceptance **`71.3% → 74.9%`**, GPU pauses **`134 ms → 0 ms`**.
- **Lossless Trimmed MTP Draft Head (`STRATA_MTP_VOCAB=65536`, `beb6b83`, `engine/src/core/mtp.cpp`):**
  - Slices `output.weight` to the first `N` rows for MTP draft GEMV + argmax (`0` extra VRAM, 100% lossless under the full-vocab verifier).
  - Verified live A/B on `agent-venus`: avg TG **`29.82 → 30.28 tok/s` (`+1.5%`)**, draft acceptance **`77.4% → 79.1%`**, warm-up `510 → 503 ms`.
- **Mass-Preserving MoE Tail Renormalization (`effective_tail_skip_rank()`, `107374a`, `expert_source.{hpp,cpp}`, `verify.cpp`):**
  - Wired `STRATA_ROUTE_TAIL_RENORM=1` to trigger for both `STRATA_ROUTE_TAIL_SKIP` and `STRATA_MOE_SKIP=light`.
  - Verified live 3-way A/B (`math=True, needle=True`): renorm at rank 7 lifted avg TG **`29.72 → 30.58 tok/s` (`+2.9%`)**, peak **`34.50 tok/s` (`+8.8%`)**, draft accept **`75.7% → 77.7%`**; pushing to `STRATA_ROUTE_TAIL_SKIP=6` + `STRATA_ROUTE_TAIL_RENORM=1` reached **`30.98 avg` (`+4.2%`) / `35.30 peak` (`+11.4%`)**, **`496 ms`** warm-up, and **`87 ms`** 5-token verify.
- **Tighter QSA Selection Width (`STRATA_QSA_TOPK`, `0b30f90`, `qsa.hpp`, `layout.hpp`):**
  - Dynamic override of `idx_top_k` (rounded to `idx_block = 4`) propagated through `qsa_shapes()` / `qsa_real_shapes()` to all QSA buffers and selection kernels.
  - Verified 4-way **7.5K-context dual-needle (`AMBER-4819` + `QUARTZ-9137`) + math** A/B: `STRATA_QSA_TOPK=1024` passed all gates, added **`+2` VRAM slots (`1,479`)**, lifted 7.5K PP **`340.8 → 346.8 tok/s` (`+1.8%`)**, 7.5K TG **`31.5 → 32.7 tok/s` (`+3.8%`)**, and draft acceptance **`74.0% → 75.2%`** (`512` hit `350.1 tok/s` PP / `31.8` TG; `256` rejected after draft acceptance dropped to `61.7%` / `26.4` TG).
- **Config rollout (`0011a06`):** Enabled `STRATA_HC_REQ4=2`, `STRATA_MTP_VOCAB=65536`, `STRATA_ROUTE_TAIL_SKIP=6`, `STRATA_ROUTE_TAIL_RENORM=1`, and `STRATA_QSA_TOPK=1024` across all 12 active Qwen4 configs; live `ministrata.service` verified on `ratatoskr`.

## [1.0.7] - 2027-01-01 (NoTensorStrata RDNA2 Kernels: `EXPDEC` `down16`, Native `gfx1034` `sdot4` GEMM & `--kv nvfp4` — `320 tok/s` PP / `34.1 tok/s` Peak TG)

### Added & Optimized (Cherry-Picked from `fgroo/NoTensorStrata` MIT, Adapted for `gfx1034`)
- **RDNA2 `EXPDEC` `XB=64` + `down16` `HB=16` expert decode kernels (`57b847e`, `engine/src/kernels/cuda/iq_kernels.cu`):**
  - Previously, `uStrata` hardcoded `ED_XB=80` / `ED_HB=20`, silently skipping every Qwen4 (`2048×512`) layer under `STRATA_EXPDEC=1`. Added `XB=64` gate/up + RDNA2 low-VGPR `expdec_down16_kernel` (`HB=16`, ~44 VGPR, 0 spills, `gfx1034` enabled) + `Split<23>::apply_u` (`IQ4_XS`).
  - Verified **`iq_multi_parity: 0 failures`** (bitwise equal) and live A/B on `agent-venus`: **`+2.4%` avg TG (`28.35 → 29.02 tok/s`)**, **`+2.4%` peak (`32.90 → 33.70 tok/s`)**, faster warm-up at every window width (`1:50..5:93 → 1:49..5:91`).
- **Native `gfx1034` `rdna2_sdot4_dense` 128×128 / 128×64 INT8 prefill GEMM (`e56f8ba`, `quant/kernels/arch/gfx1034/w8_sdot4_hsaco.hpp`, `primitives/gemm/rdna2_w8_sdot4/w8_sdot4_launch.hpp`, `engine/src/kernels/cuda/rdna2_sdot4_dense.cu`, `engine/src/prefill/gemm.cu`):**
  - Assembled all 8 native `gfx1034` Wave32 `v_dot4_i32_i8` HSACOs from RDNA2 assembly and wired `STRATA_RDNA2_SDOT4_KB` into `Gemm`.
  - Verified live A/B on `agent-venus` (3.1K prompt): **`282.1 → 302.7 tok/s` (`KB=64`, `+7.3%`) → `311.7 tok/s` (`KB=128`, `+10.5%`)**, 5-token verify window `90 ms`, `0 ms` pauses.
- **Unrotated `--kv nvfp4` + Wave32 `fdot2` QSA prompt attention + RDNA2 `kdec8_lean` decode attention (`5d936d5`, `engine/src/kernels/cuda/{kv_nvfp4.cu,qsa_prompt_attn_w32.cu,qsa_decode_attn.cu}`, `quant/codecs/e2m1_rdna2.cuh`, `engine/src/core/{layer,verify,mtp,conversation_snapshot}.cpp`, `engine/src/prefill/prefill.cpp`, `engine/src/program/generate.cpp`):**
  - Added full `--kv nvfp4` (E2M1 + group-16 UE4M3FN, `144 B/head` — same VRAM footprint as `q4_0` with better FP4 dynamic range and no Hadamard rotation), Wave32 `fdot2` prompt attention, and RDNA2 `kdec8_lean` decode attention while preserving `STRATA_QSA_DP4A=1`.
  - Verified live A/B stacked on Ports 1 & 2 (`--kv q4_0` vs `--kv nvfp4`): 3.1K PP **`307.1 → 319.8 tok/s` (`+4.1%`, `+14.7%` total over v1.0.6)**, avg TG **`27.83 → 28.83 tok/s` (`+3.6%`)**, peak TG **`30.90 → 34.10 tok/s` (`+10.4%`)**, `0 ms` pauses.
- **Config rollout (`264c750`):** Enabled `STRATA_EXPDEC=1`, `STRATA_RDNA2_SDOT4_KB=128`, and `--kv nvfp4` across all 12 active Qwen4 configs; live sanity verified (`17 * 23 = 391`, `33.0 tok/s`, `72.4%` VRAM hit, `0 ms` stalls).

## [1.0.6] - 2027-01-01 (Silicon-Limit Hill-Climb: `STRATA_ADAPT_FETCH=2`, Static 2 MiB `hugetlb`, Fused RDNA Prompt & Tiger-Style README)

### Optimized & Verified (`ratatoskr`, RX 6400 4 GB + i7-4790 + 16 GB DDR3, `~55.4 W` CPU+GPU)
- **Free VRAM admission on PCIe fetches (`STRATA_ADAPT_OVERLAP=0`, `STRATA_ADAPT_FETCH=2`, `STRATA_ADAPT_FETCH_MARGIN=0.25`, all 12 Qwen4 configs):**
  - Previously, `STRATA_ADAPT_OVERLAP=1` silently disabled `STRATA_ADAPT_FETCH`, forcing redundant adaptive-tier PCIe DMA copies over the PCIe 3.0 ×4 (`3.14 GB/s`) link. Switching to `STRATA_ADAPT_FETCH=2` (with `STRATA_ADAPT_FETCH_MARGIN=0.25`) admits hot cold-misses directly into VRAM on the same PCIe fetch transfer, lifting decode TG **`+13.5%` alone (`23.85 → 27.08 tok/s`)** and cutting 5-token verify window latency **`-33.1%` (`136 ms → 91 ms`)**.
- **Fused AMD RDNA prompt kernels (`STRATA_GDN_HEAD=1`, `STRATA_GDN_PP=2`, `STRATA_GDN_CONVL2=1`, `STRATA_GDN_NOY=1`, `STRATA_CVEC_FUSE=1`, `STRATA_QSA_FUSE_GATE=1`, `STRATA_GDN_CHUNKED=1`, all 12 Qwen4 configs):**
  - Unlocked the bit-exact AMD RDNA fused GDN & QSA prompt epilogue kernels that `arch_default_env()` left empty for `gfx1034`, lifting 3.4K PP **`+5.0%` (`277.2 → 291.0 tok/s` 2-run mean, up to `293.6 tok/s`)**.
- **Static 2 MiB HugePages (`vm.nr_hugepages=5560`, `STRATA_ARENA_RAM_WAIT_S=0`) + Anti-Compaction VM sysctls + C2+ Disable:**
  - Locks `5,552 / 5,560` 2 MiB `hugetlb` pages (`10.84 GiB`) for the expert arena (512× fewer Haswell TLB entries, non-movable/non-swappable), permanently eliminating 1–61 s Linux KFD MMU-notifier GPU stalls (**`0 ms` pauses across 18/18 consecutive benchmark runs**).
  - **2-run validated hill-climb summary on `agent-venus` (QuantWise v4.1 Medium, 128K):**
    - 3.4K PP: `277.2 → 291.0 tok/s` (**`+5.0%`**, peak `292.2`)
    - Avg TG: `23.85 → 28.27 tok/s` (**`+18.5%`**, peak run **`28.55 tok/s` / `+19.7%`**)
    - Peak TG: `26.10 → 32.90 tok/s` (**`+26.1%`**, hitting **`33.00 tok/s`**)
    - VRAM expert slots: `1,315 → 1,333` (`+18` slots), load time `50.0 s → 46–49 s`, silicon draw **`55.4 W`** (`33.4 W` CPU + `22.0 W` GPU, `71–76 °C`).
- **113K-context vision RAM hardening (`527c176`):** Lowered `vision.max_tokens` `512 → 256` across all 12 Qwen4 configs (4× lower ViT activation RAM) and bumped `--vram-reserve-mib` `128 → 160` on `agent-venus` & `uni-merge-qwen4`.
- **Documentation:** Rebuilt `README.md` in Wu-Tang Tiger Style with 4 custom dark-mode SVG infographics (`docs/assets/{hero-banner,speed-progression,memory-architecture,efficiency-and-slots}.svg`) and Mermaid decode pipeline diagram; updated `CHANGELOG.md`, `STATUS.md`, and `AGENTS.md`.

## [1.0.5] - 2026-12-31 (Zero-Copy Host-Mapped MTP Experts — `+34%` Prefill & `73.7%` VRAM Hit Rate)

### Added & Optimized
- **Zero-copy mapped pinned host RAM for MTP draft experts (`STRATA_MTP_EXP_HOST=1`, `engine/include/strata/core/mtp.hpp`, `engine/src/core/mtp.cpp`, all 12 active Qwen4 configs):**
  - Places MTP's `216 MiB` Q2_0 expert table in `cudaHostAllocMapped` pinned host RAM (`0 MiB` VRAM, 100% bit-exact via the same GPU MoE kernel, cleanly skipped by `experts_lend`/`experts_reclaim`), freeing `+216 MiB` (`~+195` main expert cache slots) on 4 GB `gfx1034`.
  - **Verified A/B on `ratatoskr` (`agent-venus` QuantWise v4.1 Medium, `--kv-resident 20480`):** 2.2K PP jumped **`+33.9%` (`234.2 → 313.6 tok/s`)** via full single-pass `layer-major` borrow, decode expert cache hit rate climbed to **`68.2% – 73.7%`**, and 3-prompt avg TG improved **`+1.2%` (`24.83 → 25.13 tok/s`)**.
  - Also A/B verified `--kv-resident 8192` (`25.50 tok/s` avg TG, `29.7` peak, `99.1–99.4%` VRAM KV hit); kept `--kv-resident 20480` paired with `STRATA_MTP_EXP_HOST=1` for the best combined PP + TG balance.

## [1.0.4] - 2026-12-31 (VRAM Cache Uplift, Cross-Session Expert Survival, MiniCPM-o 5.5, Uni-Merge & QuantWise v4.1)

### Added (VRAM Caching, Multimodal, Models & Plugins)
- **Cross-session VRAM expert survival tracker (`engine/include/strata/core/expert_survival.hpp`, `engine/src/core/expert_survival_test.cpp`, `engine/src/program/generate.cpp`, `terminal/tools/hot_experts.py`):**
  - Persists `<pack>/expert-profile.bin.history` on periodic saves and clean shutdown/model switch (idempotently within each session so a long session counts once) and re-ranks `expert-profile.bin` by cross-session survival count → current residency → cumulative heat → prior rank so always-hot experts load into VRAM from turn 1.
  - Enabled `--expert-profile-save` across all 12 active Qwen4/Swift/Agent-Venus/Uni-Merge configs (`expert_survival_test: OK`; 2-session verification on `agent-venus` confirmed `953/1,144` (`83.3%`) VRAM experts surviving `2/2` sessions).
- **Proportional + additive LFU hysteresis for VRAM expert swaps (`engine/include/strata/core/adapt_hysteresis.hpp`, `engine/src/core/adapt_hysteresis_test.cpp`, `engine/src/program/generate.cpp`):**
  - Replaced flat `+1.5` additive eviction margin with `max(adapt_min_gain, victim * adapt_hyst_frac)` (default `0.25`, configurable via `--adapt-hyst-frac` / `STRATA_ADAPT_HYST_FRAC`), preventing warm-expert ping-pong on multi-topic sessions (`adapt_hysteresis_test: OK`; `+1.4%` avg TG across 3 diverse topics on `ratatoskr`, 3/3 wins).
- **Hyper-connection Q8 requantization rollout (`STRATA_HC_REQ8=1`, all Qwen4 configs):**
  - Requantized BF16 hyper-connection projections to `int8 + fp32/32`, reclaiming `~280–300 MiB` VRAM (`+47%` more expert cache slots, up to `1,039–1,144` slots and `65–70%` decode cache hit rate; `qwen4-quasar` `26.0 avg / 29.2 peak tok/s`, `swift-quasar` `26.0 avg / 27.6 peak tok/s`).
- **`MiniCPM-o 5.5 35B-A3B` + multi-token media template handling (`terminal/setup.py`, `terminal/serve/{server,frontend}.py`, `engine/include/strata/vision/vit_geometry.h`, `terminal/strata-minicpmo-5.5.json`):**
  - Added `minicpmo-5.5` (`qwen35moe`, `bartowski/MiniCPM-o-5_5-GGUF` `IQ2_XS` + vision projector), multi-token `(<image>./</image>)` marker replacement, `MEDIA_LITERAL_TAGS` escaping, and `VIDEO_PARTS` frame expansion (`141/141` vision tests + `31/31` parser/frontend tests + live image & 2-frame video PASS; `225.9 tok/s` PP, `27.6 tok/s` TG).
- **New & upgraded Qwen4/Swift models (`terminal/strata-*.json`):**
  - Added `uni-merge-qwen4` (`phantomic12/Uni-Merge-Qwen4-35B-A3B-GSQ-RCO-GGUF` `Q2_K_XL` + `Strata_mtp` + `Q8_0` mmproj, `--spec 2` after `n=0..4` MTP sweep: **`252.9 tok/s` PP, `25.1 avg / 27.8 peak tok/s` TG**, `1,039` VRAM slots, vision verified).
  - Upgraded `agent-venus` to `Kataguru-Agent-Venus-35BA3B-QuantWise-v4.1-Medium.gguf` (`13.37 GiB`) + compact `mmproj-Agent-Venus-35BA3B-Q8_0.gguf` (`586 MiB`, `idle_s: 30`) and removed `venus-cvec-v2-pca`: **`235.0 tok/s` PP (`+33.5%`), `25.4 avg / 28.8 peak tok/s` TG (`+12.9%`)**, `68.0–70.2%` VRAM cache hit rate.
  - Upgraded Qwen4/Swift uncensored LoRA to `nchapman/Qwen4-35B-A3B-Heretic-LoRA` v2, stripped `qwen4-` prefix from Swift aliases, added `swift-heretic` (`Heretic:0.7`) and `swift-heretic-pi` (`Heretic:0.7 + Pi:0.8`), and removed 6 duplicate/orphaned Qwen4 configs (`strata-qwen4{,-64k,-nothink,-linux-optimal,-abliterated,-swift}.json`, aliasing `qwen4`/`swift` to `qwen4-quasar`/`swift-quasar`).
- **Pi Roam inference monitor plugin (`plugins/pi-roam-inference-monitor/`):** Packaged the native Pi Roam v1 `ron.inference-monitor` plugin matching the `uStrata` Web UI `#monitor` layout (6-badge model card, 9-metric sparkline grid, 270° context donut gauge, `GaugeIcon` SVG, 17/17 tests PASS).
- **Host rename (`turing` → `ratatoskr`):** Updated all repo references and configs.

### Fixed (`q4_lite` Long-Context Stability)
- **Bounded `spill_live_direct()` RAM usage at 80K+ context (`engine/src/program/generate.cpp`):** Trimmed checkpoints before calling `conversation_snapshot_sources()` during direct-to-SSD conversation spills (keeping at most the single deepest checkpoint when RAM allows, falling back to `0`-checkpoint live-only spill, or cleanly skipping when `MemAvailable < peak + min(floor, 256 MiB)`) with `progress_beat()` heartbeats. Eliminates the 6-checkpoint `~2.5 GiB` RAM-copy explosion that previously thrashed 16 GiB hosts into `3.3 GiB` swap and tripped the 60 s watchdog (`SIGABRT`) when switching/compacting at 85K context (verified on `ratatoskr`: `0` swap growth, `DMESG_DELTA=0`, `0`-ckpt live spill in `248 ms`).

### Optimized (Caldera RDNA 2 HIP Cherry-Picks — `strata_poly_lib`)
- **System-scope HIP doorbell atomics (`engine/src/poly/kernels.cu`, `engine/src/kernels/cuda/{elementwise,verify_kernels}.cu`):** Replaced redundant `__threadfence_system()` + `volatile` polling in both `strata_poly_lib` (`bell_ring_kernel` / `bell_add_kernel`) and `q4_lite` (`doorbell_ring_kernel`, `doorbell_wait_kernel`, `doorbell_publish*_kernel`, `copy_rows_from_mapped_kernel`, `strata_wait_flag_ge_bounded`) with `__hip_atomic_store(..., __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)` and `__hip_atomic_load(..., __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)` (verified on `ratatoskr`: Inkling 2 Mini `1.5K` `160.4 tok/s` PP / `12.3 tok/s` TG, `agent-venus` `2.0K` `250.1 tok/s` PP, `0` faults).
- **16-byte aligned `ds_read_b128` LDS loads in Gemma 4 RDNA 2 FlashAttention (`engine/src/poly/hip_fa_r2d.cuh`):** Updated `VSTR` for `D=256` from `BC + 2` to `BC + 8` (`28 KiB <= 32 KiB`, preserving 2 WG/CU occupancy) and replaced 8× `ds_read_b32` with 2× `uint4` (`ds_read_b128`) on every `P × V` tile (verified on `ratatoskr`: `123.3–143.1 tok/s` 1.5K–6.1K PP, `24.1–26.4 tok/s` TG, `0` faults).
- **Branchless `__builtin_amdgcn_perm` FP8 E4M3 dequant (`engine/src/poly/inkling2.cu`):** Replaced divergent `__constant__ float kE4m3Lut[256]` lookup in `e4m3_val()` with a zero-memory-traffic register-LUT converter (256/256 bit-exact parity, eliminating constant-cache waterfall stalls on `--kv fp8`).

## [1.0.3] - 2026-12-29 (Long-Context & Multi-Turn Layer-Major Borrow Cliff Fix)

### Fixed & Optimized
- **Eliminated `1,024..3,071`-token `STRATA_LM_BORROW` prefill cliff (`engine/src/program/generate.cpp`):**
  - Lowered the `STRATA_LM_BORROW` (`set_lm_borrow`) activation threshold from hardcoded `tokens >= 3072` to `std::max<int64_t>(lm_borrow_min, 2 * want_p)` (`1,024` tokens by default, matching `Prefill::lm_prepare`'s `min_s = 2 * m.T`; overrideable via `STRATA_LM_BORROW_MIN`).
  - Previously, `1,024..3,071`-token prompts and multi-turn coding-agent deltas skipped `xcache` slot `[32, first)` borrowing and relied on unallocated free VRAM (`free_b - 96 MiB`). Once long-context QSA buffers dropped free VRAM below `123 MiB` (around `~50K` context with `--vram-reserve-mib 256`, or from token `0` with `--vram-reserve-mib 128`), `layer-major` turned off completely and collapsed to `512`-token chunked prefill (`120.7 tok/s`); below `50K` context, `1,537..3,071`-token deltas split into two PCIe passes instead of one.
  - Tracked `PfPart::lent_lm` across the `!p.lent.empty()` loan-reuse check so multi-segment prompts (e.g. short prefix segment followed by a `>= 1,024`-token segment) cleanly upgrade to `lm_borrow`, and cleared `set_lm_borrow(nullptr, 0)` inside `refill_wait()` when lent slots are restored from the host arena before decode.
  - **Verified on `ratatoskr` (`gfx1034`, `agent-venus` VAL-APEX 128K):** `2,711`-token multi-turn delta ran in **1 `layer-major` super-chunk at `273.3 tok/s` (`9.92 s`, `286.6 tok/s` `lm_run`) vs `120.7 tok/s` (`23.80 s`) before (`2.26×` faster)** with full decode expert-cache hit rate restored (`44.7%` + `8.3%` PCIe); `2,345` cold tokens ran at **`261.1 tok/s`** (`280.3 tok/s` `lm_run`), and `4,985` cold tokens ran at **`333.9 tok/s`** (`345.1 tok/s` `lm_run`).

## [1.0.2] - 2026-12-29 (P0/P1 Scheduling Uplift: HIP Poly Doorbell, Gemma 4 VRAM/Threading, Double-Buffered Spill & HTTP Proxy Hardening)

### Added & Optimized (P0 — `strata_poly_lib`)
- **HIP Coherent Mapped-Memory Doorbell (`engine/src/poly/engine.cpp`, `kernels.cu`, `kernels.hpp`, `terminal/strata-inkling-2-mini*.json`):**
  - Enabled `bell_on()` and `bell_serve()` on HIP (`gfx10+`/`gfx11+`/`gfx12+` and `gfx90x`) using `hipHostMallocMapped | hipHostMallocCoherent` for `h_bell_`, `h_x_`, and `h_cpu_`, acquire/release atomics with throttled `cudaEventQuery`, `volatile` payload writes + `__threadfence_system()` in `bell_ring_kernel`, and `__builtin_amdgcn_s_sleep(8)` in `bell_add_kernel` (eliminating 48 per-layer `hipEventSynchronize` stalls/token on looped-core Inkling 2 Mini).
  - Added `--lookup 3` across all 4 `strata-inkling-2-mini*.json` profiles (activating `halves_` + 8-row AVX2 `cpu_iq8` on repeat spans at zero extra VRAM slot cost).
  - **Verified on `ratatoskr` (`gfx1034`, 128K `q4_0` KV, `DMESG_DELTA=0`):** Decode TG rose **`+13.7%` (`12.10 → 13.76 tok/s` median, peak `14.21`)**, 1K PP `112.6 → 114.7 tok/s`, identical greedy output.
- **Gemma 4 26B Small-Card Staging, Physical-Core Threading, Heat-Ranked `pin_mmap` & Idle-Gated `mapper_` (`engine/src/poly/{engine.hpp,engine.cpp,cpu_experts.hpp,cpu_experts.cpp}`, `terminal/strata-gemma4-26b*.json`):**
  - Defaulted `stage_mib` to `128` (instead of `2048`) on `<= 6 GiB` VRAM cards when `STRATA_VMM_RELEASE_WITH_ADDRESSES` disables stage lending, and added `--stage-mib 128 --threads 5` to all 4 Gemma 4 profiles — reclaiming **`+88` VRAM expert cache slots (`257 → 345`, `+34.2%`, `820 → 1,100 MiB`)**.
  - Capped `default_threads()` on `<= 8`-core SMT hosts to `phys` (`+1` when `draft_` uses `halves_` launch overlap) and added physical-core-first worker thread pinning in `poly::Workers` (`STRATA_POLY_PIN_THREADS=0` rollback) without restricting the main thread's CPU mask inherited by lazy rocBLAS worker threads.
  - Ranked `Engine::pin_mmap()` layers under `STRATA_POLY_PIN_MAX_MIB` by outside-VRAM routing miss heat (`prior_ + use_`) per byte, enabled `mapper_` background readahead for unpinned layers when `mmap_pinned_partial_` is true, and paused `map_pages()` whenever `!lock_idle_` so background warming never contends with active DDR3 decode/prefill.
  - **Verified on `ratatoskr` (`gfx1034`, 128K `int8` KV, MTP `win=2`, `DMESG_DELTA=0`):** Decode TG rose **`+9.8%` (`25.50 → 28.00 tok/s` median, peak `29.07`)** and 1K PP rose **`193.1 → 198.6 tok/s`**.

### Fixed & Optimized (P1 — `q4_lite`, `strata_poly_lib`, Serving & Profiles)
- **Inverted `down`-Projection Loop Order (`engine/src/poly/cpu_experts.cpp`):** Inverted `d_tasks` from `r`-over-`u` (`16 × n_run` random mmap jumps) to `u`-over-`dr` (`n_run` sequential 16-row streams into L1-resident thread-local scratch while preserving exact `j = 0..n-1` IEEE-754 summation order). Verified `4,000/4,000` checks in `poly_workers_test` and `13/13` formats in `poly_cpu_iq8_test` (`0` failures).
- **Double-Buffered Async `FileSink` I/O & Non-Durable Ephemeral Spill (`engine/src/core/conversation_file.cpp`, `conversation_spill.hpp`):** Upgraded `FileSink` to double-buffer two `16 MiB` aligned blocks with a lazy background writer thread (overlapping GPU/host KV extraction + XXH3 hashing with `O_DIRECT` SSD writes; `67.56 MB` `SAVE` in `140.2 ms` / `482 MB/s` on `ratatoskr`) and set `durable = false` + `progress_beat()` on `ConversationSpill::put()`. Passed `394/394` checks across `conversation_file_test`, `conversation_spill_test`, and `session_save_reclaim_test`.
- **`STRATA_PARTIAL_PIN_GIB` Enforcement & Boundary Alignment (`engine/src/core/expert_source.cpp`):** Wired `STRATA_PARTIAL_PIN_GIB` into `FileExpertSource`'s Linux `paced` branch and fixed the expert-boundary clamp to test `w` rather than `got`.
- **`ExternalHttpEngine` FIFO Serialization, Lifeline, Mid-Prefill Cancellation & Multi-Round MCP (`terminal/serve/http_backend.py`, `server.py`, `test_http_backend.py`):**
  - Serialized single-slot external HTTP requests under `svc._inference_fifo` (preventing concurrent races with `llama-server --parallel 1` and `Service.switch_model()`), spawned backends via `lifeline.popen(..., role="engine")`, scaled default `request_timeout_s` with `max_context` (`2048s` at 128K), added 250 ms socket polling for prompt mid-prefill disconnect cancellation, added multi-round OpenAI `strata_mcp` tool execution, and honored `"idle_s"` fallback in `Vision`. Passed `59/59` Python server unit tests.
- **Launch Profiles & `ministrata` CLI Cleanup (`terminal/strata-*.json`, `ministrata`):**
  - Restored `"STRATA_MOE_SKIP": "fast"` in `terminal/strata-qwen4-swift-pi.json` (**verified `+12.6%` live TG uplift on `ratatoskr`: `23.89 → 26.91 tok/s` median, peak `30.58`**).
  - Added `"STRATA_HEAD_Q4": "1"` + prompt/conversation cache flags to `strata-qwen4-{swift,abliterated,linux-optimal}.json`; removed `-29.6%` / `-10.8%` / `-7.7%` `STRATA_GDN_HEAD` / `STRATA_SMALL_UNR` / `STRATA_ATTN_LANECELL` regressions and stale `/home/jerr` paths from `strata-qwen4{,-nothink,-64k,-gfx90c}.json`; and added current 128K flagship models and HTTP `-m` preflight checks to `ministrata`.

## [1.0.1] - 2026-12-29 (SSD Spill Watchdog Fix & `ccache` Build Support)

### Fixed
- **Direct-to-SSD spill watchdog heartbeat (`engine/include/strata/core/conversation_spill.hpp`):** Wired `SessionWriteOptions::progress` in `ConversationSpill::put_streamed` to call `strata::core::progress_beat()` on every chunk written and set `opts.durable = false` (ephemeral spill directories are cleaned on restart), eliminating 60 s watchdog `SIGABRT`s when spilling 80K+ token (~1.1 GB) conversations to SATA SSD during compaction.
- **Automatic `ccache` support (`build.sh`):** Passes `-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache` automatically when `ccache` is installed.

## [1.0.0] - 2026-12-29 (Hot-Path Audit, v1.0 Hill-Climb & Release Packaging)

### Fixed
- **`qsa_decode_attn.cu` (`DP4A` Q4_0 alignment & LDS alignment):** Replaced unaligned 8-byte `uint2` global load on 2-byte-aligned `block_q4_0::qs` (`sizeof(block_q4_0) == 18`, `qs` at `+2`) with aligned 4× `uint16_t` loads, and upgraded `sq_i8` shared memory from `__align__(4)` to `__align__(16)` for `uint2` LDS loads.
- **`conversation_spill.hpp` (`put_streamed` budget safety):** Added `UINT64_MAX` overflow guard before margin addition and an over-cap single-entry drop guard so `budget_.used` can never exceed `budget_.cap` if a streamed file exceeds its estimate.
- **`native_head.cpp` (`STRATA_HEAD_Q4=1`):** Added `(n_in % 256) == 0` guard before Q5_K/Q6_K → Q4_0 requantization so non-256-multiple hidden dimensions cannot truncate.
- **Verified:** `platform_memory_test`, `conversation_copy_streams_test`, `auto_cache_test`, and `poly_cpu_iq8_test` all PASS (`4/4`), plus live adversarial stress test on `ratatoskr` (`13,738`-tok needle recall at `305.6 tok/s`, 5-turn conversation switching, 5-request mid-stream abort storm, 4-client concurrent burst, 384-tok high-temp sustained decode — **0 crashes, 0 swap growth, 0 `dmesg` GPU/TTM faults**).

### v1.0.0 Hill-Climb Uplift
- **Auto-disarm `STRATA_PREFILL_CPU_SHARE=auto` on tight RAM (`prefill.hpp`, `prefill.cpp`, `generate.cpp`):** When `share_default_ok()` detects `< 3.0 GiB` free RAM headroom, `STRATA_PREFILL_CPU_SHARE=auto` now automatically disarms itself (`Prefill::disarm_cpu_share_auto()`) instead of warning and risking `[TTM] Buffer eviction failed` swap stalls.
- **`STRATA_MOE_SKIP=light` Rollout (11 Qwen4/Swift/Quasar/`agent-venus` configs; `qwen4-swift-pi` stays `fast`):** Passed 4/4 accuracy gate (`math`, `code`, `json`, `logic`) on `agent-venus` with **`+5.7%` decode** (`21.32 → 22.53 tok/s`, `-2.17 s` gen, `0` extra VRAM).
- **VRAM Expert Cache Reclaim (`terminal/strata-agent-venus.json`, `--vram-reserve-mib 384 → 256`):** Reclaimed **`+104` VRAM expert slots** (`406 → 510`, `162 MiB` free VRAM after graph capture), lifting 3.3k PP **`+7.4%`** (`283.8 → 304.8 tok/s`) and 256-tok code decode **`+10.3%`** (`21.27 → 23.47 tok/s`).
- **Offline CI Check (`tools/ci_check.sh`):** Validates shell syntax (`bash -n`), all 34 tracked `terminal/strata-*.json` configs, and fast C++ `ctest` targets.
- **Final Soak Verification (`agent-venus`, `PID 385119`):** 13,735-tok needle recall at **`352.6 tok/s` PP** (`38.95 s`, `COBALT-4419` PASS), 3× mid-stream aborts + recovery PASS, 4-client concurrent burst PASS, 256-tok code decode **`23.31 tok/s`**, **`0` `dmesg` faults**, swap flat at `127 MiB`.

### Packaging & Documentation
- **End-user `README.md`:** Rewritten with clear requirements, 3-option Quick Start (Arch `PKGBUILD`, non-Arch `install-linux.sh`, Windows `install.ps1`), Web UI & OpenAI/Anthropic API examples, concise performance table, and host-tuning/troubleshooting guide.
- **Arch Linux package (`packaging/arch/PKGBUILD`, `.SRCINFO`):** Bumped to `0.9.0alpha` (`alpha-0.9`), switched to the unified `strata` build (symlinking `ustrata-poly -> ustrata`), installed `CHANGELOG.md` and `STATUS.md`, and added `%h/.models` to `ustrata.service` `ReadWritePaths`.
- **Non-Arch Linux installer (`install-linux.sh`):** Added distro-aware installer supporting Ubuntu/Debian (`apt`), Fedora/RHEL (`dnf`), openSUSE (`zypper`), and generic Linux (`--install-deps`, `--models`, `--no-vision`, `--install-service`).
- **`build.sh`:** Fixed unbound `HIP_BACKEND_FLAGS` error under `set -u` on `gfx1034` and switched `all`/`q4lite` to build the unified `strata` (`-DSTRATA_BUILD_POLY=ON`) + `tune_rocblas` binary.

## [0.16.6] - 2026-12-29 (Direct-to-SSD Streamed Conversation Spill, `Agent-Venus` VAL-APEX MiniPlus V3, `--pcie-frac 0.25` Rollout & DFlash2/MoEShift Audit)

### Added & Fixed
- **Direct-to-SSD Streamed Conversation Spill (`engine/include/strata/core/conversation_spill.hpp`, `engine/src/program/generate.cpp`):**
  - Added `ConversationSpill::put_streamed(...)` and `spill_live_direct(...)` so conversations that exceed `--conversation-cache-mib` or fail the physical RAM admission gate stream their live K/V straight to the SSD spill tier via `session_file_write` (zero host K/V copy) instead of being dropped (`skip parking`).
  - Added `--conversation-cache-min-free-mib 384` (replacing the 2,560 MiB default that exceeded 16 GiB host free RAM with 12+ GiB experts loaded) across `strata-agent-venus.json` and all 12 active `qwen4`/`quasar`/`swift` profiles.
  - **Verified A/B (3.3k-token Conversation A -> B -> A switch on `agent-venus`):**
    - Baseline (before): Turn A2 skipped parking (`0` reused, `10,702 ms` full re-prefill, `14.33 s` wall).
    - RAM park (`256 MiB`, floor `384 MiB`): parked in `74.9 ms`, restored `3,333` tokens in `31.7 ms` (**`5.83 s` wall, `2.46×` faster**).
    - Forced direct-to-SSD spill (`64 MiB` RAM cap): streamed `151 MiB` to SSD in `1.12 s`, read back in `1.28 s` (`3,333` reused, **`7.09 s` wall, `2.02×` faster**, identical greedy output).

### Tuned & Upgraded
- **`Agent-Venus-35BA3B-VAL-APEX-MiniPlus-V3` (`terminal/strata-agent-venus.json`):** Replaced uniform `IQ2_M` (`10.20 GiB` experts) with `IsValorum/Agent-Venus-35BA3B-VAL-APEX-MiniPlus-V3-GGUF` (`12.19 GiB` experts: `Q4_K` attn/gates, `IQ3_S` layers 0–9 & 30–39, `IQ3_XXS` layers 10–29, `622` GPU expert cache slots); passed 3/3 accuracy checks (math/code/JSON) with faster 3-prompt wall time (`32.56 s` vs `34.90 s`) and `1.03 GiB` available RAM.
- **`--pcie-frac 0.25` Rollout (all 13 `agent-venus`/`qwen4`/`quasar`/`swift` profiles, plus `--prefill-mode auto` & `STRATA_Q4_CPU_IQ8=1` where missing):**
  - `agent-venus`: 3.3k PP `309.6 → 315.7 tok/s`, decode `18.2–19.8 → 19.3–20.7 tok/s` (`-1.55 s` wall).
  - `qwen4-swift-quasar`: 3.3k PP `319.1 → 324.1 tok/s`, decode `20.3–24.5 → 22.1–27.5 tok/s` (`+7–12%`, `-1.79 s` wall).
  - `STRATA_PREFILL_CPU_SHARE=0.30` showed no gain over `auto` (kept `auto` on smaller quants).
- **`Agent-Venus` VAL-APEX 16 GiB RAM / 4 GB VRAM stability guard (`terminal/strata-agent-venus.json`):** Because `VAL-APEX-MiniPlus-V3` experts use `12.19 GiB` of host RAM (leaving `~1.0–1.2 GiB` free), set `STRATA_PREFILL_CPU_SHARE=0`, `--vram-reserve-mib 384` (`291 MiB` free VRAM after graph capture vs `98 MiB`), and `STRATA_PARTIAL_PIN_GIB=6.0` to eliminate `[TTM] Buffer eviction failed` swap thrashing on multi-thousand-token prompts (verified: `538 tok` PP `115.0 tok/s` / `20.4 tok/s` TG; `3,791 tok` PP `266.8 tok/s` / `18.9 tok/s` TG, `0` TTM/OOM events).

### Evaluated & Ruled Out on `gfx1034`
- **MTP sweep (`agent-venus`):** Verified `--spec 3 --spec-min-p 0.50` (`37.80 s` wall, `73.1%` accept, `19.4–21.9 tok/s`) beats `--spec 4` (`38.67 s`) and `--spec-min-p 0.40` (`38.52–39.77 s`).
- **DFlash2 on `qwen4-swift-quasar` & `qwen4-quasar` (`RadixArk/Qwen4-35B-A3B-Dflash2`, `quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent` packed `--q4_0 --q4_0-selector`):** Ran cleanly (`356 MiB` drafter + `116.8 MiB` draft head), but stole `~195` VRAM expert cache slots (`636 → 441` on Swift, `644 → 452` on Quasar), dropping cache hit rate by `8–10%` and trailing MTP by `11–13%` (`35.25 s` vs `31.69 s` on Swift; `36.28 s` vs `32.12 s` on Quasar). Kept MTP.
- **`STRATA_SPEC_COST=1` Rollout (`terminal/strata-*.json`, all 12 Qwen4/Swift/Quasar/`agent-venus` MTP profiles) & Demiurge Depth-Shift Audit:**
  - Enabled built-in cost-aware calibrated MTP windowing (`STRATA_SPEC_COST=1`, `DraftPolicy::keep_draft`) across all 12 MTP profiles at `--spec 3`.
  - **4-prompt greedy A/B (`agent-venus`, 768 tok: code, prose, JSON, refactor):** stock `STRATA_SPEC_COST=1 --spec 3` won **4/4 prompts** (`19.85 → 20.64 tok/s`, **`+4.0%`**, `+1.4%` to `+7.6%`, `38.48 s → 37.02 s` gen, `0` extra VRAM). `--spec 4` regressed (`19.69 tok/s`, extra verify graph VRAM + DDR3 miss cost). Prototyped `Aero-by-AI/demiurge` per-answer depth-shift logit formula (`20.45 tok/s`, `+3.0%`, won `refactor` at `20.94` but trailed stock `STRATA_SPEC_COST=1` on 3/4 prompts) — reverted prototype, kept stock `STRATA_SPEC_COST=1`.
- **`unsloth/Qwen4-35B-A3B-GGUF` 12/28 Dynamic v3.5 `UD-Q2_K_XL` (`15.05 GiB` shard 1, `12.36 GiB` experts: `IQ3_XXS`/`IQ3_S`/`IQ4_XS`):** Packed and A/B-tested head-to-head against `qwen4-quasar` (`QUASAR-Q2_K_XL`) on `ratatoskr` (`0` faults, `332.5` vs `336.1 tok/s` 3.7k PP, `-4.3%` reasoning chars), but regressed decode **`-25.7%`** (`18.66` vs `25.12 tok/s`) and short TTFT (`2.5–2.8 s` vs `1.3–1.5 s`) due to larger 3/4-bit experts over DDR3 and tighter 16 GB RAM headroom (`485 MiB` free). Kept `QUASAR-Q2_K_XL` as base `qwen4`.
- **`STRATA_ADAPT_FETCH=1|2`:** Confirmed no-op on HIP megakernel path (identical hit counts across `0/1/2`); left off.

## [0.16.4] - 2026-12-27 (Remaining Uplift Pass: `--kv-grow` VMM-Hole Fix, Gemma 4 `PIN_MAX_MIB=3072` + `--head-requant q4_0`, `STRATA_CPU_SORT_EXPERTS=1`)

### Fixed
- **Qwen4 `--kv-grow` + `--prefill-mode auto` VMM unmapped-hole fault (`5108d3b`, `engine/src/program/generate.cpp`):** Clamped both the tail loan (`first >= kvg.top`) and `STRATA_LM_BORROW` (`lm_end <= min(first, kvg.lo)` + per-chunk `VmmRange::mapped(c)` verification) so prefill never borrows across the unmapped `[kvg.lo, kvg.top)` hole created by `kvg_ensure()`. Verified fault-free across **4k (`315.6 PP / 23.20 TG`), 18k (`360.7 / 22.00`), 34k (`365.1 / 24.90`), and 48k (`360.6 / 23.00`)** with 4/4 exact needle retrieval and `DMESG_DELTA=0`. Default 128K JSON profiles retain `--kv-resident 20480` (beats `--kv-grow` on `short`: `23.70` vs `22.20 TG` and preserves full 128K context).

### Added & Tuned
- **Gemma 4 `STRATA_POLY_PIN_MAX_MIB=3072` + `--head-requant q4_0` (`6145877`, all 4 `terminal/strata-gemma4-26b*.json`):**
  - Pin-cap sweep (`0 / 2048 / 3072 / 4096 / 5120 / 6144 MiB`) identified **`3072 MiB`** as the sweet spot: cold 4k PP **`54.7 → 163.7 tok/s` (`3.0×`)**, 4k TG **`12.20 → 21.00 tok/s` (`+72%`)**, CPU vision `21–39s`, `DMESG_DELTA=0`.
  - `--head-requant q4_0` freed `+0.2 GiB` VRAM (**`+57` VRAM experts**: `200 → 257`), lifting short PP **`+46.2%` (`14.3 → 20.9`)** and decode TG **`+8.0%` (`22.60 → 24.40`)** with bit-identical math and `DMESG_DELTA=0`. (Skipped on `inkling-2-mini`, where `IQ2_XXS` `output.weight` is already smaller: `-6` experts, `-1.9%` TG.)
- **Address-Sorted CPU Expert Dispatch (`228dba8`, `engine/src/kernels/cpu/pool.cpp`, `STRATA_CPU_SORT_EXPERTS=1` default / `=0` rollback):** Sorts `ExpertJobMulti` by weight `blob` address before Haswell DDR3 CPU-pool dispatch (`100%` bit-exact): **`+7.8%` `short` TG (`21.80 → 23.50`)**, **`+5.1%` `long4k` PP (`296.1 → 311.2`) / `+1.9%` TG (`21.20 → 21.60`)**, `DMESG_DELTA=0`.
- **Non-uniform VRAM expert budget audit (WS6):** Confirmed both `strata` (`xcache` global profile rank + online `--adapt-swaps`) and `strata-poly` (`fill_expert_cache()` global `value`-ranked `Cand` allocator) already allocate VRAM expert slots non-uniformly across layers.

## [0.16.3] - 2026-12-27 (Multi-LoRA Stacking, 4-LoRA `qwen4-swift-omni`, Inkling 2 QUASAR-QAT `IQ2_XXS` & New LoRA Profiles)

### Added
- **Load-time Multi-LoRA Stacking (`1b92f48`, `engine/src/core/native_dense.cpp`, `engine/src/program/generate.cpp`, `engine/src/poly/{engine.hpp,engine.cpp,main.cpp}`):**
  - Repeatable `--lora path[:scale]` CLI flag (and `;`-separated `STRATA_LORA` env var) in both `q4_lite` (Qwen4) and `strata_poly_lib` (Gemma 4, Inkling 2, Mellum, MiniCPM5, Nemotron-H).
  - All matching LoRA deltas accumulate in FP32 in a single pass before one requantization step — **0 extra runtime overhead** and **0 extra quantization error** compared to a single LoRA.
- **4-LoRA `qwen4-swift-omni` Profile (`terminal/strata-qwen4-swift-omni.json`, aliases `swift-omni` / `qwen4-swift-stack`):**
  - Combines `Qwen4-35B-A3B-Uncensored-LoRA-F16.gguf:1.0` (`52/52` tensors) + `Qwen4-35B-A3B-pi-adapted-lora-F16.gguf:0.8` (`40/40`) + `Qwen4-35B-A3B-Cyber-LoRA.gguf:0.6` (`56/84`) + `SelfForge-35B-Gen6-F16-LoRA.gguf:0.6` (`38/126`) on `Swift-Qwen4-35B-A3B-QUASAR-Q2_K_XL` (128K, MTP3, Vision, `STRATA_HEAD_Q4=1`, `STRATA_Q4_CPU_IQ8=1`).
- **Inkling 2 Mini QUASAR-QAT `IQ2_XXS` & New LoRA Profiles (`efc6c3d`, `d65e8af`, `dfd848d`):**
  - Upgraded Inkling 2 Mini base quant to `QUASAR-QAT/Inkling-2-Mini-GGUF` `IQ2_XXS` (`7.90 GiB`, **`+61` VRAM experts** `516 → 577`, `205.6 PP`).
  - Fixed `terminal/tools/peft_lora_to_gguf.py` for `.linear` suffix and `attn.wo_ud` Inkling-2 PEFT keys.
  - Added `inkling-2-mini-cyber` (`3.3 MB` LoRA), `inkling-2-mini-uncensored` (`423 KB` LoRA), `gemma4-26b-uncensored` (`11 MB` LoRA), `gemma4-26b-gutenberg` (`142 MiB` `jir88/Gemma4-Gutenberg-26B-A4B-lora-F16-GGUF`, `205/205` tensors), and `gemma4-26b-gutenberg-uncensored` (2-LoRA stack) — **22 live 128K profiles** total.

### Fixed
- **`strata-poly` LoRA + MTP draft-model collision (`ffc8510`, `engine/src/poly/engine.cpp`):** Restricted `--lora` merging in `upload_as()` to main-model tensors (`&home(*t) == gg_.get()`) so LoRAs containing `blk.0.attn_q.weight` no longer collide with Gemma 4's MTP draft model (`dg_`).
- **Gemma 4 long-prompt `copy2: out of memory` (`be9da55`, `terminal/strata-gemma4-26b*.json`):** Bumped `--vram-reserve-mib 192 → 256` across all 4 Gemma 4 profiles (`154 MiB` free VRAM after a 4,429-token prompt vs `52 MiB` before).

### Ported & Gated (`KyokoTanaami/strata-relic` evaluation on `gfx1034` / Haswell, `DMESG_DELTA=0`)
- **Kept — Bit-exact AVX2 `IQ3_S` unpacker (`engine/src/quant/x86/iq3_s_avx2.inl`, `x86_dots.inc`, `iq_avx2.cpp`, `iq_avx2_rows.inl`):** **`+8.7%`** faster Haswell `i7-4790` microbench (`151.33 → 139.17 ms`, `2.38 → 2.59 GB/s`, bit-exact) while deduplicating 90 lines; E2E flat within noise (`short` `23.30`, `long4k` `21.90`, `copy` `26.60`, `0` faults).
- **Kept — Aligned 8-byte `Q8_0` `AlignedQ8Pair` loads (`engine/src/kernels/cuda/native_mmvq.cu`, `STRATA_Q8_ALIGNED_PAIR=1` default):** Uses two aligned `uint2` loads + bit-align for `Q8_0` 2–4 column dense projections (`short` `23.30` peak `23.90`, `long4k` `22.00`, `copy` `26.90`, `0` faults).
- **Rejected — Per-token PLE partial-prefetch reuse (`ple_reader`/`ngram`):** Regressed all 3 workloads (`-1.7%` to `-3.3%` TG) by losing cross-token SSD page deduplication/sorting on `--spec 3`; reverted.
- **Rejected — Wide suffix copy windows (`--lookup-max-t 12`):** Lifted `copy` `+3.7%` (`27.00 → 28.00`), but regressed `long4k` `-5.0%` (`22.10 → 21.00`) from `~35 MiB` extra HIP graph VRAM; kept default `T <= 5`.

### Verified (RX 6400 `gfx1034` + Haswell `i7-4790`, `DMESG_DELTA=0`)
- **Multi-LoRA smoke tests (3/3 PASS):** Qwen4 `pi+uncensored` (`25.50 TG`), Qwen4 `pi:0.8+cyber:0.7` (`20.10 TG`), Inkling 2 Mini 3-LoRA `pi+cyber:0.8+uncensored` (`10.50 TG`).
- **4-LoRA `Swift-Qwen4` (`uncensored` + `pi` + `cyber` + `selfforge`) coherence experiment (math / code / cyber, `temp=0.0`, `DMESG_DELTA=0`):**
  - **Balanced (`1.0 / 0.8 / 0.6 / 0.6`, shipped as `qwen4-swift-omni`):** **3/3 PASS** — math **`26.00 tok/s`** (`500`, clean one-line verification), code **`23.50 tok/s`** (4-line order-preserving `dedup(xs)`), cyber **`20.30 tok/s`** (accurate 2-sentence ASLR explanation).
  - **Full `1.0` (`1.0 / 1.0 / 1.0 / 1.0`):** **3/3 PASS** — math **`25.30 tok/s`**, code **`25.30 tok/s`**, cyber **`20.20 tok/s`**. Balanced scales selected as default to preserve headroom against overlapping high-alpha (`alpha=160` SelfForge + `alpha=64` Pi) projections.

## [0.16.2] - 2026-12-26 (Haswell/gfx1034 Uplift: `STRATA_Q4_CPU_IQ8=1`, `STRATA_POLY_PIN_MAX_MIB` & `Q4_0`/`Q2_K` 8-Row AVX2)

### Added
- **Qwen4 CPU Expert Unification (`STRATA_Q4_CPU_IQ8=1`, `engine/src/kernels/cpu/native_expert.cpp`, `engine/cmake/strata_poly.cmake`):** Linked `strata_poly_cpu_iq8` into `strata_kernels` and routed `nt >= 2` Qwen4 `split_gu`, `gu`, and **`down`** projections through `cpu_iq8_dot_rows_avx2` (eliminating the single-token `down` fallback on `QUASAR-QAT Q2_K_XL` `--spec 3`). Enabled across all 7 active `terminal/strata-qwen4-*.json` profiles.
- **`Q4_0` & `Q2_K` 8-Row AVX2 Kernels (`engine/src/poly/cpu_iq_avx2_8row.inc`, `cpu_experts.cpp`, `cpu_iq8_test.cpp`):** Added multi-token `row_dot_q4_0<NT>` (`1.81×` at `m=8`, restricted to `m >= 5` after Haswell `m=2..3` decode A/B) and `row_dot_q2k<NT>`; `poly_cpu_iq8_test --bench` passes **13/13 formats (`0` failures)**.
- **Budgeted Partial Pinned `mmap` (`STRATA_POLY_PIN_MAX_MIB`, `engine/src/poly/engine.{hpp,cpp}`):** Added per-layer `Layer::mmap_pinned` tracking and `STRATA_POLY_PIN_MAX_MIB` cap so large poly models can pin a safe subset of MoE layers without overflowing 16 GB RAM (`+72.5%` text TG on `gemma4-26b` at `6144 MiB`, `0` faults; kept opt-in so CPU vision stays at `21s`).

### Verified (RX 6400 `gfx1034` + Haswell `i7-4790`, `0` `dmesg` faults)
- **`qwen4-swift-pi` (`STRATA_Q4_CPU_IQ8=1`, 4.9k→128):** PP **`313.00 → 330.80 tok/s` (`+5.69%`)**, TG **`20.90 → 23.90 tok/s` (`+14.35%`, peak `24.70`)**.
- **Ruled out:** `--kv-grow` + `--prefill-mode auto` (layer-major borrow) on Qwen4 — clean at 4k/18k (`25.1` / `21.9 TG`), but faults at 34k (`gr_broadcast_kernel` on unmapped expert-cache VA tail after VMM shrink); kept `--kv-resident 20480`.

## [0.16.1] - 2026-12-26 (Extensible External HTTP Backend Router & Dory 2.0 4B 128K)

### Added
- **Extensible External HTTP Backend Router (`terminal/serve/http_backend.py`, `models.py`, `server.py`, `test_http_backend.py`, `bafa7a5`):**
  - Added `ExternalHttpEngine` (`"protocol": "http"`) allowing any OpenAI/Anthropic-compatible external server (`llama-server`, `vllm`, `sglang`, `ik_llama.cpp`, etc.) to participate in `ministrata`'s single-resident-model `Service.switch_model()` on `:8080` with streaming SSE + non-streaming proxy, health checks, and clean VRAM/RAM teardown.
- **NVIDIA Dory 2.0 4B 128K Profiles (`terminal/strata-dory2.json`, `terminal/strata-dory2-k4.json`):**
  - Built `llama.cpp-dory` (`shan18/llama.cpp` `nemotron-academia` / PR `#32766`, HIP `gfx1034`) and created custom `Q4_K_M` + `Q8_0` loop/SSM + `Q6_K` `output`/`token_embd` quant (`2.69 GiB`, `-ot token_embd.weight=CPU`, `last_loop` `q4_0` KV, 100% GPU-resident at **128K**).
  - Verified on RX 6400 (`DMESG_DELTA=0`): **`K=1` `188.7 PP / 21.31 TG`**, **`K=2` `128.2 PP / 14.61 TG`**, **`K=4` `78.1 PP / 8.98 TG`**, plus live round-trip switching `qwen4-swift-pi ↔ dory2-4b` on `:8080`.

### Changed
- **Documentation (`docs/experiments/gfx1034-round9-2026.md`, `AGENTS.md`, `README.md`, `STATUS.md`, `CHANGELOG.md`):** Annotated Round 9 to clarify it was the `v0.13.1` single-subsystem checkpoint — not a hard stop — and updated all docs to cover all 16 live 128K profiles and the HTTP backend router.

## [0.16.0] - 2026-12-26 (Unified `strata`, 128K Context Everywhere, Gemma 4 26B QAT + RDNA2 DPP16 FlashAttention, Inkling 2 `Q4_0` KV & `STRATA_HEAD_Q4=1`)

### Added
- **Unified `strata` binary (`4928929`):** Linked `strata_poly_lib` directly into `terminal/build-q4lite/strata` (`engine/src/program/generate.cpp` dispatches `--pack` to Qwen4 and `--model` to Gemma 4 / Inkling 2 / Mellum 2.1 / MiniCPM5 / Nemotron-H) and lowered the VRAM reserve floor to `128 MiB`.
- **Gemma 4 26B-A4B QAT `Q4_0` + MTP `Q4_0` + CPU Vision (`fad0dd6`, `9b12ed1`):** Added `terminal/strata-gemma4-26b.json` (`128K` context, `--kv int8`, `ggml-org` `mtp-gemma-4-26B-A4B-it-Q4_0-ggml.gguf` with `--window 2 --lookup 3`, on-demand CPU `strata-vision`, `"STRATA_POLY_PIN_MMAP": "0"` to prevent 16 GB RAM SVM deadlock).
- **RDNA2 DPP16 FlashAttention for Gemma 4 (`engine/src/poly/hip_fa_r2d.cuh`, `gemma4.{hpp,cpp}`, `kernels.{hpp,cu}`, `d3e6a42`, `bba4a0c`):** Ported `opengfx1030/radiance`'s wave32 DPP16 `r2d_wmma_f16` FlashAttention directly over Gemma 4's split `--kv int8` caches (`D=256 G=2` SWA + `D=512 G=8` Full), tuned to ≤32 KiB LDS (64 threads / 2 waves, **2 WG/CU occupancy**), eliminating `twin_k_`/`twin_v_`/`awork_` buffers and unlocking `--prompt-batch 1024` + `STRATA_POLY_BLAS_H16=16` + `STRATA_POLY_CPU_IQ8=1`.
- **Load-time `Q4_0` `lm_head` requantization (`engine/src/core/native_head.cpp`, `14f43da`):** Added `STRATA_HEAD_Q4=1` (parallel 4-thread `Q5_K`/`Q6_K` → `Q4_0` requantization in `0.2 s`), freeing **`60.6 MiB`** VRAM for **`+59` Qwen4 VRAM experts** (`558 → 617`); enabled across all 7 active Qwen4 profiles (`cyber`, `pi`, `quasar`, `selfforge`, `swift-pi`, `swift-quasar`, `uncensored`).
- **128K context across all 14 profiles & Inkling 2 optimizations (`40d592f`, `643311c`, `502b6d6`, `b7f0cd2`, `5aeee63`, `9515e16`):**
  - Added symmetric per-32 `--kv q4_0` (128K fits in VRAM) and RDNA2 `fdot2` FlashAttn + HIP FP8 E4M3 KV (`--kv fp8`) for Inkling 2 Mini.
  - Ported `--kv-resident` host-RAM KV streaming to Laguna (`MiniCPM5`) and `Inkling2`.
  - Added universal load-time GGUF `--lora` merging in `strata_poly_lib`, `qwen4-cyber` (`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`), and `inkling-2-mini-pi` (`harness-hub/Inkling-2-Mini-pi-adapted-GGUF`).
- **Poly engine & CPU/HIP micro-optimizations (`9e718c8`, `9681175`, `1cabd02`, `e03d6da`):** In-place pinned `mmap` (`STRATA_POLY_PIN_MMAP`), 43 tuned `gfx1034` `f16n` rocBLAS shapes, Haswell Port-5 stall elimination in `cpu_iq_avx2_8row` / `dot_avx2`, parallel mmap readahead, looped-core cold weighting, short-prompt VMM bypass, and `--head-requant`.
- **Upstream Strata & PolyStrata fixes (`4568904`):** Ported Linux AMDGPU TTM host-KV pin budget (`#11266`, `engine/include/strata/core/hip_ttm_budget.hpp`), PLE `ple_copy` sync & `ple_raw_dev` accounting (`prefill.cpp`), solo-`STOP` `drop_window()` (`#8765`), poly tight-tail checkpoint preservation (`#1037`), and `mrab-regex` workload gating (`#1309`).

### Fixed
- **Inkling 2 prefill attention bug (`5591d28`):** Fixed missing `+ t0` in `ink_flash_hip_kernel` upper bound that corrupted long-prompt attention.
- **Inkling 2 tool-calling & sampling (`f490962`, `2565c96`, `9fc793f`):** Fixed `--attn-requant q5_0`, dropped `--tail-skip 4`, and aligned sampling to model-card defaults (`temp=1.0, top_p=1.0, top_k=64, min_p=0.0`, satisfying `server.py`'s `1..64` `top_k` validator).

### Verified (RX 6400 `gfx1034` + Haswell `i7-4790`, 128K context, `0` `dmesg` faults)
- **`gemma4-26b` (`hip_fa_r2d.cuh` + `pb=1024` + `BLAS_H16=16`):** 7.9K PP **`126.6 → 170.4 tok/s` (`+34.6%`)**, TG **`22.46 → 23.11 tok/s` (`+2.9%`)** (`26.39 tok/s` with `ggml-org` Q4_0 MTP `--window 2 --lookup 3`, `81.2%` accept), CPU vision PASS (`0` swap thrash).
- **`qwen4-swift-pi` (`STRATA_HEAD_Q4=1` + full 256-exp MTP, 4.6k→256):** **`558 → 617` VRAM experts (`+59`)**, PP **`132.78 → 134.10 tok/s` (`+1.0%`)**, TG **`22.80 → 23.32 tok/s` (`+2.3%`)** (beat pruned `mtp-p128` at `22.53` / `21.96 tok/s`).
- **`inkling-2-mini` (`--kv q4_0`, 128K):** **`185–223 PP / 10.9–14.4 TG`**, tool-calling verified.

## [0.15.0] - 2026-12-23 (Frontier Web UI Parity: Side Canvas, PDF Upload, Voice I/O, Personas, Syntax Highlighting & Persistent Memory)

### Added
- **Frontier Web UI Controls (`terminal/serve/web/frontier.js`, `app.js`, `app.css`, `index.html`, `vendor/hljs/highlight.min.js`, `test_web_frontier.js`):**
  - **Side-Panel Artifacts / Split Canvas (`⤢`):** Pop out any Chart.js graph, Mermaid diagram, Infographic card, SVG/HTML preview, or code block into a full-height side-by-side Canvas panel with Copy and theme sync.
  - **PDF Upload & Text Extraction (`POST /api/extract` in `terminal/serve/server.py`):** Drop or attach `.pdf` files directly in the chat composer (extracted via `pdftotext`, capped at 10 MiB, own-page guarded).
  - **Personas / Projects & Deep Research Selector:** Switchable system-prompt presets (`Default`, `Deep Research`, `Coding & Systems`, `Visual Analyst`, `Personal Assistant`, and saved `Custom persona...`) persisted in `localStorage`.
  - **Offline Syntax Highlighting:** Vendored `highlight.js` (`11.10.0`) with clean light/dark token styling.
  - **Voice Input & Read-Aloud:** Browser Web Speech API dictation (`🎙`) in the composer and `speechSynthesis` Read-Aloud (`🔊`) on assistant messages.
- **Persistent Cross-Chat Memory & Photo/Document MCP Tools (`tools/mcp/strata_local_mcp.py`):**
  - Added `memory_save`, `memory_search`, `memory_delete` (persisted in `~/.local/share/ratatoskr-mcp/memory.json`), `extract_document`, `show_image`, and automatic inline lead photos in `web_fetch` and `wiki_read`.

## [0.14.0] - 2026-12-22 (Inline Web UI Visuals, Opt-In Local MCP Server Suite & Qwen4 Reasoning Effort Fix)

### Added
- **Offline Inline Web UI Visuals (`terminal/serve/web/visuals.js`, `app.js`, `app.css`, `index.html`, `webfiles.py`, `vendor/{chartjs,mermaid}`):**
  - Auto-renders fenced ```` ```chart ```` / ```` ```chartjs ```` blocks via locally vendored Chart.js (`4.4.7`) with automatic light/dark theming, responsive tooltips, code toggle, and one-click PNG export.
  - Auto-renders fenced ```` ```mermaid ```` diagrams via locally vendored Mermaid (`11.4.1`, `securityLevel: 'strict'`) with light/dark theming and SVG export.
  - Auto-renders fenced ```` ```infographic ```` JSON specs into structured, HTML-escaped executive cards (KPI tiles with trend tones, horizontal comparison bars, highlight sections).
  - Unit tests added in `terminal/serve/test_web_visuals.js`.
- **Opt-In Local MCP Server Suite (`tools/mcp/strata_local_mcp.py`, `tools/mcp/README.md`, `*.example`):**
  - Pure-Python Streamable-HTTP (`2025-06-18`) MCP server (`~28 MiB` RSS, zero Docker, LAN-restricted) wired into `serve/server.py` via `--mcp-config`.
  - Includes sandboxed `~/workspace` Pi-like tools (`read`, `write`, `edit`, `list_dir`, `find`, `grep`, `bash`), SSRF-safe `web_fetch` + `web_search`, offline Wikipedia (`wiki_search`, `wiki_read` via `kiwix-serve`), `matplotlib` `make_chart` returning inline MCP `image/png` blocks, and Google Cast + YouTube Music (`cast_list`, `cast_status`, `cast_volume`, `cast_playback`, `cast_play_media`, `cast_play_song`) with persistent Cast connections and a dedicated read-only faststart media port (`8932`).

### Fixed
- **Qwen4 `reasoning_effort: "medium"` HTTP 400 (`terminal/serve/frontend.py`):** Mapped client `medium` → `high` (Qwen4's native chat template default) so clients with `off`/`low`/`medium`/`high` levels work across all Qwen4 GGUF templates without 400 errors.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Installed `numpy`, `regex`, and `jinja2` for Python unit tests and added `test_web_preview.js`, `test_web_visuals.js`, and `strata_local_mcp.py` checks.

## [0.13.3] - 2026-12-22 (Native GPU `Q2_K` Gate/Up & `Q3_K` Down Experts, QUASAR-QAT `Q2_K_XL` + Dec-7 MTP)

### Added
- **Native GPU `Q2_K` gate/up & `Q3_K` down-expert kernels (`engine/src/kernels/cuda/iq_kernels.cu`):**
  - Added `vec_dot_q3_K_q8_1` (`Fmt<11>`) with `q3k_load_int_b2` and HIP-safe unsigned 4×8-bit subtraction (`STRATA_D_FMTS`), and enabled `Fmt<10>` (`Q2_K`) in `STRATA_GU_FMTS`.
  - Unlocks full native GPU+CPU execution of `QUASAR-QAT` `Q2_K_XL` heterogeneous MoE layers (`IQ2_S`/`Q2_K` gate/up and `IQ3_XXS`/`Q3_K` down).

### Verified (RX 6400 `gfx1034` + Haswell `i7-4790`, 40.96 GB BF16 PLE, Built-in Dec-7 MTP, `--kv k8v4`, 0 GPU/KFD faults)
- **`qwen4-swift-quasar` (`Swift-Qwen4-35B-A3B-QUASAR-Q2_K_XL` + Dec-7 MTP, 518 VRAM slots):** `short` TG **`23.60 tok/s`** (`+17.4%` vs `IQ2_S` `20.10 tok/s`; `88.6%`–`100%` MTP draft acceptance), 4.9k PP **`266.4 tok/s`** / TG **`20.50 tok/s`**, `nll_short` PPL `6.989` (CPU-only parity `7.052`, `0.45%` NLL delta), `nll_long3264` PPL `1.00098`, `0` non-finite logits, `100%` 4k–32k NIAH, `vision` PASS.
- **`qwen4-quasar` (`Qwen4-35B-A3B-QUASAR-Q2_K_XL` + Dec-7 MTP, 527 VRAM slots):** `short` TG **`22.90 tok/s`** (`+14.5%` vs `IQ2_S` `20.00 tok/s`; `75.9%`–`88.6%` MTP draft acceptance), 4.9k PP **`274.9 tok/s`** / TG **`21.80 tok/s`**, `nll_short` PPL **`6.703`** (`-3.75%` vs `IQ2_S` `6.964`), `nll_long3264` PPL `1.00074`, `0` non-finite logits, `100%` 4k–32k NIAH, `vision` PASS.

## [0.13.2] - 2026-12-22 (Heterogeneous `gate != up` MoE Quantization, GPU `Q2_K` Down Experts, QUASAR-QAT `IQ2_S` + BF16 PLE & Rounds 6–9 Closeout)

### Added
- **Native heterogeneous `gate_type != up_type` MoE expert support (`terminal/tools/iq_pack.py`, `engine/include/strata/kernels/cpu/native_expert.hpp`, `engine/src/kernels/cpu/{expert_layout,native_expert}.cpp`, `engine/src/core/{expert_source,verify}.cpp`, `engine/include/strata/kernels/iq_kernels.hpp`, `engine/src/kernels/cuda/iq_kernels.cu`, `engine/src/prefill/prefill.cpp`, `engine/src/program/generate.cpp`):**
  - Allows per-layer mixed `ffn_gate_exps` / `ffn_up_exps` quant types (e.g. `IQ2_XS` gate + `IQ2_S` up, `IQ2_S` gate + `IQ3_XXS` up in QUASAR-QAT `IQ2_S` GGUFs) via backward-compatible `gt/ut` encoding in `native_experts.txt`.
  - Adds split-half AVX2 CPU execution in `native_gu_rows_impl`, split-half GPU decode `native_gu_half_kernel<TY, IS_UP>` feeding existing SwiGLU+Q8_1/down kernels, and per-half `dequant_gu_kernel(gate_ty, up_ty)` for FP16 prefill.
- **Native GPU `Q2_K` (ggml type 10) down-expert support (`engine/src/kernels/cuda/iq_kernels.cu`):** Ported `vec_dot_q2_K_q8_1` (`Fmt<10>`) into `STRATA_D_FMTS` and `is_iq` for QUASAR-QAT layers using `Q2_K` down projections.
- **Rounds 6–9 `gfx1034`/Haswell Optimization Reports & Raw Artifacts (`docs/experiments/gfx1034-round{6,7,8,9}-2026.md`, `docs/experiments/r6-9/`):**
  - Documented Haswell Port-5 AVX2 micro-optimizations (Round 6: `-5.2%` to `-17.0%` L3-cached cycles, reverted at `-0.35%` E2E due to 4-thread cold-DDR3 fill-buffer saturation), `--pcie-frac 0.25` concave optimum re-verification (Round 7), full 2,534-kernel `gfx1034` HSACO ELF + `STRATA_VERIFY_PROFILE` GPU audit (Round 8), and 7-run `mixed-20` + `run_eval.py` integrated validation (Round 9).

### Verified (RX 6400 `gfx1034` + Haswell `i7-4790`, 40.96 GB Lossless BF16 PLE, 0 GPU/KFD faults)
- **`qwen4-quasar` (`QUASAR-QAT/Qwen4-35B-A3B-GGUF` `IQ2_S` + BF16 PLE):** `nll_short` PPL **`6.964`** (`-5.6%` vs `GSQ-RCO-IQ2_S` `7.376`), `nll_long3264` PPL `1.00045`, `0` non-finite logits, `100%` 4k–32k NIAH, `vision` PASS, `20.00 TG` short / `300.0 PP` & `22.50 TG` 4.2k.
- **`qwen4-swift-quasar` (`QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF` `IQ2_S` + BF16 PLE):** `nll_short` PPL **`6.665`** (`-9.6%` vs `Swift-Qwen4 GSQ-RCO-IQ2_S` `7.376`), `nll_long3264` PPL `1.00091`, `0` non-finite logits, `100%` 4k–32k NIAH, `vision` PASS, `20.10 TG` short / `310.8 PP` & `21.60 TG` 4.2k.

## [0.13.1] - 2026-12-22 (`gfx1034` Wave32 HIP QSA Prompt Attention, FP16-Out Prefill, VMM Settle & Causal DFlash2/Pruned MTP)

### Added
- **Wave32 HIP QSA prompt attention (`engine/src/kernels/cuda/qsa_pattn.cu`, `qsa_pattn.hpp`, `qsa_pattn_parity.cpp`):** Ported upstream `openconstruct/ministrata1034` `6f9d33fa` `STRATA_PATTN_SM60` support for HIP `gfx103x` (default ON for 8 Q heads per KV head, supporting `int8` and `q4_0` KV; `STRATA_PATTN_SM60=0` rollback).
- **FP16-output prefill GEMMs & fused FP16 readers (`engine/src/prefill/gemm.{hpp,cu}`, `kernels.{hpp,cu}`, `prefill.cpp`):** Added `bf16_f16_out`, `f16_f16_out`, `gr_mix_r_h_kernel`, `STRATA_LM_EXP_H=1` (keeps layer-major MoE `GU` and `gr_mix` outputs in FP16 without widening to FP32), and hoisted `gather_rows16` to once per expert group.
- **HIP VMM page-table settle & `pool_grow()` clear-ordering fix (`engine/src/core/vmm.cpp`, `engine/src/core/layer.cpp`):** Eliminates intermittent ~1-in-30 startup `"illegal memory access"` faults on `gfx1034` after `amdgpu_bo_va_op` VMM chunk mapping.
- **Opt-in Qwen4 causal DFlash2 & pruned MTP (`n_exp_`) support (`engine/src/core/dflash2.cpp`, `mtp.cpp`, `engine/src/kernels/cuda/dflash2.cu`, `terminal/tools/dflash2_pack.py`):** Supports `NH=16, NKV=2, N=2048, causal=1` Qwen4-35B-A3B DFlash2 packs (`--draft dflash2`), pruned MTP packs (`n_exp_`), and `STRATA_MTP_DUMP`.

### Verified (RX 6400 `gfx1034` + Haswell `i7-4790`, 0 GPU/KFD faults)
- **`qsa_pattn_parity`:** **468 cases, 0 differ, 19,644,888 nonzero outputs → PASS (100% bit-exact)**.
- **4K Prefill Interleaved A/B (`Swift-Qwen4-35B-A3B-IQ2_S`, 4095 tokens, 2 rounds):** `354.0 → 382.1` (`+7.9%`) and `358.5 → 381.1` (`+6.3%`), mean **`356.3 → 381.6 tok/s` (`+7.1%`, 2/2 wins)**.
- **DFlash2 vs MTP A/B (`Swift-Qwen4-35B-A3B-IQ2_S`, 256 tokens, 2 rounds):** MTP `--spec 2` **`25.14 tok/s`** (`1,015` VRAM slots) vs DFlash2 Q4_0 **`18.97 tok/s`** (`--spec 4`, `-24.5%`, `878` slots), **`16.27`** (`--spec 6`), **`9.98`** (`--spec 8`); MTP `--spec 2` remains the recommended default on 4 GB `gfx1034`.

## [0.13.0] - 2026-12-22 (`nemotron_h_moe` Architecture + AVX2 8-Row MoE Kernels & 16 GiB RAM-Pool Uplift)

### Added
- **`nemotron_h_moe` architecture support in `strata-poly` (`engine/src/poly/nemotron_h.{hpp,cpp}`, `engine/src/poly/kernels.cu`, `engine/src/poly/mamba2_test.cu`):**
  - Full support for NVIDIA's hybrid Mamba-2 SSM + 2-matrix `ReLU²` MoE + GQA Attention architecture (e.g., `Nemotron-Labs-Cascade-3-30B-A3B`).
  - Added Wave32/Wave64-safe GPU kernels `relu2_rows`, `mamba2_conv_silu`, and `mamba2_scan_gate_norm` (register-resident state across prompt batches), plus `poly_mamba2_test` parity suite (`max_y_err=6.21e-07`, `max_state_err=1.14e-08`, `max_relu2_err=4.10e-07` on both `gfx900` and `gfx1034`).
  - Added 2-matrix `ReLU²` MoE loading (`L.u_bytes = 0`, 33% smaller VRAM slots) and trailing-`1` 4D GGUF tensor shape support in `engine/src/poly/engine.cpp` and `engine/src/poly/cpu_experts.cpp`.
- **8-row AVX2 / AVX-VNNI CPU expert dot kernels (`engine/src/poly/cpu_iq_avx2_8row.{hpp,inc,cpp}`, `cpu_iq_avxvnni_8row.cpp`, `cpu_iq8_test.cpp`):**
  - Ported from `simplexai-labs/PolyStrata` and `jesdga95/basalt`, covering **11 formats** (`Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`) in both `gate`/`up` and `down` projections (default ON on AVX2; `STRATA_POLY_CPU_IQ8=0` rollback).
  - Single-thread microbenchmark (`n=2048, m=8`): up to **3.43×** on Haswell `i7-4790` (`iq3_s` 3.43×, `iq2_xs` 3.41×, `iq4_xs` 1.94×, `iq4_nl` 1.87×, `q5_K` 1.77×, `q6_K` 1.54×, `iq2_s` 1.47×) and up to **3.30×** on Zen 2 `4650U`.
- **Opt-in time-based hybrid worker spin-wait (`STRATA_POLY_CPU_SPIN_US` in `engine/src/poly/cpu_experts.cpp`):** Bridges GPU layer gaps on Windows (`2500` us default) while keeping Linux default `0` (verified flat on Linux Haswell).

### Changed
- **Single-pass AVX2 `quantize_q8_K_avx2` (`engine/src/quant/x86/q8k_avx2.inc`):** Replaced the 2-pass scalar-`bsums` quantizer with Basalt's single-pass dual-max + SIMD-`bsums` implementation (verified bit-exact against `quantize_q8_K_ref` across 200 trials).
- **VRAM-complement RAM expert pool for 2-matrix `ReLU²` MoEs & 16 GiB hosts (`engine/src/poly/engine.cpp`):** Fixed `pool_read()` and `swap_loop()` for `L.u_bytes == 0` and scaled `kRamHeadroom` to `clamp(avail/6, 2 GiB, 4 GiB)` (`STRATA_POLY_RAM_HEADROOM_MIB` override), expanding the auto-budgeted RAM pool on 16 GiB hosts by `+1.6 GiB` (`10,733 -> 12,355 MiB`).

### Verified (RX 6400 `gfx1034` + Haswell `i7-4790`, 0 GPU/KFD faults)
- **`mellum`** (`Mellum2.1-Instruct-MTP-IQ3_M`, 512→128): **`169.9 -> 184.2 PP` (`+8.4%`)**, **`57.71 -> 58.73 TG` (`+1.8%`)**, `-13.2%` CPU expert time, bit-identical output (`44606bb19c67`).
- **`minicpm5_moe`** (`MiniCPM5-15B-A2.5B-IQ3_M`, 512→128): **`154.2 -> 173.5 PP` (`+12.5%`)**, **`55.59 -> 56.27 TG` (`+1.2%`)**, `-11.9%` CPU expert time (`82/82` MTP).
- **`nemotron_h_moe`** (`Nemotron-Labs-Cascade-3-30B-A3B.i1-IQ3_S`, 14→64 realistic): **`2.36 -> 3.33 TG` (`+41.1%` vs mmap-all, `+26.6%` vs 4 GiB headroom)**, bit-identical output (`21ee0f1cc5f9`); synthetic 512→64 TG **`+41–52%`** from 8-row `IQ4_NL`.
- **`qwen4`** (`Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S`, `strata` `q4_lite`, `--spec 2`): **`19.1 -> 24.2 PP` (`+26.7%`)**, 0 faults.

## [0.12.2] - 2026-12-22 (Vega `gfx90c` / Zen 2 & Haswell AVX2 + HIP Kernel Uplift)

### Changed
- **Zen 2 & Haswell AVX2 `IQ2_XXS` / `IQ3_XXS` kernels (`engine/src/quant/x86/x86_dots.inc`, `engine/src/kernels/cpu/iq_avx2.cpp`):** Replaced per-subblock `_mm256_set1_epi16(2*ls+1)` / `sc32(...)` broadcasts with aligned `k_sc16[ls]` / `scale_vecs.s32[...]` table loads (matching commit `4116b49`). Added ISA-safe `-mtune=native` to AVX2 TUs when `STRATA_PORTABLE=OFF` (`engine/cmake/backends/quant.cmake`, `engine/cmake/backends/cpu.cmake`).
  - Single-thread `quant_bench`: `iq2_xxs` **`+8.7%` DRAM / `+8.3%` L2** on Zen 2 (`3.55 -> 3.86 GB/s`) and **`+6.5%` DRAM / `+6.8%` L2** on Haswell (`2.32 -> 2.47 GB/s`); Haswell L2 `q6_K` `+12.6%`, `q8_0` `+6.3%`.
- **Vega (`gfx90c`/`gfx900`) & RDNA2 (`gfx1034`) HIP inner loops (`engine/include/strata/hip_compat/intrinsics.hpp`, `engine/src/kernels/cuda/iq_kernels.cu`):**
  - Replaced quarter-rate `v_mul_lo_u32` (`(x >> 7) * 0xffu`) in `vcmpne4` and `vsubss4` with 2 full-rate ops `((x << 1) - (x >> 7))`.
  - Replaced `s * 0x01010101` in `unpack_ksigns` with a single 1-cycle `__builtin_amdgcn_perm(0u, s, 0)` on AMD HIP.
  - Added `iq_apply_signs(g, s)` (3 fewer SWAR ops per 4 weights on AMD HIP) across `vec_dot_iq2_xxs/xs/s`, `vec_dot_iq3_xxs/s`, and `Split<16/17/18/21/22>::load`.
  - Fixed `DotG<16/17/18/21/22, 1>` so non-`sdot4` targets (`gfx900`/`gfx90c`/`gfx902`/`gfx1010`) execute 2 SDWA `dp4a`s + `iq_apply_signs` instead of 4 SDWA `dp4a`s (saving 12 VALU ops per 8 weights; `gfx906`/`gfx1034` keep the 4× hardware `sdot4` path).

### Verified
- **Vega `gfx90c` + Zen 2 (`UD-IQ2_XXS`, interleaved A/B):** Short PP **`22.35` vs `18.65` (`+19.8%`)**, mixed-5 TG **`11.15` vs `10.40` (`+7.2%`, 2/2 wins)**, long-4k PP **`73.40` vs `72.85` (`+0.8%`)**, bit-identical `short_sha`, NLL **`1.9667` vs `1.9833` (`-0.83%`)**, `100%` top-1 on 3264-tok, `0` non-finite logits, `0` GPU/KFD faults, Hyprland intact.
- **RX 6400 `gfx1034` + Haswell (`GSQ-RCO-IQ2_S`, interleaved A/B):** Flat (`±0.4%`, `24.3–24.4` mixed TG), bit-identical `long4k_sha`, `0` GPU/KFD faults; `quant_selftest` 66/66 dot + 9/9 activation kernels PASS, `iq256x_rows` 0 bit-mismatches.

## [0.12.1] - 2026-12-21 (Vega `gfx90c` Bringup & UMA Verification)

### Added
- **Unified Vega `gfx90c` Wave64 + desktop guards into `main`:** Merged all Vega `gfx90c` Wave64 kernels, `vega_admission.hpp`, `kNoLendMinKeepMib = 1024`, `gfx900-rocblas-5.7.0.416eae89.txt` (376 rows, 364 tuned, 0 duplicates), and `terminal/strata-qwen4-gfx90c.json` into `main` alongside Round 1–6 `gfx1034` improvements.
- **UMA / `HSA_OVERRIDE_GFX_VERSION` support in `terminal/serve/host_selfcheck.py`:** Auto-detects APU/UMA (`512 MiB` carve-out + GTT), `--mmap-experts`, `HSA_OVERRIDE_GFX_VERSION=9.0.0 -> gfx900`, and `cfg["lib_dirs"]` rocBLAS detection (9/9 unit tests passing; 0 false warnings on Vega UMA).
- **`--config` support & 600s NIAH timeout in `terminal/eval/run_eval.py`:** Preserves UMA desktop guards during offline quality evaluation (`55% == 55%` tools, `100% == 100%` 4k–32k NIAH, `0` non-finite logits).
- **Vega `gfx90c` experiment report (`docs/experiments/gfx90c-2026-12-21.md`):** Measured LPDDR4X roofline (`39.8` CPU / `47.4` GPU / `47.7` zero-copy mapped / `49.5 GB/s` concurrent), Zen 2 CPU pool audit, quality attribution, and 2-hour active-desktop soak (`454` requests, `+1.59%` TG drift, `4,310–4,315 MiB` flat GTT, `0` kernel faults, Hyprland 100% alive).

### Changed
- **Vega `gfx90c` default speculative depth (`terminal/strata-qwen4-gfx90c.json`):** Switched `--spec 3 -> --spec 2` with `--prefill-mode auto` (`long4k`: **`81.7 PP / 14.03 TG`**, **`+23.2%`** TG vs `v0.6` `11.39`; `mixed-20`: **`9.94 TG`**, **`+13.1%`** vs `--spec 3`).
- **`build.sh`, `install.sh`, and `packaging/arch/PKGBUILD`:** Added automatic `gfx900`/`gfx90c` (`STRATA_HIP_GFX906=ON`) detection and fixed `ustrata-serve`'s rocBLAS duplicate-key check to key on the exact 5-field `(type, N, K, ldy, T)` tuple.

## [0.12.0] - 2026-12-20

### Added
- **Loud rocBLAS table validation (`terminal/serve/host_selfcheck.py`):** Validates `STRATA_ROCBLAS_TUNING` at server startup for exact `rocBLAS` version/arch match and zero duplicate `(type, N, K, ldy, T)` keys. Prints a loud `[ustrata self-check] ERROR:` and refuses launch on mismatch or duplicates unless `STRATA_ALLOW_BROKEN_ROCBLAS=1`. Covered by 7 offline unit tests (`terminal/serve/test_host_selfcheck.py`).
- **Offline CI workflow (`.github/workflows/ci.yml`) & `terminal/eval/test_eval.py`:** Non-GPU CI running Python compile checks, `terminal/eval` unit tests (5/5), `terminal/serve` self-check tests (7/7), `tools/headroom_model.py`, rocBLAS duplicate-key validation across all bundled tables, Arch `PKGBUILD`/`.SRCINFO` diff + `namcap`, and conditional `hipcc` CMake configure.
- **Reproducibility bundle (`docs/repro/`):** Exact environment snapshot, model checksums, raw Phase 0 JSON results (7-run `mixed-20` noise floor + `128/4k/8k/16k`), and `reproduce_headline.sh` (`GPL-2.0-only`).
- **Upstream patch drafts (`docs/upstream-patches/`):** 5 standalone patch files + `PR_DRAFTS.md` (local drafts only) and licensing/attribution audit (`docs/LICENSING.md`).
- **Closeout memo (`docs/experiments/gfx1034-closeout-2026-12-20.md`):** Full Rounds 1–6 ledger, Phase 1.1 integer-expert oracle negative result (`+0.66%` < `3%` gate), ranked remaining levers, hardware headroom table with error bars, and recommended stopping point.

### Fixed
- Corrected pinned-RAM unit across `AGENTS.md`, `README.md`, and Round 5 docs (`11,061 MiB` = `10.80 GiB`, not `~11.06 GiB`, leaving `1,227 MiB` = `1.20 GiB` headroom under `ttm.pages_limit = 12,288 MiB`).
- Reconciled `README.md` benchmark table, Mermaid charts, and flags with `AGENTS.md` (explicit `--kv int8` vs `q4_0` headline decode and 7-run noise floor `22.70 tok/s` median, `±1.47%` stdev, `3.74%` full spread).

## [0.11.1] - 2026-12-20 (Round 5)
- Added Linux `/dev/kfd` startup self-check (`terminal/serve/host_selfcheck.py`) wired into `serve/server.py` for `RLIMIT_MEMLOCK >= 12 GiB`, `ttm.pages_limit` headroom (`<512 MiB` warn, `<256 MiB` hard-fail under `STRATA_STRICT_SELFCHECK=1`), and pre-load VRAM (`>256 MiB` warn on `<=4 GB` cards).
- Verified `STRATA_PCIE_BALANCE=1` on HIP (`wall_clock64() * 10ns` accurate to `-0.04%`), but ruled it out (`-4.4%` mixed-20 regression from disabling `fuse_wait`/`fuse_rows` + 120 stamp launches/window).
- Verified CPU pool parallel efficiency (`97.01%` across 4 physical cores, `30.8 µs/layer` skew) and 4-hour mixed-20 + vision + concurrency + cancellation stress matrix (`0` faults, `0` leaks, `-0.39%` TG drift).

## [0.11.0] - 2026-12-20 (Round 4)
- Added deterministic offline quality & soak regression harness (`terminal/eval/`, `GPL-2.0-only`): `0.0000%` NLL delta, `100.0%` top-1 parity vs pre-optimization `5c1bae1`, `100%` NIAH `4k–32k`, `70%` vs `65%` tool-call validity, `--vision` PASS (`0 MiB` VRAM delta).
- Added calibrated hardware headroom model (`tools/headroom_model.py`, `GPL-2.0-only`, `1.30%` MAPE / `3.50%` max error).
- Hardened Arch Linux packaging (`packaging/arch/PKGBUILD`, `.SRCINFO`, `ustrata-rocblas.hook`, `check-host-tuning.sh`, `GPL-2.0-only`), clean-chroot verified with `extra-x86_64-build` + `namcap`.
- Verified `--kv int8` at 128k fits 4 GB VRAM + 16 GB RAM (`693` slots, `37–42 MiB` free VRAM, `80.3%` MTP acceptance, `0` faults).

## [0.10.0] - 2026-12-19 (Round 3)
- Removed Linux HIP non-monotonic `+256 MiB` `late_priced` VRAM cliff for explicit `--vram-reserve-mib` (`3e2e03b`), recovering `+34` expert cache slots (`--vram-reserve-mib 128`).
- Rebalanced Haswell Port-5 `vpextrd`/`vpbroadcastd` stalls in AVX2 `dot_iq3_s_q8_K` and `dot_iq2_s_q8_K` (`4116b49`, `+10.6%` IPC, `+2.0%` mixed-20 TG; Haswell-specific).

## [0.9.0] - 2026-12-19 (Round 2)
- Added `--prefill-mode auto|layer-major|chunked` (default `auto`, `d8f0d04`) enabling HIP layer-major expert-cache borrow at `>=3072` tokens with zero `STRATA_LM_*` env vars (`313–334 tok/s` 4k, `346.5 tok/s` 8k, `342.1 tok/s` 16k).

## [0.8.0] - 2026-12-19 (Round 1)
- Deduplicated 12 duplicate keys in `terminal/tools/hip/gfx1034-rocblas-5.8.0.txt` (`1ac25f7`, `+15.9–19.5%` 4k PP).
- Retuned `--pcie-frac` from `0.35` to `0.25` (`+4.2%` mixed-20 to `+15.8%` R2_4k TG).
- Added opt-in `STRATA_LM_BORROW=1` (`4c76a5a`, `4f87505`) gated at `>=3072` tokens.
