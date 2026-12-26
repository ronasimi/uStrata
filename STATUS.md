# uStrata Uplift Status

- **v0.12.0 (Rounds 1–6 Closeout, `gfx1034`):** DONE. Deduplicated `gfx1034-rocblas-5.8.0.txt`, layer-major prefill (`--prefill-mode auto`), `--kv int8` 128k default, loud rocBLAS validation, offline CI, and `docs/repro/` bundle (`313–347 tok/s` 4k–8k LM PP, `22.70–22.95 tok/s` mixed-20 TG, `0` faults).
- **v0.12.1 (Vega `gfx90c` Bringup & UMA Verification):** DONE. Unified Wave64 GCN5 kernels, desktop-safe UMA guards (`--vram-reserve-mib 2048 --expert-cache 960`), `gfx900-rocblas-5.7.0.416eae89.txt`, and 2-hour active-desktop soak (`454` reqs, `0` faults, Hyprland intact).
- **v0.12.2 (Vega/Zen 2 & Haswell AVX2 + HIP Kernel Uplift):** DONE. Table-loaded AVX2 `IQ2_XXS`/`IQ3_XXS` scales (`+8.7%` Zen 2 / `+6.5%` Haswell DRAM), full-rate HIP `vcmpne4`/`vsubss4`/`__builtin_amdgcn_perm`, and 2-SDWA-`dp4a` Vega dot path (`+19.8%` short PP, `+7.2%` mixed-5 TG on Vega).
- **v0.13.0 (`nemotron_h_moe` + 8-Row AVX2 MoE Kernels + 16 GiB RAM-Pool Uplift):** DONE.
  - Added `nemotron_h_moe` (Mamba-2 SSM + 2-matrix `ReLU²` MoE + GQA) verified on both `gfx900` and `gfx1034`.
  - Ported 11-format 8-row AVX2/VNNI CPU expert kernels (up to `3.43×` Haswell / `3.30×` Zen 2 microbench; `+8.4%` Mellum PP, `+12.5%` MiniCPM5 PP, `+41–52%` Nemotron `IQ4_NL` TG) and single-pass bit-exact `quantize_q8_K_avx2`.
  - Fixed 2-matrix `ReLU²` RAM-pool/swap reads and scaled 16 GiB host RAM headroom (`+1.6 GiB` resident experts, `+41.1%` realistic Nemotron decode).
- **v0.13.1 (`gfx1034` QSA Prompt Attention, FP16-Out Prefill, VMM Settle & Causal DFlash2/Pruned MTP):** DONE.
  - Ported Wave32 HIP `qsa_pattn` (`468/468` bit-exact parity on RX 6400), FP16-out prefill GEMMs (`STRATA_LM_EXP_H`), and HIP VMM `settle()` + `pool_grow()` fix: **`356.3 → 381.6 tok/s` (`+7.1%`)** 4k Qwen4 prefill, `0` faults.
  - Ported causal Qwen4 DFlash2 & pruned MTP (`n_exp_`) support; hardware A/B on 4 GB `gfx1034` confirmed MTP `--spec 2` (`25.14 tok/s`) beats DFlash2 (`18.97 tok/s` at `--spec 4`) due to `-138` expert cache slots and Haswell DDR3 verify cost.
- **v0.13.2–v0.13.3 (Heterogeneous MoE & QUASAR-QAT `Q2_K_XL`):** DONE. Added native heterogeneous `gate != up` MoE quant support and GPU `Q2_K`/`Q3_K` expert kernels (`qwen4-quasar` / `qwen4-swift-quasar` + Dec-7 MTP).
- **v0.14.0–v0.15.0 (Frontier Web UI & Local MCP Suite):** DONE. Added offline Chart.js/Mermaid/Infographic rendering, Split Canvas artifacts, PDF upload, personas, voice I/O, syntax highlighting, and opt-in `strata_local_mcp.py` with persistent cross-chat memory.
- **v0.16.0 (Unified `strata`, 128K Everywhere, Gemma 4 DPP16 FA, Inkling 2 `Q4_0` KV & `STRATA_HEAD_Q4=1`):** DONE.
  - Unified `strata` + `strata-poly` into `terminal/build-q4lite/strata`, eliminated Haswell Port-5 stalls in poly 8-row AVX2 kernels, added `--kv q4_0` & `--kv-resident` to bring all **14 active profiles** to **128K context**, and fixed Inkling 2's prefill HIP FA `+ t0` bound.
  - Brought up **Gemma 4 26B-A4B QAT `Q4_0`** with `ggml-org` Q4_0 MTP (`--window 2 --lookup 3`, `26.39 tok/s`), CPU vision (`STRATA_POLY_PIN_MMAP=0`), and ported RDNA2 DPP16 `hip_fa_r2d.cuh` FlashAttention (≤32 KiB LDS / 2 WG/CU, unlocks `pb=1024`, **`+34.6%` 7.9K PP** `126.6 → 170.4 tok/s`).
  - Ported upstream Linux/HIP/serve fixes (`#11266` TTM budget, `#8765` solo-`STOP` `drop_window()`, `#1037` poly checkpoint tail, `#1309` regex gating, PLE sync) and added **`STRATA_HEAD_Q4=1`** (`-60.6 MiB` VRAM, **`+59` Qwen4 VRAM experts** `558 → 617`, **`+2.3%` TG** `22.80 → 23.32 tok/s`, `0` `dmesg` faults).
