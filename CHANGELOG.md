# Changelog (`μStrata` / `uStrata`)

All notable changes across Rounds 1–6 on `gfx1034` (AMD Radeon RX 6400 4 GB GDDR6, PCIe 3.0 ×4, Intel i7-4790 4C/8T Haswell, 16 GB DDR3, Arch Linux `/dev/kfd`, ROCm 10.2 / rocBLAS 5.8.0) are documented here.

## [Unreleased — Round 6 Closeout] - 2026-12-20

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
