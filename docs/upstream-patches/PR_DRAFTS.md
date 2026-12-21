# Upstream PR Drafts (Local Drafts Only — Not Pushed / Not Opened)

These five standalone patches split the generally useful `uStrata` Round 1–6 improvements into reviewable units targeting `openconstruct/ministrata1034` and `simplexai-labs/PolyStrata` (as applicable). Each patch is stored alongside this document in `docs/upstream-patches/`.

---

## Patch 01: `01-rocblas-dedup.patch`
- **Target:** `openconstruct/ministrata1034`
- **Commit title:** `hip(rocblas): deduplicate 12 keys in gfx1034-rocblas-5.8.0.txt so tuning activates`
- **Problem:** `terminal/tools/hip/gfx1034-rocblas-5.8.0.txt` contained 12 duplicate `(type, N, K, ldy, T)` rows, causing `RocBlasTuningTable::load()` to reject the entire file and fall back to untuned rocBLAS kernels.
- **Measured evidence (`gfx1034` RX 6400, ROCm 10.2 / rocBLAS 5.8.0, `--prompt-cache 0`):**
  - 4k prefill: `+15.9%` to `+19.5%` (`213–262 -> 247–313 tok/s` chunk-major).
  - Quality gate: `0.0000%` NLL delta, `100.0%` top-1 agreement, `0 dmesg` faults.

## Patch 02: `02-hip-late-priced-cliff.patch`
- **Target:** `openconstruct/ministrata1034` & `simplexai-labs/PolyStrata`
- **Commit title:** `hip(vram): remove non-monotonic +256 MiB late_priced cliff when --vram-reserve-mib is explicit`
- **Problem:** On Linux HIP (`/dev/kfd`), explicit `--vram-reserve-mib <N>` still applied an implicit `+256 MiB` `late_priced` safety cushion, creating a non-monotonic slot cliff on 4 GB cards (`160 MiB` -> 777 slots, `128 MiB` -> 811 slots).
- **Measured evidence (`gfx1034` RX 6400, 4,080 MiB VRAM):**
  - Recovers `+34` expert-cache slots (`777 -> 811` at `q4_0`, `693` at `--kv int8`), holding `35.4–42 MiB` free VRAM across 16k/32k layer-major prefill, vision, concurrency, and 4h soak (`0` faults).

## Patch 03: `03-hip-layer-major-prefill.patch`
- **Target:** `openconstruct/ministrata1034` & `simplexai-labs/PolyStrata`
- **Commit title:** `hip(prefill): add --prefill-mode auto|layer-major|chunked with expert-cache borrow >=3072 tokens`
- **Problem:** On 4 GB GPUs, chunk-major prefill re-streams expert weights every 1,024-token chunk. Borrowing the expert-cache arena for a single layer-major super-chunk at `>=3072` tokens eliminates repeated PCIe weight transfers while avoiding host-R overhead on short prompts.
- **Measured evidence (`gfx1034` RX 6400, `--prompt-cache 0`, zero LM env vars):**
  - 4k PP: `247–313 -> 304–326 tok/s`; 8k PP: `285 -> 344 tok/s` (`+20.7%`); 16k PP: `339 tok/s` (99.4% compute-bound, `0.6–1.2%` wait copy).
  - Quality gate (`auto` vs `chunked`): bit-identical short NLL (`2.027139`), `100%` top-1 on 3.2k LM prefill, `100%` NIAH (`4k–32k`), `0 dmesg` faults.

## Patch 04: `04-quality-harness.patch`
- **Target:** `openconstruct/ministrata1034` & `simplexai-labs/PolyStrata`
- **Commit title:** `eval: add deterministic offline quality & soak regression harness (GPL-2.0-only)`
- **Summary:** Adds `terminal/eval/{dataset.py,run_eval.py,soak_bench.py,README.md}` testing teacher-forced NLL (English, Python/C++, Multilingual), 30-prompt greedy parity, 20-schema tool-call JSON validity, 4k–32k NIAH retrieval, and `--vision` with strict pass/fail gates (`<=0.5%` NLL delta, `>=99%` top-1 agreement).
- **Measured evidence:** Verified Round 1–5 speedups against pre-optimization commit `5c1bae1` (`0.0000%` NLL delta, `100.0%` top-1, `100%` NIAH `4k–32k`, `0` non-finite logits).

## Patch 05: `05-host-selfcheck.patch`
- **Target:** `openconstruct/ministrata1034` & `simplexai-labs/PolyStrata`
- **Commit title:** `serve: add Linux /dev/kfd startup self-check for memlock, TTM headroom, VRAM, and rocBLAS table integrity`
- **Summary:** Adds `terminal/serve/host_selfcheck.py` and `terminal/serve/test_host_selfcheck.py` (wired into `serve/server.py`). Checks `RLIMIT_MEMLOCK >= 12 GiB`, `ttm.pages_limit` headroom (`<512 MiB` warn, `<256 MiB` hard-fail under `STRATA_STRICT_SELFCHECK=1`), pre-load VRAM (`>256 MiB` warn on `<=4 GB` cards), and validates `STRATA_ROCBLAS_TUNING` for exact version/arch match and zero duplicate keys (loud `ERROR` + startup refusal unless `STRATA_ALLOW_BROKEN_ROCBLAS=1`).
- **Measured evidence:** 7/7 offline unit tests pass; prevents silent `-16..19%` PP regression from duplicate rocBLAS keys or ROCm upgrades.
