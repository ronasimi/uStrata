# Headline Benchmark Reproducibility Bundle (`docs/repro/`)

This bundle captures the exact configuration, environment, checksums, and raw JSON outputs for the Round 6 verified headline benchmarks on `ratatoskr` (`gfx1034` RX 6400 4 GB + Intel i7-4790 + 16 GB DDR3, Arch Linux `/dev/kfd`, ROCm 10.2 / rocBLAS 5.8.0).

## Contents

- [`env_snapshot.txt`](env_snapshot.txt): Exact git commit, Linux kernel & cmdline, `ttm.pages_limit`, `ulimit -l`, ROCm package versions, engine flags, and environment variables.
- [`model_checksums.json`](model_checksums.json): Model manifest with SHA-256 checksums and exact byte sizes (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S`, Mellum 2.1, MiniCPM5).
- [`headline_results.json`](headline_results.json): Raw JSON results from Round 6 Phase 0 (7-run `mixed-20` noise floor + 3-run `128 / R0_4k / R1_4k / R2_4k / 8k / 16k`) and Phase 1.1 oracle upper-bound check.
- [`reproduce_headline.sh`](reproduce_headline.sh): Re-runs the startup self-check and headline benchmarks, then compares medians against `headline_results.json` (5% tolerance).

## Running

```bash
# Stop any running ustrata/ministrata service first so VRAM is free
systemctl --user stop ministrata.service || true
bash docs/repro/reproduce_headline.sh
```
