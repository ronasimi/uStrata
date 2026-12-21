# Licensing & Attribution Audit (`μStrata` / `uStrata`)

## 1. Original `uStrata` Code

All original code, scripts, evaluation harnesses, models, and packaging authored for `uStrata` (including `terminal/eval/*`, `terminal/serve/host_selfcheck.py`, `terminal/serve/test_host_selfcheck.py`, `tools/headroom_model.py`, `packaging/arch/*`, `docs/repro/*`, and `.github/workflows/ci.yml`) is licensed under **`GPL-2.0-only`** (`SPDX-License-Identifier: GPL-2.0-only`).

## 2. Upstream Engine Attribution

- **PolyStrata / Strata:** `uStrata` is a fork of [PolyStrata](https://github.com/simplexai-labs/PolyStrata) / [Strata](https://github.com/Niko1221/Strata) (original upstream documentation preserved in [`docs/POLYSTRATA-README.md`](POLYSTRATA-README.md)).
- **`gfx1034` HIP fork base:** Incorporates and builds upon [openconstruct/ministrata1034](https://github.com/openconstruct/ministrata1034).

## 3. Model Weights & Licenses

`uStrata` does not bundle model weights in this repository. Models listed in [`models.manifest.json`](../models.manifest.json) retain their upstream licenses:

- **Qwen4-35B-A3B** (including Swift and Abliterated derivatives, `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`): **Apache-2.0**
- **Mellum 2.1 12B-A2.5B** (`jerrimu/Mellum2.1-Instruct-IQ3`, `mradermacher/Mellum2.1-12B-A2.5B-Thinking-MTP-GGUF`): **Apache-2.0**
- **MiniCPM5 15B-A2.5B** (`jerrimu/MiniCPM5-15B-A2.5B-IQ3`): **Apache-2.0**

## 4. Bundled / External Third-Party Code

- **`stb_image.h`** (used by `terminal/tools/vision/own/image_prep.cpp`): Dual-licensed **Public Domain (Unlicense) / MIT** (Sean Barrett). `uStrata` does **not** vendor `stb_image.h` directly in the repository; `./build.sh vision` and `packaging/arch/PKGBUILD` build against the system `stb` / `libstb-dev` package (`/usr/include/stb/stb_image.h`).
- **ROCm / HIP / rocBLAS / hipBLAS:** Dynamically linked system libraries (MIT / AMD open-source ROCm licenses).

## 5. Arch Linux Package (`packaging/arch/PKGBUILD`)

- `license=("GPL-2.0-only")` (SPDX-compliant, verified with `namcap` in clean chroot `extra-x86_64-build`).
- Runtime dependencies explicitly declare `hip-runtime-amd`, `rocblas`, `hipblas`, `python`, and `bash`; `makedepends` declares `cmake`, `ninja`, `gcc`, `stb`.
