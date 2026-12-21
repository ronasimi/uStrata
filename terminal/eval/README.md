# uStrata Offline Quality Regression Harness (`terminal/eval/`)

Deterministic, offline quality evaluation harness for `strata` (Qwen4-35B-A3B).

## Sections
1. **`nll`**: Teacher-forced NLL, perplexity, and top-1 argmax on held-out English systems prose, Python/C++ code, Multilingual (FR/ES/DE/JA), and a 3,264-token document (3,200-token batched prefill exercising `>=3072` layer-major vs chunked + 64 teacher-forced positions) via full-vocab `logprobs=0 allowed=<target>`.
2. **`greedy`**: Greedy decode (`temperature=0.0`, 48 tokens) on 30 fixed prompts for token-level comparison against a reference build.
3. **`tools`**: Native tool-call JSON validity & schema conformance across 20 schemas.
4. **`niah`**: Needle-in-haystack retrieval at 4k, 8k, 16k, and 32k context lengths.
5. **`vision`**: Offline synthetic 256x256 PNG prompt through CPU `strata-vision` + `GENI` (verifying 0 MiB VRAM overhead).

## Usage
```bash
terminal/.venv/bin/python terminal/eval/run_eval.py \
  --bin terminal/build-q4lite/strata \
  --vision-bin terminal/build-vision/bin/strata-vision \
  --prefill-mode auto --mtp on --cache-state warm \
  --out /tmp/eval-main.json [--compare /tmp/eval-ref.json]
```

## Quality Gate
- Teacher-forced NLL within `0.5%` of reference (with matched GPU/CPU expert placement; GPU-vs-CPU quantized float reduction order causes ~93-98% top-1 agreement across different slot counts / `--pcie-frac`, documented in `generate.cpp:9404`).
- Top-1 agreement `>= 99.0%` on teacher-forced positions.
- Tool-call JSON validity rate not lower than reference.
- NIAH retrieval rate not lower than reference.
- Vision pass not lower than reference.
- Zero NaN/Inf logits and zero `dmesg` GPU faults.
