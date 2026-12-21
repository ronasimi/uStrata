#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Deterministic, offline quality-regression harness for uStrata (Phase 1).

Sections:
  nll     : Teacher-forced NLL/perplexity + top-1 argmax on English, Code, Multilingual,
            and a 3,264-token long document (3,200-tok batched prefill exercising >=3072 LM
            + 64 teacher-forced positions) via engine full-vocab logprobs.
  greedy  : Greedy decode (temperature=0.0) on 30 fixed prompts for token-level comparison.
  tools   : Native tool-call JSON validity & schema conformance across 20 schemas.
  niah    : Needle-in-haystack retrieval at 4k, 8k, 16k, and 32k context lengths.
  vision  : Deterministic synthetic image prompt through --vision (strata-vision CPU + GENI).

Quality gate (--compare <ref.json>):
  - NLL within 0.5% of reference (overall & per-sample)
  - Top-1 agreement >= 99.0% on teacher-forced positions
  - Tool-call JSON validity rate not lower than reference
  - NIAH retrieval rate not lower than reference
  - Vision pass not lower than reference
  - Zero NaN/Inf logits
"""
import argparse
import json
import math
import os
import re
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "terminal"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tools.strata_tokenizer import Tokenizer
from serve.frontend import ChatTemplate, parse_tool_call
import dataset

DEFAULT_BIN = str(REPO_ROOT / "terminal/build-q4lite/strata")
DEFAULT_VISION_BIN = str(REPO_ROOT / "terminal/build-vision/bin/strata-vision")
DEFAULT_PACK = "/home/ron/.models/packs/qwen4"
DEFAULT_SHARD1 = "/home/ron/.models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
DEFAULT_SHARD2 = "/home/ron/.models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
DEFAULT_MMPROJ = "/home/ron/.models/qwen4/mmproj-F16.gguf"
GPU_DIR = Path("/sys/class/drm/card1/device")


def read_vram_mib():
    try:
        used = int((GPU_DIR / "mem_info_vram_used").read_text().strip()) / 1048576.0
        total = int((GPU_DIR / "mem_info_vram_total").read_text().strip()) / 1048576.0
        return round(used, 1), round(total, 1)
    except Exception:
        return 0.0, 4080.0


def build_base_env(rocblas_dir: str, extra_env: list[str], config_path: str = ""):
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("STRATA_LM") or k.startswith("STRATA_PREFILL_LAYER_MAJOR"):
            env.pop(k, None)
    if config_path:
        cfg = json.loads(Path(config_path).read_text())
        for k, v in (cfg.get("env") or {}).items():
            env[str(k)] = str(v)
        if cfg.get("lib_dirs"):
            ld = ":".join(str(d) for d in cfg["lib_dirs"])
            env["LD_LIBRARY_PATH"] = ld + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        for kv in extra_env:
            if "=" in kv:
                k, v = kv.split("=", 1)
                if v == "__UNSET__":
                    env.pop(k, None)
                else:
                    env[k] = v
        return env
    env.update({
        "LD_LIBRARY_PATH": "/opt/rocm/lib",
        "STRATA_ROCBLAS_TUNING": rocblas_dir,
        "STRATA_PF_FEWROWS": "1",
        "STRATA_MTP_KEEP": "1",
        "STRATA_PARTIAL_PIN_GIB": "10.0",
        "STRATA_KV_HOST_DMA": "1",
        "STRATA_PREFILL_CPU_SHARE": "auto",
        "STRATA_EXP_MODE": "8",
        "STRATA_TSUM": "1",
        "STRATA_MEGAKERNEL": "1",
        "STRATA_ADAPT_OVERLAP": "1",
        "STRATA_PREFILL_COPY_EVENT_EVERY": "1",
    })
    env.pop("STRATA_ARENA_PIN_GIB", None)
    for kv in extra_env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            if v == "__UNSET__":
                env.pop(k, None)
            else:
                env[k] = v
    return env


def common_engine_args(args, *, use_mtp: bool, adapt_swaps: int | None):
    if getattr(args, "config", ""):
        cfg = json.loads(Path(args.config).read_text())
        cmd = [args.bin, "--serve"] + [str(a) for a in cfg.get("args", [])]
        if args.prefill_mode != "omit":
            cmd.extend(["--prefill-mode", args.prefill_mode])
        cmd.extend(args.extra_arg)
    else:
        cmd = [
            args.bin, "--serve",
            "--pack", args.pack,
            "--native", args.shard1,
            "--ple-gguf", args.shard2,
            "--max-context", "131072",
            "--kv", args.kv,
            "--spec", "2",
            "--prefill", "auto",
            "--kv-resident", "20480",
            "--ple-io", "direct",
            "--expert-profile", f"{args.pack}/expert-profile.bin",
            "--expert-cache", "auto",
            "--vram-reserve-mib", str(args.vram_reserve_mib),
            "--pcie-frac", str(args.pcie_frac),
        ]
        if args.vision_enable:
            cmd.append("--vision")
        if args.prefill_mode != "omit":
            cmd.extend(["--prefill-mode", args.prefill_mode])
        if use_mtp:
            cmd.extend(["--mtp", f"{args.pack}/mtp", "--mtp-q4", "proj"])
        if adapt_swaps is not None:
            cmd.extend(["--adapt-swaps", str(adapt_swaps)])
        cmd.extend(args.extra_arg)
    return cmd


class ServeSession:
    def __init__(self, cmd: list[str], env: dict, log_path: Path | None = None):
        self.cmd = cmd
        self.env = env
        self.stderr_lines: list[str] = []
        self.stdout_q: queue.Queue[str | None] = queue.Queue()
        self.log_fp = open(log_path, "w") if log_path else None
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env
        )
        self._te = threading.Thread(target=self._drain_err, daemon=True)
        self._te.start()
        self._to = threading.Thread(target=self._drain_out, daemon=True)
        self._to.start()
        self._wait_ready()

    def _drain_err(self):
        for line in self.proc.stderr:
            self.stderr_lines.append(line)
            if self.log_fp:
                self.log_fp.write(line)
                self.log_fp.flush()

    def _drain_out(self):
        for line in self.proc.stdout:
            self.stdout_q.put(line)
        self.stdout_q.put(None)

    def _wait_ready(self, timeout_s=180):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                line = self.stdout_q.get(timeout=1.0)
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError("Engine exited before READY:\n" + "".join(self.stderr_lines[-40:]))
            if line.startswith("READY"):
                return
        raise TimeoutError("Engine did not print READY within timeout")

    def gen(self, token_ids: list[int], max_new: int, *, emb_path: str | None = None,
            extra_keys: str = "", timeout_s: int = 240):
        ids_s = ",".join(str(int(t)) for t in token_ids)
        ek = (" " + extra_keys.strip()) if extra_keys.strip() else ""
        if emb_path:
            req = f"GENI {max_new} temperature=0.0{ek} {emb_path} {ids_s}\n"
        else:
            req = f"GEN {max_new} temperature=0.0{ek} {ids_s}\n"
        self.proc.stdin.write(req)
        self.proc.stdin.flush()
        out_tokens = []
        lp_lines = []
        done_line = ""
        t0 = time.monotonic()
        deadline = t0 + timeout_s
        while time.monotonic() < deadline:
            try:
                line = self.stdout_q.get(timeout=2.0)
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise RuntimeError("Engine died mid-request:\n" + "".join(self.stderr_lines[-30:]))
                continue
            if line is None:
                raise RuntimeError("EOF from engine mid-request")
            if line.startswith("T "):
                out_tokens.append(int(line.split()[1]))
            elif line.startswith("LP "):
                lp_lines.append(line.strip())
            elif line.startswith("DONE"):
                done_line = line.strip()
                break
            elif line.startswith("ERR"):
                raise RuntimeError(f"Engine ERR: {line.strip()}")
        if not done_line:
            raise TimeoutError(f"GEN timed out after {timeout_s}s")
        return out_tokens, lp_lines, done_line, round(time.monotonic() - t0, 3)

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill()
        if self.log_fp:
            self.log_fp.close()


def teacher_force_sample(sess: ServeSession, tokens: list[int], start_pos: int, n_steps: int):
    """Compute exact teacher-forced NLL & top-1 argmax via engine full-vocab logprobs."""
    end_pos = min(len(tokens) - 1, start_pos + n_steps)
    nlls = []
    top1_ids = []
    non_finite = 0
    hits = 0
    t0 = time.monotonic()
    for pos in range(start_pos, end_pos):
        target = int(tokens[pos])
        prefix = tokens[:pos]
        toks, lps, _, _ = sess.gen(prefix, 1, extra_keys=f"logprobs=0 allowed={target}")
        if not toks or not lps:
            raise RuntimeError(f"Missing T/LP at pos {pos}: toks={toks} lps={lps}")
        pred = int(toks[0])
        top1_ids.append(pred)
        if pred == target:
            hits += 1
        lp_parts = lps[0].split()
        # Format: LP <pred_lp> [<target_id>:<target_lp>]  OR  LP nan
        if len(lp_parts) < 2 or lp_parts[1].lower() == "nan":
            non_finite += 1
            nlls.append(float("nan"))
            continue
        if pred == target:
            tgt_lp = float(lp_parts[1])
        else:
            tgt_lp = None
            for kv in lp_parts[2:]:
                if ":" in kv:
                    k, v = kv.split(":", 1)
                    if int(k) == target:
                        tgt_lp = float(v)
                        break
            if tgt_lp is None or not math.isfinite(tgt_lp):
                non_finite += 1
                nlls.append(float("nan"))
                continue
        nlls.append(-tgt_lp)
    dt = round(time.monotonic() - t0, 2)
    mean_nll = float(np.mean(nlls)) if non_finite == 0 else float("nan")
    return {
        "n_tf_positions": len(nlls),
        "start_pos": start_pos,
        "non_finite_logits": non_finite,
        "mean_nll": round(mean_nll, 6) if math.isfinite(mean_nll) else None,
        "ppl": round(math.exp(mean_nll), 6) if math.isfinite(mean_nll) else None,
        "top1_acc_vs_gt": round(100.0 * hits / max(1, len(nlls)), 3),
        "top1_ids": top1_ids,
        "wall_s": dt,
    }


def validate_tool_args(args_obj: dict, schema: dict) -> tuple[bool, str]:
    if not isinstance(args_obj, dict):
        return False, "arguments not a JSON object"
    params = schema["function"]["parameters"]
    props = params.get("properties", {})
    req = params.get("required", [])
    for k in req:
        if k not in args_obj:
            return False, f"missing required key '{k}'"
    type_map = {
        "string": (str,),
        "integer": (int,),
        "number": (int, float),
        "boolean": (bool,),
        "array": (list,),
        "object": (dict,),
    }
    for k, v in args_obj.items():
        if k not in props:
            continue
        spec = props[k]
        t = spec.get("type")
        if t == "integer" and isinstance(v, bool):
            return False, f"key '{k}' expected integer, got bool"
        if t == "number" and isinstance(v, bool):
            return False, f"key '{k}' expected number, got bool"
        if t in type_map and not isinstance(v, type_map[t]):
            return False, f"key '{k}' expected {t}, got {type(v).__name__}"
        if "enum" in spec and v not in spec["enum"]:
            return False, f"key '{k}' value {v!r} not in enum {spec['enum']}"
    return True, "ok"


def extract_tool_call(text: str, expected_name: str):
    m = re.search(r"<tool_call>\s*(<function=.*?</function>)\s*</tool_call>", text, re.S)
    if m:
        parsed = parse_tool_call(m.group(1))
        pname = parsed.get("name") if isinstance(parsed, dict) else getattr(parsed, "name", None)
        pargs = parsed.get("arguments") if isinstance(parsed, dict) else getattr(parsed, "arguments", None)
        if parsed and pname == expected_name:
            try:
                args_obj = json.loads(pargs) if isinstance(pargs, str) else pargs
                return True, args_obj, "xml"
            except Exception as e:
                return False, None, f"xml json error: {e}"
        return False, None, f"xml name mismatch: {parsed}"
    jm = re.search(r"\{.*\}", text, re.S)
    if jm:
        try:
            obj = json.loads(jm.group(0))
            if isinstance(obj, dict):
                if "arguments" in obj and isinstance(obj["arguments"], dict):
                    return True, obj["arguments"], "json_wrapped"
                return True, obj, "json_raw"
        except Exception as e:
            return False, None, f"raw json error: {e}"
    return False, None, "no tool call found"


def run_all_sections(args, tok: Tokenizer, env: dict, sections: set[str]):
    adapt = 0 if args.cache_state == "cold" else 96
    use_mtp = (args.mtp == "on")
    cmd = common_engine_args(args, use_mtp=use_mtp, adapt_swaps=adapt)
    log_path = Path(args.out).with_suffix(".serve.log")
    sess = ServeSession(cmd, env, log_path=log_path)
    out = {}
    try:
        # Prepare expert cache state
        if args.cache_state == "warm":
            for p in dataset.GREEDY_30[:10]:
                sess.gen(tok.encode(p), 32, extra_keys="ckpt=0")
        elif args.cache_state == "post-lm":
            lm_toks = []
            i = 0
            while len(lm_toks) < 4096:
                lm_toks.extend(tok.encode(dataset.LONG_NLL_PARAGRAPHS[i % len(dataset.LONG_NLL_PARAGRAPHS)]))
                i += 1
            sess.gen(lm_toks[:4096], 16, extra_keys="ckpt=0")

        # (a) Teacher-forced NLL / perplexity
        if "nll" in sections:
            nll_res = {}
            all_nlls = []
            all_top1 = []
            tot_nf = 0
            for name, text in dataset.NLL_SAMPLES.items():
                toks = tok.encode(text)
                r = teacher_force_sample(sess, toks, start_pos=16, n_steps=80)
                nll_res[name] = r
                if r["mean_nll"] is not None:
                    all_nlls.append((r["mean_nll"], r["n_tf_positions"]))
                all_top1.extend(r["top1_ids"])
                tot_nf += r["non_finite_logits"]
            # Weighted short aggregate
            tot_p = sum(n for _, n in all_nlls)
            agg_nll = sum(v * n for v, n in all_nlls) / max(1, tot_p)
            nll_res["short_agg"] = {
                "n_tf_positions": tot_p,
                "non_finite_logits": tot_nf,
                "mean_nll": round(agg_nll, 6),
                "ppl": round(math.exp(agg_nll), 6),
                "top1_ids": all_top1,
            }
            # Long 3,264-token document (3,200 batched prefill >= 3072 -> exercises LM vs chunked!)
            long_toks = []
            idx = 0
            while len(long_toks) < 3264:
                long_toks.extend(tok.encode(dataset.LONG_NLL_PARAGRAPHS[idx % len(dataset.LONG_NLL_PARAGRAPHS)]))
                idx += 1
            long_toks = long_toks[:3264]
            err_before = len(sess.stderr_lines)
            lr = teacher_force_sample(sess, long_toks, start_pos=3200, n_steps=64)
            new_err = "".join(sess.stderr_lines[err_before:]).lower()
            lr["lm_active"] = ("layer-major" in new_err)
            nll_res["long_3264_pf3200"] = lr
            out["nll"] = nll_res

        # (b) Greedy 30
        if "greedy" in sections:
            greedy_res = []
            for idx, prompt in enumerate(dataset.GREEDY_30):
                chat = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
                ids = tok.encode(chat)
                toks, _, _, dt = sess.gen(ids, 48, extra_keys="ckpt=0")
                greedy_res.append({
                    "idx": idx,
                    "tokens": toks,
                    "text": tok.decode(toks),
                    "wall_s": dt,
                })
            out["greedy"] = {"n_prompts": len(greedy_res), "items": greedy_res}

        # (c) Tool-call JSON validity over 20 schemas
        if "tools" in sections:
            tpl_path = Path(args.pack) / "tokenizer" / "chat_template.jinja"
            tpl = ChatTemplate(tpl_path) if tpl_path.exists() else None
            tool_items = []
            valid_count = 0
            for item in dataset.TOOL_SCHEMAS_20:
                if tpl is not None:
                    rendered = tpl.render(
                        [{"role": "user", "content": item["user"]}],
                        tools=[item["tool"]],
                        add_generation_prompt=True,
                        effort="off",
                    )
                    if rendered.endswith("<think>"):
                        rendered += "\n</think>\n"
                else:
                    schema_s = json.dumps(item["tool"])
                    rendered = (
                        f"<|im_start|>system\nYou are a tool-calling assistant. Call the tool with valid JSON arguments.\n"
                        f"Tool schema: {schema_s}<|im_end|>\n"
                        f"<|im_start|>user\n{item['user']}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
                    )
                ids = tok.encode(rendered)
                toks, _, _, dt = sess.gen(ids, 128, extra_keys="ckpt=0")
                txt = tok.decode(toks)
                ok_parse, parsed_args, mode = extract_tool_call(txt, item["tool"]["function"]["name"])
                if ok_parse:
                    ok_schema, reason = validate_tool_args(parsed_args, item["tool"])
                else:
                    ok_schema, reason = False, mode
                if ok_schema:
                    valid_count += 1
                tool_items.append({
                    "id": item["id"], "valid": ok_schema, "mode": mode,
                    "reason": reason, "output": txt[:300],
                })
            out["tools"] = {
                "n_schemas": len(tool_items),
                "valid": valid_count,
                "validity_rate_pct": round(100.0 * valid_count / len(tool_items), 2),
                "items": tool_items,
            }

        # (d) Needle-in-haystack at 4k, 8k, 16k, 32k
        if "niah" in sections:
            niah_items = []
            passed = 0
            for spec in dataset.NIAH_SPECS:
                target_n = spec["target_tokens"]
                needle_t = tok.encode("\n" + spec["needle"] + "\n")
                q_t = tok.encode(
                    "\nQuestion: What is the secret calibration code for observatory Vega-7? "
                    "Reply with only the 6-digit number.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
                )
                hdr_t = tok.encode("<|im_start|>user\nRead the following notes carefully:\n")
                budget = target_n - len(hdr_t) - len(needle_t) - len(q_t)
                half = budget // 2
                pre, post = [], []
                i = 0
                while len(pre) < half:
                    pre.extend(tok.encode(dataset.NIAH_FILLER[i % len(dataset.NIAH_FILLER)]))
                    i += 1
                pre = pre[:half]
                while len(post) < (budget - half):
                    post.extend(tok.encode(dataset.NIAH_FILLER[i % len(dataset.NIAH_FILLER)]))
                    i += 1
                post = post[: budget - half]
                prompt_ids = hdr_t + pre + needle_t + post + q_t
                toks, _, _, dt = sess.gen(prompt_ids, 32, extra_keys="ckpt=0", timeout_s=600)
                ans = tok.decode(toks).strip()
                hit = spec["expected"] in ans
                if hit:
                    passed += 1
                niah_items.append({
                    "name": spec["name"], "prompt_tokens": len(prompt_ids),
                    "expected": spec["expected"], "answer": ans[:120],
                    "pass": hit, "wall_s": dt,
                })
            out["niah"] = {
                "n_tests": len(niah_items),
                "passed": passed,
                "pass_rate_pct": round(100.0 * passed / len(niah_items), 2),
                "items": niah_items,
            }

        # (e) Vision prompt through --vision (CPU strata-vision + GENI)
        if "vision" in sections:
            from PIL import Image, ImageDraw
            with tempfile.TemporaryDirectory(prefix="ustrata-vis-") as vtd:
                img_path = Path(vtd) / "red_circle.png"
                emb_path = Path(vtd) / "red_circle.emb"
                im = Image.new("RGB", (256, 256), (255, 255, 255))
                draw = ImageDraw.Draw(im)
                draw.ellipse((48, 48, 208, 208), fill=(220, 20, 20), outline=(180, 0, 0), width=4)
                im.save(img_path)

                vram_before, _ = read_vram_mib()
                vproc = subprocess.Popen(
                    [args.vision_bin, "--mmproj", args.mmproj, "--model", args.shard1, "--max-tokens", "256"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, bufsize=1,
                )
                v_ready = False
                for line in vproc.stdout:
                    if line.startswith("READY"):
                        v_ready = True
                        break
                if not v_ready:
                    err = vproc.stderr.read()
                    vproc.kill()
                    raise RuntimeError(f"strata-vision failed to start: {err}")

                t0 = time.monotonic()
                vproc.stdin.write(f"ENC {img_path} {emb_path}\n")
                vproc.stdin.flush()
                enc_line = vproc.stdout.readline().strip()
                enc_s = round(time.monotonic() - t0, 3)
                vram_during, _ = read_vram_mib()
                try:
                    vproc.stdin.write("QUIT\n")
                    vproc.stdin.flush()
                    vproc.wait(timeout=10)
                except Exception:
                    vproc.kill()

                parts = enc_line.split()
                if not parts or parts[0] != "OK":
                    raise RuntimeError(f"strata-vision ENC failed: {enc_line}")
                n_img_toks = int(parts[1])
                vs_id = tok.ids["<|vision_start|>"]
                ip_id = tok.ids["<|image_pad|>"]
                ve_id = tok.ids["<|vision_end|>"]
                pre_ids = tok.encode("<|im_start|>user\n")
                post_ids = tok.encode(
                    "What color and geometric shape are shown in this image? Answer in one short sentence."
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
                )
                vis_prompt = pre_ids + [vs_id] + [ip_id] * n_img_toks + [ve_id] + post_ids
                toks, _, _, gen_s = sess.gen(vis_prompt, 48, emb_path=str(emb_path), extra_keys="ckpt=0")
                ans = tok.decode(toks).strip()
                ans_l = ans.lower()
                vis_pass = ("red" in ans_l) and ("circle" in ans_l or "dot" in ans_l or "disc" in ans_l or "round" in ans_l)
                out["vision"] = {
                    "n_img_tokens": n_img_toks, "encode_s": enc_s, "gen_s": gen_s,
                    "vram_before_mib": vram_before, "vram_during_mib": vram_during,
                    "vram_delta_mib": round(vram_during - vram_before, 1),
                    "answer": ans, "pass": vis_pass,
                }
    finally:
        # Capture peak VRAM and expert cache slots from stderr
        out["vram_end_mib"], _ = read_vram_mib()
        sess.close()
        for l in sess.stderr_lines:
            if "expert cache:" in l or "filling the GPU" in l or "rocBLAS tuning" in l:
                out.setdefault("engine_notes", []).append(l.strip())
    return out


def compare_against_ref(cur: dict, ref: dict) -> dict:
    gate = {"pass": True, "checks": {}}
    cs, rs = cur.get("results", {}), ref.get("results", {})

    if "nll" in cs and "nll" in rs:
        nll_checks = {}
        for key in ("short_agg", "en_systems", "code_py_cpp", "multilingual", "long_3264_pf3200"):
            if key not in cs["nll"] or key not in rs["nll"]:
                continue
            c, r = cs["nll"][key], rs["nll"][key]
            rel_pct = 100.0 * (c["mean_nll"] - r["mean_nll"]) / r["mean_nll"]
            ct, rt = c["top1_ids"], r["top1_ids"]
            n = min(len(ct), len(rt))
            agree = 100.0 * sum(1 for a, b in zip(ct[:n], rt[:n]) if a == b) / max(1, n)
            ok = (abs(rel_pct) <= 0.5) and (agree >= 99.0) and (c["non_finite_logits"] == 0)
            if not ok and key in ("short_agg", "long_3264_pf3200"):
                gate["pass"] = False
            nll_checks[key] = {
                "cur_nll": c["mean_nll"], "ref_nll": r["mean_nll"],
                "rel_delta_pct": round(rel_pct, 4),
                "top1_agree_pct": round(agree, 3),
                "non_finite": c["non_finite_logits"],
                "pass": ok,
            }
        gate["checks"]["nll"] = nll_checks

    if "greedy" in cs and "greedy" in rs:
        ci, ri = cs["greedy"]["items"], rs["greedy"]["items"]
        exact = 0
        tok_agree = 0
        tok_tot = 0
        for a, b in zip(ci, ri):
            ta, tb = a["tokens"], b["tokens"]
            if ta == tb:
                exact += 1
            m = min(len(ta), len(tb))
            tok_agree += sum(1 for x, y in zip(ta[:m], tb[:m]) if x == y)
            tok_tot += m
        gate["checks"]["greedy"] = {
            "exact_prompts": exact, "total_prompts": len(ci),
            "exact_rate_pct": round(100.0 * exact / max(1, len(ci)), 2),
            "token_match_pct": round(100.0 * tok_agree / max(1, tok_tot), 2),
        }

    if "tools" in cs and "tools" in rs:
        cv, rv = cs["tools"]["validity_rate_pct"], rs["tools"]["validity_rate_pct"]
        ok = cv >= rv
        if not ok:
            gate["pass"] = False
        gate["checks"]["tools"] = {"cur_pct": cv, "ref_pct": rv, "pass": ok}

    if "niah" in cs and "niah" in rs:
        cv, rv = cs["niah"]["pass_rate_pct"], rs["niah"]["pass_rate_pct"]
        ok = cv >= rv
        if not ok:
            gate["pass"] = False
        gate["checks"]["niah"] = {"cur_pct": cv, "ref_pct": rv, "pass": ok}

    if "vision" in cs and "vision" in rs:
        cv, rv = cs["vision"]["pass"], rs["vision"]["pass"]
        ok = (cv >= rv)
        if not ok:
            gate["pass"] = False
        gate["checks"]["vision"] = {"cur_pass": cv, "ref_pass": rv, "pass": ok}

    return gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--vision-bin", default=DEFAULT_VISION_BIN)
    ap.add_argument("--pack", default=DEFAULT_PACK)
    ap.add_argument("--shard1", default=DEFAULT_SHARD1)
    ap.add_argument("--shard2", default=DEFAULT_SHARD2)
    ap.add_argument("--mmproj", default=DEFAULT_MMPROJ)
    ap.add_argument("--rocblas-dir", default=str(REPO_ROOT / "terminal/tools/hip"))
    ap.add_argument("--prefill-mode", default="auto", choices=["auto", "chunked", "layer-major", "omit"])
    ap.add_argument("--kv", default="q4_0", choices=["q4_0", "k8v4", "int8", "fp16"])
    ap.add_argument("--mtp", default="on", choices=["on", "off"])
    ap.add_argument("--cache-state", default="warm", choices=["cold", "warm", "post-lm"])
    ap.add_argument("--vram-reserve-mib", type=int, default=128)
    ap.add_argument("--pcie-frac", default="0.25")
    ap.add_argument("--vision-enable", action="store_true", default=True)
    ap.add_argument("--sections", default="nll,greedy,tools,niah,vision")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--config", default="", help="Optional strata-*.json config (preserves UMA/desktop guards)")
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default="")
    args = ap.parse_args()

    sections = {s.strip() for s in args.sections.split(",") if s.strip()}
    tok = Tokenizer.from_dir(Path(args.pack) / "tokenizer")
    env = build_base_env(args.rocblas_dir, args.env, getattr(args, 'config', ''))

    report = {
        "bin": args.bin,
        "prefill_mode": args.prefill_mode,
        "kv": args.kv,
        "mtp": args.mtp,
        "cache_state": args.cache_state,
        "vram_reserve_mib": args.vram_reserve_mib,
        "pcie_frac": args.pcie_frac,
        "sections": sorted(sections),
        "results": run_all_sections(args, tok, env, sections),
    }

    if args.compare:
        ref = json.loads(Path(args.compare).read_text())
        report["gate"] = compare_against_ref(report, ref)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))

    # Print concise summary
    res = report["results"]
    summary = {
        "out": args.out, "prefill_mode": args.prefill_mode, "kv": args.kv,
        "mtp": args.mtp, "cache_state": args.cache_state,
    }
    if "nll" in res:
        summary["nll_short_agg"] = {k: res["nll"]["short_agg"][k] for k in ("mean_nll", "ppl", "non_finite_logits")}
        summary["nll_long3264"] = {k: res["nll"]["long_3264_pf3200"][k] for k in ("mean_nll", "ppl", "non_finite_logits", "lm_active")}
    if "tools" in res:
        summary["tools_pct"] = res["tools"]["validity_rate_pct"]
    if "niah" in res:
        summary["niah_pct"] = res["niah"]["pass_rate_pct"]
    if "vision" in res:
        summary["vision"] = {k: res["vision"][k] for k in ("pass", "vram_delta_mib", "answer")}
    if "gate" in report:
        summary["gate"] = report["gate"]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
