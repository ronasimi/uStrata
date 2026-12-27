#!/usr/bin/env python3
"""Convert a HuggingFace PEFT Qwen4 LoRA (adapter_config.json + adapter_model.safetensors)
into a GGUF v3 LoRA adapter file compatible with uStrata (--lora) and llama.cpp (--lora).

Zero external dependencies beyond NumPy.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import struct
import sys
import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

MODULE_MAP = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "attn.wo_ud": "attn_output.weight",
    "linear_attn.in_proj_qkv": "attn_qkv.weight",
    "linear_attn.in_proj_z": "attn_gate.weight",
    "linear_attn.out_proj": "ssm_out.weight",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
}

LAYER_RE = re.compile(r"layers\.(\d+)\.(.+?)(?:\.linear)?\.(lora_[AB])(?:\.default)?\.weight$")


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_str(k: str, v: str) -> bytes:
    return _pack_str(k) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_str(v)


def _pack_kv_f32(k: str, v: float) -> bytes:
    return _pack_str(k) + struct.pack("<If", GGUF_TYPE_FLOAT32, float(v))


def _load_safetensors_array(f, data_start: int, info: dict) -> np.ndarray:
    dtype = info["dtype"]
    shape = tuple(info["shape"])
    off0, off1 = info["data_offsets"]
    f.seek(data_start + off0)
    raw = f.read(off1 - off0)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape)
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u16.view(np.float32).reshape(shape)
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def convert(src_dir: pathlib.Path, out_path: pathlib.Path, out_dtype: str = "f16") -> None:
    cfg_path = src_dir / "adapter_config.json"
    st_path = src_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not st_path.is_file():
        raise FileNotFoundError(f"Expected adapter_config.json and adapter_model.safetensors in {src_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    alpha = float(cfg.get("lora_alpha", cfg.get("r", 1)))
    ggml_type = GGML_TYPE_F16 if out_dtype == "f16" else GGML_TYPE_F32
    np_dtype = np.float16 if out_dtype == "f16" else np.float32

    tensors: list[tuple[str, tuple[int, int], bytes]] = []
    skipped_experts = 0
    skipped_other: list[str] = []

    with st_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        data_start = 8 + hlen

        for key in sorted(hdr.keys()):
            if key == "__metadata__":
                continue
            m = LAYER_RE.search(key)
            if not m:
                skipped_other.append(key)
                continue
            layer_idx, mod_name, ab = int(m.group(1)), m.group(2), m.group(3)
            gguf_suffix = MODULE_MAP.get(mod_name)
            if gguf_suffix is None:
                if "experts" in mod_name:
                    skipped_experts += 1
                else:
                    skipped_other.append(key)
                continue
            arr = _load_safetensors_array(f, data_start, hdr[key])
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D tensor for {key}, got shape {arr.shape}")
            # PyTorch [rows, cols] row-major == GGUF [ne0=cols, ne1=rows]
            ne0, ne1 = int(arr.shape[1]), int(arr.shape[0])
            gguf_name = f"blk.{layer_idx}.{gguf_suffix}.{ab.lower()}"
            payload = np.ascontiguousarray(arr.astype(np_dtype)).tobytes()
            tensors.append((gguf_name, (ne0, ne1), payload))

    if not tensors:
        raise RuntimeError(f"No supported Qwen4 LoRA tensors found in {st_path}")

    kvs = [
        _pack_kv_str("general.architecture", "qwen4exp"),
        _pack_kv_str("general.type", "adapter"),
        _pack_kv_str("adapter.type", "lora"),
        _pack_kv_f32("adapter.lora.alpha", alpha),
    ]

    # Build tensor info table with 32-byte aligned offsets
    tinfo_parts: list[bytes] = []
    offset = 0
    for name, (ne0, ne1), payload in tensors:
        tinfo_parts.append(
            _pack_str(name)
            + struct.pack("<IQQIQ", 2, ne0, ne1, ggml_type, offset)
        )
        offset += len(payload)
        pad = (GGUF_DEFAULT_ALIGNMENT - (offset % GGUF_DEFAULT_ALIGNMENT)) % GGUF_DEFAULT_ALIGNMENT
        offset += pad

    header = (
        GGUF_MAGIC
        + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
        + b"".join(kvs)
        + b"".join(tinfo_parts)
    )
    header_pad = (GGUF_DEFAULT_ALIGNMENT - (len(header) % GGUF_DEFAULT_ALIGNMENT)) % GGUF_DEFAULT_ALIGNMENT

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as out:
        out.write(header)
        if header_pad:
            out.write(b"\x00" * header_pad)
        for _, _, payload in tensors:
            out.write(payload)
            pad = (GGUF_DEFAULT_ALIGNMENT - (len(payload) % GGUF_DEFAULT_ALIGNMENT)) % GGUF_DEFAULT_ALIGNMENT
            if pad:
                out.write(b"\x00" * pad)

    print(
        f"Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB): "
        f"{len(tensors)} tensors ({len(tensors)//2} pairs), alpha={alpha}, dtype={out_dtype}"
    )
    if skipped_experts:
        print(f"Note: skipped {skipped_experts} routed-expert LoRA tensors (only dense projections supported by NativeDense)")
    if skipped_other:
        print(f"Note: skipped {len(skipped_other)} unrecognized tensors: {skipped_other[:5]}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert HuggingFace PEFT Qwen4 LoRA to GGUF v3 LoRA")
    ap.add_argument("--src", required=True, type=pathlib.Path, help="Directory with adapter_config.json + adapter_model.safetensors")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="Output .gguf path")
    ap.add_argument("--dtype", choices=("f16", "f32"), default="f16")
    args = ap.parse_args()
    convert(args.src, args.out, args.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
