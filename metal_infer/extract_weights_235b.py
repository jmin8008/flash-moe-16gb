#!/usr/bin/env python3
"""extract_weights_235b.py — Extract non-expert weights from Qwen3-235B-A22B-Instruct-2507 MLX-4bit.

Outputs to --output dir:
  model_weights_235b.bin   contiguous binary, 64-byte aligned per tensor
  model_weights_235b.json  manifest: per-tensor offset/size/shape/dtype + config

Skips:
  - switch_mlp.{gate,up,down}_proj.*  (expert weights — handled by repack_experts_235b.py)

Keeps everything else: embed_tokens, lm_head, model.norm, per-layer attention (q/k/v/o
with their scales/biases + q_norm + k_norm), layer norms, and the 8-bit MoE router
(mlp.gate.{weight,scales,biases}).

Diff vs extract_weights_30b.py: hidden_size 2048→4096, layers 48→94, heads 32→64,
moe_intermediate 768→1536, rope_theta 1e7→5e6, default --model path.
"""

import argparse
import json
import os
import re
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path


def parse_safetensors_header(path):
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_start = 8 + header_len
    return header, data_start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/open/workspace/flash-moe/metal_infer/qwen3_235b_src",
                    help="Path to MLX 4-bit snapshot directory")
    ap.add_argument("--output", default="/Users/open/workspace/flash-moe/metal_infer",
                    help="Output directory for model_weights_235b.bin and .json")
    args = ap.parse_args()

    model_path = Path(args.model)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    idx_path = model_path / "model.safetensors.index.json"
    if not idx_path.exists():
        print(f"ERROR: {idx_path} not found", file=sys.stderr)
        sys.exit(1)

    with open(idx_path) as f:
        idx = json.load(f)
    weight_map = idx["weight_map"]

    expert_pattern = re.compile(r"\.switch_mlp\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$")

    to_extract = {}
    skipped_expert = 0
    for name, shard in weight_map.items():
        if expert_pattern.search(name):
            skipped_expert += 1
            continue
        to_extract[name] = shard

    print(f"Model:         {model_path}")
    print(f"Total tensors: {len(weight_map)}")
    print(f"Skipped exp:   {skipped_expert}")
    print(f"Extracting:    {len(to_extract)}")

    by_shard = defaultdict(list)
    for name, shard in to_extract.items():
        by_shard[shard].append(name)

    print("\nParsing safetensors headers...")
    header_cache = {}
    for shard in sorted(by_shard.keys()):
        header_cache[shard] = parse_safetensors_header(str(model_path / shard))

    manifest = {
        "model": str(model_path),
        "num_tensors": len(to_extract),
        "tensors": {},
        "config": {
            "hidden_size": 4096,
            "num_hidden_layers": 94,
            "num_attention_heads": 64,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 1536,
            "partial_rotary_factor": 1.0,
            "rope_theta": 5000000.0,
            "norm_topk_prob": True,
            "tie_word_embeddings": False,
            "quantization": {"bits": 4, "group_size": 64, "gate_bits": 8},
        },
    }

    bin_path = out_dir / "model_weights_235b.bin"
    ALIGN = 64

    print(f"\nWriting {bin_path}...")
    t0 = time.time()
    offset = 0
    total = 0

    ordered = sorted(to_extract.keys())
    with open(bin_path, "wb") as out_f:
        for i, name in enumerate(ordered):
            shard = to_extract[name]
            header, data_start = header_cache[shard]
            if name not in header:
                print(f"  WARN: {name} not in {shard} header; skipping")
                continue
            meta = header[name]
            tstart, tend = meta["data_offsets"]
            size = tend - tstart

            if offset % ALIGN != 0:
                pad = ALIGN - (offset % ALIGN)
                out_f.write(b"\x00" * pad)
                offset += pad

            with open(model_path / shard, "rb") as sf:
                sf.seek(data_start + tstart)
                out_f.write(sf.read(size))

            manifest["tensors"][name] = {
                "offset": offset,
                "size": size,
                "shape": meta["shape"],
                "dtype": meta["dtype"],
            }
            offset += size
            total += size
            if (i + 1) % 100 == 0 or i == len(ordered) - 1:
                print(f"  [{i+1}/{len(ordered)}]  {total/1e6:.1f} MB")

    elapsed = time.time() - t0
    print(f"\nDone: {total/1e6:.1f} MB in {elapsed:.1f}s  ({total/elapsed/1e9:.2f} GB/s)")

    json_path = out_dir / "model_weights_235b.json"
    with open(json_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest: {json_path}")

    cats = defaultdict(lambda: {"n": 0, "b": 0})
    for name, info in manifest["tensors"].items():
        if "embed_tokens" in name:
            c = "embedding"
        elif "lm_head" in name:
            c = "lm_head"
        elif name == "model.norm.weight":
            c = "final_norm"
        elif "layernorm" in name:
            c = "layer_norms"
        elif "mlp.gate." in name:
            c = "moe_router_8bit"
        elif "self_attn.q_norm" in name or "self_attn.k_norm" in name:
            c = "qk_norms"
        elif "self_attn" in name:
            c = "attention"
        else:
            c = "other"
        cats[c]["n"] += 1
        cats[c]["b"] += info["size"]
    print("\nCategories:")
    for k in sorted(cats):
        print(f"  {k:18s}  {cats[k]['n']:4d}  {cats[k]['b']/1e6:8.1f} MB")


if __name__ == "__main__":
    main()
