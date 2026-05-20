#!/usr/bin/env python3
"""
extract_weights_mixtral.py — Extract non-expert weights from Mixtral-8x7B-Instruct-v0.1-4bit
into model_weights.bin + model_weights.json for flash-moe ingestion.

Mixtral arch (vs Qwen3-30B-A3B for reference):
  hidden_size:           4096   (Qwen3: 2048)
  intermediate_size:    14336   (Qwen3: 768)
  num_hidden_layers:       32   (Qwen3: 48)
  num_attention_heads:     32   (Qwen3: 32)
  num_key_value_heads:      8   (Qwen3: 4)   GQA fold = 4
  head_dim:               128
  num_local_experts:        8   (Qwen3: 128)
  num_experts_per_tok:      2   (Qwen3: 4)
  vocab_size:           32000   (Qwen3: 151936)
  rope_theta:           1e6     (Qwen3: 1e4)

Non-expert tensors (per layer):
  model.layers.X.self_attn.q_proj.weight              [4096, 4096] MLX4 packed
  model.layers.X.self_attn.q_proj.scales              [4096, 64]   fp16
  model.layers.X.self_attn.q_proj.biases              [4096, 64]   fp16
  model.layers.X.self_attn.k_proj.weight              [1024, 4096] MLX4
  ... (scales/biases similar)
  model.layers.X.self_attn.v_proj.weight              [1024, 4096]
  model.layers.X.self_attn.o_proj.weight              [4096, 4096]
  model.layers.X.input_layernorm.weight               [4096] fp16
  model.layers.X.post_attention_layernorm.weight      [4096]
  model.layers.X.block_sparse_moe.gate.weight         [8, 4096] (router, fp16 NOT quantized)

Global:
  model.embed_tokens.weight  [32000, 4096]
  model.norm.weight          [4096]
  lm_head.weight             [32000, 4096]

Skipped (extracted by repack_experts_mixtral.py):
  model.layers.X.block_sparse_moe.experts.E.w1.weight  [14336, 4096] MLX4
  model.layers.X.block_sparse_moe.experts.E.w2.weight  [4096, 14336]
  model.layers.X.block_sparse_moe.experts.E.w3.weight  [14336, 4096]

Output:
  model_weights.bin                    binary blob (~5 GB packed)
  model_weights.json                   tensor manifest

Usage:
    python extract_weights_mixtral.py [--model PATH] [--output DIR]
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


def parse_safetensors_header(filepath):
    with open(filepath, 'rb') as f:
        header_len = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_start = 8 + header_len
    return header, data_start


def find_snapshot_dir(cache_root: Path, repo_id: str) -> Path:
    """Resolve the actual snapshot dir for an MLX/HF cached model."""
    safe_repo = repo_id.replace('/', '--')
    base = cache_root / f"models--{safe_repo}"
    if not base.exists():
        return None
    snapshots = base / "snapshots"
    if not snapshots.exists():
        return None
    # Pick the most recent snapshot (lexicographically last is often newest commit hash)
    candidates = sorted(snapshots.iterdir())
    if not candidates:
        return None
    return candidates[-1]


def main():
    parser = argparse.ArgumentParser(description='Extract non-expert weights for Mixtral 8x7B → flash-moe')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to model directory (default: ~/.cache/huggingface/.../Mixtral-8x7B-Instruct-v0.1-4bit/snapshots/<hash>)')
    parser.add_argument('--output', type=str, default='.',
                        help='Output dir for model_weights.bin + .json')
    args = parser.parse_args()

    if args.model is None:
        cache = Path(os.path.expanduser('~/.cache/huggingface/hub'))
        snap = find_snapshot_dir(cache, 'mlx-community/Mixtral-8x7B-Instruct-v0.1-4bit')
        if snap is None:
            print('ERROR: cannot find Mixtral 4-bit snapshot. Run huggingface-cli download first.', file=sys.stderr)
            sys.exit(1)
        model_path = snap
    else:
        model_path = Path(args.model)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Model:  {model_path}")
    print(f"Output: {output_dir}")

    # Load index (or fall back to single-file)
    index_path = model_path / 'model.safetensors.index.json'
    if index_path.exists():
        with open(index_path) as f:
            idx = json.load(f)
        weight_map = idx['weight_map']
    else:
        # Single-shard fallback: list all .safetensors files and probe their headers
        weight_map = {}
        for safe in model_path.glob('*.safetensors'):
            header, _ = parse_safetensors_header(str(safe))
            for name in header:
                if name == '__metadata__':
                    continue
                weight_map[name] = safe.name

    # Filter: skip expert weights (block_sparse_moe.experts.E.{w1,w2,w3})
    expert_pat = re.compile(r'\.block_sparse_moe\.experts\.\d+\.(w1|w2|w3)\.(weight|scales|biases)$')
    tensors_to_extract = {}
    skipped_expert = 0
    for name, filename in weight_map.items():
        if expert_pat.search(name):
            skipped_expert += 1
            continue
        tensors_to_extract[name] = filename

    print(f"Index size: {len(weight_map)}")
    print(f"Skip experts: {skipped_expert} (handled by repack_experts_mixtral.py)")
    print(f"Extract: {len(tensors_to_extract)} tensors")

    # Group by shard for sequential I/O
    by_file = defaultdict(list)
    for name, fn in tensors_to_extract.items():
        by_file[fn].append(name)

    header_cache = {}
    for fn in sorted(by_file.keys()):
        header_cache[fn] = parse_safetensors_header(str(model_path / fn))

    def sanitize(name):
        # Drop the leading "model." prefix to match flash-moe naming.
        if name.startswith('model.'):
            return name[len('model.'):]
        return name

    all_tensors = []
    for name in sorted(tensors_to_extract.keys()):
        all_tensors.append((sanitize(name), name, tensors_to_extract[name]))

    bin_path = output_dir / 'model_weights.bin'
    manifest = {
        "model": str(model_path),
        "num_tensors": len(all_tensors),
        "tensors": {},
        # Mixtral 8x7B-Instruct-v0.1 config
        "config": {
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,    # GQA: fold ratio 32/8 = 4
            "head_dim": 128,
            "vocab_size": 32000,
            "rms_norm_eps": 1e-5,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 14336,
            "rope_theta": 1000000.0,
            "tokenizer": "mistral_sentencepiece_v1",
            "chat_template": "mistral_inst_v1",
            "eos_token_id": 2,
            "bos_token_id": 1,
        },
        "_note": "All layers are full-attention (no GatedDeltaNet)."
    }
    # Mixtral has no mixed layer types — uniform full attention.
    manifest["config"]["layer_types"] = ["full_attention"] * 32

    print(f"\nWriting {bin_path}...")
    t0 = time.time()
    offset = 0
    ALIGN = 64

    with open(bin_path, 'wb') as out_f:
        for i, (san_name, orig_name, filename) in enumerate(all_tensors):
            filepath = model_path / filename
            header, data_start = header_cache[filename]
            if orig_name not in header:
                print(f"  WARN: {orig_name} not in {filename}, skip")
                continue
            meta = header[orig_name]
            byte_len = meta['data_offsets'][1] - meta['data_offsets'][0]
            shape = meta['shape']
            dtype = meta['dtype']

            if offset % ALIGN != 0:
                pad = ALIGN - (offset % ALIGN)
                out_f.write(b'\x00' * pad)
                offset += pad

            with open(filepath, 'rb') as sf:
                sf.seek(data_start + meta['data_offsets'][0])
                data = sf.read(byte_len)
            out_f.write(data)

            manifest["tensors"][san_name] = {
                "offset": offset, "size": byte_len, "shape": shape, "dtype": dtype,
            }
            offset += byte_len
            if (i + 1) % 50 == 0:
                print(f"  [{i+1:4d}/{len(all_tensors)}] {san_name[:60]:60s}  offset={offset/1e6:.1f} MB")

    bin_size = bin_path.stat().st_size
    print(f"\nbin size: {bin_size/1e6:.1f} MB ({bin_size} bytes)")

    json_path = output_dir / 'model_weights.json'
    with open(json_path, 'w') as jf:
        json.dump(manifest, jf, indent=2)
    print(f"manifest: {json_path}")
    print(f"elapsed:  {time.time() - t0:.1f}s")

    # Print summary of which tensors were extracted (sanity)
    bucket = defaultdict(int)
    for name in manifest["tensors"]:
        if name.startswith("layers."):
            kind = '.'.join(name.split('.')[2:])
        else:
            kind = name
        bucket[kind] += 1
    print("\n=== Extracted tensors by kind ===")
    for k, n in sorted(bucket.items()):
        print(f"  {n:4d}  {k}")


if __name__ == '__main__':
    main()
