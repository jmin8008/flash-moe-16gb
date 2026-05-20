#!/usr/bin/env python3
"""
repack_experts_mixtral.py — Repack Mixtral 8x7B MLX-4bit experts into flash-moe packed_experts/layer_XX.bin.

Mixtral arch:
  32 layers × 8 experts × {w1 (gate), w2 (down), w3 (up)}
  w1, w3: [14336, 4096] MLX-4bit
  w2:     [4096, 14336] MLX-4bit
  group_size = 64

Per-expert layout (mirrors Qwen3-30B but with Mixtral shapes):
  gate (w1).weight   [14336, 512] uint32     @ 0           29,360,128 B
  gate.scales        [14336, 64]  fp16       @ 29,360,128   1,835,008 B
  gate.biases        [14336, 64]  fp16       @ 31,195,136   1,835,008 B
  up (w3).weight     [14336, 512] uint32     @ 33,030,144  29,360,128 B
  up.scales          [14336, 64]  fp16       @ 62,390,272   1,835,008 B
  up.biases          [14336, 64]  fp16       @ 64,225,280   1,835,008 B
  down (w2).weight   [4096, 1792] uint32     @ 66,060,288  29,360,128 B
  down.scales        [4096, 224]  fp16       @ 95,420,416   1,835,008 B
  down.biases        [4096, 224]  fp16       @ 97,255,424   1,835,008 B
  TOTAL: 99,090,432 B per expert

Per layer (8 experts): 792,723,456 B (≈ 756 MB)
Total (32 layers): ≈ 24.2 GB

Output: packed_experts/layer_XX.bin (32 files)

Usage:
    python repack_experts_mixtral.py [--model PATH] [--output DIR]
"""

import argparse
import json
import os
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

# Architecture
NUM_LAYERS = 32
NUM_EXPERTS = 8
HIDDEN = 4096
INTERMEDIATE = 14336
GROUP_SIZE = 64

# Tensor shapes (MLX 4-bit packed)
W1_OUT, W1_IN = INTERMEDIATE, HIDDEN     # gate: [14336, 4096]
W3_OUT, W3_IN = INTERMEDIATE, HIDDEN     # up:   [14336, 4096]
W2_OUT, W2_IN = HIDDEN, INTERMEDIATE     # down: [4096, 14336]

W1_NG = W1_IN // GROUP_SIZE              # 64
W3_NG = W3_IN // GROUP_SIZE              # 64
W2_NG = W2_IN // GROUP_SIZE              # 224

# Packed shapes (8 nibbles per uint32)
W1_PACKED = W1_OUT * (W1_IN // 8) * 4    # 14336 * 512 * 4 = 29_360_128
W3_PACKED = W3_OUT * (W3_IN // 8) * 4    # same
W2_PACKED = W2_OUT * (W2_IN // 8) * 4    # 4096 * 1792 * 4 = 29_360_128

W1_SB_SIZE = W1_OUT * W1_NG * 2          # 14336 * 64 * 2 = 1_835_008  (fp16)
W3_SB_SIZE = W3_OUT * W3_NG * 2          # same
W2_SB_SIZE = W2_OUT * W2_NG * 2          # 4096 * 224 * 2 = 1_835_008  (same!)

GATE_W_OFF = 0
GATE_S_OFF = GATE_W_OFF + W1_PACKED      # 29_360_128
GATE_B_OFF = GATE_S_OFF + W1_SB_SIZE     # 31_195_136
UP_W_OFF   = GATE_B_OFF + W1_SB_SIZE     # 33_030_144
UP_S_OFF   = UP_W_OFF   + W3_PACKED      # 62_390_272
UP_B_OFF   = UP_S_OFF   + W3_SB_SIZE     # 64_225_280
DOWN_W_OFF = UP_B_OFF   + W3_SB_SIZE     # 66_060_288
DOWN_S_OFF = DOWN_W_OFF + W2_PACKED      # 95_420_416
DOWN_B_OFF = DOWN_S_OFF + W2_SB_SIZE     # 97_255_424
EXPERT_SIZE = DOWN_B_OFF + W2_SB_SIZE    # 99_090_432


def parse_safetensors_header(fp):
    with open(fp, 'rb') as f:
        hl = struct.unpack('<Q', f.read(8))[0]
        h = json.loads(f.read(hl))
        ds = 8 + hl
    return h, ds


def read_tensor(model_path: Path, weight_map, header_cache, tensor_name, expected_shape=None):
    """Read a single tensor from MLX-4bit safetensors. Returns bytes (raw)."""
    fn = weight_map[tensor_name]
    header, data_start = header_cache[fn]
    meta = header[tensor_name]
    byte_len = meta['data_offsets'][1] - meta['data_offsets'][0]
    if expected_shape is not None and list(meta['shape']) != list(expected_shape):
        raise ValueError(f"{tensor_name}: shape {meta['shape']} != expected {expected_shape}")
    with open(model_path / fn, 'rb') as f:
        f.seek(data_start + meta['data_offsets'][0])
        return f.read(byte_len), meta['shape'], meta['dtype']


def find_snapshot_dir(cache_root, repo_id):
    safe = repo_id.replace('/', '--')
    base = cache_root / f"models--{safe}"
    if not base.exists(): return None
    snaps = base / 'snapshots'
    if not snaps.exists(): return None
    candidates = sorted(snaps.iterdir())
    return candidates[-1] if candidates else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, default=None)
    ap.add_argument('--output', type=str, default='packed_experts')
    ap.add_argument('--limit-layer', type=int, default=None,
                    help='Smoke test: only process first N layers')
    args = ap.parse_args()

    if args.model is None:
        cache = Path(os.path.expanduser('~/.cache/huggingface/hub'))
        snap = find_snapshot_dir(cache, 'mlx-community/Mixtral-8x7B-Instruct-v0.1-4bit')
        if snap is None:
            print('ERROR: Mixtral snapshot not found in HF cache', file=sys.stderr)
            sys.exit(1)
        model_path = snap
    else:
        model_path = Path(args.model)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load weight index
    idx_path = model_path / 'model.safetensors.index.json'
    if idx_path.exists():
        with open(idx_path) as f:
            weight_map = json.load(f)['weight_map']
    else:
        # Single-shard fallback
        weight_map = {}
        for sf in model_path.glob('*.safetensors'):
            h, _ = parse_safetensors_header(sf)
            for name in h:
                if name != '__metadata__':
                    weight_map[name] = sf.name

    # Cache headers
    header_cache = {}
    for fn in set(weight_map.values()):
        header_cache[fn] = parse_safetensors_header(model_path / fn)

    print(f"Model:  {model_path}")
    print(f"Output: {out_dir}")
    print(f"Per-expert: {EXPERT_SIZE} B ({EXPERT_SIZE/1e6:.1f} MB)")
    print(f"Per-layer:  {NUM_EXPERTS * EXPERT_SIZE} B ({NUM_EXPERTS * EXPERT_SIZE/1e6:.1f} MB)")
    print(f"Total:      {NUM_LAYERS * NUM_EXPERTS * EXPERT_SIZE} B "
          f"({NUM_LAYERS * NUM_EXPERTS * EXPERT_SIZE/1e9:.2f} GB)")

    n_layers = args.limit_layer if args.limit_layer is not None else NUM_LAYERS
    t0 = time.time()

    for layer in range(n_layers):
        layer_blob = bytearray(NUM_EXPERTS * EXPERT_SIZE)
        layer_view = memoryview(layer_blob)

        for e in range(NUM_EXPERTS):
            base = e * EXPERT_SIZE
            prefix = f"model.layers.{layer}.block_sparse_moe.experts.{e}"

            # w1 (gate)
            w1_w, _, _ = read_tensor(model_path, weight_map, header_cache,
                                     f"{prefix}.w1.weight", [W1_OUT, W1_IN // 8])
            w1_s, _, _ = read_tensor(model_path, weight_map, header_cache,
                                     f"{prefix}.w1.scales", [W1_OUT, W1_NG])
            w1_b, _, _ = read_tensor(model_path, weight_map, header_cache,
                                     f"{prefix}.w1.biases", [W1_OUT, W1_NG])
            layer_view[base + GATE_W_OFF:base + GATE_W_OFF + W1_PACKED] = w1_w
            layer_view[base + GATE_S_OFF:base + GATE_S_OFF + W1_SB_SIZE] = w1_s
            layer_view[base + GATE_B_OFF:base + GATE_B_OFF + W1_SB_SIZE] = w1_b

            # w3 (up)
            w3_w, _, _ = read_tensor(model_path, weight_map, header_cache,
                                     f"{prefix}.w3.weight", [W3_OUT, W3_IN // 8])
            w3_s, _, _ = read_tensor(model_path, weight_map, header_cache,
                                     f"{prefix}.w3.scales", [W3_OUT, W3_NG])
            w3_b, _, _ = read_tensor(model_path, weight_map, header_cache,
                                     f"{prefix}.w3.biases", [W3_OUT, W3_NG])
            layer_view[base + UP_W_OFF:base + UP_W_OFF + W3_PACKED] = w3_w
            layer_view[base + UP_S_OFF:base + UP_S_OFF + W3_SB_SIZE] = w3_s
            layer_view[base + UP_B_OFF:base + UP_B_OFF + W3_SB_SIZE] = w3_b

            # w2 (down)
            w2_w, _, _ = read_tensor(model_path, weight_map, header_cache,
                                     f"{prefix}.w2.weight", [W2_OUT, W2_IN // 8])
            w2_s, _, _ = read_tensor(model_path, weight_map, header_cache,
                                     f"{prefix}.w2.scales", [W2_OUT, W2_NG])
            w2_b, _, _ = read_tensor(model_path, weight_map, header_cache,
                                     f"{prefix}.w2.biases", [W2_OUT, W2_NG])
            layer_view[base + DOWN_W_OFF:base + DOWN_W_OFF + W2_PACKED] = w2_w
            layer_view[base + DOWN_S_OFF:base + DOWN_S_OFF + W2_SB_SIZE] = w2_s
            layer_view[base + DOWN_B_OFF:base + DOWN_B_OFF + W2_SB_SIZE] = w2_b

        out_path = out_dir / f"layer_{layer:02d}.bin"
        with open(out_path, 'wb') as f:
            f.write(layer_blob)

        elapsed = time.time() - t0
        per_layer = elapsed / (layer + 1)
        eta = per_layer * (n_layers - layer - 1)
        print(f"[layer {layer:02d}/{n_layers-1}] wrote {out_path.name} ({len(layer_blob)/1e6:.1f} MB) "
              f"elapsed={elapsed:.1f}s per-layer={per_layer:.2f}s ETA={eta:.0f}s")

    total_size = sum((out_dir / f"layer_{i:02d}.bin").stat().st_size for i in range(n_layers))
    print(f"\nTotal: {n_layers} layers, {total_size/1e9:.2f} GB")
    print(f"Wall:  {time.time() - t0:.1f}s")


if __name__ == '__main__':
    main()
