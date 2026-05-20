#!/usr/bin/env python3
"""Repack Qwen3-30B-A3B-Thinking MLX-4bit experts into per-layer packed binaries.

MLX quantizes all 128 experts per layer as *batched* "switch_mlp" tensors:
  model.layers.{L}.mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}
Each batched tensor has leading dim = 128 (num_experts). We slice per expert and
pack them contiguously in the same 9-component layout used by the 397B engine.

Output: packed_experts/layer_XX.bin  (128 experts × 2,654,208 bytes = ~340 MB each)

Layout per expert (2,654,208 bytes):
  gate_proj.weight  [768, 256] uint32   @ 0        (786,432 B)
  gate_proj.scales  [768, 32]  bf16     @ 786432   (49,152 B)
  gate_proj.biases  [768, 32]  bf16     @ 835584   (49,152 B)
  up_proj.weight    [768, 256] uint32   @ 884736   (786,432 B)
  up_proj.scales    [768, 32]  bf16     @ 1671168  (49,152 B)
  up_proj.biases    [768, 32]  bf16     @ 1720320  (49,152 B)
  down_proj.weight  [2048, 96] uint32   @ 1769472  (786,432 B)
  down_proj.scales  [2048, 12] bf16     @ 2555904  (49,152 B)
  down_proj.biases  [2048, 12] bf16     @ 2605056  (49,152 B)

Shapes derive from:
  hidden_size=2048, moe_intermediate_size=768, num_experts=128, bits=4, group_size=64
  weight packs 8 nibbles per uint32 → [out_dim, in_dim/8]
  scales/biases one per (out_dim, in_dim/group_size) group in bf16
"""

import argparse
import json
import os
import sys
import time

from safetensors import safe_open

# Architecture (Qwen3-30B-A3B-Thinking-2507 MLX 4-bit)
NUM_EXPERTS = 128
NUM_LAYERS = 48
HIDDEN = 2048
MOE_INT = 768
GROUP_SIZE = 64

# Per-expert component sizes (bytes)
W_GATE_UP = MOE_INT * (HIDDEN // 8) * 4                  # 768*256*4   = 786432
S_GATE_UP = MOE_INT * (HIDDEN // GROUP_SIZE) * 2         # 768*32*2    = 49152
W_DOWN    = HIDDEN * (MOE_INT // 8) * 4                  # 2048*96*4   = 786432
S_DOWN    = HIDDEN * (MOE_INT // GROUP_SIZE) * 2         # 2048*12*2   = 49152

COMPONENTS = [
    ("gate_proj", "weight",  W_GATE_UP),
    ("gate_proj", "scales",  S_GATE_UP),
    ("gate_proj", "biases",  S_GATE_UP),
    ("up_proj",   "weight",  W_GATE_UP),
    ("up_proj",   "scales",  S_GATE_UP),
    ("up_proj",   "biases",  S_GATE_UP),
    ("down_proj", "weight",  W_DOWN),
    ("down_proj", "scales",  S_DOWN),
    ("down_proj", "biases",  S_DOWN),
]

# Component offsets within expert block
OFFSETS = []
_acc = 0
for proj, typ, size in COMPONENTS:
    OFFSETS.append((proj, typ, _acc, size))
    _acc += size
EXPERT_SIZE = _acc  # 2,654,208
LAYER_SIZE = NUM_EXPERTS * EXPERT_SIZE  # 339,738,624 bytes (~324 MB)


def parse_layers(spec):
    if spec is None or spec == 'all':
        return list(range(NUM_LAYERS))
    layers = []
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-', 1)
            layers.extend(range(int(a), int(b) + 1))
        else:
            layers.append(int(part))
    return sorted(set(layers))


def load_weight_map(src_dir):
    idx_path = os.path.join(src_dir, "model.safetensors.index.json")
    with open(idx_path) as f:
        idx = json.load(f)
    return idx["weight_map"]


def repack_layer(layer_idx, src_dir, weight_map, out_dir, dry_run=False):
    t0 = time.monotonic()

    # Group this layer's 9 switch_mlp tensors by the shard that contains them.
    # A layer can straddle shard boundaries (e.g. down_proj lands in the next shard).
    by_shard = {}
    for proj, typ, _, _ in OFFSETS:
        key = f"model.layers.{layer_idx}.mlp.switch_mlp.{proj}.{typ}"
        if key not in weight_map:
            raise KeyError(f"Missing tensor in index: {key}")
        by_shard.setdefault(weight_map[key], []).append((proj, typ, key))

    batched = {}
    for shard_name, entries in by_shard.items():
        shard_path = os.path.join(src_dir, shard_name)
        with safe_open(shard_path, framework="numpy") as st:
            for proj, typ, key in entries:
                batched[(proj, typ)] = st.get_tensor(key)

    # Sanity-check leading dim
    for (proj, typ), arr in batched.items():
        if arr.shape[0] != NUM_EXPERTS:
            raise RuntimeError(
                f"Layer {layer_idx} {proj}.{typ} leading dim = {arr.shape[0]}, expected {NUM_EXPERTS}. "
                f"Full shape: {arr.shape}"
            )

    # Verify per-expert byte size of each slice matches our EXPERT_SIZE layout.
    expected = {
        ("gate_proj", "weight"): W_GATE_UP,
        ("gate_proj", "scales"): S_GATE_UP,
        ("gate_proj", "biases"): S_GATE_UP,
        ("up_proj",   "weight"): W_GATE_UP,
        ("up_proj",   "scales"): S_GATE_UP,
        ("up_proj",   "biases"): S_GATE_UP,
        ("down_proj", "weight"): W_DOWN,
        ("down_proj", "scales"): S_DOWN,
        ("down_proj", "biases"): S_DOWN,
    }
    for (proj, typ), arr in batched.items():
        per_expert_bytes = arr.nbytes // NUM_EXPERTS
        if per_expert_bytes != expected[(proj, typ)]:
            raise RuntimeError(
                f"Layer {layer_idx} {proj}.{typ}: per-expert bytes = {per_expert_bytes}, "
                f"expected {expected[(proj, typ)]}. Shape = {arr.shape}, dtype = {arr.dtype}"
            )

    if dry_run:
        print(f"  Layer {layer_idx:2d}: DRY RUN OK (all {len(OFFSETS)} tensors validated)")
        return 0, time.monotonic() - t0

    # Build layer buffer.
    buf = bytearray(LAYER_SIZE)
    for expert_idx in range(NUM_EXPERTS):
        base = expert_idx * EXPERT_SIZE
        for proj, typ, off, size in OFFSETS:
            src = batched[(proj, typ)][expert_idx].tobytes()
            assert len(src) == size, f"size mismatch: got {len(src)} want {size}"
            buf[base + off : base + off + size] = src

    out_path = os.path.join(out_dir, f"layer_{layer_idx:02d}.bin")
    with open(out_path, "wb") as f:
        f.write(buf)

    elapsed = time.monotonic() - t0
    return LAYER_SIZE, elapsed


def write_layout(out_dir):
    layout = {
        "expert_size": EXPERT_SIZE,
        "num_experts": NUM_EXPERTS,
        "num_layers": NUM_LAYERS,
        "hidden": HIDDEN,
        "moe_intermediate": MOE_INT,
        "group_size": GROUP_SIZE,
        "bits": 4,
        "components": [
            {"name": f"{proj}.{typ}", "offset": off, "size": size}
            for proj, typ, off, size in OFFSETS
        ],
    }
    path = os.path.join(out_dir, "layout.json")
    with open(path, "w") as f:
        json.dump(layout, f, indent=2)
    print(f"Wrote {path}")


def verify_layer(layer_idx, src_dir, weight_map, out_dir):
    """Spot-check a few experts against the batched source tensors."""
    packed_path = os.path.join(out_dir, f"layer_{layer_idx:02d}.bin")
    if not os.path.exists(packed_path):
        print(f"  Layer {layer_idx}: packed file not found")
        return False

    # Pre-load the batched source tensors (may span multiple shards).
    by_shard = {}
    for proj, typ, _, _ in OFFSETS:
        key = f"model.layers.{layer_idx}.mlp.switch_mlp.{proj}.{typ}"
        by_shard.setdefault(weight_map[key], []).append((proj, typ, key))
    source = {}
    for shard_name, entries in by_shard.items():
        shard_path = os.path.join(src_dir, shard_name)
        with safe_open(shard_path, framework="numpy") as st:
            for proj, typ, key in entries:
                source[(proj, typ)] = st.get_tensor(key)

    mismatches = 0
    with open(packed_path, "rb") as fp:
        for expert_idx in [0, 1, 63, 127]:
            for proj, typ, off, size in OFFSETS:
                orig = source[(proj, typ)][expert_idx].tobytes()
                fp.seek(expert_idx * EXPERT_SIZE + off)
                got = fp.read(size)
                if orig != got:
                    print(f"  MISMATCH: layer {layer_idx} expert {expert_idx} {proj}.{typ}")
                    mismatches += 1
    if mismatches == 0:
        print(f"  Layer {layer_idx}: verification PASSED (experts 0, 1, 63, 127)")
    return mismatches == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="/Users/open/workspace/flash-moe/metal_infer/qwen3_30b_src",
                   help="Path to downloaded MLX 4-bit snapshot")
    p.add_argument("--out", default="/Users/open/workspace/flash-moe/metal_infer/packed_experts",
                   help="Output directory for layer_XX.bin files")
    p.add_argument("--layers", default=None, help='"all", "0-4", "0,5,10"')
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verify-only", type=int, default=None)
    args = p.parse_args()

    weight_map = load_weight_map(args.src)

    os.makedirs(args.out, exist_ok=True)
    print(f"Source: {args.src}")
    print(f"Output: {args.out}")
    print(f"Expert size: {EXPERT_SIZE:,} bytes  |  Layer size: {LAYER_SIZE / 1024**2:.1f} MB")

    if args.verify_only is not None:
        verify_layer(args.verify_only, args.src, weight_map, args.out)
        return

    layers = parse_layers(args.layers)
    print(f"Layers: {layers[0]}..{layers[-1]} ({len(layers)})")

    total_bytes = len(layers) * LAYER_SIZE
    stat = os.statvfs(args.out)
    free = stat.f_bavail * stat.f_frsize
    print(f"Total to write: {total_bytes / 1024**3:.2f} GB  |  Free: {free / 1024**3:.1f} GB")
    if not args.dry_run and free < total_bytes + (1 << 30):
        print("ABORT: insufficient free space")
        sys.exit(1)

    if not args.dry_run:
        write_layout(args.out)

    t_start = time.monotonic()
    total_written = 0
    for i, L in enumerate(layers):
        written, elapsed = repack_layer(L, args.src, weight_map, args.out, dry_run=args.dry_run)
        total_written += written
        if not args.dry_run and written > 0:
            mb = written / 1024**2
            gb_sec = (written / elapsed / 1024**3) if elapsed > 0 else float("inf")
            eta = (len(layers) - i - 1) * (time.monotonic() - t_start) / (i + 1)
            print(f"  Layer {L:2d}: {mb:.1f} MB in {elapsed:.2f}s  ({gb_sec:.2f} GB/s)  ETA {eta:.0f}s")
            if not verify_layer(L, args.src, weight_map, args.out):
                print(f"ABORT: verification failed for layer {L}")
                sys.exit(1)

    print(f"\nDONE: wrote {total_written / 1024**3:.2f} GB in {time.monotonic() - t_start:.1f}s")


if __name__ == "__main__":
    main()
