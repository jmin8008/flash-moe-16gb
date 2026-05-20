#!/usr/bin/env python3
"""
repack_experts_235b_2bit.py — Pack Qwen3-235B MLX 4-bit experts to 2-bit, reading
directly from the safetensors source (no intermediate 4-bit packed dir required).

This differs from the 30B sibling: that script reads the already-packed 4-bit
binaries because the 30B 4-bit dir easily fits alongside the 2-bit output. For
235B (119 GB 4-bit) we delete the 4-bit dir BEFORE packing 2-bit (60 GB), so we
must source the original safetensors at qwen3_235b_src/.

NOTE: Qwen3-235B MLX 4-bit stores scales/biases as **bfloat16** (NOT float16
like the 30B sibling). We treat those uint16 buffers as bf16 throughout and
write bf16 on the 2-bit side too — this matches the shader's bf16_to_f32()
helper used by dequant_matvec_2bit.

2-bit format (per expert, 5,898,240 bytes):
  gate_proj.weight  [1536, 256]  uint32   @ 0           1,572,864 B
  gate_proj.scales  [1536, 64]   bfloat16 @ 1,572,864     196,608 B
  gate_proj.biases  [1536, 64]   bfloat16 @ 1,769,472     196,608 B
  up_proj.weight    [1536, 256]  uint32   @ 1,966,080   1,572,864 B
  up_proj.scales    [1536, 64]   bfloat16 @ 3,538,944     196,608 B
  up_proj.biases    [1536, 64]   bfloat16 @ 3,735,552     196,608 B
  down_proj.weight  [4096,  96]  uint32   @ 3,932,160   1,572,864 B
  down_proj.scales  [4096, 24]   bfloat16 @ 5,505,024     196,608 B
  down_proj.biases  [4096, 24]   bfloat16 @ 5,701,632     196,608 B

Requantization per group of 64 values:
  1. Dequantize: f[i] = uint4[i] * scale + bias
  2. New 2-bit params: S2 = (max(f) - min(f)) / 3, B2 = min(f)
  3. Quantize:   uint2[i] = clamp(round((f[i] - B2) / S2), 0, 3)
  4. Repack:     16 x 2-bit values per uint32
"""

import argparse
import json
import os
import sys
import time
import numpy as np
from pathlib import Path

import torch
from safetensors import safe_open

# ============================================================================
# Architecture (Qwen3-235B-A22B-Instruct-2507, MLX 4-bit)
# ============================================================================
NUM_EXPERTS = 128
NUM_LAYERS = 94
HIDDEN = 4096
MOE_INT = 1536
GROUP_SIZE = 64

# ============================================================================
# 2-bit layout (output)
# ============================================================================
GATE_W_SIZE_2 = MOE_INT * (HIDDEN // 16) * 4       # 1,572,864
GATE_S_SIZE   = MOE_INT * (HIDDEN // GROUP_SIZE) * 2  # 196,608
DOWN_W_SIZE_2 = HIDDEN * (MOE_INT // 16) * 4       # 1,572,864
DOWN_S_SIZE   = HIDDEN * (MOE_INT // GROUP_SIZE) * 2  # 196,608

GATE_W_OFF_2 = 0
GATE_S_OFF_2 = GATE_W_OFF_2 + GATE_W_SIZE_2        # 1,572,864
GATE_B_OFF_2 = GATE_S_OFF_2 + GATE_S_SIZE          # 1,769,472
UP_W_OFF_2   = GATE_B_OFF_2 + GATE_S_SIZE          # 1,966,080
UP_S_OFF_2   = UP_W_OFF_2   + GATE_W_SIZE_2        # 3,538,944
UP_B_OFF_2   = UP_S_OFF_2   + GATE_S_SIZE          # 3,735,552
DOWN_W_OFF_2 = UP_B_OFF_2   + GATE_S_SIZE          # 3,932,160
DOWN_S_OFF_2 = DOWN_W_OFF_2 + DOWN_W_SIZE_2        # 5,505,024
DOWN_B_OFF_2 = DOWN_S_OFF_2 + DOWN_S_SIZE          # 5,701,632
EXPERT_SIZE_2BIT = DOWN_B_OFF_2 + DOWN_S_SIZE      # 5,898,240

assert GATE_S_OFF_2 == 1_572_864
assert UP_W_OFF_2 == 1_966_080
assert DOWN_W_OFF_2 == 3_932_160
assert EXPERT_SIZE_2BIT == 5_898_240

LAYER_SIZE_2BIT = NUM_EXPERTS * EXPERT_SIZE_2BIT   # 754,974,720  (~720 MB)

# (name, out_dim, in_dim, w_off_2, s_off_2, b_off_2)
PROJS_2BIT = [
    ("gate_proj", MOE_INT, HIDDEN, GATE_W_OFF_2, GATE_S_OFF_2, GATE_B_OFF_2),
    ("up_proj",   MOE_INT, HIDDEN, UP_W_OFF_2,   UP_S_OFF_2,   UP_B_OFF_2),
    ("down_proj", HIDDEN, MOE_INT, DOWN_W_OFF_2, DOWN_S_OFF_2, DOWN_B_OFF_2),
]

# ============================================================================
# Pack/unpack helpers
# ============================================================================

def unpack_4bit(packed: np.ndarray) -> np.ndarray:
    """[..., N] uint32 -> [..., N*8] uint8 in [0,15]."""
    shape = packed.shape
    flat = packed.ravel()
    n = flat.size
    out = np.empty(n * 8, dtype=np.uint8)
    for i in range(8):
        out[i::8] = ((flat >> (i * 4)) & 0xF).astype(np.uint8)
    return out.reshape(shape[:-1] + (shape[-1] * 8,))


def pack_2bit(vals: np.ndarray) -> np.ndarray:
    """[..., M] uint8 in [0,3] -> [..., M/16] uint32 (LSB first)."""
    shape = vals.shape
    assert shape[-1] % 16 == 0
    n_packed = shape[-1] // 16
    flat = vals.reshape(-1, shape[-1])
    rows = flat.shape[0]
    out = np.zeros((rows, n_packed), dtype=np.uint32)
    for i in range(16):
        out |= flat[:, i::16].astype(np.uint32) << (i * 2)
    return out.reshape(shape[:-1] + (n_packed,))


# ============================================================================
# bf16 helpers (Qwen3-235B uses bfloat16, NOT IEEE float16)
# ============================================================================

def bf16_to_f32(arr_bf16_u16: np.ndarray) -> np.ndarray:
    """uint16 view of bf16 -> float32 by upper-half placement."""
    u32 = arr_bf16_u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(arr_bf16_u16.shape)


def f32_to_bf16(arr_f32: np.ndarray) -> np.ndarray:
    """float32 -> uint16 view of bf16, with round-to-nearest-even."""
    u32 = arr_f32.astype(np.float32).view(np.uint32)
    rounded = (u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


# ============================================================================
# Requantize one (out_dim, in_dim) projection: 4-bit -> 2-bit
# ============================================================================

def requantize_projection(
    packed_4bit: np.ndarray,   # [out_dim, in_dim/8] uint32
    scales_bf16: np.ndarray,   # [out_dim, num_groups] uint16 (bf16 bit pattern)
    biases_bf16: np.ndarray,   # [out_dim, num_groups] uint16 (bf16 bit pattern)
    out_dim: int,
    in_dim: int,
):
    num_groups = in_dim // GROUP_SIZE

    vals_4bit = unpack_4bit(packed_4bit)
    assert vals_4bit.shape == (out_dim, in_dim), \
        f"unpack got {vals_4bit.shape}, expected ({out_dim}, {in_dim})"

    s_f32 = bf16_to_f32(scales_bf16)   # [out_dim, num_groups]
    b_f32 = bf16_to_f32(biases_bf16)

    vals_grouped = vals_4bit.reshape(out_dim, num_groups, GROUP_SIZE).astype(np.float32)
    s = s_f32[:, :, np.newaxis]
    b = b_f32[:, :, np.newaxis]
    dequant = vals_grouped * s + b   # [out_dim, num_groups, 64]

    f_min = dequant.min(axis=2, keepdims=True)
    f_max = dequant.max(axis=2, keepdims=True)
    s2 = (f_max - f_min) / 3.0
    b2 = f_min

    degenerate = (s2 == 0.0)
    s2_safe = np.where(degenerate, 1.0, s2)

    vals_2bit_f = (dequant - b2) / s2_safe
    vals_2bit = np.clip(np.round(vals_2bit_f), 0, 3).astype(np.uint8)

    # Reconstruction error
    recon = vals_2bit.astype(np.float32) * s2 + b2
    rmse = float(np.sqrt(np.mean((dequant - recon) ** 2)))

    vals_2bit_flat = vals_2bit.reshape(out_dim, in_dim)
    packed_2bit = pack_2bit(vals_2bit_flat)

    new_scales_bf16 = f32_to_bf16(s2.squeeze(axis=2).astype(np.float32))
    new_biases_bf16 = f32_to_bf16(b2.squeeze(axis=2).astype(np.float32))

    return packed_2bit, new_scales_bf16, new_biases_bf16, rmse


# ============================================================================
# Load weight_map and shards for a given layer
# ============================================================================

def load_weight_map(src_dir):
    idx_path = os.path.join(src_dir, "model.safetensors.index.json")
    with open(idx_path) as f:
        idx = json.load(f)
    return idx["weight_map"]


def load_layer_tensors(layer_idx, src_dir, weight_map):
    """Load all 9 batched switch_mlp tensors for one layer (handles cross-shard)."""
    by_shard = {}
    for proj, _, _, _, _, _ in PROJS_2BIT:
        for typ in ("weight", "scales", "biases"):
            key = f"model.layers.{layer_idx}.mlp.switch_mlp.{proj}.{typ}"
            if key not in weight_map:
                raise KeyError(f"Missing tensor in index: {key}")
            by_shard.setdefault(weight_map[key], []).append((proj, typ, key))

    batched = {}
    for shard_name, entries in by_shard.items():
        shard_path = os.path.join(src_dir, shard_name)
        with safe_open(shard_path, framework="pt") as st:
            for proj, typ, key in entries:
                batched[(proj, typ)] = st.get_tensor(key)
    return batched


def torch_to_numpy_uint(arr, target_dtype):
    """Convert torch tensor to a numpy array with the given uint dtype, preserving
    raw bytes. Handles bf16 (element_size=2) by viewing as uint16."""
    sub = arr.contiguous()
    es = sub.element_size()
    if es == 4:
        view = sub.view(torch.uint32)
    elif es == 2:
        view = sub.view(torch.uint16)
    elif es == 1:
        view = sub.view(torch.uint8)
    else:
        raise ValueError(f"unsupported element size: {es}")
    return view.numpy().astype(target_dtype, copy=True)


# ============================================================================
# Layer driver
# ============================================================================

def repack_layer(layer_idx, src_dir, weight_map, out_dir):
    layer_t0 = time.monotonic()

    print(f"=== Layer {layer_idx:02d} ({NUM_EXPERTS} experts) ===")
    batched = load_layer_tensors(layer_idx, src_dir, weight_map)

    # Sanity-check shapes (per-expert dims must match)
    for proj, out_dim, in_dim, _, _, _ in PROJS_2BIT:
        w = batched[(proj, "weight")]
        s = batched[(proj, "scales")]
        b = batched[(proj, "biases")]
        if w.shape[0] != NUM_EXPERTS:
            raise RuntimeError(f"layer {layer_idx} {proj}.weight leading dim {w.shape[0]} != {NUM_EXPERTS}")
        # weight: [E, out_dim, in_dim/8]   scales/biases: [E, out_dim, in_dim/group]
        assert w.shape[1] == out_dim, f"{proj}.weight shape {w.shape} mismatch out_dim={out_dim}"
        assert w.shape[2] == in_dim // 8, f"{proj}.weight shape {w.shape} mismatch in_dim={in_dim}"
        assert s.shape[1] == out_dim and s.shape[2] == in_dim // GROUP_SIZE
        assert b.shape == s.shape

    # Pre-extract numpy uint views per (proj, typ)
    arrays = {}
    for proj, _, _, _, _, _ in PROJS_2BIT:
        arrays[(proj, "weight")] = torch_to_numpy_uint(batched[(proj, "weight")], np.uint32)
        arrays[(proj, "scales")] = torch_to_numpy_uint(batched[(proj, "scales")], np.uint16)
        arrays[(proj, "biases")] = torch_to_numpy_uint(batched[(proj, "biases")], np.uint16)

    out_path = Path(out_dir) / f"layer_{layer_idx:02d}.bin"
    rmse_accum = {p: 0.0 for p, _, _, _, _, _ in PROJS_2BIT}

    # Write streamingly per expert (avoids holding full layer in memory)
    with open(out_path, "wb") as fout:
        for eidx in range(NUM_EXPERTS):
            output = bytearray(EXPERT_SIZE_2BIT)
            for proj, out_dim, in_dim, w_off_2, s_off_2, b_off_2 in PROJS_2BIT:
                w_arr = arrays[(proj, "weight")][eidx]    # [out_dim, in_dim/8]
                s_arr = arrays[(proj, "scales")][eidx]    # [out_dim, num_groups]
                b_arr = arrays[(proj, "biases")][eidx]
                packed_2bit, new_scales, new_biases, rmse = requantize_projection(
                    w_arr, s_arr, b_arr, out_dim, in_dim
                )
                rmse_accum[proj] += rmse
                w_data = packed_2bit.tobytes()
                s_data = new_scales.tobytes()
                b_data = new_biases.tobytes()
                output[w_off_2 : w_off_2 + len(w_data)] = w_data
                output[s_off_2 : s_off_2 + len(s_data)] = s_data
                output[b_off_2 : b_off_2 + len(b_data)] = b_data
            fout.write(bytes(output))

            if (eidx + 1) % 32 == 0 or eidx == NUM_EXPERTS - 1:
                elapsed = time.monotonic() - layer_t0
                rate = (eidx + 1) / elapsed if elapsed > 0 else 0
                eta = (NUM_EXPERTS - eidx - 1) / rate if rate > 0 else 0
                print(f"  [{eidx + 1:3d}/{NUM_EXPERTS}] {elapsed:.1f}s  "
                      f"{rate:.1f} exp/s  ETA {eta:.0f}s")

    # Free the layer's tensors
    del batched, arrays

    avg_rmse = {p: rmse_accum[p] / NUM_EXPERTS for p in rmse_accum}
    layer_elapsed = time.monotonic() - layer_t0
    out_size = out_path.stat().st_size
    print(f"  done in {layer_elapsed:.1f}s ({NUM_EXPERTS / layer_elapsed:.1f} exp/s)")
    print(f"  Avg RMSE: gate={avg_rmse['gate_proj']:.6f}  "
          f"up={avg_rmse['up_proj']:.6f}  down={avg_rmse['down_proj']:.6f}")
    print(f"  -> {out_path} ({out_size / 1024**2:.1f} MB)")
    print()


# ============================================================================
# Main
# ============================================================================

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


def main():
    parser = argparse.ArgumentParser(description='Repack Qwen3-235B safetensors -> 2-bit packed experts')
    parser.add_argument('--src', type=str,
                        default='/Users/open/workspace/flash-moe/metal_infer/qwen3_235b_src',
                        help='Path to Qwen3-235B MLX 4-bit safetensors snapshot')
    parser.add_argument('--output', type=str,
                        default='/Users/open/workspace/flash-moe/metal_infer/packed_experts_235b_2bit',
                        help='Output dir for 2-bit packed experts')
    parser.add_argument('--layers', type=str, default='all',
                        help='"all", "0-4", or "0,5,10"')
    args = parser.parse_args()

    src_dir = args.src
    out_dir = Path(args.output)

    if not os.path.isdir(src_dir):
        print(f"ERROR: src dir not found: {src_dir}", file=sys.stderr)
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)

    layers = parse_layers(args.layers)

    print(f"Source:       {src_dir}")
    print(f"Output:       {out_dir}")
    print(f"Layers:       {layers[0]}..{layers[-1]} ({len(layers)})")
    print(f"2-bit/expert: {EXPERT_SIZE_2BIT:,} B  ({NUM_EXPERTS * EXPERT_SIZE_2BIT / 1024**2:.1f} MB/layer)")
    print(f"Total output: {len(layers) * NUM_EXPERTS * EXPERT_SIZE_2BIT / 1024**3:.2f} GB")
    print()

    stat = os.statvfs(out_dir)
    free = stat.f_bavail * stat.f_frsize
    needed = len(layers) * NUM_EXPERTS * EXPERT_SIZE_2BIT
    print(f"Free space: {free / 1024**3:.1f} GB | Needed: {needed / 1024**3:.2f} GB")
    if free < needed + (1 << 30):
        print("WARNING: free space is tight (<1GB margin)")

    weight_map = load_weight_map(src_dir)

    total_t0 = time.monotonic()
    for layer_idx in layers:
        out_path = out_dir / f"layer_{layer_idx:02d}.bin"
        if out_path.exists() and out_path.stat().st_size == LAYER_SIZE_2BIT:
            print(f"=== Layer {layer_idx:02d}: already exists ({LAYER_SIZE_2BIT / 1024**2:.1f} MB), skipping")
            print()
            continue
        repack_layer(layer_idx, src_dir, weight_map, out_dir)

    total_elapsed = time.monotonic() - total_t0
    print(f"DONE: {len(layers)} layers in {total_elapsed:.1f}s")
    print()
    print("2-bit expert layout offsets (for C/Metal code):")
    print(f"  #define EXPERT_SIZE_2BIT  {EXPERT_SIZE_2BIT}")
    print(f"  #define GATE_W_OFF_2  {GATE_W_OFF_2}")
    print(f"  #define GATE_S_OFF_2  {GATE_S_OFF_2}")
    print(f"  #define GATE_B_OFF_2  {GATE_B_OFF_2}")
    print(f"  #define UP_W_OFF_2    {UP_W_OFF_2}")
    print(f"  #define UP_S_OFF_2    {UP_S_OFF_2}")
    print(f"  #define UP_B_OFF_2    {UP_B_OFF_2}")
    print(f"  #define DOWN_W_OFF_2  {DOWN_W_OFF_2}")
    print(f"  #define DOWN_S_OFF_2  {DOWN_S_OFF_2}")
    print(f"  #define DOWN_B_OFF_2  {DOWN_B_OFF_2}")


if __name__ == '__main__':
    main()
