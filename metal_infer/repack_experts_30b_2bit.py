#!/usr/bin/env python3
"""
repack_experts_30b_2bit.py — Requantize Qwen3-30B 4-bit packed experts to 2-bit.

Reads packed_experts/layer_XX.bin (128 experts x 2,654,208 bytes each, MLX 4-bit
with IEEE float16 scales/biases) and writes packed_experts_30b_2bit/layer_XX.bin
(128 experts x 1,474,560 bytes each).

4-bit format (per expert, 2,654,208 bytes):
  gate_proj.weight  [768, 256]  uint32   @ 0          786,432 B
  gate_proj.scales  [768, 32]   float16  @ 786,432    49,152 B
  gate_proj.biases  [768, 32]   float16  @ 835,584    49,152 B
  up_proj.weight    [768, 256]  uint32   @ 884,736    786,432 B
  up_proj.scales    [768, 32]   float16  @ 1,671,168  49,152 B
  up_proj.biases    [768, 32]   float16  @ 1,720,320  49,152 B
  down_proj.weight  [2048, 96]  uint32   @ 1,769,472  786,432 B
  down_proj.scales  [2048, 12]  float16  @ 2,555,904  49,152 B
  down_proj.biases  [2048, 12]  float16  @ 2,605,056  49,152 B

2-bit format (per expert, 1,474,560 bytes):
  gate_proj.weight  [768, 128]  uint32   @ 0          393,216 B
  gate_proj.scales  [768, 32]   float16  @ 393,216    49,152 B
  gate_proj.biases  [768, 32]   float16  @ 442,368    49,152 B
  up_proj.weight    [768, 128]  uint32   @ 491,520    393,216 B
  up_proj.scales    [768, 32]   float16  @ 884,736    49,152 B
  up_proj.biases    [768, 32]   float16  @ 933,888    49,152 B
  down_proj.weight  [2048, 48]  uint32   @ 983,040    393,216 B
  down_proj.scales  [2048, 12]  float16  @ 1,376,256  49,152 B
  down_proj.biases  [2048, 12]  float16  @ 1,425,408  49,152 B

Requantization per group of 64 values:
  1. Dequantize: f[i] = uint4[i] * scale + bias (range 0-15 affinely mapped)
  2. New 2-bit params: S2 = (max(f) - min(f)) / 3, B2 = min(f)
  3. Quantize:   uint2[i] = clamp(round((f[i] - B2) / S2), 0, 3)
  4. Repack:     16 x 2-bit values per uint32

NOTE: Unlike the 397B port (bf16 scales/biases), the 30B MLX-4bit format uses
IEEE float16 (half) for scales/biases. We preserve that on the 2-bit output side.
"""

import argparse
import os
import sys
import time
import numpy as np
from pathlib import Path

# ============================================================================
# Architecture (Qwen3-30B-A3B-Thinking, MLX 4-bit)
# ============================================================================
NUM_EXPERTS = 128
NUM_LAYERS = 48
HIDDEN = 2048
MOE_INT = 768
GROUP_SIZE = 64

# ============================================================================
# 4-bit layout (input)
# ============================================================================
EXPERT_SIZE_4BIT = 2_654_208
GATE_W_OFF_4 = 0
GATE_W_SIZE_4 = MOE_INT * (HIDDEN // 8) * 4         # 786,432
GATE_S_OFF_4 = GATE_W_OFF_4 + GATE_W_SIZE_4         # 786,432
GATE_S_SIZE_4 = MOE_INT * (HIDDEN // GROUP_SIZE) * 2  # 49,152
GATE_B_OFF_4 = GATE_S_OFF_4 + GATE_S_SIZE_4         # 835,584
GATE_B_SIZE_4 = GATE_S_SIZE_4

UP_W_OFF_4 = GATE_B_OFF_4 + GATE_B_SIZE_4           # 884,736
UP_W_SIZE_4 = GATE_W_SIZE_4
UP_S_OFF_4 = UP_W_OFF_4 + UP_W_SIZE_4               # 1,671,168
UP_S_SIZE_4 = GATE_S_SIZE_4
UP_B_OFF_4 = UP_S_OFF_4 + UP_S_SIZE_4               # 1,720,320
UP_B_SIZE_4 = GATE_S_SIZE_4

DOWN_W_OFF_4 = UP_B_OFF_4 + UP_B_SIZE_4             # 1,769,472
DOWN_W_SIZE_4 = HIDDEN * (MOE_INT // 8) * 4         # 786,432
DOWN_S_OFF_4 = DOWN_W_OFF_4 + DOWN_W_SIZE_4         # 2,555,904
DOWN_S_SIZE_4 = HIDDEN * (MOE_INT // GROUP_SIZE) * 2  # 49,152
DOWN_B_OFF_4 = DOWN_S_OFF_4 + DOWN_S_SIZE_4         # 2,605,056
DOWN_B_SIZE_4 = DOWN_S_SIZE_4

assert DOWN_B_OFF_4 + DOWN_B_SIZE_4 == EXPERT_SIZE_4BIT, "4-bit layout mismatch"

# (name, out_dim, in_dim, w_off, s_off, b_off)
PROJS_4BIT = [
    ("gate", MOE_INT, HIDDEN, GATE_W_OFF_4, GATE_S_OFF_4, GATE_B_OFF_4),
    ("up",   MOE_INT, HIDDEN, UP_W_OFF_4,   UP_S_OFF_4,   UP_B_OFF_4),
    ("down", HIDDEN, MOE_INT, DOWN_W_OFF_4, DOWN_S_OFF_4, DOWN_B_OFF_4),
]

# ============================================================================
# 2-bit layout (output)
# ============================================================================
GATE_W_SIZE_2 = MOE_INT * (HIDDEN // 16) * 4       # 393,216
UP_W_SIZE_2   = GATE_W_SIZE_2
DOWN_W_SIZE_2 = HIDDEN * (MOE_INT // 16) * 4       # 393,216  (HIDDEN=2048, MOE_INT/16=48)

GATE_W_OFF_2 = 0
GATE_S_OFF_2 = GATE_W_OFF_2 + GATE_W_SIZE_2        # 393,216
GATE_B_OFF_2 = GATE_S_OFF_2 + GATE_S_SIZE_4        # 442,368
UP_W_OFF_2   = GATE_B_OFF_2 + GATE_B_SIZE_4        # 491,520
UP_S_OFF_2   = UP_W_OFF_2   + UP_W_SIZE_2          # 884,736
UP_B_OFF_2   = UP_S_OFF_2   + UP_S_SIZE_4          # 933,888
DOWN_W_OFF_2 = UP_B_OFF_2   + UP_B_SIZE_4          # 983,040
DOWN_S_OFF_2 = DOWN_W_OFF_2 + DOWN_W_SIZE_2        # 1,376,256
DOWN_B_OFF_2 = DOWN_S_OFF_2 + DOWN_S_SIZE_4        # 1,425,408
EXPERT_SIZE_2BIT = DOWN_B_OFF_2 + DOWN_B_SIZE_4    # 1,474,560

assert GATE_S_OFF_2 == 393216
assert UP_W_OFF_2 == 491520
assert DOWN_W_OFF_2 == 983040
assert EXPERT_SIZE_2BIT == 1_474_560

LAYER_SIZE_2BIT = NUM_EXPERTS * EXPERT_SIZE_2BIT   # 188,743,680  (≈180 MB)

PROJS_2BIT_OFFSETS = {
    "gate": (GATE_W_OFF_2, GATE_S_OFF_2, GATE_B_OFF_2),
    "up":   (UP_W_OFF_2,   UP_S_OFF_2,   UP_B_OFF_2),
    "down": (DOWN_W_OFF_2, DOWN_S_OFF_2, DOWN_B_OFF_2),
}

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


def unpack_2bit(packed: np.ndarray) -> np.ndarray:
    """[..., N] uint32 -> [..., N*16] uint8 in [0,3]."""
    shape = packed.shape
    flat = packed.ravel()
    n = flat.size
    out = np.empty(n * 16, dtype=np.uint8)
    for i in range(16):
        out[i::16] = ((flat >> (i * 2)) & 0x3).astype(np.uint8)
    return out.reshape(shape[:-1] + (shape[-1] * 16,))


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
# f16 helpers
# ============================================================================
# 30B uses IEEE float16 (np.float16), not bf16. Just cast.

def f16_to_f32(arr_f16_u16: np.ndarray) -> np.ndarray:
    return arr_f16_u16.view(np.float16).astype(np.float32)


def f32_to_f16(arr_f32: np.ndarray) -> np.ndarray:
    return arr_f32.astype(np.float16).view(np.uint16)


# ============================================================================
# Requantize a single projection
# ============================================================================

def requantize_projection(
    packed_4bit: np.ndarray,   # [out_dim, in_dim/8] uint32
    scales_f16: np.ndarray,    # [out_dim, num_groups] uint16 (f16 bit pattern)
    biases_f16: np.ndarray,    # [out_dim, num_groups] uint16 (f16 bit pattern)
    out_dim: int,
    in_dim: int,
):
    num_groups = in_dim // GROUP_SIZE

    vals_4bit = unpack_4bit(packed_4bit)
    assert vals_4bit.shape == (out_dim, in_dim)

    s_f32 = f16_to_f32(scales_f16)   # [out_dim, num_groups]
    b_f32 = f16_to_f32(biases_f16)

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

    new_scales_f16 = f32_to_f16(s2.squeeze(axis=2).astype(np.float32))
    new_biases_f16 = f32_to_f16(b2.squeeze(axis=2).astype(np.float32))

    return packed_2bit, new_scales_f16, new_biases_f16, rmse


# ============================================================================
# Process one expert
# ============================================================================

def requantize_expert(expert_blob: bytes):
    assert len(expert_blob) == EXPERT_SIZE_4BIT

    output = bytearray(EXPERT_SIZE_2BIT)
    proj_rmses = {}

    for name, out_dim, in_dim, w_off, s_off, b_off in PROJS_4BIT:
        packed_cols_4 = in_dim // 8
        num_groups = in_dim // GROUP_SIZE

        w_end = w_off + out_dim * packed_cols_4 * 4
        s_end = s_off + out_dim * num_groups * 2
        b_end = b_off + out_dim * num_groups * 2

        packed_4bit = np.frombuffer(
            expert_blob[w_off:w_end], dtype=np.uint32
        ).reshape(out_dim, packed_cols_4)
        scales_f16 = np.frombuffer(
            expert_blob[s_off:s_end], dtype=np.uint16
        ).reshape(out_dim, num_groups)
        biases_f16 = np.frombuffer(
            expert_blob[b_off:b_end], dtype=np.uint16
        ).reshape(out_dim, num_groups)

        packed_2bit, new_scales, new_biases, rmse = requantize_projection(
            packed_4bit, scales_f16, biases_f16, out_dim, in_dim
        )
        proj_rmses[name] = rmse

        w_off_2, s_off_2, b_off_2 = PROJS_2BIT_OFFSETS[name]
        w_data = packed_2bit.tobytes()
        s_data = new_scales.tobytes()
        b_data = new_biases.tobytes()

        output[w_off_2 : w_off_2 + len(w_data)] = w_data
        output[s_off_2 : s_off_2 + len(s_data)] = s_data
        output[b_off_2 : b_off_2 + len(b_data)] = b_data

    return bytes(output), proj_rmses


# ============================================================================
# Verification
# ============================================================================

def verify_expert(expert_4bit: bytes, expert_2bit: bytes):
    max_errors = {}
    rmse_errors = {}
    for name, out_dim, in_dim, w_off_4, s_off_4, b_off_4 in PROJS_4BIT:
        packed_cols_4 = in_dim // 8
        packed_cols_2 = in_dim // 16
        num_groups = in_dim // GROUP_SIZE

        w4 = np.frombuffer(
            expert_4bit[w_off_4:w_off_4 + out_dim * packed_cols_4 * 4],
            dtype=np.uint32,
        ).reshape(out_dim, packed_cols_4)
        s4 = np.frombuffer(
            expert_4bit[s_off_4:s_off_4 + out_dim * num_groups * 2],
            dtype=np.uint16,
        ).reshape(out_dim, num_groups)
        b4 = np.frombuffer(
            expert_4bit[b_off_4:b_off_4 + out_dim * num_groups * 2],
            dtype=np.uint16,
        ).reshape(out_dim, num_groups)
        vals4 = unpack_4bit(w4).reshape(out_dim, num_groups, GROUP_SIZE).astype(np.float32)
        deq4 = vals4 * f16_to_f32(s4)[:, :, np.newaxis] + f16_to_f32(b4)[:, :, np.newaxis]

        w_off_2, s_off_2, b_off_2 = PROJS_2BIT_OFFSETS[name]
        w2 = np.frombuffer(
            expert_2bit[w_off_2:w_off_2 + out_dim * packed_cols_2 * 4],
            dtype=np.uint32,
        ).reshape(out_dim, packed_cols_2)
        s2 = np.frombuffer(
            expert_2bit[s_off_2:s_off_2 + out_dim * num_groups * 2],
            dtype=np.uint16,
        ).reshape(out_dim, num_groups)
        b2 = np.frombuffer(
            expert_2bit[b_off_2:b_off_2 + out_dim * num_groups * 2],
            dtype=np.uint16,
        ).reshape(out_dim, num_groups)
        vals2 = unpack_2bit(w2).reshape(out_dim, num_groups, GROUP_SIZE).astype(np.float32)
        deq2 = vals2 * f16_to_f32(s2)[:, :, np.newaxis] + f16_to_f32(b2)[:, :, np.newaxis]

        diff = deq4 - deq2
        max_errors[name] = float(np.max(np.abs(diff)))
        rmse_errors[name] = float(np.sqrt(np.mean(diff ** 2)))

    return max_errors, rmse_errors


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
    parser = argparse.ArgumentParser(description='Repack Qwen3-30B 4-bit experts to 2-bit')
    parser.add_argument('--input', type=str,
                        default='/Users/open/workspace/flash-moe/metal_infer/packed_experts',
                        help='Input dir of 4-bit packed_experts/')
    parser.add_argument('--output', type=str,
                        default='/Users/open/workspace/flash-moe/metal_infer/packed_experts_30b_2bit',
                        help='Output dir for 2-bit packed experts')
    parser.add_argument('--layers', type=str, default='all',
                        help='"all", "0-4", or "0,5,10"')
    parser.add_argument('--verify', action='store_true',
                        help='Verify by dequantizing and comparing (first 4 experts/layer)')
    args = parser.parse_args()

    in_dir = Path(args.input)
    out_dir = Path(args.output)

    if not in_dir.exists():
        print(f"ERROR: {in_dir} does not exist", file=sys.stderr)
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)

    layers = parse_layers(args.layers)

    print(f"Input:        {in_dir}")
    print(f"Output:       {out_dir}")
    print(f"Layers:       {layers[0]}..{layers[-1]} ({len(layers)})")
    print(f"4-bit/expert: {EXPERT_SIZE_4BIT:,} B  ({NUM_EXPERTS * EXPERT_SIZE_4BIT / 1024**2:.1f} MB/layer)")
    print(f"2-bit/expert: {EXPERT_SIZE_2BIT:,} B  ({NUM_EXPERTS * EXPERT_SIZE_2BIT / 1024**2:.1f} MB/layer)")
    print(f"Savings:      {1 - EXPERT_SIZE_2BIT / EXPERT_SIZE_4BIT:.1%}")
    print(f"Total output: {len(layers) * NUM_EXPERTS * EXPERT_SIZE_2BIT / 1024**3:.2f} GB")
    print()

    # Free space check
    stat = os.statvfs(out_dir)
    free = stat.f_bavail * stat.f_frsize
    needed = len(layers) * NUM_EXPERTS * EXPERT_SIZE_2BIT
    print(f"Free space: {free / 1024**3:.1f} GB | Needed: {needed / 1024**3:.2f} GB")
    if free < needed + (1 << 30):
        print("WARNING: free space is tight (<1GB margin)")

    total_t0 = time.monotonic()

    for layer_idx in layers:
        in_path = in_dir / f"layer_{layer_idx:02d}.bin"
        out_path = out_dir / f"layer_{layer_idx:02d}.bin"

        actual_size = in_path.stat().st_size
        if actual_size != NUM_EXPERTS * EXPERT_SIZE_4BIT:
            print(f"ERROR: {in_path} is {actual_size} bytes, expected {NUM_EXPERTS * EXPERT_SIZE_4BIT}")
            sys.exit(1)

        print(f"=== Layer {layer_idx:02d} ({NUM_EXPERTS} experts) ===")
        layer_t0 = time.monotonic()

        rmse_accum = {"gate": 0.0, "up": 0.0, "down": 0.0}
        max_err_accum = {"gate": 0.0, "up": 0.0, "down": 0.0}

        with open(in_path, 'rb') as fin, open(out_path, 'wb') as fout:
            for eidx in range(NUM_EXPERTS):
                fin.seek(eidx * EXPERT_SIZE_4BIT)
                blob_4 = fin.read(EXPERT_SIZE_4BIT)
                if len(blob_4) != EXPERT_SIZE_4BIT:
                    print(f"  ERROR: short read for expert {eidx}", file=sys.stderr)
                    sys.exit(1)

                blob_2, rmses = requantize_expert(blob_4)
                assert len(blob_2) == EXPERT_SIZE_2BIT

                if args.verify and eidx < 4:
                    max_e, _rmse_e = verify_expert(blob_4, blob_2)
                    for p in ("gate", "up", "down"):
                        max_err_accum[p] = max(max_err_accum[p], max_e[p])

                for p in ("gate", "up", "down"):
                    rmse_accum[p] += rmses[p]

                fout.write(blob_2)

                if (eidx + 1) % 32 == 0 or eidx == NUM_EXPERTS - 1:
                    elapsed = time.monotonic() - layer_t0
                    rate = (eidx + 1) / elapsed if elapsed > 0 else 0
                    eta = (NUM_EXPERTS - eidx - 1) / rate if rate > 0 else 0
                    print(f"  [{eidx + 1:3d}/{NUM_EXPERTS}] {elapsed:.1f}s  "
                          f"{rate:.1f} exp/s  ETA {eta:.0f}s")

        avg_rmse = {p: rmse_accum[p] / NUM_EXPERTS for p in rmse_accum}
        layer_elapsed = time.monotonic() - layer_t0
        print(f"  done in {layer_elapsed:.1f}s "
              f"({NUM_EXPERTS / layer_elapsed:.1f} exp/s)")
        print(f"  Avg RMSE: gate={avg_rmse['gate']:.6f}  "
              f"up={avg_rmse['up']:.6f}  down={avg_rmse['down']:.6f}")
        if args.verify:
            print(f"  Max err:  gate={max_err_accum['gate']:.6f}  "
                  f"up={max_err_accum['up']:.6f}  down={max_err_accum['down']:.6f}")
        out_size = out_path.stat().st_size
        print(f"  -> {out_path} ({out_size / 1024**2:.1f} MB)")
        print()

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
