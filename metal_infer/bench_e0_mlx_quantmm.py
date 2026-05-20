"""E0 microbench: native mlx quantized_matmul on a real flash-moe expert tile.

Asks: can mlx-lm's native 4-bit kernels match flash-moe's hand-rolled
dequant_matvec_4bit_v3 closely enough to bet E2-E5 on?

Layout: packed_experts/layer_00.bin holds 128 experts of (gate, up, down) at
4-bit affine quant, group_size=64, bf16 scales/biases. Per layout.json:
  expert_size  = 2_654_208 bytes
  gate_proj.weight  offset 0,        size 786_432   (uint32 [768, 256])
  gate_proj.scales  offset 786_432,  size 49_152    (bf16   [768, 32])
  gate_proj.biases  offset 835_584,  size 49_152    (bf16   [768, 32])

Hidden = 2048, moe_intermediate = 768, group_size = 64, bits = 4.

We benchmark a single matvec (1x2048) @ (768x2048 dequantized) repeatedly
and report GB/s of weight bytes streamed.
"""
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent
LAYOUT = json.load(open(ROOT / "packed_experts/layout.json"))
LAYER_FILE = ROOT / "packed_experts/layer_00.bin"

EXPERT_SIZE = LAYOUT["expert_size"]
HIDDEN = LAYOUT["hidden"]                 # 2048
INTER = LAYOUT["moe_intermediate"]        # 768
GS = LAYOUT["group_size"]                 # 64
BITS = LAYOUT["bits"]                     # 4
COMPS = {c["name"]: c for c in LAYOUT["components"]}


def load_expert_tile(expert_idx: int):
    """Return (W, S, B) mx.arrays for gate_proj of one expert. Zero-copy from numpy."""
    base = expert_idx * EXPERT_SIZE
    blob = LAYER_FILE.read_bytes()  # cheap; file is 340MB and we want it warm in cache anyway

    def slc(name, dtype, shape):
        c = COMPS[name]
        off = base + c["offset"]
        return np.frombuffer(blob, dtype=dtype, count=c["size"] // np.dtype(dtype).itemsize,
                             offset=off).reshape(shape).copy()

    # weight: uint32 packed [out, in/8] -> [INTER, HIDDEN/8]
    w_np = slc("gate_proj.weight", np.uint32, (INTER, HIDDEN // 8))
    # scales/biases: bf16. numpy can't represent bf16 natively -> read as uint16 and view.
    s_np = slc("gate_proj.scales", np.uint16, (INTER, HIDDEN // GS))
    b_np = slc("gate_proj.biases", np.uint16, (INTER, HIDDEN // GS))

    W = mx.array(w_np)
    # uint16 -> bf16 view via mlx
    S = mx.array(s_np).view(mx.bfloat16)
    B = mx.array(b_np).view(mx.bfloat16)
    return W, S, B


def bench_one(W, S, B, n_warmup=20, n_iter=400):
    x = mx.random.uniform(shape=(1, HIDDEN)).astype(mx.bfloat16)
    mx.eval(x, W, S, B)

    for _ in range(n_warmup):
        y = mx.quantized_matmul(x, W, scales=S, biases=B,
                                transpose=True, group_size=GS, bits=BITS)
        mx.eval(y)

    t0 = time.perf_counter()
    for _ in range(n_iter):
        y = mx.quantized_matmul(x, W, scales=S, biases=B,
                                transpose=True, group_size=GS, bits=BITS)
        mx.eval(y)
    dt = time.perf_counter() - t0
    per_call_us = dt / n_iter * 1e6
    weight_bytes = INTER * HIDDEN // 2  # 4-bit packed
    scale_bytes = INTER * (HIDDEN // GS) * 2 * 2  # scales + biases bf16
    bytes_streamed = weight_bytes + scale_bytes
    gbs = bytes_streamed / (per_call_us * 1e-6) / 1e9
    return per_call_us, gbs, weight_bytes, scale_bytes, y


def bench_three_proj_per_expert(n_iter=200):
    """Realistic: per active expert we run gate, up, down. Time the whole triple."""
    # gate_proj
    W, S, B = load_expert_tile(0)

    x = mx.random.uniform(shape=(1, HIDDEN)).astype(mx.bfloat16)
    mx.eval(x, W, S, B)
    for _ in range(20):
        y = mx.quantized_matmul(x, W, scales=S, biases=B,
                                transpose=True, group_size=GS, bits=BITS)
        mx.eval(y)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        y = mx.quantized_matmul(x, W, scales=S, biases=B,
                                transpose=True, group_size=GS, bits=BITS)
        mx.eval(y)
    dt = time.perf_counter() - t0
    return dt / n_iter * 1e6


def main():
    print(f"Hardware: Apple M4 (10 cores, 16 GB).  Theoretical LPDDR5X peak ~ 120 GB/s")
    print(f"Tile: gate_proj of one expert, 4-bit, group={GS}, bf16 scales/biases")
    print(f"Shape: weight uint32[{INTER},{HIDDEN // 8}] = {INTER*HIDDEN//2:,} bytes")
    print()

    W, S, B = load_expert_tile(0)
    mx.eval(W, S, B)

    # Sanity: dequant via mlx's own dequantize, compare to a pure-fp matmul
    Wd = mx.dequantize(W, scales=S, biases=B, group_size=GS, bits=BITS)
    x = mx.random.uniform(shape=(1, HIDDEN)).astype(mx.bfloat16)
    y_q = mx.quantized_matmul(x, W, scales=S, biases=B,
                              transpose=True, group_size=GS, bits=BITS)
    y_d = x @ Wd.T
    mx.eval(y_q, y_d)
    err = mx.max(mx.abs(y_q - y_d)).item()
    print(f"correctness: |quantized_matmul - dequant@matmul|_inf = {err:.4f}")

    per_call_us, gbs, wb, sb, _ = bench_one(W, S, B)
    print(f"\nsingle-tile gate_proj matvec:")
    print(f"  per-call: {per_call_us:7.2f} us")
    print(f"  bytes streamed: {wb + sb:,} (W={wb:,} + S+B={sb:,})")
    print(f"  achieved bandwidth: {gbs:6.1f} GB/s")
    print(f"  fraction of M4 peak (120 GB/s): {gbs/120*100:5.1f}%")

    # All three projections (gate, up, down) per expert, K=4 experts per token.
    # For a fair "MoE block" estimate we'll run gate alone and multiply by 12
    # (3 projections × 4 experts) — this is a rough SLA, not a measured
    # combined kernel.
    print()
    moe_block_us = per_call_us * 12
    print(f"estimated MoE block (3 proj × K=4 experts, naive sum): {moe_block_us:7.1f} us")
    print(f"   per-layer 1 token (for 48 layers in 30B): {moe_block_us*48/1000:.2f} ms")
    print(f"   implied tok/s (compute only, no SSD I/O): {1000/(moe_block_us*48/1000):.2f}")


if __name__ == "__main__":
    main()
