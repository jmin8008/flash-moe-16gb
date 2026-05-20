"""E2.1: correctness + timing for the StreamedQuantizedSwitchLinear prototype.

Compares a single MoE layer:
  vanilla = mlx-lm QuantizedSwitchLinear/SwitchGLU (full stack in memory)
  streamed = our StreamedQuantizedSwitchLinear/StreamedSwitchGLU (pread per call)

Both consume the SAME bytes from `packed_experts/layer_00.bin`. Vanilla path
loads all 128 experts into memory once; streamed path pread's K experts per
call. We expect bit-identical outputs (modulo any non-determinism in
gather_qmm, which there shouldn't be for this kernel).

Test signal:
  - max-abs and RMS difference between outputs
  - timing breakdown for streamed path: pread, mx.array conversion, kernel
"""
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU, SwiGLU

from streaming_switch import StreamedQuantizedSwitchLinear, StreamedSwitchGLU, LayoutInfo

ROOT = Path(__file__).resolve().parent
LAYOUT_PATH = ROOT / "packed_experts/layout.json"
LAYER_FILE = ROOT / "packed_experts/layer_00.bin"


def load_full_stack(file_path: Path, layout: LayoutInfo, proj: str):
    """Read all N experts of one projection into stacked mx.arrays. Vanilla path."""
    blob = file_path.read_bytes()
    N = layout.num_experts
    if proj == "down_proj":
        out, in_ = layout.hidden, layout.moe_intermediate
    else:
        out, in_ = layout.moe_intermediate, layout.hidden
    GS = layout.group_size

    W = np.empty((N, out, in_ // 8), dtype=np.uint32)
    S = np.empty((N, out, in_ // GS), dtype=np.uint16)
    B = np.empty((N, out, in_ // GS), dtype=np.uint16)
    c = layout.components
    cw, cs, cb = c[f"{proj}.weight"], c[f"{proj}.scales"], c[f"{proj}.biases"]
    for e in range(N):
        base = e * layout.expert_size
        W[e] = np.frombuffer(blob, dtype=np.uint32, count=cw["size"] // 4,
                             offset=base + cw["offset"]).reshape(out, in_ // 8)
        S[e] = np.frombuffer(blob, dtype=np.uint16, count=cs["size"] // 2,
                             offset=base + cs["offset"]).reshape(out, in_ // GS)
        B[e] = np.frombuffer(blob, dtype=np.uint16, count=cb["size"] // 2,
                             offset=base + cb["offset"]).reshape(out, in_ // GS)
    # mlx-lm 30B safetensors store scales/biases as float16 (the source weights
    # are fp16). The streaming layer matches that — we mirror it here so vanilla
    # and streamed are the apples-to-apples comparison.
    return mx.array(W), mx.array(S).view(mx.float16), mx.array(B).view(mx.float16)


def build_vanilla_switchglu(layout: LayoutInfo) -> SwitchGLU:
    """Construct SwitchGLU with weights loaded from packed_experts/layer_00.bin."""
    sg = SwitchGLU(
        input_dims=layout.hidden,
        hidden_dims=layout.moe_intermediate,
        num_experts=layout.num_experts,
        activation=SwiGLU(),
        bias=False,
    )
    # We need to QUANTIZE the SwitchLinear children. mlx-lm quantizes the model
    # via mx.nn.quantize on the Module. We'll bypass: construct
    # QuantizedSwitchLinear objects directly and assign them to the module tree.
    qsl_g = QuantizedSwitchLinear(layout.hidden, layout.moe_intermediate,
                                   layout.num_experts, bias=False,
                                   group_size=layout.group_size, bits=layout.bits)
    qsl_u = QuantizedSwitchLinear(layout.hidden, layout.moe_intermediate,
                                   layout.num_experts, bias=False,
                                   group_size=layout.group_size, bits=layout.bits)
    qsl_d = QuantizedSwitchLinear(layout.moe_intermediate, layout.hidden,
                                   layout.num_experts, bias=False,
                                   group_size=layout.group_size, bits=layout.bits)
    Wg, Sg, Bg = load_full_stack(LAYER_FILE, layout, "gate_proj")
    Wu, Su, Bu = load_full_stack(LAYER_FILE, layout, "up_proj")
    Wd, Sd, Bd = load_full_stack(LAYER_FILE, layout, "down_proj")
    qsl_g.weight = Wg; qsl_g.scales = Sg; qsl_g.biases = Bg
    qsl_u.weight = Wu; qsl_u.scales = Su; qsl_u.biases = Bu
    qsl_d.weight = Wd; qsl_d.scales = Sd; qsl_d.biases = Bd
    sg.gate_proj = qsl_g
    sg.up_proj = qsl_u
    sg.down_proj = qsl_d
    mx.eval(sg.parameters())
    return sg


def main():
    layout = LayoutInfo.load(LAYOUT_PATH)
    print(f"layout: {layout.num_experts} experts, hidden={layout.hidden}, "
          f"moe_intermediate={layout.moe_intermediate}, group={layout.group_size}, "
          f"bits={layout.bits}, expert_size={layout.expert_size:,} bytes")

    print("\n[1] Building vanilla in-memory SwitchGLU (loads full layer-0 stack)...")
    t0 = time.perf_counter()
    vanilla = build_vanilla_switchglu(layout)
    print(f"  load + quantized assemble: {time.perf_counter() - t0:.2f}s")

    print("\n[2] Building streaming SwitchGLU (no weights resident)...")
    t0 = time.perf_counter()
    streamed = StreamedSwitchGLU(LAYER_FILE, layout)
    print(f"  construction: {(time.perf_counter() - t0)*1000:.2f}ms (file open only)")

    # ---- correctness ----
    print("\n[3] Correctness: random x, fixed indices")
    mx.random.seed(0)
    np.random.seed(0)
    x = mx.random.uniform(low=-1, high=1, shape=(1, layout.hidden)).astype(mx.bfloat16)
    indices_np = np.random.choice(layout.num_experts, size=(1, 8), replace=False).astype(np.uint32)
    indices = mx.array(indices_np)
    print(f"  x.shape = {tuple(x.shape)}, indices = {indices.tolist()}")

    y_v = vanilla(x, indices)
    y_s = streamed(x, indices)
    mx.eval(y_v, y_s)
    print(f"  vanilla.shape  = {tuple(y_v.shape)}  dtype = {y_v.dtype}")
    print(f"  streamed.shape = {tuple(y_s.shape)}  dtype = {y_s.dtype}")

    diff = mx.abs(y_v - y_s).astype(mx.float32)
    max_abs = mx.max(diff).item()
    rms = mx.sqrt(mx.mean(diff * diff)).item()
    rel = max_abs / (mx.max(mx.abs(y_v.astype(mx.float32))).item() + 1e-9)
    print(f"  max abs err: {max_abs:.6e}")
    print(f"  rms err:     {rms:.6e}")
    print(f"  max abs / max_y: {rel:.6e}")
    PASS = max_abs < 1e-2
    print(f"  spec (max abs < 0.01): {'PASS ✅' if PASS else 'FAIL ❌'}")
    if not PASS:
        # output shape is (B, K, hidden) — 3 dims for B=1
        print(f"  vanilla[0,0,:4]  = {y_v[0,0,:4].astype(mx.float32).tolist()}")
        print(f"  streamed[0,0,:4] = {y_s[0,0,:4].astype(mx.float32).tolist()}")

    # ---- timing ----
    print("\n[4] Per-call timing (streamed path)")
    # warmup (also primes page cache)
    for _ in range(5):
        y = streamed(x, indices)
        mx.eval(y)

    N = 50
    t0 = time.perf_counter()
    for _ in range(N):
        y = streamed(x, indices)
        mx.eval(y)
    dt_warm = (time.perf_counter() - t0) / N * 1e3
    print(f"  warm-cache MoE block (3 proj × K=8): {dt_warm:.2f} ms")

    # cold-cache: drop page cache and re-time. macOS has `purge` but it's
    # privileged; skip and report warm only.

    # Component breakdown: pread alone, then numpy→mx.array, then kernel.
    print("\n[5] Component breakdown for one projection (gate_proj)")
    proj = streamed.gate_proj
    expert_set = list(set(int(v) for v in indices.flatten().tolist()))

    # raw pread time
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        for e in expert_set:
            proj._load_one(e)
    pread_us = (time.perf_counter() - t0) / n / len(expert_set) * 1e6
    print(f"  pread+numpy view per expert tile: {pread_us:.1f} us "
          f"({(proj._w_sz + proj._s_sz + proj._b_sz):,} bytes -> "
          f"{(proj._w_sz+proj._s_sz+proj._b_sz)/(pread_us*1e-6)/1e9:.2f} GB/s)")

    # _load_stack (numpy → mx.array conversion + view bf16)
    n = 100
    t0 = time.perf_counter()
    for _ in range(n):
        proj._load_stack(expert_set)
    stack_us = (time.perf_counter() - t0) / n * 1e6
    print(f"  _load_stack (K={len(expert_set)} experts → mx.array stack): {stack_us:.1f} us")

    # gather_qmm in isolation (cached W,S,B)
    W, S, B = proj._load_stack(expert_set)
    mx.eval(W, S, B)
    rmap = {e: i for i, e in enumerate(expert_set)}
    flat_idx = [int(v) for v in indices.flatten().tolist()]
    small_idx = mx.array(np.array([rmap[e] for e in flat_idx], dtype=np.int32)
                         .reshape(indices.shape), dtype=mx.uint32)
    x_small = mx.expand_dims(x, (-2, -3))
    mx.eval(small_idx, x_small)
    n = 200
    for _ in range(20):
        y = mx.gather_qmm(x_small, W, S, B, rhs_indices=small_idx,
                          transpose=True, group_size=64, bits=4, sorted_indices=False)
        mx.eval(y)
    t0 = time.perf_counter()
    for _ in range(n):
        y = mx.gather_qmm(x_small, W, S, B, rhs_indices=small_idx,
                          transpose=True, group_size=64, bits=4, sorted_indices=False)
        mx.eval(y)
    qmm_us = (time.perf_counter() - t0) / n * 1e6
    print(f"  gather_qmm dispatch (cached W,S,B):   {qmm_us:.1f} us")

    # ---- projection per-token ----
    print("\n[6] Full-model projection (assuming 48 layers × decode K=8)")
    # warm full-block timing already in dt_warm
    full_token_ms = dt_warm * 48
    print(f"  full-token MoE compute (warm cache, single layer × 48): {full_token_ms:.1f} ms")
    print(f"  implied tok/s (compute only, ignoring attention/io): "
          f"{1000/full_token_ms:.2f}")
    print()
    print("  reminder: this is WARM cache. Cold-cache pread on M4 SSD is the "
          "real I/O test; reproducing flash-moe paper requires page cache to be "
          "stressed by a 15GB working set across 48 layers, not 1 layer.")


if __name__ == "__main__":
    main()
