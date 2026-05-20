"""Diagnostic: compare packed_experts/layer_00.bin against the actual
mx.array weights loaded by mlx_lm from qwen3_30b_src/*.safetensors.

If they differ, the streaming layer is reading the WRONG weights and that
explains the gibberish output from E2.2.
"""
import json
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_lm import load

ROOT = Path(__file__).resolve().parent
LAYOUT = json.loads((ROOT / "packed_experts/layout.json").read_text())
LAYER_FILE = ROOT / "packed_experts/layer_00.bin"

EXPERT_SIZE = LAYOUT["expert_size"]
NUM_EXPERTS = LAYOUT["num_experts"]
HIDDEN, INTER, GS = LAYOUT["hidden"], LAYOUT["moe_intermediate"], LAYOUT["group_size"]
COMPS = {c["name"]: c for c in LAYOUT["components"]}

print("Loading mlx-lm 30B (mmap)...")
model, _ = load("metal_infer/qwen3_30b_src")
print(f"loaded. inspecting model.layers[0].mlp.switch_mlp.*\n")

sl = model.layers[0].mlp.switch_mlp

for proj in ("gate_proj", "up_proj", "down_proj"):
    print(f"\n--- {proj} ---")
    qsl = getattr(sl, proj)
    # mlx-lm QuantizedSwitchLinear has weight, scales, biases
    W_mlx = qsl["weight"]   # uint32 [E, out, in/8]
    S_mlx = qsl["scales"]   # bf16 [E, out, num_groups]
    B_mlx = qsl["biases"]   # bf16 [E, out, num_groups]
    print(f"  mlx weight: {W_mlx.shape} {W_mlx.dtype}")
    print(f"  mlx scales: {S_mlx.shape} {S_mlx.dtype}")
    print(f"  mlx biases: {B_mlx.shape} {B_mlx.dtype}")

    # Force materialization (small slice only)
    expert_id = 0
    W_mlx_e0 = mx.array(W_mlx[expert_id])  # forces eval of just that row
    S_mlx_e0 = mx.array(S_mlx[expert_id])
    B_mlx_e0 = mx.array(B_mlx[expert_id])
    mx.eval(W_mlx_e0, S_mlx_e0, B_mlx_e0)
    print(f"  expert 0 loaded into RAM: {W_mlx_e0.shape}, {S_mlx_e0.shape}, {B_mlx_e0.shape}")

    # Convert to numpy for byte-level compare
    W_mlx_np = np.array(W_mlx_e0).view(np.uint32).reshape(W_mlx_e0.shape)
    # bf16 -> uint16 view
    S_mlx_np = np.frombuffer(np.ascontiguousarray(np.array(S_mlx_e0, copy=True).view(np.uint16)).tobytes(), dtype=np.uint16).reshape(S_mlx_e0.shape)
    B_mlx_np = np.frombuffer(np.ascontiguousarray(np.array(B_mlx_e0, copy=True).view(np.uint16)).tobytes(), dtype=np.uint16).reshape(B_mlx_e0.shape)

    # Compare with packed_experts/layer_00.bin expert 0
    blob = LAYER_FILE.read_bytes()
    base = expert_id * EXPERT_SIZE

    if proj == "down_proj":
        out, in_ = HIDDEN, INTER
    else:
        out, in_ = INTER, HIDDEN

    cw = COMPS[f"{proj}.weight"]; cs = COMPS[f"{proj}.scales"]; cb = COMPS[f"{proj}.biases"]
    W_bin = np.frombuffer(blob, dtype=np.uint32, count=cw["size"] // 4,
                          offset=base + cw["offset"]).reshape(out, in_ // 8)
    S_bin = np.frombuffer(blob, dtype=np.uint16, count=cs["size"] // 2,
                          offset=base + cs["offset"]).reshape(out, in_ // GS)
    B_bin = np.frombuffer(blob, dtype=np.uint16, count=cb["size"] // 2,
                          offset=base + cb["offset"]).reshape(out, in_ // GS)

    print(f"  bin shape:  W {W_bin.shape}  S {S_bin.shape}  B {B_bin.shape}")
    print(f"  W equal? mlx vs bin: {np.array_equal(W_mlx_np, W_bin)}")
    print(f"  S equal? mlx vs bin: {np.array_equal(S_mlx_np, S_bin)}")
    print(f"  B equal? mlx vs bin: {np.array_equal(B_mlx_np, B_bin)}")
    if not np.array_equal(W_mlx_np, W_bin):
        # show a few different values
        diffs = (W_mlx_np != W_bin)
        print(f"    W diff count: {diffs.sum()} / {W_mlx_np.size}")
        if diffs.sum() > 0:
            idx = np.argmax(diffs)
            i, j = np.unravel_index(idx, W_mlx_np.shape)
            print(f"    first diff at [{i},{j}]: mlx=0x{W_mlx_np[i,j]:08x}  bin=0x{W_bin[i,j]:08x}")
        # check if it's a transpose: would (in/8, out) match?
        try:
            W_mlx_T = W_mlx_np.T
            if W_mlx_T.shape == W_bin.shape:
                print(f"    W (transposed mlx) == bin: {np.array_equal(W_mlx_T, W_bin)}")
        except Exception as e:
            print(f"    transpose check skipped: {e}")
