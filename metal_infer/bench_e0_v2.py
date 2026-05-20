"""E0 v2: Realistic dispatch patterns to isolate per-call overhead from kernel cost.

Hypothesis: 184 us/call from v1 is mx.eval barrier overhead, not kernel time.
v2 tests:
  A) batched single eval: 12 matvecs in one graph, eval once
  B) gather_qmm with K active experts (mlx's MoE-native path)
  C) compare to non-quantized matmul same shape
  D) compare to large quantized matmul (M=64 instead of M=1) to see scaling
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
HIDDEN, INTER, GS, BITS = (LAYOUT[k] for k in ("hidden", "moe_intermediate", "group_size", "bits"))
COMPS = {c["name"]: c for c in LAYOUT["components"]}
NUM_EXPERTS = LAYOUT["num_experts"]
K = 4  # active experts per token


def load_all_experts_one_proj(name: str):
    """Stack one projection across all experts → [E, out, in/8] etc. Mirrors mlx's SwitchLinear layout."""
    blob = LAYER_FILE.read_bytes()
    # weight: out, in for gate/up = INTER, HIDDEN; for down = HIDDEN, INTER
    if name == "down_proj":
        out, in_ = HIDDEN, INTER
    else:
        out, in_ = INTER, HIDDEN

    w = np.empty((NUM_EXPERTS, out, in_ // 8), dtype=np.uint32)
    s = np.empty((NUM_EXPERTS, out, in_ // GS), dtype=np.uint16)
    b = np.empty((NUM_EXPERTS, out, in_ // GS), dtype=np.uint16)
    c_w = COMPS[f"{name}.weight"]
    c_s = COMPS[f"{name}.scales"]
    c_b = COMPS[f"{name}.biases"]
    for e in range(NUM_EXPERTS):
        base = e * EXPERT_SIZE
        w[e] = np.frombuffer(blob, dtype=np.uint32, count=c_w["size"] // 4,
                             offset=base + c_w["offset"]).reshape(out, in_ // 8)
        s[e] = np.frombuffer(blob, dtype=np.uint16, count=c_s["size"] // 2,
                             offset=base + c_s["offset"]).reshape(out, in_ // GS)
        b[e] = np.frombuffer(blob, dtype=np.uint16, count=c_b["size"] // 2,
                             offset=base + c_b["offset"]).reshape(out, in_ // GS)
    W = mx.array(w)
    S = mx.array(s).view(mx.bfloat16)
    B = mx.array(b).view(mx.bfloat16)
    return W, S, B


def bench(label, fn, n_warmup=20, n_iter=200):
    for _ in range(n_warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        fn()
    dt = time.perf_counter() - t0
    return dt / n_iter * 1e6  # us


def main():
    print(f"M4 base, 16GB, peak ~120 GB/s\n")

    # Load gate proj of one expert (small) and full stack
    Wg_all, Sg_all, Bg_all = load_all_experts_one_proj("gate_proj")
    Wu_all, Su_all, Bu_all = load_all_experts_one_proj("up_proj")
    Wd_all, Sd_all, Bd_all = load_all_experts_one_proj("down_proj")
    mx.eval(Wg_all, Sg_all, Bg_all, Wu_all, Su_all, Bu_all, Wd_all, Sd_all, Bd_all)
    W1 = Wg_all[0]; S1 = Sg_all[0]; B1 = Bg_all[0]
    print(f"loaded full layer-0 expert stack: gate {tuple(Wg_all.shape)}")

    # ---- A) single matvec, eval-per-call (the 184us baseline) ----
    x1 = mx.random.uniform(shape=(1, HIDDEN)).astype(mx.bfloat16); mx.eval(x1)
    def f_single():
        y = mx.quantized_matmul(x1, W1, scales=S1, biases=B1,
                                transpose=True, group_size=GS, bits=BITS)
        mx.eval(y)
    us = bench("single eval-per-call", f_single)
    print(f"  A) 1 expert, 1 token, eval-per-call:        {us:7.2f} us "
          f"({884736/(us*1e-6)/1e9:5.1f} GB/s)")

    # ---- B) 12 matvecs (3 proj × 4 experts) in ONE eval ----
    x_g = mx.random.uniform(shape=(1, HIDDEN)).astype(mx.bfloat16); mx.eval(x_g)
    x_d = mx.random.uniform(shape=(1, INTER)).astype(mx.bfloat16); mx.eval(x_d)
    Wg = [Wg_all[i] for i in range(K)]; Sg = [Sg_all[i] for i in range(K)]; Bg = [Bg_all[i] for i in range(K)]
    Wu = [Wu_all[i] for i in range(K)]; Su = [Su_all[i] for i in range(K)]; Bu = [Bu_all[i] for i in range(K)]
    Wd = [Wd_all[i] for i in range(K)]; Sd = [Sd_all[i] for i in range(K)]; Bd = [Bd_all[i] for i in range(K)]
    def f_block():
        ys = []
        for i in range(K):
            yg = mx.quantized_matmul(x_g, Wg[i], scales=Sg[i], biases=Bg[i],
                                     transpose=True, group_size=GS, bits=BITS)
            yu = mx.quantized_matmul(x_g, Wu[i], scales=Su[i], biases=Bu[i],
                                     transpose=True, group_size=GS, bits=BITS)
            yd = mx.quantized_matmul(x_d, Wd[i], scales=Sd[i], biases=Bd[i],
                                     transpose=True, group_size=GS, bits=BITS)
            ys.append(yd)
        mx.eval(*ys)
    us_b = bench("MoE block, K=4 experts × 3 proj, single eval", f_block)
    moe_bytes = 4 * (884736 + 884736 + 884736)  # rough; down_proj has different shape but same bytes
    print(f"  B) full MoE block (K=4 × 3 proj), 1 token:  {us_b:7.2f} us "
          f"({moe_bytes/(us_b*1e-6)/1e9:5.1f} GB/s)")
    print(f"     per-call equivalent:                      {us_b/12:7.2f} us")

    # ---- C) gather_qmm: native MoE path with stacked experts ----
    indices = mx.array([[0, 1, 2, 3]], dtype=mx.uint32); mx.eval(indices)
    x_q = mx.random.uniform(shape=(1, 1, HIDDEN)).astype(mx.bfloat16); mx.eval(x_q)
    def f_gqmm():
        y = mx.gather_qmm(x_q, Wg_all, Sg_all, Bg_all,
                          rhs_indices=indices, transpose=True,
                          group_size=GS, bits=BITS)
        mx.eval(y)
    us_g = bench("gather_qmm K=4", f_gqmm)
    print(f"  C) gather_qmm (1 proj, K=4 experts, 1 tok): {us_g:7.2f} us "
          f"({4*884736/(us_g*1e-6)/1e9:5.1f} GB/s)")

    # ---- D) larger M to see if dispatch overhead is fixed cost ----
    for M in (4, 16, 64, 256):
        xM = mx.random.uniform(shape=(M, HIDDEN)).astype(mx.bfloat16); mx.eval(xM)
        def fM():
            y = mx.quantized_matmul(xM, W1, scales=S1, biases=B1,
                                    transpose=True, group_size=GS, bits=BITS)
            mx.eval(y)
        usM = bench(f"M={M}", fM, n_iter=100)
        flop = 2 * M * INTER * HIDDEN
        print(f"  D) qmm M={M:3d}: {usM:7.2f} us, {flop/(usM*1e-6)/1e12:6.2f} TFLOP/s, "
              f"{884736/(usM*1e-6)/1e9:5.1f} GB/s (weight)")


if __name__ == "__main__":
    main()
