"""E1 235B load-only probe: mmap-load via mlx_lm.load() and measure RSS.

The full forward pass is expected to thrash on 16GB; 30B already shows that.
This isolates whether the LOADER itself works (it should, since it's mmap-based).
"""
import argparse, json, os, time, subprocess
import psutil

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("--label", default="vanilla_mlx_loadonly")
args = ap.parse_args()

def swap_used_mb():
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    used = float(out.split("used =")[1].split("M")[0].strip())
    return used

rec = {"label": args.label, "model_dir": args.model_dir,
       "swap_before": swap_used_mb()}

t0 = time.perf_counter()
from mlx_lm import load
rec["import_s"] = time.perf_counter() - t0

t0 = time.perf_counter()
model, tok = load(args.model_dir)
rec["load_s"] = time.perf_counter() - t0
p = psutil.Process(os.getpid())
rec["rss_mb"] = p.memory_info().rss / 1e6
rec["vms_mb"] = p.memory_info().vms / 1e6
rec["swap_after"] = swap_used_mb()
rec["swap_delta"] = rec["swap_after"] - rec["swap_before"]

# Try to also report total weight bytes (rough)
total = 0
for k, v in model.parameters().items():
    pass  # parameters() returns a dict tree; skip recursion for simplicity
import mlx.core as mx
def sum_arrays(d):
    s = 0
    if isinstance(d, dict):
        for v in d.values():
            s += sum_arrays(v)
    elif isinstance(d, list):
        for v in d:
            s += sum_arrays(v)
    elif isinstance(d, mx.array):
        s += d.nbytes
    return s
rec["total_weight_bytes"] = sum_arrays(model.parameters())

print("=" * 60)
for k, v in rec.items():
    if isinstance(v, float):
        print(f"  {k:24s} {v:>12.2f}")
    else:
        print(f"  {k:24s} {v!s:>12}")
print("=" * 60)
print("JSONL:", json.dumps(rec))
