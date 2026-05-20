"""E2.2: full 30B model with every MoE layer streamed from disk.

Strategy: load via `mlx_lm.load` (mmap, lazy — only ~830 MB RSS as E1 shows),
then BEFORE any forward pass, swap each layer's `switch_mlp` for a
`StreamedSwitchGLU`. The original mx.array refs to stacked-expert weights are
dropped; gc + `mx.metal.clear_cache()` reclaim the mmap'd buffers.

Validation (per E2.2 spec):
  - coherent decoded text
  - peak RSS comparable to flash-moe (< 6 GB target)
  - decode tok/s — first end-to-end ground truth on this prototype
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def vm_swap_mb():
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    return float(out.split("used =")[1].split("M")[0].strip())


class RSSMonitor(threading.Thread):
    def __init__(self, pid, interval=0.25):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.peak = 0
        self.samples = []
        # NOTE: name must not be `_stop` — that shadows threading.Thread._stop.
        self._stop_evt = threading.Event()

    def run(self):
        p = psutil.Process(self.pid)
        while not self._stop_evt.is_set():
            try:
                rss = p.memory_info().rss
                self.peak = max(self.peak, rss)
                self.samples.append((time.time(), rss))
            except psutil.NoSuchProcess:
                return
            time.sleep(self.interval)

    def stop_(self):
        self._stop_evt.set()
        self.join(timeout=2)


def patch_streaming(model, packed_dir: Path, layout):
    from streaming_switch import StreamedSwitchGLU
    n = 0
    for L, layer in enumerate(model.layers):
        if not hasattr(layer, "mlp"):
            continue
        if not hasattr(layer.mlp, "switch_mlp"):
            continue
        f = packed_dir / f"layer_{L:02d}.bin"
        if not f.exists():
            print(f"  [WARN] layer {L}: no packed file {f}, leaving vanilla", flush=True)
            continue
        layer.mlp.switch_mlp = StreamedSwitchGLU(f, layout)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="metal_infer/qwen3_30b_src")
    ap.add_argument("--packed-dir", default="metal_infer/packed_experts")
    ap.add_argument("--prompt", default="Explain what a Mixture-of-Experts model is in one paragraph.")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--label", default="streamed_mlx_30b")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    packed_dir = Path(args.packed_dir)
    layout_path = packed_dir / "layout.json"

    pid = os.getpid()
    mon = RSSMonitor(pid)
    mon.start()

    rec = {"label": args.label, "model_dir": str(model_dir),
           "packed_dir": str(packed_dir), "max_tokens": args.max_tokens,
           "swap_before": vm_swap_mb()}

    print(f"[T0] RSS before import: {psutil.Process(pid).memory_info().rss/1e6:.0f} MB", flush=True)

    t0 = time.perf_counter()
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler
    from streaming_switch import LayoutInfo
    rec["import_s"] = time.perf_counter() - t0
    print(f"[T1] imports done in {rec['import_s']:.1f}s, RSS {psutil.Process(pid).memory_info().rss/1e6:.0f} MB",
          flush=True)

    t0 = time.perf_counter()
    model, tok = load(args.model_dir)
    rec["load_s"] = time.perf_counter() - t0
    rec["rss_after_load_mb"] = psutil.Process(pid).memory_info().rss / 1e6
    rec["mlx_active_after_load_mb"] = mx.metal.get_active_memory() / 1e6
    print(f"[T2] load() done in {rec['load_s']:.1f}s, RSS {rec['rss_after_load_mb']:.0f} MB, "
          f"mlx active {rec['mlx_active_after_load_mb']:.0f} MB", flush=True)

    layout = LayoutInfo.load(layout_path)

    t0 = time.perf_counter()
    n_patched = patch_streaming(model, packed_dir, layout)
    rec["patch_s"] = time.perf_counter() - t0
    rec["n_layers_streamed"] = n_patched
    print(f"[T3] patched {n_patched} switch_mlp -> streaming in {rec['patch_s']*1000:.1f}ms",
          flush=True)

    # Drop refs and reclaim
    gc.collect()
    mx.metal.clear_cache()
    rec["rss_after_patch_mb"] = psutil.Process(pid).memory_info().rss / 1e6
    rec["mlx_active_after_patch_mb"] = mx.metal.get_active_memory() / 1e6
    print(f"[T4] after gc+clear_cache: RSS {rec['rss_after_patch_mb']:.0f} MB, "
          f"mlx active {rec['mlx_active_after_patch_mb']:.0f} MB", flush=True)

    # Encode prompt with chat template
    if hasattr(tok, "apply_chat_template"):
        try:
            messages = [{"role": "user", "content": args.prompt}]
            prompt_str = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        except Exception:
            prompt_str = args.prompt
    else:
        prompt_str = args.prompt
    prompt_tokens = tok.encode(prompt_str)
    rec["prompt_tokens"] = len(prompt_tokens)

    sampler = make_sampler(temp=0.0)

    print(f"[T5] generating TTFT (first token)...", flush=True)
    mx.metal.reset_peak_memory()
    t0 = time.perf_counter()
    gen = generate_step(prompt=mx.array(prompt_tokens), model=model,
                        sampler=sampler, max_tokens=1)
    first_tok, _ = next(iter(gen))
    mx.eval(first_tok)
    rec["ttft_s"] = time.perf_counter() - t0
    rec["mlx_peak_after_ttft_mb"] = mx.metal.get_peak_memory() / 1e6
    rec["rss_after_ttft_mb"] = psutil.Process(pid).memory_info().rss / 1e6
    print(f"[T6] TTFT = {rec['ttft_s']:.2f}s, mlx peak {rec['mlx_peak_after_ttft_mb']:.0f} MB, "
          f"RSS {rec['rss_after_ttft_mb']:.0f} MB", flush=True)

    print(f"[T7] decoding {args.max_tokens} tokens...", flush=True)
    out_tokens = []
    gen = generate_step(prompt=mx.array(prompt_tokens), model=model,
                        sampler=sampler, max_tokens=args.max_tokens)
    t0 = time.perf_counter()
    for tk, _ in gen:
        out_tokens.append(int(tk))
        if len(out_tokens) >= args.max_tokens:
            break
    rec["decode_s"] = time.perf_counter() - t0
    rec["decode_tokens"] = len(out_tokens)
    rec["decode_tok_s"] = len(out_tokens) / rec["decode_s"] if rec["decode_s"] > 0 else 0
    rec["mlx_peak_after_decode_mb"] = mx.metal.get_peak_memory() / 1e6
    rec["rss_after_decode_mb"] = psutil.Process(pid).memory_info().rss / 1e6

    text = tok.decode(out_tokens) if out_tokens else ""
    rec["sample_output"] = text[:200]

    rec["rss_peak_mb"] = mon.peak / 1e6
    rec["swap_after"] = vm_swap_mb()
    rec["swap_delta"] = rec["swap_after"] - rec["swap_before"]

    mon.stop_()

    print()
    print("=" * 70)
    for k, v in rec.items():
        if isinstance(v, float):
            print(f"  {k:32s} {v:>12.2f}")
        elif isinstance(v, int):
            print(f"  {k:32s} {v:>12d}")
        else:
            print(f"  {k:32s} {v!s}")
    print("=" * 70)
    print("JSONL:", json.dumps(rec))


if __name__ == "__main__":
    main()
