"""E2.5 / E3-prep: mmap-streaming variant — works on any mlx-quantized MoE
checkpoint without a separate packed file. Required for 235B where disk space
prevents extraction.

Strategy:
  1. mlx_lm.load(model_dir) — mmap'd, lazy, low RSS.
  2. For every MoE layer, replace `mlp.switch_mlp` with MmapStreamedSwitchGLU,
     which keeps refs to the same W/S/B mx.arrays but slices on demand.
  3. Run generate.

Compared to E2.3 (pread-based on packed_experts/), this version's load() must
NOT call mx.eval(model.parameters()) — that would force-fault all 119 GB on
235B and OOM. mlx_lm provides a `lazy=True` flag in newer versions.
"""
import argparse, gc, json, os, subprocess, sys, threading, time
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
        self.pid, self.interval = pid, interval
        self.peak = 0
        self.samples = []
        self._stop_evt = threading.Event()
    def run(self):
        p = psutil.Process(self.pid)
        while not self._stop_evt.is_set():
            try:
                rss = p.memory_info().rss
                self.peak = max(self.peak, rss)
                self.samples.append((time.time(), rss))
            except psutil.NoSuchProcess: return
            time.sleep(self.interval)
    def stop_(self):
        self._stop_evt.set(); self.join(timeout=2)


def patch_mmap_streaming(model, num_experts):
    from streaming_switch import MmapStreamedSwitchGLU
    from mlx_lm.models.switch_layers import SwitchGLU
    n = 0
    for L, layer in enumerate(model.layers):
        if not hasattr(layer, "mlp") or not hasattr(layer.mlp, "switch_mlp"):
            continue
        sg = layer.mlp.switch_mlp
        if not isinstance(sg, SwitchGLU):
            continue
        layer.mlp.switch_mlp = MmapStreamedSwitchGLU(sg, num_experts)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="metal_infer/qwen3_30b_src")
    ap.add_argument("--prompt", default="Explain what a Mixture-of-Experts model is in one paragraph.")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--label", default="mmap_streamed")
    ap.add_argument("--lazy", action="store_true",
                    help="Pass lazy=True to mlx_lm.load to skip the trailing mx.eval(parameters)")
    args = ap.parse_args()

    pid = os.getpid()
    mon = RSSMonitor(pid)
    mon.start()

    rec = {"label": args.label, "model_dir": args.model_dir,
           "max_tokens": args.max_tokens, "lazy": args.lazy,
           "swap_before": vm_swap_mb()}

    print(f"[T0] RSS pre-import: {psutil.Process(pid).memory_info().rss/1e6:.0f} MB", flush=True)

    t0 = time.perf_counter()
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler
    rec["import_s"] = time.perf_counter() - t0
    print(f"[T1] import {rec['import_s']:.1f}s, RSS {psutil.Process(pid).memory_info().rss/1e6:.0f} MB", flush=True)

    t0 = time.perf_counter()
    if args.lazy:
        # mlx_lm 0.31+ supports lazy=True on load() to skip the trailing eval.
        try:
            model, tok = load(args.model_dir, lazy=True)
        except TypeError:
            print("  (this mlx_lm version doesn't support lazy=True; falling back)", flush=True)
            model, tok = load(args.model_dir)
    else:
        model, tok = load(args.model_dir)
    rec["load_s"] = time.perf_counter() - t0
    rec["rss_after_load_mb"] = psutil.Process(pid).memory_info().rss / 1e6
    rec["mlx_active_after_load_mb"] = mx.get_active_memory() / 1e6
    print(f"[T2] load() {rec['load_s']:.1f}s RSS={rec['rss_after_load_mb']:.0f}MB "
          f"mlx_active={rec['mlx_active_after_load_mb']:.0f}MB", flush=True)

    # Find num_experts from the first MoE layer
    num_experts = None
    for layer in model.layers:
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "switch_mlp"):
            num_experts = layer.mlp.switch_mlp.gate_proj.num_experts
            break
    rec["num_experts"] = num_experts

    t0 = time.perf_counter()
    n_patched = patch_mmap_streaming(model, num_experts)
    rec["patch_s"] = time.perf_counter() - t0
    rec["n_layers_streamed"] = n_patched
    gc.collect()
    rec["rss_after_patch_mb"] = psutil.Process(pid).memory_info().rss / 1e6
    rec["mlx_active_after_patch_mb"] = mx.get_active_memory() / 1e6
    print(f"[T3] patched {n_patched} layers in {rec['patch_s']*1000:.1f}ms, "
          f"RSS={rec['rss_after_patch_mb']:.0f}MB", flush=True)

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
    mx.reset_peak_memory()
    print(f"[T5] TTFT...", flush=True)
    t0 = time.perf_counter()
    gen = generate_step(prompt=mx.array(prompt_tokens), model=model, sampler=sampler, max_tokens=1)
    first_tok, _ = next(iter(gen))
    mx.eval(first_tok)
    rec["ttft_s"] = time.perf_counter() - t0
    rec["mlx_peak_after_ttft_mb"] = mx.get_peak_memory() / 1e6
    rec["rss_after_ttft_mb"] = psutil.Process(pid).memory_info().rss / 1e6
    print(f"[T6] TTFT={rec['ttft_s']:.2f}s mlx_peak={rec['mlx_peak_after_ttft_mb']:.0f}MB "
          f"RSS={rec['rss_after_ttft_mb']:.0f}MB", flush=True)

    print(f"[T7] decoding {args.max_tokens}...", flush=True)
    out = []
    gen = generate_step(prompt=mx.array(prompt_tokens), model=model, sampler=sampler, max_tokens=args.max_tokens)
    t0 = time.perf_counter()
    for tk, _ in gen:
        out.append(int(tk))
        if len(out) >= args.max_tokens: break
    rec["decode_s"] = time.perf_counter() - t0
    rec["decode_tokens"] = len(out)
    rec["decode_tok_s"] = len(out) / rec["decode_s"] if rec["decode_s"] else 0
    rec["mlx_peak_after_decode_mb"] = mx.get_peak_memory() / 1e6
    rec["rss_after_decode_mb"] = psutil.Process(pid).memory_info().rss / 1e6
    rec["sample_output"] = (tok.decode(out) if out else "")[:200]
    rec["rss_peak_mb"] = mon.peak / 1e6
    rec["swap_after"] = vm_swap_mb()
    rec["swap_delta"] = rec["swap_after"] - rec["swap_before"]
    mon.stop_()

    print()
    print("=" * 70)
    for k, v in rec.items():
        if isinstance(v, float): print(f"  {k:32s} {v:>12.2f}")
        elif isinstance(v, int): print(f"  {k:32s} {v:>12d}")
        else: print(f"  {k:32s} {v!s}")
    print("=" * 70)
    print("JSONL:", json.dumps(rec))


if __name__ == "__main__":
    main()
