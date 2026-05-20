"""Generic streaming bench: pread from raw safetensors.

Works on any mlx-quantized MoE checkpoint without packed_experts/ extraction.
For 235B this is the only viable path on a 16 GB device with limited disk.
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
        self._stop_evt = threading.Event()
    def run(self):
        p = psutil.Process(self.pid)
        while not self._stop_evt.is_set():
            try:
                self.peak = max(self.peak, p.memory_info().rss)
            except psutil.NoSuchProcess: return
            time.sleep(self.interval)
    def stop_(self):
        self._stop_evt.set(); self.join(timeout=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompt", default="Explain what a Mixture-of-Experts model is in one paragraph.")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--label", default="safetensors_streamed")
    args = ap.parse_args()

    pid = os.getpid()
    mon = RSSMonitor(pid); mon.start()
    rec = {"label": args.label, "model_dir": args.model_dir,
           "max_tokens": args.max_tokens, "swap_before": vm_swap_mb()}

    print(f"[T0] RSS pre-import: {psutil.Process(pid).memory_info().rss/1e6:.0f} MB", flush=True)

    t0 = time.perf_counter()
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler
    from streaming_switch import SafetensorsExpertReader, SafetensorsStreamedSwitchGLU
    from mlx_lm.models.switch_layers import SwitchGLU
    rec["import_s"] = time.perf_counter() - t0
    print(f"[T1] import {rec['import_s']:.1f}s", flush=True)

    t0 = time.perf_counter()
    reader = SafetensorsExpertReader(args.model_dir)
    rec["reader_parse_s"] = time.perf_counter() - t0
    rec["n_tensors_indexed"] = len(reader.tensor_map)
    print(f"[T1.5] safetensors reader parsed {rec['n_tensors_indexed']} tensors in "
          f"{rec['reader_parse_s']:.2f}s", flush=True)

    # Read quantization config
    cfg = json.loads((Path(args.model_dir) / "config.json").read_text())
    qcfg = cfg.get("quantization", {})
    GS = qcfg.get("group_size", 64); BITS = qcfg.get("bits", 4)
    NUM_LAYERS = cfg["num_hidden_layers"]
    rec["num_hidden_layers"] = NUM_LAYERS
    rec["group_size"] = GS; rec["bits"] = BITS
    print(f"[T1.6] config: layers={NUM_LAYERS}, group_size={GS}, bits={BITS}", flush=True)

    t0 = time.perf_counter()
    model, tok = load(args.model_dir, lazy=True)
    rec["load_s"] = time.perf_counter() - t0
    rec["rss_after_load_mb"] = psutil.Process(pid).memory_info().rss / 1e6
    print(f"[T2] load(lazy=True) {rec['load_s']:.1f}s RSS={rec['rss_after_load_mb']:.0f}MB", flush=True)

    # Replace every MoE switch_mlp with SafetensorsStreamedSwitchGLU
    t0 = time.perf_counter()
    n = 0
    for L, layer in enumerate(model.layers):
        if not hasattr(layer, "mlp") or not hasattr(layer.mlp, "switch_mlp"):
            continue
        if not isinstance(layer.mlp.switch_mlp, SwitchGLU):
            continue
        layer.mlp.switch_mlp = SafetensorsStreamedSwitchGLU(reader, L, GS, BITS)
        n += 1
    rec["patch_s"] = time.perf_counter() - t0
    rec["n_layers_streamed"] = n
    gc.collect()
    mx.clear_cache()
    rec["rss_after_patch_mb"] = psutil.Process(pid).memory_info().rss / 1e6
    rec["mlx_active_after_patch_mb"] = mx.get_active_memory() / 1e6
    print(f"[T3] patched {n} switch_mlp -> safetensors-streamed in {rec['patch_s']*1000:.1f}ms, "
          f"RSS={rec['rss_after_patch_mb']:.0f}MB mlx_active={rec['mlx_active_after_patch_mb']:.0f}MB",
          flush=True)

    # prompt encode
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
    rec["sample_output"] = (tok.decode(out) if out else "")[:300]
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
