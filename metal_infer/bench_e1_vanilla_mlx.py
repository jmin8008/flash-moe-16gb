"""E1: Vanilla mlx-lm baseline on this M4 16GB.

Measures: load time, TTFT, decode tok/s, peak RSS, swap delta.

Usage:
  python bench_e1_vanilla_mlx.py <model_dir> [--max-tokens N] [--prompt TEXT] [--label TAG]

Output: a JSON line printed to stdout for easy collection. Also prints a human
summary block. Designed to be runnable as `subprocess` for OOM safety.
"""
import argparse
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import psutil


def vm_stat():
    out = subprocess.check_output(["vm_stat"], text=True)
    pages = {}
    for line in out.splitlines():
        if ":" not in line: continue
        k, _, v = line.partition(":")
        v = v.strip().rstrip(".")
        try:
            pages[k.strip()] = int(v)
        except ValueError:
            pass
    return pages


def swap_used_mb():
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    # "total = 2048.00M  used = 1262.75M  free = 785.25M  (encrypted)"
    parts = {}
    for tok in out.replace("=", " ").split():
        parts.setdefault("_", []).append(tok)
    toks = parts["_"]
    # cheap parse
    try:
        used = float(toks[toks.index("used") + 1].rstrip("M"))
    except Exception:
        used = -1
    return used


class RSSMonitor:
    def __init__(self, pid, interval=0.5):
        self.pid = pid
        self.interval = interval
        self.peak = 0
        self.samples = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        p = psutil.Process(self.pid)
        while not self._stop.is_set():
            try:
                rss = p.memory_info().rss
                self.peak = max(self.peak, rss)
                self.samples.append((time.time(), rss))
            except psutil.NoSuchProcess:
                return
            time.sleep(self.interval)

    def start(self): self._t.start()
    def stop(self):
        self._stop.set()
        self._t.join(timeout=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--prompt", default="Explain what a Mixture-of-Experts model is in one paragraph.")
    ap.add_argument("--label", default="vanilla_mlx")
    args = ap.parse_args()

    pid = os.getpid()
    monitor = RSSMonitor(pid, interval=0.25)
    monitor.start()

    record = {"label": args.label, "model_dir": args.model_dir,
              "max_tokens": args.max_tokens}

    swap_before = swap_used_mb()
    record["swap_used_mb_before"] = swap_before

    # ---- import + load ----
    t_imp0 = time.perf_counter()
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler
    import mlx.core as mx
    record["import_s"] = time.perf_counter() - t_imp0

    t_load0 = time.perf_counter()
    model, tok = load(args.model_dir)
    record["load_s"] = time.perf_counter() - t_load0
    record["rss_after_load_mb"] = psutil.Process(pid).memory_info().rss / 1e6

    # ---- prompt encode ----
    if hasattr(tok, "apply_chat_template"):
        try:
            messages = [{"role": "user", "content": args.prompt}]
            prompt_str = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        except Exception:
            prompt_str = args.prompt
    else:
        prompt_str = args.prompt
    prompt_tokens = tok.encode(prompt_str)
    record["prompt_tokens"] = len(prompt_tokens)

    # ---- single token (TTFT) ----
    sampler = make_sampler(temp=0.0)

    from mlx_lm.generate import generate_step
    t_ttft0 = time.perf_counter()
    gen_iter = generate_step(
        prompt=mx.array(prompt_tokens),
        model=model,
        sampler=sampler,
        max_tokens=1,
    )
    first_tok, _ = next(iter(gen_iter))
    mx.eval(first_tok)
    ttft = time.perf_counter() - t_ttft0
    record["ttft_s"] = ttft

    # ---- decode N more tokens (warm) ----
    gen_iter = generate_step(
        prompt=mx.array(prompt_tokens),
        model=model,
        sampler=sampler,
        max_tokens=args.max_tokens,
    )
    out_tokens = []
    t_dec0 = time.perf_counter()
    for tk, _ in gen_iter:
        out_tokens.append(int(tk))
        if len(out_tokens) >= args.max_tokens:
            break
    mx.eval(*out_tokens) if out_tokens else None
    dec_dt = time.perf_counter() - t_dec0
    record["decode_tokens"] = len(out_tokens)
    record["decode_s"] = dec_dt
    record["decode_tok_s"] = len(out_tokens) / dec_dt if dec_dt > 0 else 0

    record["rss_peak_mb"] = monitor.peak / 1e6
    record["swap_used_mb_after"] = swap_used_mb()
    record["swap_delta_mb"] = record["swap_used_mb_after"] - swap_before

    decoded_text = tok.decode(out_tokens) if out_tokens else ""
    record["sample_output"] = decoded_text[:200]

    monitor.stop()

    print("=" * 60)
    print(f"label:           {record['label']}")
    print(f"model:           {record['model_dir']}")
    print(f"load:            {record['load_s']:.2f} s")
    print(f"prompt_tokens:   {record['prompt_tokens']}")
    print(f"TTFT:            {record['ttft_s']*1000:.1f} ms")
    print(f"decode tokens:   {record['decode_tokens']}")
    print(f"decode time:     {record['decode_s']:.2f} s")
    print(f"decode tok/s:    {record['decode_tok_s']:.2f}")
    print(f"RSS after load:  {record['rss_after_load_mb']:.0f} MB")
    print(f"RSS peak:        {record['rss_peak_mb']:.0f} MB")
    print(f"swap delta:      {record['swap_delta_mb']:+.1f} MB "
          f"(was {record['swap_used_mb_before']:.0f} → now {record['swap_used_mb_after']:.0f})")
    print(f"sample:          {record['sample_output'][:100]!r}")
    print("=" * 60)
    print("JSONL:", json.dumps(record))


if __name__ == "__main__":
    main()
