#!/usr/bin/env python3
"""flash-moe benchmark driver.

Wraps `./infer` in a worktree, sweeps prompt sizes, captures TTFT, decode
tok/s, peak memory, and page faults via `/usr/bin/time -l`. Saves JSON.

Usage:
  python3 bench_runner.py \\
    --worktree /path/to/metal_infer \\
    --label 30b-4bit \\
    --prompt-tokens 8 1024 4096 16384 \\
    --gen-tokens 50 \\
    --out bench_logs/30b_4bit.json \\
    [--cold]   # sudo purge before each run; will prompt for password

Notes:
  - rope tables in current builds are sized 8192 positions; prompts beyond
    that may yield incorrect output or crash. We still record what happens.
  - decode_tok_per_s = gen_tokens / (total_time - ttft).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def make_prompt(target_tokens: int) -> str:
    """Build a prompt aiming for ~target_tokens (Qwen BPE ~3.3 chars/tok)."""
    if target_tokens <= 16:
        return "The capital of France is"
    target_chars = int(target_tokens * 5.0)  # measured: ~5 chars/token on repeated text
    base = (
        "Once upon a time, in a land far beyond the seven seas, there lived a "
        "clever fox who studied mathematics and physics with great enthusiasm. "
        "Every morning he would walk to the library and read about quantum "
        "mechanics, neural networks, and ancient history. The fox had many "
        "friends in the village, including a wise owl and a curious rabbit. "
    )
    body = (base * (target_chars // len(base) + 2))[:target_chars]
    return body + "\n\nQuestion: Summarize the passage in one sentence.\nAnswer:"


def run_infer(worktree: Path, prompt: str, n_tokens: int, timeout_s: int,
              extra_args=""):
    import shlex
    cmd = [
        "/usr/bin/time", "-l", "./infer",
        "--prompt", prompt,
        "--tokens", str(n_tokens),
        "--k", "8",
    ]
    if extra_args:
        cmd.extend(shlex.split(extra_args))
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd, cwd=str(worktree),
            capture_output=True, text=True, timeout=timeout_s,
        )
        wall = time.time() - t0
        return parse_output(proc.stdout, proc.stderr, wall, proc.returncode)
    except subprocess.TimeoutExpired as e:
        return {"error": f"timeout after {timeout_s}s", "wall_s": time.time() - t0}


def parse_output(stdout: str, stderr: str, wall: float, rc: int):
    out = {"returncode": rc, "wall_s": round(wall, 3)}
    full = stdout + "\n" + stderr

    def find_int(pattern, key, allow_negative=False):
        rx = r'(-?\d+)' if allow_negative else r'(\d+)'
        m = re.search(rx + r'\s+' + pattern, full)
        if m:
            out[key] = int(m.group(1))

    def find_re(pattern, key, conv=str):
        m = re.search(pattern, full)
        if m:
            out[key] = conv(m.group(1))

    find_re(r'\[ttft\]\s+(\d+)\s+ms', "ttft_ms", int)
    find_re(r'\[prompt\]\s+(\d+)\s+tokens', "prompt_tokens", int)
    m = re.search(r'Tokens:\s+(\d+)\s+\(prompt\s+(\d+)\s+\+\s+gen\s+(\d+)\)', full)
    if m:
        out["total_tokens"] = int(m.group(1))
        out["gen_tokens"] = int(m.group(3))
    find_re(r'Total time:\s+([\d.]+)\s+s', "total_time_s", float)

    find_int("maximum resident set size", "rss_max_bytes")
    find_int("peak memory footprint", "peak_memory_bytes")
    find_int("page reclaims", "page_reclaims", allow_negative=True)
    find_int("page faults", "page_faults")
    find_int("voluntary context switches", "ctx_switches_voluntary")
    find_int("involuntary context switches", "ctx_switches_involuntary")

    # Decode rate: gen_tokens / (total_time - ttft).
    tt = out.get("total_time_s")
    gt = out.get("gen_tokens")
    ttft = out.get("ttft_ms")
    if tt is not None and gt is not None and ttft is not None:
        decode_s = tt - ttft / 1000.0
        if decode_s > 0 and gt > 0:
            out["decode_tok_per_s"] = round(gt / decode_s, 3)

    # Capture first 200 chars of generated text (between '--- Output ---' and
    # '--- Statistics ---') for coherence sanity check.
    m = re.search(r'---\s*Output\s*---\s*(.*?)\s*---\s*Statistics\s*---', full, re.S)
    if m:
        out["sample_output"] = m.group(1).strip()[:200]

    return out


def cold_purge():
    print("[cold] sudo purge ...", file=sys.stderr, flush=True)
    subprocess.run(["sudo", "purge"], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worktree", required=True, help="metal_infer worktree path")
    ap.add_argument("--label", required=True, help="e.g. 30b-4bit / 235b-4bit")
    ap.add_argument("--prompt-tokens", type=int, nargs="+",
                    default=[8, 1024, 4096, 16384])
    ap.add_argument("--gen-tokens", type=int, default=50)
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--cold", action="store_true",
                    help="sudo purge before each prompt size (warm follows)")
    ap.add_argument("--timeout", type=int, default=3600,
                    help="Per-run timeout in seconds (default 3600)")
    ap.add_argument("--extra-args", type=str, default="",
                    help="Extra args to pass to ./infer as a single string (e.g. --extra-args=\"--2bit\")")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "label": args.label,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "worktree": str(Path(args.worktree).resolve()),
        "gen_tokens": args.gen_tokens,
        "runs": [],
    }

    for ptok in args.prompt_tokens:
        prompt = make_prompt(ptok)
        modes = ["cold", "warm"] if args.cold else ["warm"]
        for mode in modes:
            if mode == "cold":
                cold_purge()
            tag = f"{args.label} prompt~{ptok}tok {mode} gen={args.gen_tokens}"
            print(f"[run] {tag}", file=sys.stderr, flush=True)
            r = run_infer(Path(args.worktree), prompt, args.gen_tokens, args.timeout,
                          extra_args=args.extra_args)
            r["mode"] = mode
            r["target_prompt_tokens"] = ptok
            results["runs"].append(r)
            ttft = r.get("ttft_ms")
            dec = r.get("decode_tok_per_s")
            mem = r.get("peak_memory_bytes")
            pf = r.get("page_faults")
            mem_gb = f"{mem/1e9:.2f}" if mem else "?"
            print(f"  TTFT={ttft}ms decode={dec} tok/s peak={mem_gb}GB pf={pf}",
                  file=sys.stderr, flush=True)
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    print(f"[done] saved {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
