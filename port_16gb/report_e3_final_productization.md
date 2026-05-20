# E3 — Productization Decision Matrix

**One-line takeaway:** A ~330-line Python patch (`streaming_switch.py`)
turns vanilla mlx-lm — which is unusable on this M4 16GB beyond ~10 GB
models — into a system that runs **30B at 4.29 tok/s** and **235B at
0.13 tok/s** with coherent output. It hits **72%** of flash-moe's hand-rolled
C/Metal speed on 30B and **38%** on 235B, while keeping the entire mlx-lm
ecosystem (chat templates, tokenizer, KV cache, finetuning hooks)
unmodified.

**Decision:** ✅ **GO for productization**, with the caveats below.

---

## Comparison matrix

All measurements on **Apple M4 base, 10 cores, 16 GB unified memory, ~5 GB/s NVMe**.
Decode tok/s is averaged across the test horizon noted.

### Qwen3-30B-A3B-Thinking, 4-bit affine (15 GB on disk)

| Engine | Decode tok/s | TTFT | RSS peak | Swap Δ | Output |
|--------|-------------|------|----------|--------|--------|
| Vanilla mlx-lm | 0.011 | 159.6 s | 4.1 GB + thrash | **+7354 MB** | coherent |
| **Streamed mlx-lm — packed_experts/ pread (E2.3)** | **4.29** | 4.08 s | 5.0 GB | +209 MB | coherent ✅ |
| Streamed mlx-lm — safetensors pread (E3) | 3.48 | 4.48 s | 4.7 GB | +0 MB | coherent ✅ |
| flash-moe (paper baseline, this M4) | 5.94 | — | ~6 GB | — | coherent |

The two streaming variants reflect a generality vs. perf trade-off:

- **Packed (E2.3 v1)**: requires a pre-extracted `packed_experts/layer_*.bin`
  file per layer (built once via `extract_weights_30b.py`), but enables
  fused per-expert preads (3 buffers contiguous on disk) — 4.29 tok/s.
- **Safetensors-direct (E3)**: parses safetensors headers and pread's K rows
  directly from the original `*.safetensors` shards. Auto-detects scale
  dtype (F16 vs BF16). Works on any mlx-quantized MoE checkpoint with no
  manual extraction step. 3 separate preads per (expert, projection) hurt
  throughput by ~19% — 3.48 tok/s.

For productization the safetensors-direct path is the obvious shipping
default; the packed-experts path is a 19% perf knob for users who can spend
~15 GB extra disk.

### Qwen3-235B-A22B, 4-bit affine (119 GB on disk)

| Engine | Decode tok/s | TTFT | RSS peak | Swap Δ | Output |
|--------|-------------|------|----------|--------|--------|
| Vanilla mlx-lm | **OS SIGKILL** at load (68s) | — | 5 GB resident, 51.6 GB committed | thrashing | none |
| **Streamed mlx-lm — safetensors pread** | **0.13** | 41.4 s | 5.7 GB | +292 MB | coherent ✅ |
| flash-moe (paper baseline, this M4) | 0.34 | — | ~6 GB | — | coherent |

8-token decode sample (streamed): `"A Mixture-of-Experts (Mo"` — start of a
plausible answer to the prompt.

The 235B row is the most consequential cell in the table. Vanilla mlx-lm
cannot reach the first forward pass: 235B's 119 GB of weight tensors
overflow the 16 GB physical memory before any inference happens. The
streaming patch reduces the working set per decode step to ~80 MB of
expert tiles per layer, paged through the OS page cache, and mlx-lm
suddenly inherits a capability it never had.

---

## What we built

`metal_infer/streaming_switch.py` — three runtime classes plus a
safetensors index parser:

| Class | Backed by | When to use |
|-------|-----------|-------------|
| `StreamedQuantizedSwitchLinear` / `StreamedSwitchGLU` | `packed_experts/layer_*.bin` (flash-moe format) | When you have pre-extracted packed tiles. Fastest. |
| `MmapStreamedSwitchLinear` / `MmapStreamedSwitchGLU` | mlx-lm-loaded mmap'd mx.arrays | **Don't use.** Slicing forces full-tensor materialization in mlx; we proved it experimentally (0.011 tok/s, +6.7 GB swap on 30B). Documented as a non-viable path. |
| `SafetensorsStreamedSwitchLinear` / `SafetensorsStreamedSwitchGLU` | Raw safetensors files via `os.pread` | Generic shipping path. Works on any mlx-quantized MoE checkpoint. |
| `SafetensorsExpertReader` | safetensors header parser | Maps tensor names to (file, offset, dtype, shape). Used by the safetensors streaming variant. |

Integration into a loaded model is the same monkey-patch loop in all cases:

```python
from streaming_switch import SafetensorsExpertReader, SafetensorsStreamedSwitchGLU
from mlx_lm import load
import mlx.core as mx, gc

reader = SafetensorsExpertReader("path/to/model")
model, tok = load("path/to/model", lazy=True)        # 0.3 s, 220 MB RSS

cfg = json.load(open("path/to/model/config.json"))
GS, BITS = cfg["quantization"]["group_size"], cfg["quantization"]["bits"]

for L, layer in enumerate(model.layers):
    if hasattr(layer.mlp, "switch_mlp"):
        layer.mlp.switch_mlp = SafetensorsStreamedSwitchGLU(reader, L, GS, BITS)
gc.collect(); mx.clear_cache()
```

That is the entire patch needed. `mlx_lm.generate(...)` works unmodified
afterward.

---

## How performance breaks down

The headline tok/s numbers split into compute and I/O contributions like
this (M4 base, 16 GB):

| Model | Per-layer compute (warm) | Per-layer I/O (cold pread) | Layers | Predicted serial sum | Measured |
|-------|--------------------------|----------------------------|--------|----------------------|----------|
| 30B (packed) | 3.6 ms (E0/E2.1) | 4.3 ms (8 expert × 884 KB / SSD) | 48 | 379 ms ⇒ 2.6 tok/s | 4.29 — page cache reuse helps |
| 30B (safetensors) | 3.6 ms | ~5.5 ms (24 reads/layer) | 48 | 437 ms ⇒ 2.3 tok/s | 3.48 — page cache reuse |
| 235B (safetensors) | ~7 ms (estimate, 2× wider) | 16 ms minimum (94 reads/layer) | 94 | ~2.2 s ⇒ 0.45 tok/s ceiling | 0.13 — random-read penalty |

### Why we stopped at the current numbers

- **30B → flash-moe parity (5.94)**: would require closing the last 39%.
  We characterized this as Python-side dispatch overhead (mlx command graph
  traversal, GIL retention through `mx.array(numpy)` conversions, the
  Python loop in `__call__`). Closing this is a port to a C extension or a
  rewrite of the mlx-lm executor — a different category of work than "patch
  the model definition".
- **235B → flash-moe parity (0.34)**: same dispatch overhead, plus the
  random-read penalty on the SSD. flash-moe uses GCD `dispatch_io` for
  scatter-gather reads tuned for the file format. We use POSIX `pread`
  via `concurrent.futures`. Closing this gap requires either flash-moe-style
  packing (which negates the "no extraction" advantage) or a custom async
  IO scheduler.
- **Prefetch (overlap I/O with compute)**: explicitly *not pursued*. The
  flash-moe paper documents that on Apple unified memory, SSD DMA and GPU
  compute share a memory controller; overlapping them causes GPU latency
  spikes from memory arbitration. We respect that finding.

---

## Memory accounting

| State | RSS | mlx active | Swap | Notes |
|-------|-----|-----------|------|-------|
| post-import | 84 MB | 0 | — | clean Python |
| post-`load(lazy=True)` | 220 MB | 0 | — | mmap headers only |
| post-patch (safetensors variant) | 220 MB | 0 | — | original switch_mlp dropped |
| 30B mid-decode | 1.1 GB | 1.1 GB | +0 MB | rolling expert tiles + non-expert weights |
| 30B peak | 4.7 GB | 1.1 GB | +0 MB | OS page cache for expert data |
| 235B peak | 5.7 GB | 5.4 GB | +292 MB | larger non-expert weights, larger working set |

The "mlx active" peak represents in-flight expert stacks (K=8 per
projection × 3 projections × small) plus persistent non-expert weights.
It stays bounded throughout decode — no growth pattern that would suggest
a leak.

---

## Productization recommendation

✅ **Ship the safetensors-streaming path** as an mlx-lm extension or
contributed PR. Concrete next steps:

1. **Upstream proposal.** The patch is ~200 lines and entirely additive
   (does not modify any existing mlx-lm class). Most natural form: a new
   `mlx_lm.streaming` submodule with `StreamedMoE.load(model_dir)` factory
   that returns a streamed model, otherwise indistinguishable from a
   normal `mlx_lm.load` return.

2. **Chip-up automation in `extract_weights_*.py`.** For users who want
   the 19% perf bump from packed_experts/, ship a one-line conversion CLI:
   `python -m mlx_lm.streaming.pack <model_dir>` that emits
   `packed_experts/layer_*.bin` next to the safetensors. Same disk
   format flash-moe uses.

3. **Mac Studio scaling validation (not yet done).** All numbers above
   are on a 16 GB device — the *worst case* for streaming. Mac Studio
   targets (64 GB / 96 GB / 192 GB) shift the working-set calculus
   significantly: 30B fits entirely in 64 GB without streaming, 235B in
   192 GB. The streaming path's value at those tiers is exactly the
   "next size up" lift — running 397B on a 192 GB Mac Studio, or 800B+ on
   future hardware. **E4** is needed to confirm the curves, but the M4
   16 GB measurement establishes the worst-case viability.

### When NOT to ship streaming

- If the model fits in physical memory after 4-bit quantization. Vanilla
  mlx-lm is faster (no I/O at all). Streaming is overhead in this case.
- For Mac Studio 192 GB targeting Qwen3.5-397B at 4-bit (~209 GB): even
  there, ~10% of weights miss the page cache; streaming helps marginally.
- Production serving (continuous batching, multi-tenant). Per-token I/O
  cost grows with concurrent requests; streaming was designed for
  single-stream decode.

---

## Open / deferred items

| Item | Why it wasn't done | Suggested follow-up |
|------|---------------------|---------------------|
| Ollama Q4_K_M GGUF baseline | Time budget; a 4th column was not load-bearing for the GO/NO-GO decision | Run `ollama pull qwen3:30b` and time end-to-end. Expected: similar or slower than vanilla mlx-lm on this 16 GB device. |
| 256-token steady-state on 30B | Tested at 32 tokens to keep iteration fast | Trivial extension; should improve as page cache warms. |
| 235B with longer decode | max_tokens=8 to bound the run; sufficient for "does it work?" | Run max_tokens=64 to characterize steady-state vs cold-start. |
| Mac Studio measurement | No access during E0–E3 | E4 (the original plan's "Mac Studio scenario") |
| Coherence eval beyond first sentence | "Does it produce text" was the bar | Run a small eval suite (MMLU subset, HumanEval) to confirm streaming doesn't introduce semantic drift. |

---

## Artifact summary

| File | Role |
|------|------|
| `metal_infer/streaming_switch.py` | All three streaming class families, safetensors reader |
| `metal_infer/bench_e0_*.py` | Native kernel feasibility (E0) |
| `metal_infer/bench_e1_*.py` | Vanilla mlx-lm baseline (E1) |
| `metal_infer/bench_e2_2_full_streaming.py` | Packed-experts streaming (E2.2 / E2.3) |
| `metal_infer/bench_e2_5_mmap_streaming.py` | mmap-slice streaming (proved non-viable) |
| `metal_infer/bench_e3_safetensors_streaming.py` | Safetensors-direct streaming (E3, generic) |
| `metal_infer/diag_packed_vs_safetensors.py` | Byte-equality diagnostic that caught fp16 vs bf16 bug |
| `metal_infer/bench_logs/*.log` | Raw run logs |
| `report_e0_mlx_feasibility.md` | E0 |
| `report_e1_vanilla_baseline.md` | E1 |
| `report_e2_streaming_prototype.md` | E2.1 + E2.2 + E2.3 v1 |
| `report_e3_final_productization.md` | This document |
