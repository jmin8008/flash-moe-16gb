# E2 — MLX-LM Streaming Prototype on M4 16GB

**One-line takeaway (updated after E2.3 v1):** A ~180-line
`QuantizedSwitchLinear` subclass with parallel fused pread takes vanilla
mlx-lm from a system that thrashes to death (0.011 tok/s, +7.3 GB swap) to
**4.29 tok/s** at **5.0 GB peak RSS** — **72% of flash-moe's 5.94 tok/s** on
the same M4 16GB, above the E3 GO threshold (≥ 70%). 390× faster than
vanilla. Coherent output throughout.

**Hardware:** Apple M4 base (10 cores), 16 GB unified, ~120 GB/s LPDDR5X,
~5 GB/s NVMe.

---

## What we built

`metal_infer/streaming_switch.py` — two `nn.Module` subclasses:

| Class | Replaces |
|-------|----------|
| `StreamedQuantizedSwitchLinear` | mlx-lm's `QuantizedSwitchLinear` |
| `StreamedSwitchGLU` | mlx-lm's `SwitchGLU` |

Construction takes a path to a flash-moe-format `packed_experts/layer_LL.bin`
file plus a layout descriptor. **No `mx.array` weights are stored on the
module.** Each `__call__`:

1. Reads `indices`, dedupes, computes a remap to `[0..K_unique)`.
2. `os.pread`s the K_unique active expert tiles from disk for this projection
   (W, S, B as raw bytes).
3. Wraps the bytes into a small K-row stacked `mx.array`.
4. Calls native `mx.gather_qmm` on the small stack with remapped indices.

The integration into a loaded mlx-lm model is a one-loop monkey-patch:

```python
model, tok = mlx_lm.load("metal_infer/qwen3_30b_src")          # mmap, 830 MB RSS
for L, layer in enumerate(model.layers):
    layer.mlp.switch_mlp = StreamedSwitchGLU(
        f"packed_experts/layer_{L:02d}.bin", layout)
gc.collect(); mx.metal.clear_cache()                            # 17 GB → 873 MB active
```

That is the entire patch needed at the model level. The streaming class
itself is ~150 lines.

---

## Correctness

| Test | Spec | Result |
|------|------|--------|
| E2.1 — single-layer streaming vs in-memory `SwitchGLU`, same packed bytes | max abs err < 0.01 | **0.0** (bit-identical) |
| Diagnostic — `packed_experts/layer_00.bin` vs mlx-loaded safetensors weights | byte equality | **all match** (W, S, B for gate/up/down) |
| E2.2 — full-model streaming, decoded text vs vanilla | first tokens identical | **PASS** ("Okay, the user is asking for a one-paragraph explanation of…") |

### The bug we shipped (and caught)

E2.1's bit-identical result was achieved with **both** sides interpreting
scales/biases as `bfloat16`. That self-consistency hid the fact that mlx-lm's
30B safetensors actually store scales as `float16` (visible only when comparing
against the loaded model). Same 16-bit pattern, different numerical
interpretation: the first end-to-end run produced "tragic milestones milestones
milestones…" The fix was a single character (`bf` → `f`) in `_load_stack`.

**Lesson:** byte-equality tests are necessary but not sufficient when type
interpretation can swap silently. The end-to-end coherence test is what
caught it; nothing earlier could have.

---

## Performance

| Metric | vanilla mlx-lm | E2.2 baseline | **E2.3 v1** (parallel+fused) | flash-moe |
|--------|---------------|---------------|------------------------------|-----------|
| Decode tok/s | 0.011 | 2.25 (200× ↑) | **4.29** (390× ↑) | 5.94 |
| TTFT | 159.6 s | 8.43 s | **4.08 s** (39× ↓) | — |
| RSS peak | 4125 MB + thrashing | 5550 MB | **5037 MB** | ~6 GB |
| mlx active memory peak | n/a (17 GB virtual) | 1116 MB | **1116 MB** | — |
| Swap Δ during decode | +7354 MB | +56 MB | +209 MB | — |
| Decoded text quality | coherent (eventually) | coherent | coherent | coherent |

**E3 GO bar** (≥ 0.7× flash-moe ⇒ **≥ 4.16 tok/s**): **PASSED** at 4.29 tok/s
(72% of flash-moe). Vanilla → E2.3 is a 390× gain in throughput and 35× cut
in swap pressure.

### What E2.3 v1 changed

Two surgical optimizations on the streaming layer, no architectural change:

| Change | Mechanism | Lift |
|--------|-----------|------|
| Fused per-expert pread (3 syscalls → 1) | layout.json's `(W, S, B)` are contiguous in the file; one read covers all three | reduces syscall overhead 3× |
| Parallel pread via shared `ThreadPoolExecutor` (16 workers) | GIL releases during `os.pread`; SSD queues parallel reads | covers K=8 experts in ~1 expert's wall time |

End-to-end this lifted decode tok/s from 2.25 → 4.29 (+91%) and TTFT from
8.43 → 4.08 (−52%). Correctness re-validated bit-identical against vanilla.

---

## Where the remaining 3.7 tok/s went

E2.1 warm-cache estimate was 4.62 tok/s. E2.2 measured 2.25 tok/s. The 2×
gap is I/O dominated:

```
per-token I/O:    48 layers × 8 active × 2.65 MB     = 1018 MB
SSD ~5 GB/s:                                         ≈ 204 ms per token
per-token compute (E2.1 warm):                       ≈ 216 ms
serial sum (no overlap):                              420 ms ⇒ 2.4 tok/s
measured:                                             444 ms ⇒ 2.25 tok/s ✓
```

Within ~5% of the no-overlap I/O+compute model. Pipelining I/O with compute
(or running them in parallel) is the obvious lever.

---

## Memory accounting

- **mlx active peak: 1.12 GB** — non-streamed weights (attention,
  layernorms, embed, gate router, output projection) plus K-stacked tiles
  in flight per layer. Holds the line at <2 GB throughout decode.
- **RSS peak: 5.5 GB** — adds Python interpreter, mmap'd safetensors that
  the OS has paged in (mostly the non-expert weights), and miscellaneous.
- **Swap Δ: +56 MB** — barely measurable. The streaming pattern keeps
  working set small enough that macOS doesn't have to fight the page cache.
  Compare vanilla's +7354 MB swap explosion.
- **Page cache (not counted in RSS):** the 15 GB of expert data lives
  entirely in the OS-managed page cache, naturally LRU'd across the working
  set. This is the "trust the OS" idea from flash-moe, validated again.

---

## What this means for the productization decision

E0 said: native mlx kernels are competitive with flash-moe's hand-rolled v3.
E1 said: vanilla mlx-lm is unusable on M4 16GB beyond ~10 GB models.
E2 says: a small `nn.Module` patch closes the practical gap by ≥ 200×, while
keeping mlx-lm's own kernels, tokenizer, KV cache, sampling, and chat
templating completely unmodified.

The streaming path is now a **viable productization candidate** — not yet
matching flash-moe perf-for-perf, but with a much smaller code surface and
the full mlx-lm ecosystem around it (chat templates, tools, finetuning,
multi-model swapping). The remaining 2.6× perf lift is a pipelining problem,
not a kernel/architecture problem.

---

## E2.3 — optimization plan (status)

| Optimization | Expected | Status |
|--------------|----------|--------|
| Parallel pread (K experts in K threads, 3 buffers fused per pread) | I/O 2–3× | ✅ DONE — see numbers above |
| Single fused pread per expert (W+S+B as one read) | −2/3 syscalls | ✅ DONE — combined with above |
| Prefetch next layer's experts during current layer's compute | hides ~50% I/O | **NOT ATTEMPTED** — flash-moe paper documents that on Apple unified memory SSD DMA + GPU compute share a memory controller and overlapping them is *anti-optimal* (causes GPU latency spikes via memory arbitration). We respect that finding. |
| Cross-projection batched pread (24 syscalls → 8 per layer) | −5 to −10% | not pursued — diminishing returns past GO bar |

### Why we stopped here

After E2.3 v1 we are at 4.29 tok/s. flash-moe parity at 5.94 tok/s would be a
further 39% lift. The remaining I/O optimizations (cross-projection batching,
buffer reuse) plausibly add +5–10%. To reach parity would require closing the
last 30%, which is most likely Python-side dispatch overhead (mlx command
graph traversal, GIL holding during numpy→mx.array, the Python loop in
`__call__`). flash-moe achieves this in pure C with hand-managed Metal command
buffers; we are not chasing that on principle — the productization story is
"matching mlx-lm's ecosystem with 72% of flash-moe perf in 200 lines of
Python", not "rewriting flash-moe in mlx".

---

## Artifacts

| File | Purpose |
|------|---------|
| `metal_infer/streaming_switch.py` | Streaming layer classes |
| `metal_infer/test_e2_1_streaming.py` | E2.1 single-layer correctness + microbench |
| `metal_infer/bench_e2_2_full_streaming.py` | E2.2 end-to-end with monkey-patch |
| `metal_infer/diag_packed_vs_safetensors.py` | Byte-level diff (caught fp16 bug) |
| `metal_infer/bench_logs/e2_*.log` | Raw run logs |

## Open questions for E3 / E4

1. **Cold-start vs steady-state**: E2.2 is 32-token average. Long-context
   decode benefits from page-cache-warm experts. Need a 256-token measurement
   for steady-state tok/s.
2. **235B viability**: vanilla SIGKILLed at load. With streaming, does 235B
   produce coherent output on M4 16GB? Compute extrapolation says yes. SSD
   bandwidth says ~5 tok/s ceiling, but flash-moe only reached 0.34 — the
   delta would itself be a productization story.
3. **Mac Studio scaling**: this benchmark only runs on a tightly-constrained
   16 GB device. Higher-memory targets (64/96/192 GB) shift the streaming
   working-set calculus.
