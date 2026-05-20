# E1 — Vanilla mlx-lm Baseline on M4 16GB

**One-line takeaway:** vanilla mlx-lm is functionally broken on this hardware
beyond ~10 GB models — 30B 4-bit runs at 0.011 tok/s (540× slower than flash-moe),
235B 4-bit gets SIGKILLed by the OS inside 68 s of `load()`. The streaming patch
target must be *both* throughput **and** the ability to run at all.

**Hardware:** Apple M4 base, 10 cores, 16 GB unified, ~120 GB/s LPDDR5X.

---

## Results

| Model | Disk | Status | Load | TTFT | Decode | RSS peak | Swap Δ | tok/s vs flash-moe |
|-------|------|--------|------|------|--------|----------|--------|--------------------|
| Qwen3-30B-A3B 4-bit (mlx-quantized) | 15 GB | coherent text but unusable | 9.3 s | **159.6 s** | 32 toks in 2999 s | 4.1 GB | **+7.3 GB** | 0.011 / 5.94 = **1/540** |
| Qwen3-235B-A22B 4-bit | 119 GB | **OS-killed during load** | killed @ 68 s | — | — | 4.95 GB resident, 51.6 GB committed | thrashing | flash-moe = 0.34, mlx = N/A |
| Qwen3-Next-80B-A3B 4-bit | not downloaded | skipped | | | | | | |

Coherence sample (30B):
> "Okay, the user is asking for a one-paragraph explanation of a Mixture-of-Experts (MoE) model. Let me…"

so the *output* is correct — the engine just can't produce it at any usable rate.

---

## Why it breaks (interpretation)

mlx-lm loads models via mmap — `load()` returns in 9 s for 30B and ~minutes
for 235B because no actual weight bytes are paged in yet. Resident memory at
load is **830 MB** for 30B — almost nothing.

The breakdown happens on **first forward pass.** mlx evaluates the full
expert stack via `mx.gather_qmm`, which on M4 means each layer's
`switch_mlp.{gate,up,down}_proj.weight` (∼330 MB stacked tensor each) is
touched. Across 48 layers × 3 projections ≈ 47 GB of expert weight per token,
all of which must be live in 16 GB RAM. The OS thrashes hard:

- 30B: TTFT spent **159 seconds** purely on page faults; per-token cost climbs
  to 94 s as the page cache fights itself.
- 235B: never even completes the load step. Peak committed memory hits 51.6 GB
  before macOS sends `SIGKILL`.

The expert stack layout is the killer. Even though only K=8 of 128 experts are
active per token, mlx-lm holds all 128 on GPU, accessed via `gather_qmm` —
so the page-cache eviction pattern is essentially random across the full
stack. Every token re-faults whatever was evicted.

---

## What this proves for E2

flash-moe's "trust the OS, but only put K experts in front of the GPU"
strategy is the load-bearing trick. Vanilla mlx-lm fails on M4 16GB *not*
because of slow kernels (we measured those at near-bandwidth in E0) but
because of the **stacked weight layout** — the GPU side asks for too much
memory at once. The streaming patch's job is to reduce that ask to K experts
× per-layer = ~22 MB at any time.

Concretely, the streaming `QuantizedSwitchLinear` will:
1. Hold no `weight`/`scales`/`biases` mx.array at construction. Just a
   record of where on disk each expert lives.
2. On `__call__(x, indices)`: pread the K experts named by `indices`,
   stack them into a small mx.array (K × out × in/8), call `mx.gather_qmm`
   over only those K rows, drop the temporary array.
3. Trust the OS page cache for repeat-expert hits, identical to flash-moe.

E0's measurement (mlx native quantized_matmul ≈ flash-moe v3 within noise)
plus E1's measurement (vanilla mlx-lm collapses without streaming) together
mean E2's only real engineering risk is: does mlx's command-graph executor
keep up under per-token disk I/O without serialization stalls. flash-moe
already characterized this as serial-pipeline-required; we just need to
reproduce it through `mx.eval()` placement.

---

## E3 success bar (carried forward)

- 30B 4-bit on M4 16GB: streaming mlx must beat flash-moe's 5.94 tok/s × 0.7 = **≥ 4.16 tok/s**, with vanilla mlx-lm's 0.011 tok/s as the "problem we're solving".
- 235B 4-bit on M4 16GB: must produce ANY coherent output (vanilla = killed; flash-moe = 0.34 tok/s).

---

## Artifacts

- `metal_infer/bench_e1_vanilla_mlx.py` — full TTFT + decode + RSS bench harness
- `metal_infer/bench_e1_loadonly.py` — load-only probe for OOM characterization
- `metal_infer/bench_logs/e1_vanilla_30b.log` — raw run log

## Disk plan

Currently 86 GB free. 235B src (123 GB) is the only large existing asset that
would let us re-run a 235B test. Recommend keeping it for now (E2 streaming
test target). If E2.1 prototype works on 30B, only then revisit cleanup.
