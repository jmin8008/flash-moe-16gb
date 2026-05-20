# Flash-MoE: Running a 397B Parameter Model on a Laptop

> **[Read the paper](paper/flash_moe.pdf)** — Full technical details, 90+ experiments, and the story of how an AI and a human built this in 24 hours.

Pure C/Metal inference engine that runs **Qwen3.5-397B-A17B** (a 397 billion parameter Mixture-of-Experts model) on a MacBook Pro with 48GB RAM at **4.4+ tokens/second** with production-quality output including tool calling.

The entire 209GB model streams from SSD through a custom Metal compute pipeline. No Python. No frameworks. Just C, Objective-C, and hand-tuned Metal shaders.

## Current Working Environment

> **Important for agents**: this repository is now active on a *different* machine than the original benchmark hardware. Read this before assuming you can reproduce paper results here.

- **Current machine**: Mac mini M4, **16GB RAM** (Mac16,10) — active development for 30B/235B ports and the swap-bench experiment.
- **Original paper benchmark**: MacBook Pro M3 Max, 48GB RAM — where the 4.36 tok/s @ 397B result was achieved. Section *Original Benchmark Hardware* below describes that environment.

**Current focus**:
- `port_16gb/` — Qwen3-30B-A3B and Qwen3-235B-A22B porting to 16GB.
- `/Users/open/workspace/swap-bench/` — Mac mini swap cliff benchmark (Ollama / MLX-LM / flash-moe × Dense / MoE × 3-40GB). See `swap-bench/DESIGN.md`.

### swap-bench 작업 프로토콜 (절대 잊지 말 것, 2026-05-07~)

> **1순위**: `swap-bench/DESIGN.md`의 전체 매트릭스를 **빠짐없이** 채운다. 메트릭 / 메소드 / 셀 어느 것도 임의로 생략하지 않는다. 생략 시 명시적으로 N/A + 사유.

**3개 메소드 트랙은 모두 진행 (어느 하나도 누락하지 않음)**:
1. **Ollama** (llama.cpp 백엔드) — 진행 중
2. **MLX-LM** — 별도 트랙, 별도 모델 다운로드 필요
3. **flash-moe** — `metal_infer/` 바이너리, `tokenizer.bin` / `vocab.bin` 생성 후 사용

**각 셀의 전체 메트릭 (DESIGN.md §6.1 기준 — 모두 채운다)**:
TTFT cold/warm, Decode tps, Resident RAM, Swap used, Memory pressure, Page-in rate, OOM ceiling, Practical ceiling, Quality ceiling, JSON parse rate, PPL, KV @ turn 5/25/50, Recommended convo tokens, Thermal throttle, Drift.

**작업 추적**:
- 추적 단일 진실 원천: `swap-bench/analysis/REPORT.md` + Claude Code TaskList
- 셀별 raw: `swap-bench/results/raw/<cell_id>/` (inference.jsonl, json_50.jsonl, kv_accumulation.jsonl, context_ceiling.jsonl, summary.json, meta.json)
- 매트릭스: `swap-bench/results/csv/matrix.csv` (`scripts/aggregate.py`로 갱신)

**절대 금지**:
- "다 됐다 / 완료다"고 보고 — `aggregate.py` 실행 후 모든 cell × metric 칸 검증 전에는 안 됨
- 한 메소드 (예: Ollama)만 채우고 다른 메소드를 기다리겠다고 미루기 — 셋업 미완이면 task로 명시
- 메트릭 일부만 측정하고 cell "완료" 표시

**Disk state caveat**: the original 397B 4-bit experts (209GB) are **not on this machine**. The directory `metal_infer/packed_experts/` currently holds **Qwen3-30B-A3B 4-bit** (≈15GB, 48 layers × 128 experts × ~6.75MB) — the directory name was reused from porting work. The 397B paper results remain valid; they were produced on the M3 Max. The 235B port files have been moved to Trash on 2026-05-06.

## Results

![Progress](progress.png)

| Configuration | tok/s | Quality | Notes |
|--------------|-------|---------|-------|
| 4-bit experts, FMA kernel | **4.36** | Excellent | Current best. Full tool calling. 209GB on disk. |
| 4-bit experts, baseline | 3.90 | Excellent | Before FMA kernel optimization. |
| 2-bit experts, trust OS | 5.74 | Good* | 120GB on disk. *Breaks JSON/tool calling. |
| 2-bit peak single token | 7.05 | Good* | Warm cache burst. *Not suitable for tool use. |

*2-bit quantization produces `\name\` instead of `"name"` in JSON output, making tool calling unreliable. 4-bit is the production configuration.

## Original Benchmark Hardware (paper results)

> Hardware described below is **not** the current machine. It is the M3 Max where the 4.36 tok/s @ 397B paper result was produced. See *Current Working Environment* above for the present machine.

- **Machine**: MacBook Pro, Apple M3 Max
- **Chip**: 16-core CPU (12P + 4E), 40-core GPU, 16-core ANE
- **Memory**: 48 GB unified (~400 GB/s bandwidth)
- **SSD**: 1TB Apple Fabric, **17.5 GB/s sequential read** (measured)
- **macOS**: 26.2 (Darwin 25.2.0)

## Architecture

The model has 60 transformer layers: 45 GatedDeltaNet (linear attention) + 15 standard full attention. Each layer has 512 experts, of which K=4 are activated per token (plus one shared expert). Hidden dimension is 4096.

### Key Techniques

1. **SSD Expert Streaming** — Expert weights (209GB at 4-bit) are read from NVMe SSD on demand via parallel `pread()` with GCD dispatch groups. Only the K=4 active experts per layer are loaded (~6.75MB each). The OS page cache manages caching — no custom cache needed ("Trust the OS" principle). Inspired by Apple's "LLM in a Flash" paper.

2. **FMA-Optimized Dequant Kernel** — The inner loop of the 4-bit dequantized matrix-vector multiply rearranges the math from `(nibble * scale + bias) * x` to `fma(nibble, scale*x, bias*x)`. Pre-computing `scale*x` and `bias*x` lets the GPU fused multiply-add unit do dequant+multiply in one instruction. 12% faster than the naive formulation.

3. **Metal Compute Shaders** — Hand-written Metal kernels for:
   - 4-bit and 2-bit dequantized matrix-vector multiply (tiled, SIMD-reduced, shared input cache, FMA-optimized)
   - Fused SwiGLU activation
   - RMS normalization (two-pass: sum-of-squares reduction + apply)
   - Batched GPU attention (Q@K^T, softmax, scores@V) for full attention layers
   - GPU RoPE (fused with Q deinterleave and K normalization)
   - MoE combine + residual + sigmoid gate (fused kernel)

4. **Deferred GPU Expert Compute** — CMD3 (expert forward pass) is submitted without waiting. The GPU executes it while the CPU prepares the next layer. The combine + residual + norm are also on GPU, feeding directly into the next layer's attention projections.

5. **Accelerate BLAS for Linear Attention** — The GatedDeltaNet recurrence uses `cblas_sscal`, `cblas_sgemv`, and `cblas_sger` for the 64-head × 128×128 state matrix update. 64% faster than scalar code.

6. **Trust the OS** — No custom expert cache. The OS page cache (~35GB) manages expert data caching via standard LRU. Every custom caching approach we tested (Metal LRU, malloc cache, LZ4 compressed cache) was slower due to GPU memory pressure or overhead. The page cache achieves ~71% hit rate naturally.

### Pipeline Per Layer (4.28ms average at 4-bit)

```
CMD3(prev) → CMD1: attention projections + delta-net  [1.22ms GPU]
           → CPU: flush results                       [0.01ms CPU]
           → CMD2: o_proj + norm + routing + shared    [0.55ms GPU]
           → CPU: softmax + topK routing               [0.003ms]
           → I/O: parallel pread K=4 experts           [2.41ms SSD]
           → CMD3: expert forward + combine + norm     [0.04ms encode, DEFERRED]
```

### Unified Memory Constraint

On Apple Silicon, SSD DMA and GPU compute share the same memory controller and cannot be profitably overlapped. The GPU's dequant kernels are bandwidth-saturated at ~418 GiB/s. Even small background SSD DMA causes disproportionate GPU latency spikes through memory controller arbitration. The serial pipeline (GPU → SSD → GPU) is hardware-optimal.

## Quick Start

```bash
cd metal_infer
make
# 4-bit inference (needs packed_experts/ directory)
./infer --prompt "Explain quantum computing" --tokens 100

# 2-bit inference (faster but breaks tool calling)
./infer --prompt "Explain quantum computing" --tokens 100 --2bit

# Interactive chat with tool calling
./chat

# Per-layer timing breakdown
./infer --prompt "Hello" --tokens 20 --timing
```

## Project Structure

```
metal_infer/
  infer.m              # Complete inference engine (~7000 lines)
  shaders.metal        # Metal compute kernels (~1200 lines)
  chat.m               # Interactive chat TUI with tool calling
  tokenizer.h          # C BPE tokenizer (single-header, 449 lines)
  main.m               # MoE-only benchmark
  Makefile             # Build system
  extract_weights.py   # 397B: non-expert weights → model_weights.bin
  repack_experts_2bit.py  # 397B: 4-bit packed → 2-bit requantization
  train_predictor.py   # Expert routing prediction analysis
  model_weights.bin    # Non-expert weights (5.5GB, mmap'd)
  model_weights.json   # Tensor manifest
  vocab.bin            # Vocabulary for token decoding
  tokenizer.bin        # Pre-exported BPE tokenizer data

  # 30B port (Qwen3-30B-A3B-Thinking, MLX 4-bit source)
  download_30b.py             # HF snapshot_download → qwen3_30b_src/
  extract_weights_30b.py      # non-expert weights → model_weights.bin
  repack_experts_30b.py       # MLX switch_mlp → packed_experts/layer_XX.bin (4-bit)
  repack_experts_30b_2bit.py  # 4-bit packed → 2-bit (RMSE 0.008-0.011, f16 scales)

  # 235B port (Qwen3-235B-A22B-Instruct, MLX 4-bit source)
  download_235b.py             # HF snapshot_download → qwen3_235b_src/
  extract_weights_235b.py      # non-expert weights → model_weights_235b.bin
  repack_experts_235b.py       # safetensors → packed_experts_235b/ (4-bit, cross-shard)
  repack_experts_235b_2bit.py  # safetensors → 2-bit direct (bf16 scales)

repack_experts.py      # 397B: 4-bit expert packing from safetensors
progress.py            # Results visualization (Q2/Q4 tracks)
results.tsv            # Experiment log (58 experiments)
port_16gb/             # 16GB M4 port docs: phase reports + handoff
```

## What We Tried (and What Worked)

### Kept
| Approach | Result | Impact |
|----------|--------|--------|
| FMA dequant kernel | GPU compute -12% | **+12% tok/s** |
| Trust OS page cache | Deleted Metal LRU → +38% | **Foundational** |
| GPU combine+norm in CMD3 | Eliminates CPU round-trip | **Pipeline** |
| BLAS delta-net (Accelerate) | cpu_attn 0.78→0.28ms | **+64% attn** |
| F_NOCACHE for 2-bit | +3% from avoiding page thrash | **2-bit only** |
| GPU fused attention (RoPE) | +2% for full-attn layers | **Small** |
| C BPE tokenizer | 180ms vs 3500ms startup | **20x startup** |
| Deferred CMD3 execution | GPU/CPU overlap | **Pipeline** |

### Discarded (58 experiments, highlights)
| Approach | Result | Why |
|----------|--------|-----|
| LZ4 expert compression | -13% | Decompress overhead > warm cache savings |
| F_RDADVISE prefetch | net 0% | Unified memory: SSD DMA slows GPU -73% |
| Temporal expert prediction | -18% | 25% hit rate, SSD bandwidth waste |
| MLP routing predictor | 31% accuracy | Worse than temporal baseline |
| GPU LUT dequant kernel | -2% | Indirect register access serializes |
| GPU private buffer compression | -20% pipeline | Blit cost 4×7MB > matvec savings |
| Spin-poll GPU wait | -23% | CPU thermal competes with GPU |
| Expert file clustering | 0% | NVMe ignores scatter at 7MB granularity |
| dispatch_io | -70% | dispatch_data management overhead |
| mmap expert files | -5x | Per-page fault overhead on cold data |
| Speculative early routing | -38% | Cache pollution + overhead |
| MTP speculative decoding | break-even | MoE I/O scales per-token (unlike dense) |

## Safety

This is a primary development machine. The engine explicitly controls memory:
- Non-expert weights: 5.5GB (mmap'd, read-only)
- Metal scratch buffers: ~200MB
- Total: ~6GB, leaving 42GB for OS + page cache
- No OOM risk. Expert data streams from SSD on demand.
- No custom caches. Trust the OS.
