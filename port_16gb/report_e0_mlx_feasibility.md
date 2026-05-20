# E0 — MLX-LM Streaming Feasibility (1 day)

**Verdict: 🟢 GO for E1–E5.** Native `mx.quantized_matmul` is **binary-compatible** with
flash-moe's existing 4-bit packed expert tiles, and matches flash-moe's hand-rolled
v3 kernel within the noise of measurement on this hardware. The streaming patch
does **not** require a custom `mx.fast.metal_kernel` — only an override of
`QuantizedSwitchLinear.__call__`.

**Hardware:** Apple M4 base (10 cores: 4P+6E), 16 GB unified memory, ~120 GB/s LPDDR5X peak.

---

## E0 row results

| 항목 | 결과 | 결정 |
|------|------|------|
| mlx-lm Qwen3 MoE 모듈 존재 | `qwen3_moe.py` (235B), `qwen3_5_moe.py` (397B), `qwen3_next.py` (80B) **모두 존재** | ✅ fork 대상 명확 |
| `mx.fast.metal_kernel` 4-bit dequant 가능 | API 확인 (jit-compiled body, auto signature). 단, **불필요** — 아래 참고 | ✅ (사용 안 함) |
| weight loader / mmap 호환 | `mx.array(numpy)` **copy**. 단, ~2.5MB tile 업로드 = 14 us @ 60 GB/s — dispatch 비용 대비 무시 가능 | ✅ |
| KV rotating cache 호환 | `RotatingKVCache` 는 K/V 만 보관, expert weight 와 독립. streaming 충돌 없음 | ✅ |

---

## Key architectural finding

mlx-lm 의 MoE 는 `SwitchGLU` 구조 — **128 experts 의 weight 가 stack 된 단일 mx.array**
를 `mx.gather_qmm` (또는 expert 별 `mx.quantized_matmul`) 로 indexing 합니다.
원래 계획서의 "weight loader 가로채기" 전략은 적용 불가:

- **수정 위치:** `mlx_lm/models/switch_layers.py`의 `QuantizedSwitchLinear.__call__`
- **구현:** routing index 받으면 K=4 expert tile 만 SSD 에서 pread → numpy →
  `mx.array` (소형 stacked tensor) → `mx.gather_qmm` 호출
- **재포장 불필요:** flash-moe 의 `packed_experts/layer_*.bin` 가 이미
  mlx 의 affine quant 포맷 (uint32 packed + bf16 scales/biases, group=64) 과
  **바이너리 호환**임을 확인함

---

## Performance ground truth (M4 base, 16GB)

타일 = layer-0 의 single expert gate_proj (`uint32[768, 256]`, 786 KB packed +
98 KB bf16 scales/biases = **884,736 bytes**).

| 패턴 | per-call | weight bandwidth | 해석 |
|------|---------|------------------|------|
| 1 expert × 1 proj × 1 token, eval-per-call | 200 us | 4.4 GB/s | dispatch overhead 지배 |
| **MoE block: K=4 × 3 proj × 1 token, single eval** | **251 us** | **42.2 GB/s** | **현실적 단위** |
| `gather_qmm` K=4, 1 proj | 221 us | 16.0 GB/s | 단일 dispatch fuse |
| qmm M=256 (compute-bound) | 457 us | — | 1.76 TFLOP/s (compute ceiling) |
| `mx.array(np[2.5MB])` upload | 14 us | 60.5 GB/s | streaming 업로드 비용 |

**Compute-only ceiling (30B-A3B, 48 layers):** 251 us × 48 = 12 ms/token →
**~83 tok/s.** Flash-moe 30B 베이스라인은 5.94 tok/s (이 머신, MEMORY 기록).
즉 mlx 내부 커널은 flash-moe 와 동급 또는 더 빠르며, 30B 의 진짜 병목은 SSD I/O
입니다 — flash-moe 결론과 일치.

---

## E2 streaming patch projection (rough)

| 모델 | 실험 K | per-tok I/O | M4 SSD 5GB/s | compute 12·K us | 예상 tok/s (serial pipeline) |
|------|--------|-------------|---------------|------------------|---------|
| 30B-A3B 4-bit | 8 active | 21 MB | 4.2 ms | 0.6 ms | ≈ 200 ms / 48L = **5–10 tok/s** |
| 235B-A22B 4-bit | 8 active | 21 MB / layer | ~960 MB / token | 4.2 ms / L · 48L | ≈ 192 ms = **~5 tok/s** ceiling |
| 397B-A17B 4-bit | 4 active | 28 MB / layer | 5.6 ms / L | 0.25 ms | ≈ 270 ms / 60L = **3–4 tok/s** |

flash-moe ground truth (이 M4 16GB):
- 30B = 5.94 tok/s
- 235B = 0.34 tok/s (메모리 압박 의심)

**E3 GO 기준 (≥ 0.7×):** 30B 에서 **≥ 4.16 tok/s** — 산술적으로 이미 ceiling 안.
235B 에서 mlx 가 flash-moe 를 능가할 가능성 (현재 0.34 → 1+ tok/s) 도 있어
실험 가치 큼.

---

## Risks for E2 (이미 알려진 것 외)

1. **`mx.array` copy semantics** — 14us/tile 은 무시 가능하지만, 매 토큰 12 회
   업로드 = 168us overhead. 측정 결과 dispatch 노이즈 안에 묻힘.
2. **Stacked weight 메모리 압박** — 30B 에서 모든 layer 의 `switch_mlp.gate_proj`
   를 stacked 로 메모리 보유 ≈ 15GB 가 그대로 mlx-lm 의 기본 동작. streaming
   이 의미 있으려면 stack 자체를 비워야 (= weight 로 라우팅 index 가 들어올 때
   on-demand 로 K experts 만 stack 으로 빌드). 패치 핵심부.
3. **Sorted index 가정 (`do_sort = indices.size >= 64`)** — decode 단일 token
   에서는 K=4/8 이라 항상 unsorted 경로. 우리 streaming 패치는 그 단일 경로만
   다루면 됨 (단순화 효과).
4. **GPU/SSD 직렬 파이프라인 (flash-moe 발견)** — mlx 에서도 동일 적용. mlx 의
   `mx.eval()` 호출 순서로 SSD pread 와 GPU compute 의 직렬화 강제 가능.

---

## 디스크 사항

현재 88 GB free. E1 측정 (235B vanilla mlx-lm 부팅 시도) 에서 119 GB 모델
다운로드 또는 기존 `qwen3_235b_src/` (123 GB) 활용 필요. 80B 모델 (45 GB)
까지 더하면 추가 정리 필요. **E1 시작 전 235B src 정리 결정 필요.**

---

## 다음 단계 (E0 → E1 transition)

1. ✅ `metal_infer/bench_e0_mlx_quantmm.py`, `bench_e0_v2.py` — 회귀 측정용 보존.
2. ▶ **E1 (Vanilla MLX-LM 베이스라인)** 즉시 진입 가능. 30B 4-bit 부팅 측정
   부터 (이미 다운로드된 src 활용).
3. ▶ E2.1 (단일 레이어 streaming prototype) — `QuantizedSwitchLinear` 서브클래스
   1 개 작성으로 시작. 별 워크트리에서 E1 과 병렬 가능.
