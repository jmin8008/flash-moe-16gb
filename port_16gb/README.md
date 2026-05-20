# port_16gb/ — 16GB M4 SSD-스트리밍 포트 사이드 프로젝트

> 메인 flash-moe (397B / M3 Max 48GB) 와 **별개**로 진행 중인 사이드 트랙.
> "원 논문의 SSD 스트리밍 클레임을 더 작은 머신(16GB M4)에서 다른 모델(30B/235B/80B)에 재현할 수 있는가" 를 측정하는 작업.
> 메인 브랜치(`main`)에는 **아무것도 머지되지 않음**. 모든 코드 변경은 `.claude/worktrees/` 안의 워크트리에서만.

## 한눈에 보는 현재 상태

| 트랙 | 단계 | 상태 |
|---|---|---|
| **A**: 네이티브 C/Metal 포트 (flash-moe 엔진 백포트) | Phase 0 (30B/235B 4-bit 매트릭스) | ✅ 완료 |
| | Phase 1 (30B/235B 2-bit 백포트) | ✅ 완료 |
| | Phase 1.5 (MLX-LM/Ollama 비교 측정) | ⏸ **다음 액션** |
| | Phase 2 (Qwen3-Next-80B 포트) | ⏸ |
| | Phase 2.5 (80B MLX/Ollama) | ⏸ |
| | Phase 3 (통합 보고서) | ⏸ |
| **B**: MLX-LM streaming patch (대안 접근) | E0–E3 | ✅ 완료, 산출물 `streaming_switch.py` |

전반적인 마스터 플랜과 디스크/일정 잠금은 [TODO_benchmark.md](TODO_benchmark.md), 다음 세션 진입 가이드는 [HANDOFF_NEXT_SESSION.md](HANDOFF_NEXT_SESSION.md), 시간순 작업 일지는 [changelog.md](changelog.md) 참고.

---

## 두 개의 병렬 트랙 — 무엇이 다른가

### 트랙 A: 네이티브 C/Metal 포트 (flash-moe 엔진 백포트)

flash-moe 메인의 397B용 `infer.m` (~7000줄) 을 30B / 235B 모델에 맞춰 백포트. 4-bit 베이스라인 + 2-bit 변주. **원본 엔진의 모든 최적화(FMA 커널, deferred CMD3, BLAS delta-net 등) 그대로 가져감.**

- 30B 워크트리: `agent-aa5eb33d10c995d5d` (4-bit/2-bit 양 모드 동작)
- 235B 워크트리: `agent-235b-port` (2-bit 백포트, 4-bit packed는 디스크 셔플로 삭제됨 — 재실험 시 src에서 7분 repack)
- **결과**: 30B 4-bit 7.41 → 1.82 tok/s (16K context), 235B 4-bit 0.34 → 0.29 tok/s (4K). 235B 2-bit는 +51-62% (I/O 절반).

### 트랙 B: MLX-LM streaming patch (E0–E3)

vanilla `mlx-lm` 의 `QuantizedSwitchLinear` 를 ~330줄 Python 패치로 갈아끼워 expert를 SSD에서 streaming. 하드코딩된 C/Metal 엔진을 다시 짤 필요 없이 mlx 생태계(체팅 템플릿, KV 캐시 등) 그대로 활용.

- **결과**: vanilla mlx-lm은 30B 4-bit에서 0.011 tok/s (540× 느림, +7.3GB swap thrashing). 패치 적용 후 4.29 tok/s, 5.0GB peak. 235B 4-bit는 vanilla = OS-killed → 패치 = 0.13 tok/s coherent.
- 산출 코드: `metal_infer/streaming_switch.py`
- E3 결정: ✅ GO for productization

두 트랙은 **같은 packed_experts 4-bit 데이터를 공유**해서 측정 비교 가능 (E0에서 호환성 확인됨).

---

## 디렉토리 안의 파일 — 각 문서 한 줄 설명

읽기 순서대로 정렬:

### 진입점 / 계획

| 파일 | 무엇 |
|---|---|
| **[TODO_benchmark.md](TODO_benchmark.md)** | 마스터 플랜. Phase 0–3 매트릭스 + 디스크 일정 + 결정 잠금 사항. **새 세션 시 가장 먼저 읽기**. |
| **[HANDOFF_NEXT_SESSION.md](HANDOFF_NEXT_SESSION.md)** | 다음 세션 진입 프롬프트. 어디서 멈췄고, 무엇부터 시작하면 되는지. |
| [changelog.md](changelog.md) | 시간순 작업 일지 (2026-04-22 ~ 04-26). 무엇을 시도했고 왜 그랬는지 의사결정 트레이스. |
| [troubleshoot.md](troubleshoot.md) | Claude가 만든 실수/버그 + 원인 + 교훈. cross-shard repack 버그, infer.m 전면재작성으로 최적화 증발 사고 등. |

### 트랙 A 보고서 (네이티브 포트)

| 파일 | 무엇 |
|---|---|
| [report_30b_port_eval.md](report_30b_port_eval.md) | 30B 포팅 평가. agent-A(clean rewrite + 최적화 재이식) vs agent-B(main 분기 수술) 비교. |
| [report_235b_port_eval.md](report_235b_port_eval.md) | 235B 포팅 평가. **7.5× 오버서브스크립션**에서 streaming 가설 검증. 0.341 tok/s coherent, RSS 158MB. |
| [report_phase0_flashmoe_4bit.md](report_phase0_flashmoe_4bit.md) | Phase 0 — 30B/235B 4-bit context 스윕 매트릭스. MAX_SEQ_LEN trade-off 발견. |
| [report_phase1_flashmoe_quant.md](report_phase1_flashmoe_quant.md) | Phase 1 — 30B/235B 2-bit 백포트 + 측정. **30B는 GPU/KV 바운드, 235B는 SSD 바운드**의 정량 분리. |

### 트랙 B 보고서 (MLX-LM 패치, E0–E3)

| 파일 | 무엇 |
|---|---|
| [report_e0_mlx_feasibility.md](report_e0_mlx_feasibility.md) | E0 — `mx.quantized_matmul` 이 flash-moe 4-bit 패키지와 binary-compatible 인지 확인. ✅ GO. |
| [report_e1_vanilla_baseline.md](report_e1_vanilla_baseline.md) | E1 — vanilla mlx-lm 베이스라인. 30B 0.011 tok/s, 235B = OS kill. |
| [report_e2_streaming_prototype.md](report_e2_streaming_prototype.md) | E2 — `StreamedQuantizedSwitchLinear` 프로토타입. 4.29 tok/s, 5.0GB peak. |
| [report_e3_final_productization.md](report_e3_final_productization.md) | E3 — 산출 결정 매트릭스. 30B 4.29/235B 0.13 tok/s. ✅ GO for productization. |

---

## 코드는 어디 있나 (이 폴더에 없음)

bench/패커 스크립트는 path-anchored (`Path(__file__).resolve().parent` 로 `packed_experts/` 등 데이터 디렉토리를 찾음) 라서 **`metal_infer/` 안에 그대로 둠**. 옮기면 경로 깨짐.

### `metal_infer/` 안의 untracked 코드 (이 사이드 프로젝트 전용)

**측정 러너**
- `bench_runner.py` — flash-moe `infer` 바이너리 wrapper. context 스윕 + JSON 누적. Phase 0/1 raw 데이터 생성기.
- `bench_logs/` — 측정 결과 JSON 보존소 (Phase 0/1 raw, e1-e3 raw 모두). 재측정 비용 회피.

**트랙 A: 30B 포트**
- `download_30b.py` — HF 에서 Qwen3-30B-A3B-Thinking MLX 4-bit 받기.
- `extract_weights_30b.py` — non-expert 가중치 → `model_weights.bin` (mmap 용).
- `repack_experts_30b.py` — safetensors → flash-moe 포맷 (4-bit packed, group_size=64, f16 scales).
- `repack_experts_30b_2bit.py` — 4-bit packed → 2-bit packed 재양자화 (RMSE 0.008-0.011).

**트랙 A: 235B 포트**
- `download_235b.py` — HF 에서 Qwen3-235B-A22B-Instruct-2507 받기.
- `extract_weights_235b.py` — non-expert 가중치 추출. 산출 `model_weights_235b.bin/json`.
- `repack_experts_235b.py` — 4-bit packed (cross-shard 핸들링 포함; troubleshoot.md 참고).
- `repack_experts_235b_2bit.py` — bf16 scales 처리 포함한 2-bit 재양자화 (직접 dequant 후 재양자화).

**트랙 B: MLX-LM streaming patch (E0–E3 실험 코드)**
- `bench_e0_v2.py`, `bench_e0_mlx_quantmm.py` — E0 binary-compat / dispatch overhead 측정.
- `bench_e1_loadonly.py`, `bench_e1_vanilla_mlx.py` — E1 vanilla mlx-lm load-only / 풀 추론 베이스라인.
- `bench_e2_2_full_streaming.py`, `bench_e2_5_mmap_streaming.py`, `test_e2_1_streaming.py` — E2 프로토타입 변주.
- `bench_e3_safetensors_streaming.py` — E3 safetensors 직접 streaming 변주.
- `streaming_switch.py` — **E2/E3 산출물.** `StreamedQuantizedSwitchLinear` + `StreamedSwitchGLU` 클래스 구현.
- `diag_packed_vs_safetensors.py` — packed_experts 와 safetensors 의 binary 동치성 확인 도구.

---

## 데이터 / 큰 파일 위치 (gitignore, 옮길 일 없음)

`metal_infer/` 안에 큰 untracked 데이터:

| 디렉토리/파일 | 크기 | 용도 |
|---|---:|---|
| `qwen3_30b_src/` | ~16 GB | HF 다운로드 (30B safetensors). `extract_weights_30b.py` / `repack_experts_30b.py` 입력. |
| `qwen3_235b_src/` | ~123 GB | HF 다운로드 (235B safetensors). |
| `packed_experts/` | ~15 GB | 30B 4-bit packed (`bench_runner.py`/`infer --30b` 입력). |
| `packed_experts_30b_2bit/` | ~9 GB | 30B 2-bit packed. |
| `packed_experts_235b_2bit/` | ~66 GB | 235B 2-bit packed. (235B 4-bit packed는 디스크 셔플로 **삭제됨**) |
| `model_weights_235b.bin` / `.json` | ~3 GB | 235B non-expert 가중치 (mmap). |

현재 디스크 잔여: **~86 GB free**. Phase 2(80B 포트)는 235B 일괄 정리 후 진행하기로 잠금 (TODO_benchmark.md 디스크 플랜 참고).

---

## 워크트리

`.claude/worktrees/` 아래에 분기:

| 워크트리 | 베이스 | 무엇 |
|---|---|---|
| `agent-aa5eb33d10c995d5d` | main | **30B 메인 포트** (Phase 0 caps + Phase 1 2-bit 백포트). 4-bit/2-bit 양 모드. |
| `agent-235b-port` | main | **235B 포트** (2-bit 백포트만 적용). |
| `agent-ad44c3f2` | — | 30B clean rewrite (1127줄). report_30b_port_eval 의 agent-A 베이스. |
| `agent-a667ff0ae18f9e37c` | — | (정확한 용도 미확인 — 필요 시 worktree dir 점검) |

---

## 다음 액션 (HANDOFF 요약)

가장 빠른 진입점:

```text
1. 이 디렉토리의 TODO_benchmark.md + HANDOFF_NEXT_SESSION.md 읽기
2. Phase 1.5 시작 — /Users/open/workspace/bench-mlx-vs-ollama/ 신규 디렉토리 만들고
   MLX-LM/Ollama 러너부터 작성. 30B 측정 → 보고서 → 235B 측정 → 보고서.
3. 끝나면 Phase 2 (235B 정리 + Qwen3-Next-80B-A3B 포트) 진입.
```

세부 디스크/명령은 [HANDOFF_NEXT_SESSION.md](HANDOFF_NEXT_SESSION.md) 참고.

---

## 메인 flash-moe 와의 관계

| 측면 | 메인 (`main` 브랜치) | 이 사이드 프로젝트 |
|---|---|---|
| 머신 | M3 Max 48GB | M4 base 16GB |
| 모델 | Qwen3.5-397B-A17B | Qwen3-30B-A3B / 235B-A22B / (예정) Next-80B-A3B |
| 결과 | 4.36 tok/s @ 4-bit (페이퍼 본문) | 30B 7.41/235B 0.34 tok/s @ 4-bit |
| 코드 위치 | `metal_infer/infer.m` 등 (tracked) | 워크트리 + `metal_infer/*_30b.py` `*_235b.py` (untracked) |
| 보고서 | `paper/flash_moe.pdf` (확정) | 이 디렉토리 (작성 중) |
| 배포 | 공개 가능 | 내부 측정 단계 |

**메인 코드 수정 금지** 가 이번 사이드 프로젝트의 잠금 규칙.
