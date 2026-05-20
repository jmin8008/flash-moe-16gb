# Next-Session Handoff Prompt

**Copy-paste the section below into the next Claude Code session as your opening message.**

---

## Context

이전 세션에서 flash-moe 16GB SSD MoE 통합 벤치마크의 Phase 0 (4-bit) + Phase 1의 일부 (30B/235B 2-bit) 까지 완료했다. 진행 계획은 `TODO_benchmark.md`에 잠금되어 있고 단계별 보고서 1건이 작성됐다 (`report_phase0_flashmoe_4bit.md`).

세션 진행 이력은 `changelog.md` 의 **2026-04-25 ~ 2026-04-26** 섹션에 상세 기록되어 있으니 먼저 읽어볼 것.

## 현재 상태 요약

**완료된 측정 (raw: `metal_infer/bench_logs/`)**:
- 30B 4-bit warm: 5/683/2694/5373/16254 토큰 컨텍스트 → 7.41 → 1.82 tok/s
- 30B 2-bit warm: 5/1032/4074/16254 → 9.99 → 2.24 tok/s
- 235B 4-bit warm: 5/1032/4074 → 0.340 → 0.291 tok/s
- 235B 2-bit warm: 5/1032/4074 → 0.551 → 0.438 tok/s

**워크트리 상태**:
- `agent-aa5eb33d10c995d5d` (30B): Phase 0 caps 3건 패치 + 2-bit 백포트. `--2bit` 옵트인. 4-bit/2-bit 모두 동작.
- `agent-235b-port` (235B): 2-bit 백포트. **4-bit packed 삭제됨** (235B 4-bit 재실험 필요시 src에서 7분 재repack).

**디스크 (현재 90 GB free)**:
- 30B src 16, 30B 4-bit packed 15, 30B 2-bit packed 9
- 235B src 123, 235B 2-bit packed 66 (235B 4-bit packed는 없음)

## 다음 액션 (우선순위 순)

### Action 1 — Phase 1 보고서 마무리 (권장 시작점, ~30분)
```
파일: report_phase1_flashmoe_quant.md (신규 작성)
내용:
- 30B 4-bit vs 2-bit 비교표 (이미 위 raw JSON에 데이터 있음)
- 235B 4-bit vs 2-bit 비교표 (동일)
- I/O 절반 효과 정량화 (235B에서 +50-62%)
- 양자화 trade-off (속도 vs 출력 품질)
참고: report_phase0_flashmoe_4bit.md 의 형식 준수
```

### Action 2 — Phase 1.5 시작: MLX-LM/Ollama 30B/235B 측정 (~1일)
```
위치: /Users/open/workspace/bench-mlx-vs-ollama/ (신규 디렉토리)
구성:
- uv 프로젝트 init
- 표준 프롬프트 셋 (4K/8K/16K/32K, 멀티턴 5턴)
- runner_mlx.py (mlx_lm.generate API + RSS 샘플링)
- runner_ollama.py (ollama API + RSS 샘플링)
대상 모델:
- 30B: MLX는 기존 metal_infer/qwen3_30b_src/ 직접 재사용. Ollama는 GGUF Q4_K_M 신규 다운로드 (~18 GB).
- 235B: MLX는 metal_infer/qwen3_235b_src/ 재사용 (16GB에서 OOM 예상 — 그게 결과).
       Ollama 235B GGUF는 ~135 GB → 디스크 검토 필요 (235B src 보존하면 안 들어감 — 정책 결정 필요).
보고서: bench-mlx-vs-ollama/report_phase15_mlx_ollama_30_235.md
```

### Action 3 — Phase 2: 235B 정리 + Qwen3-Next-80B-A3B 포트 (~2일)
```
선행 정리:
- 235B src 삭제 (-123 GB)
- 235B 2-bit packed 삭제 (-66 GB)
- 결과: 디스크 +189 GB → ~280 GB free → 80B 작업 충분

80B 포트 작업:
- HF mlx-community/Qwen3-Next-80B-A3B 4-bit 다운로드 (~45 GB)
- 아키처 조사: hybrid attention (GatedDeltaNet 사용 여부 확인 필수). 
  → 만약 GatedDeltaNet 사용한다면 397B 메인 엔진의 GatedDeltaNet 코드 재활용 가능
  → full-attention만이면 30B 코드 패턴 재사용
- extract_weights_80b.py + repack_experts_80b.py 신규 작성
- 새 워크트리 (agent-80b-port) 생성, 베이스는 30B agent-A로
- 4-bit 정확성 smoke + 매트릭스 측정
- (선택) 2-bit 변주 (30B/235B 패턴 재사용)
보고서: report_phase2_flashmoe_80b.md
```

### Action 4/5 — Phase 2.5/3 (위 끝나고 나서)
- Phase 2.5: MLX-LM + Ollama로 80B 측정
- Phase 3: 통합 최종 보고서 (4차원 매트릭스 + 그래프)

## 옵션: 30B 8-bit (시간 허용 시)

이번 세션에서 스킵. 30B 2-bit 패턴 재활용해서 추가 가능.
- 신규 작업: dequant_matvec_8bit_expert 커널 (현재는 router용 8-bit만 있음)
- 4-bit → 8-bit 재양자화 알고리즘 (S8 = (max-min)/255, B8 = min)
- 신규 repack_experts_30b_8bit.py
- packed_experts_30b_8bit/ ~30 GB (디스크 충분)
- 추정: 4-6시간 작업

## 진행 원칙 (이번 세션 합의 사항)

- Phase 순차 진행 (동시 X — SSD/페이지 캐시 간섭)
- 모든 측정 콜드/웜 분리 (`sudo purge` 필요)
- flash-moe 메인 브랜치 수정 금지. 워크트리에서만
- 측정 raw JSON 모두 보존 — 재측정 비용 회피
- 각 Phase 끝나면 중간 보고서, 마지막에 통합 보고서

## 즉시 명령으로 시작하려면

**가장 빠른 진입점**:
```
TODO_benchmark.md 와 changelog.md 마지막 섹션 (2026-04-25~26) 읽고,
report_phase1_flashmoe_quant.md 부터 작성해줘.
metal_infer/bench_logs/{30b_4bit_warm,30b_2bit_warm,235b_4bit_warm,235b_2bit_warm}.json 4건이 입력 데이터.
```

또는 보고서 건너뛰고 바로:
```
Phase 1.5 시작 — bench-mlx-vs-ollama/ 디렉토리 만들고 MLX-LM 러너부터 작성.
30B는 metal_infer/qwen3_30b_src/ 직접 사용 가능.
```
