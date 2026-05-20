# 벤치마크 TODO — 16GB SSD MoE & MLX-LM vs Ollama (통합)

작성일: 2026-04-25 (구조 변경: Track 1을 Phase 1.5/2.5로 끼워넣음)
대상 머신: M4 Mac Mini 16GB (주력) / M3 Max 48GB (보조)

확정 사항 (2026-04-25):
- **Track 1 + Track 2 인터리빙**: 동일 모델 셋을 세 엔진(flash-moe SSD / MLX-LM / Ollama)으로 비교
- 모델 사이즈 스펙트럼: Qwen3-30B-A3B + Qwen3-Next-80B-A3B(신규 포트) + Qwen3-235B-A22B
- 양자화 변주: 4-bit 기준, 30B는 2/4/8-bit, 235B는 2/4-bit, 80B는 4-bit (시간 허용 시 변주)

---

## 모델 × 엔진 × 양자화 매트릭스 (확정)

| 모델 | flash-moe (SSD 스트리밍) | MLX-LM | Ollama (GGUF) |
|---|---|---|---|
| Qwen3-30B-A3B | 2/4/8-bit | 4-bit (MLX 표준) | Q4_K_M (GGUF 표준) |
| Qwen3-Next-80B-A3B | 4-bit (포트 후) | 4-bit | Q4_K_M (있다면) |
| Qwen3-235B-A22B | 2/4-bit | 4-bit (대부분 OOM 예상) | Q4_K_M (대부분 OOM 예상) |

**핵심 비교 포인트**: 16GB 환경에서 80B/235B는 MLX-LM/Ollama로 OOM/swap 예상. flash-moe SSD 스트리밍의 차별점이 곧 결과.

### 측정 항목 (각 셀당)
- TTFT: 4-token / 1K / 4K / 16K 프롬프트
- decode tok/s: warmup 20 → measure 100
- RSS peak, page faults, swap usage
- coherence (5턴 멀티턴 안정성)
- context 한도 (KV 캐시 압박, OOM/crash 지점)

### 결정 (잠금)
- ✅ "최대 모델" = 235B (외장 SSD 미도입, 235B 8-bit 포기)
- ✅ context 스윕: 4K / 8K / 16K / 32K (32K 거부 케이스도 측정값으로 기록)
- ✅ 안정성 = (a) OOM/crash + (b) 5턴 멀티턴 일관성 + (c) coherence 점수
- ✅ 양자화 통일: flash-moe = 자체 4-bit, MLX-LM = MLX 4-bit, Ollama = Q4_K_M (4-bit equivalent)

---

## Phase 진행 순서 (인터리빙 구조)

### Phase 0: flash-moe 30B/235B 4-bit 매트릭스 마무리

코드 신규 0. 워크트리에서 측정만.

- [ ] 측정 러너 스크립트 작성 (`metal_infer/bench_runner.py`): 콜드(`sudo purge`) → warmup 20 → measure 100, JSON 결과 저장
- [ ] 30B agent-A: TTFT 4종 × decode tok/s × 메모리 시계열
- [ ] 235B agent-235b-port: 동일 매트릭스. 32K는 시도 후 OOM 기록
- [ ] 멀티턴 5턴 × 양 모델
- [ ] **중간 보고서 1**: `report_phase0_flashmoe_4bit.md`

### Phase 1: flash-moe 양자화 변주 (30B 2/8-bit, 235B 2-bit)

- [ ] `repack_experts_30b_2bit.py` 작성 (397B 2-bit 패커 백포트)
- [ ] `repack_experts_30b_8bit.py` 작성
- [ ] 30B 셰이더에 2-bit/8-bit 커널 추가 (layout 검증)
- [ ] 30B 2-bit / 8-bit 매트릭스 측정
- [ ] `repack_experts_235b_2bit.py` (bf16 scales 처리 포함)
- [ ] 235B 2-bit 매트릭스 측정 (8-bit 디스크 불가 — N/A)
- [ ] **중간 보고서 2**: `report_phase1_flashmoe_quant.md`

### Phase 1.5: MLX-LM + Ollama (30B/235B) — Track 1 1차

위치: `/Users/open/workspace/bench-mlx-vs-ollama/` 신규 디렉토리.

- [ ] 디렉토리 + uv 프로젝트 init
- [ ] 표준 프롬프트 셋 정의 (4-tok / 1K / 4K / 16K, 멀티턴 5턴)
- [ ] 측정 러너: `runner_mlx.py` (mlx_lm.generate API), `runner_ollama.py` (ollama API + RSS 샘플링)
- [ ] **MLX-LM**: 30B 4-bit (재활용: `metal_infer/qwen3_30b_src/` 그대로) + 235B 4-bit (`qwen3_235b_src/`)
- [ ] **Ollama**: 30B GGUF 다운로드(~18GB) + 측정. 235B GGUF는 디스크 사정에 따라 (~135GB 필요 → Phase 1 종료 후 235B 4-bit packed 삭제 후 받기)
- [ ] **중간 보고서 3**: `report_phase15_mlx_ollama_30_235.md` — flash-moe vs MLX-LM vs Ollama 동일 모델 비교

### Phase 2: 235B 일괄 삭제 → Qwen3-Next-80B-A3B 포트

- [ ] 235B src 삭제(-123GB) + 235B 4-bit packed 삭제(-119GB) + 235B 2-bit packed 삭제(-60GB) + 235B GGUF 삭제 → 디스크 대량 확보
- [ ] Qwen3-Next 아키처 조사 (hybrid attention, GatedDeltaNet 사용 여부, 레이어 split, expert 수)
- [ ] 397B 메인 엔진의 GatedDeltaNet 코드 재활용 가능 여부 판단
- [ ] `extract_weights_80b.py` + `repack_experts_80b.py`
- [ ] 포트 워크트리 (`agent-80b-port`)
- [ ] 4-bit 정확성 검증 (sanity prompt coherence)
- [ ] 4-bit 매트릭스 측정
- [ ] (시간 허용 시) 2-bit/8-bit 변주
- [ ] **중간 보고서 4**: `report_phase2_flashmoe_80b.md`

### Phase 2.5: MLX-LM + Ollama (80B) — Track 1 2차

- [ ] MLX-LM 80B 4-bit 측정 (위 src 재활용)
- [ ] Ollama 80B GGUF (있으면, 없으면 manual import)
- [ ] **중간 보고서 5**: `report_phase25_mlx_ollama_80.md`

### Phase 3: 통합 최종 보고서

- [ ] `report_final_integrated.md`
- [ ] 모델 × 엔진 × 양자화 × context 4차원 매트릭스 종합표
- [ ] 시계열 메모리 그래프 PNG (matplotlib)
- [ ] SSD 스트리밍 클레임 vs 일반 엔진 비교 곡선
- [ ] 결론: 16GB 환경에서 oversubscription 한계 어디서 깨지는가

---

## 디스크 플랜 (현재 44GB 잔여)

원칙: **Phase 0 → 1 → 1.5(GGUF 추가) → 2(235B 일괄 삭제) → 2.5 → 3**.

| Phase | 동작 | 잔여 디스크 |
|---|---|---|
| 시작 | 273GB 사용 (235B src 123 + packed 119 + 30B src 16 + packed 15) | 44GB |
| Phase 0 끝 | 측정만, 변화 없음 | 44GB |
| Phase 1 (30B 8-bit) | 30B 4-bit packed 삭제(-15) + 8-bit packed(+30) | 29GB |
| Phase 1 (30B 2-bit) | 30B 8-bit packed 삭제(-30) + 2-bit packed(+8) | 51GB |
| Phase 1 (30B 4-bit 복원) | 4-bit repack(+15) | 36GB |
| Phase 1 (235B 2-bit) | 235B 4-bit packed 삭제(-119) + 2-bit packed(+60) → 235B 4-bit 복원 후 진행 | 95GB |
| Phase 1.5 (Ollama 30B GGUF) | +18GB | 77GB |
| Phase 1.5 (Ollama 235B GGUF) | 235B 4-bit/2-bit packed 임시 삭제 후 +135GB | tight |
| Phase 2 시작 | 235B 전체 삭제(src 123 + packed 60 + GGUF 135) → +318GB | 350GB+ |
| Phase 2 (80B 작업) | src(~45) + packed(~45) | 260GB |
| Phase 2.5 (Ollama 80B GGUF) | +~50GB | 210GB |

리스크 포인트:
- Phase 1.5에서 235B 4-bit packed와 235B GGUF가 동시에 디스크에 있어야 비교 측정 가능 (119+135 = 254GB 필요). **현실적으로 235B는 flash-moe → MLX-LM → Ollama 순차 측정**: 4-bit packed로 flash-moe 측정 → 삭제 → MLX src로 MLX-LM 측정 → src 유지 + GGUF 받아서 Ollama 측정. (235B src도 MLX-LM 입력)
- 235B 4-bit raw 측정 로그는 Phase 0에서 끝내고 보존. 재측정 회피.

---

## 진행 원칙
- Phase 순차 진행 (동시 X — SSD/페이지 캐시 간섭)
- 모든 측정 콜드/웜 분리 (`sudo purge`)
- flash-moe 메인 브랜치 수정 금지. 워크트리에서만
- 각 Phase 끝나면 중간 보고서 (총 5개), 마지막에 통합 보고서 1개
- 측정 raw JSON은 모두 보존 — 재측정 비용 회피

## 산출물 요약
- `report_phase0_flashmoe_4bit.md`
- `report_phase1_flashmoe_quant.md`
- `report_phase15_mlx_ollama_30_235.md`
- `report_phase2_flashmoe_80b.md`
- `report_phase25_mlx_ollama_80.md`
- `report_final_integrated.md`
- 원시 JSON 로그: `bench_logs/`
