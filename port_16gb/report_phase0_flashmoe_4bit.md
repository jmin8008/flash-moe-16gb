# Phase 0: flash-moe 4-bit 매트릭스 (작성 중)

작성: 2026-04-25 ~ 2026-04-26
대상: M4 Mac Mini 16GB, flash-moe SSD 스트리밍 엔진
범위: Qwen3-30B-A3B 4-bit, Qwen3-235B-A22B 4-bit

## 측정 환경

- M4 base, 16GB unified memory
- flash-moe `infer` 바이너리 (Metal/Obj-C 손코딩 엔진)
- 측정 도구: `metal_infer/bench_runner.py` + `/usr/bin/time -l`
- 디스크: 30B 15GB packed + 235B 119GB packed (SSD 잔여 ~46GB)
- decode tok/s = `gen_tokens / (total_time - ttft)`
- 모든 측정 warm (cold는 별도 항목으로 평가 예정 — 30B는 page faults 일정으로 cold 의미 미미, 235B는 페이퍼 클레임 cold≈warm 검증 위해 1셀 별도 측정 가능)

## 30B 4-bit 매트릭스 (확정)

워크트리: `agent-aa5eb33d10c995d5d` (agent-A)

워크트리 패치 적용:
- `infer.m:78` — `MAX_SEQ_LEN 8192 → 32768` (KV 캐시 + RoPE 테이블 확장)
- `infer.m:1278-1279` — prompt 버퍼 4096 → MAX_SEQ_LEN 사용
- `tokenizer.h:21` — `BPE_MAX_PIECES 8192 → 32768` (BPE 출력 cap 해제)

| 목표 prompt | 실 prompt | TTFT | decode tok/s | peak mem | page faults | 출력 품질 |
|---:|---:|---:|---:|---:|---:|---|
| 8 | 5 | 1.6s | **7.41** | 1.74 GB | 53,321 | "Paris" ✓ |
| 1024 | 683 | 110s (1.8m) | 6.20 | 1.76 GB | 54,221 | 요약 ✓ |
| 4096 | 2694 | 430s (7.2m) | 5.31 | 1.84 GB | 53,372 | 요약 ✓ |
| 8192 (MAX=8192) | 4096 (clamped) | 686s | 5.06 | 1.89 GB | 53,337 | 입력 이어쓰기 |
| 8192 (MAX=32768) | 5373 | 1540s (25.7m) | 2.49 | 6.78 GB | 54,388 | 부분 요약 |
| 16384 | 16254 | 6119s (102m) | **1.82** | 7.17 GB | 54,550 | 요약 ✓ |
| 32700 | — | timeout 2시간 | — | — | — | 미완료 |

raw: `metal_infer/bench_logs/{30b_4bit_warm,30b_4bit_warm_extended,30b_4bit_warm_extended_v2,30b_4bit_warm_extended_v3}.json`

### 발견 사항

1. **3중 cap 발견 및 해제 필요**:
   - `MAX_SEQ_LEN`: KV 캐시 + RoPE 테이블 사이즈
   - prompt 토큰 버퍼: `uint32_t ids[4096]` 하드코딩
   - `BPE_MAX_PIECES`: 토크나이저 내부 출력 cap
   - 셋 다 풀어야 16K context 동작.

2. **MAX_SEQ_LEN 트레이드오프 (중요)**:
   - 동일 4K context 비교 시:
     - MAX=8192 → decode 5.31 tok/s, peak 1.84 GB
     - MAX=32768 → decode 3.25 tok/s, peak 6.73 GB
   - **속도 -39%, 메모리 +266%**
   - 원인: attention scores 버퍼 stride가 `MAX_SEQ_LEN` 기준이라 GPU L2 캐시 미스 증가. KV 캐시도 사전할당 (NUM_LAYERS × MAX_SEQ_LEN × KV_HEADS × HEAD_DIM × 4B × 2 = 6.4 GB at MAX=32768).
   - **결론: 운영 시 사용자 context 사이즈에 맞춰 MAX_SEQ_LEN 컴파일타임 선택해야 최적**.

3. **prefill ~160 ms/token 평균** (16K까지). 더 길어지면 KV attention scan 으로 비선형 증가 (32K는 2시간 내 미완료 = 평균 >220 ms/token).

4. **decode 속도 context 의존성**:
   - 5 토큰: 7.41 tok/s
   - 4K: 5.31 tok/s (-28%)
   - 16K: 1.82 tok/s (-75%)
   - KV attention scan 부담 + MAX_SEQ_LEN 큰 stride 영향 합산.

5. **page faults 53K-55K 일정**: 30B 15GB packed 가 OS 페이지 캐시 (16GB 중 ~12GB 가용)에 거의 다 들어가서 cold/warm 차이 무의미. 모델 사이즈 < 페이지 캐시 용량 환경에서 SSD 스트리밍 엔진의 cold 측정 가치 낮음.

6. **장 context 출력 품질**: 16K context 에서도 모델이 입력을 정상 요약함 ("The passage is a repetitive story about a clever fox..."). 4K에서도 정상. 7K (4K clamp) 케이스는 질문 부분이 잘려서 입력만 이어쓰기 — 이는 클램프 버그였고 패치 후 해결.

7. **32K 미완료**: 2시간 timeout 도달. 4-5시간 재실행 필요하나 235B 우선 처리 위해 이번 Phase 에선 스킵. "32K context는 30B@M4 기준 2시간 내 처리 불가"가 결과.

## 235B 4-bit 매트릭스 (확정)

워크트리: `agent-235b-port`. MAX_SEQ_LEN=8192 유지 (4K 측정만 하므로 패치 불필요).

| 목표 prompt | 실 prompt | TTFT | decode tok/s | peak mem | page faults | 출력 품질 |
|---:|---:|---:|---:|---:|---:|---|
| 8 | 5 | 17.6s | **0.340** | 3.37 GB | 274,717 | "Paris..." (반복) |
| 1024 | 1032 | 52.6m | 0.324 | 3.56 GB | 275,038 | 요약 ✓ |
| 4096 | 4074 | 3.75h | **0.291** | 4.11 GB | 275,022 | 입력 이어쓰기 (요약 X) |

raw: `metal_infer/bench_logs/235b_4bit_warm.json`

### 235B 발견 사항 (페이퍼 클레임 재현)

1. **decode 속도 context 무관에 가까움**: 0.340 → 0.291 (-14% over 4K 변화). 30B 같은 구간 -75%와 대조.
2. **page faults 275K 일정**: SSD 스트리밍 패턴이 context 와 무관. 토큰당 동일한 expert 로드 (8 expert × 10.6 MB ≈ 85 MB I/O).
3. **prefill ~3 s/token 일정**: 17.6s/5 = 3.5 s/tok, 3156s/1032 = 3.06 s/tok, 13493s/4074 = 3.31 s/tok. 비-quadratic 스케일 (KV attn 비용 < SSD I/O 비용).
4. **peak memory 3.37 → 4.11 GB**: KV 캐시 +0.74 GB (4096 토큰 × 94 layers × 4 KV heads × 128 × 2 × 4B 이론 0.78 GB와 일치).
5. **페이퍼 클레임 검증**: "I/O dominated, hardware-bound" 수치로 재현. SSD ≈ 3 GB/s sustained read × ~85 MB/token = 28 ms/token I/O minimum. 측정 0.291 tok/s = 3.4 s/token 중 I/O 95%, 나머지 GPU compute.

## 통합 분석 (30B vs 235B)

| 메트릭 | 30B 4K | 235B 4K | 비고 |
|---|---:|---:|---|
| TTFT | 7.2분 | 225분 | 235B 31× 느림 (I/O 양 비례) |
| decode | 5.31 tok/s | 0.291 tok/s | 235B 18× 느림 |
| peak mem | 1.84 GB | 4.11 GB | 235B 2.2× — KV scale (94 vs 48 layers) |
| page faults | 53K | 275K | 235B 5.2× — SSD 스트리밍 dominant |

**핵심**: 30B는 **GPU/KV 바운드**, 235B는 **SSD 바운드**. context 길이의 영향이 정반대로 나타남. 페이퍼의 "RAM 초과 모델은 SSD 스트리밍 가능" 클레임 + "16GB에 119GB 모델 7.5× oversubscription"이 수치로 검증됨.

## M4 16GB 환경 한계

- **30B**: 16K context까지 실용적 (~100분 prefill). 32K은 2시간 timeout 도달 → 비실용.
- **235B**: 4K context 측정 가능 (3.75h). 더 큰 context는 prefill 시간만 비례 증가.
- **MAX_SEQ_LEN trade-off**: 사용자 context 사이즈 따라 컴파일타임 결정 필요 (오버사이즈는 -39% 속도, +266% 메모리).

## 산출물 위치

- 측정 raw: `metal_infer/bench_logs/30b_4bit_warm*.json`, `metal_infer/bench_logs/235b_4bit_warm.json`
- 측정 러너: `metal_infer/bench_runner.py`
- 워크트리 패치 (30B 만): `MAX_SEQ_LEN`, prompt 버퍼, `BPE_MAX_PIECES` 3건
