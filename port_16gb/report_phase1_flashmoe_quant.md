# Phase 1: flash-moe 양자화 변주 (4-bit vs 2-bit)

작성: 2026-04-26
대상: M4 Mac Mini 16GB, flash-moe SSD 스트리밍 엔진
범위: Qwen3-30B-A3B 2-bit, Qwen3-235B-A22B 2-bit (각각 4-bit 베이스라인 대비)

## 측정 환경

- M4 base, 16GB unified memory
- flash-moe `infer` 바이너리 (`--2bit` 옵트인)
- 측정 도구: `metal_infer/bench_runner.py` + `/usr/bin/time -l`
- 모든 측정 warm
- decode tok/s = `gen_tokens / (total_time - ttft)`
- 워크트리: 30B `agent-aa5eb33d10c995d5d` (Phase 0 caps + 2-bit 백포트 동시 적용), 235B `agent-235b-port` (2-bit 백포트)

### 양자화 백포트 작업

397B 메인 엔진의 2-bit 인프라 (`dequant_matvec_2bit` 셰이더 + group_size=64, f16 scales) 를 30B/235B 포트로 백포트:

- **30B 2-bit**: `infer.m` +78줄 (offsets/EXPERT_SIZE_2BIT/g_use_2bit/--2bit CLI/encode 분기). 셰이더 변경 없음. 신규 `repack_experts_30b_2bit.py` (380줄). 산출물 `packed_experts_30b_2bit/` 9.0 GB (4-bit 15 GB 대비 -40%). RMSE 0.008-0.011.
- **235B 2-bit**: 동일 패턴, EXPERT_SIZE_2BIT=5,898,240. 신규 `repack_experts_235b_2bit.py` (383줄, safetensors 직접 dequant + bf16 scales 처리). 산출물 `packed_experts_235b_2bit/` 66 GB (4-bit 119 GB 대비 -45%). RMSE 0.005-0.008.
- 30B 워크트리는 4-bit 경로 보존됨 (양 모드 동작). 235B 워크트리는 디스크 셔플로 4-bit packed 삭제 — 재실험 시 src에서 7분 재repack.

## 30B 4-bit vs 2-bit 매트릭스

| 실 prompt | 4-bit decode | 2-bit decode | Δ | 4-bit peak | 2-bit peak | 비고 |
|---:|---:|---:|---:|---:|---:|---|
| 5 | 7.41 | **9.99** | **+35%** | 1.74 GB | 6.59 GB† | 짧은 context |
| ~700 / 1032 | 6.20 (683) | 7.13 (1032) | +15% | 1.76 GB | 6.62 GB† | 다른 prompt 길이 |
| ~3K / 4K | 5.31 (2694) | 5.06 (4074) | −5% | 1.84 GB | 6.73 GB† | 다른 prompt 길이 |
| 16254 | 1.82 | **2.24** | **+23%** | 7.17 GB | 7.17 GB | 직접 비교 |

raw: `metal_infer/bench_logs/{30b_4bit_warm,30b_4bit_warm_extended_v3,30b_2bit_warm}.json`

†**MAX_SEQ_LEN 교란 주의**: 30B 2-bit 측정은 모두 MAX_SEQ_LEN=32768 컴파일 (Phase 0 caps 패치 후). 30B 4-bit 작은 context는 MAX_SEQ_LEN=8192 컴파일. 16254 ctx는 양쪽 MAX=32768 → 직접 비교 가능. 작은 context 비교는 2-bit이 KV 사전할당 6.4 GB 패널티를 지면서도 동등 이상 throughput → 양자화 효과 underestimate.

### 30B 발견 사항

1. **양자화 효과 작음**: 16K 직접 비교 +23%. 페이퍼의 "30B는 GPU/KV 바운드" 클레임과 일치 — I/O 절반이 throughput 절반으로 안 옮겨짐.
2. **MAX_SEQ_LEN 패널티 흡수**: 2-bit가 KV 6.4 GB 사전할당 부담을 지고도 작은 context에서 +15-35% 우위. 동일 MAX 으로 비교하면 격차 더 클 것으로 추정.
3. **출력 품질 저하**: 짧은 prompt 5-token 케이스에서 2-bit는 `"What is the capital of France? (answer: Paris) (answer: Paris) (answer: Paris)..."` 무한 반복. 4-bit는 정상 추론 (`"What is the capital of Spain?\n\nOkay, the user is asking..."`). 1K+ context는 양쪽 정상 요약.

## 235B 4-bit vs 2-bit 매트릭스

| 실 prompt | 4-bit decode | 2-bit decode | Δ | 4-bit TTFT | 2-bit TTFT | TTFT Δ |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.340 | **0.551** | **+62%** | 17.6s | 11.5s | −35% |
| 1032 | 0.324 | **0.514** | **+59%** | 52.6m | 33.0m | −37% |
| 4074 | 0.291 | **0.438** | **+51%** | 3.75h | 2.40h | −36% |

raw: `metal_infer/bench_logs/{235b_4bit_warm,235b_2bit_warm}.json`

| 메트릭 | 4-bit | 2-bit | 비고 |
|---|---:|---:|---|
| Disk packed | 119 GB | 66 GB | −45% (이론 −50%, group meta overhead) |
| oversubscription (16GB) | 7.5× | 4.1× | RAM 대비 |
| page faults @ 4K | 275,022 | 274,989 | 동일 (expert 슬롯 수 동일) |
| peak memory @ 4K | 4.11 GB | 4.11 GB | 동일 (KV 캐시 dominant) |

### 235B 발견 사항 — I/O 절반 효과 정량화

1. **+50-62% throughput**: SSD 스트리밍 모델에서 I/O 절반 효과 일관 재현. context 무관.
2. **TTFT 35-37% 단축**: 동일 prompt 5/1032/4074 토큰에서 prefill 시간이 비례 감소. 4K prompt 처리가 3.75h → 2.4h.
3. **page faults 일정 (275K)**: expert 슬롯 수가 같으므로 fault 횟수 동일. 단, 각 fault가 절반 데이터만 읽음 → 실효 I/O 대역폭이 throughput 의 비례 결정자임을 반증.
4. **이론 vs 실측 비교**:
   - 토큰당 I/O: 4-bit 8 expert × 10.6 MB = 85 MB → 2-bit 8 expert × 5.9 MB = 47 MB (−45%)
   - SSD ≈ 3 GB/s sustained → 토큰당 I/O 시간: 28 ms → 16 ms (−43%)
   - 측정 throughput: 4-bit 0.291 → 2-bit 0.438 tok/s (+51%) — I/O 감소량과 일치
   - 결론: **235B는 거의 순수 I/O 바운드**. GPU compute 로 가려진 여유는 무시할 수준.
5. **출력 품질**: 4K context는 양쪽 정상 요약. 짧은 prompt 5-token 에서 2-bit는 `"The city of Paris is located in France. The city of Paris is located in France..."` 반복 (30B 2-bit 와 동일 패턴). 4-bit는 비슷한 반복이 있으나 덜 결정적.

## 30B vs 235B 양자화 효과 비교

| | 30B (16K ctx) | 235B (4K ctx) | 해석 |
|---|---:|---:|---|
| 4-bit decode | 1.82 tok/s | 0.291 tok/s | 235B 6.3× 느림 |
| 2-bit decode | 2.24 tok/s | 0.438 tok/s | 235B 5.1× 느림 |
| 양자화 Δ | +23% | **+51%** | 235B 효과 2.2× |
| 모델 위치 | GPU/KV bound | **SSD bound** | bottleneck 결정자 |

**핵심**: 양자화 효과는 SSD I/O 비중에 비례. 30B 처럼 페이지 캐시 안에 들어가는 모델은 양자화로 throughput 만큼 받지 못함. 235B 처럼 RAM 초과 (oversubscription) 모델일수록 I/O 절반이 throughput 절반의 ~1:1 변환됨.

## 양자화 trade-off (속도 vs 품질)

| 모델 | 양자화 | 속도 우위 | 품질 |
|---|---|---|---|
| 30B | 4-bit | baseline | 정상 (요약/추론) |
| 30B | 2-bit | +23% (16K) | 짧은 prompt 반복 패턴, 긴 context 정상 |
| 235B | 4-bit | baseline | 정상 (요약) |
| 235B | 2-bit | **+51-62%** | 짧은 prompt 반복 패턴, 긴 context 정상 |

**397B 페이퍼의 관찰 재현**: "*2-bit produces `\name\` instead of `"name"` in JSON output*" — 30B/235B 포트에서도 짧은/구조화 prompt 에서 결정적 출력 저하. 측정 raw 의 `sample_output` 비교:

- 235B 4-bit "Paris" prompt: `"Paris. The capital of France is Paris..."` (반복 있음)
- 235B 2-bit "Paris" prompt: `"Paris. The city of Paris is located in France..."` (더 결정적 반복)
- 30B 2-bit "Paris" prompt: `"What is the capital of France? (answer: Paris) (answer: Paris)..."` (반복 패턴 강함)
- 30B 4-bit "Paris" prompt: `"What is the capital of Spain?\n\nOkay, the user is asking..."` (정상 추론)

**운영 결정 기준**: tool calling / JSON 출력 / 짧은 응답이 필요하면 4-bit. 긴 문서 요약이나 일반 텍스트 처리만이라면 2-bit 도 실용. 16GB M4 환경에서 235B 운영하려면 2-bit 가 사실상 유일한 실용 선택지 (4-bit 는 4K prompt → 4시간).

## 산출물 위치

- 측정 raw: `metal_infer/bench_logs/30b_2bit_warm.json`, `metal_infer/bench_logs/235b_2bit_warm.json`
- 베이스라인 raw (Phase 0): `metal_infer/bench_logs/30b_4bit_warm*.json`, `metal_infer/bench_logs/235b_4bit_warm.json`
- 양자화 백포트 코드: 워크트리 `agent-aa5eb33d10c995d5d`(30B), `agent-235b-port`(235B)
- 패커: `metal_infer/repack_experts_30b_2bit.py`, `metal_infer/repack_experts_235b_2bit.py`
- 디스크: 30B 4-bit 15 GB + 30B 2-bit 9 GB + 235B 2-bit 66 GB (235B 4-bit packed 는 본 Phase 에서 삭제됨)

## 다음 Phase

- **Phase 1.5**: 동일 모델셋을 MLX-LM/Ollama 로 측정. 235B는 16GB 에서 OOM/swap 예상 — 이는 곧 SSD 스트리밍 차별점의 정량 증거.
- **30B 8-bit (선택)**: 신규 dequant_matvec_8bit_expert 커널 + 4→8bit 재양자화 알고리즘 필요. 추정 4-6시간. Phase 1 종료 후 합의 시 진행.
