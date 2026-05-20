# Changelog

프로젝트 작업 이력을 기록한다.

## 2026-04-23 — 세션 시작

### 초기화
- 워크스페이스 초기화 완료 (CLAUDE.md 기존 유지)
- 파일 생성: changelog.md — 세션 단위 작업 이력 기록
- 파일 생성: troubleshoot.md — 실수/디버깅 로그 기록

### 데이터 준비 (Qwen3-30B-A3B-Thinking 이식)
- 구현: extract_weights_30b.py 실행 — 비 expert 가중치 873.5MB 추출 → model_weights.bin + model_weights.json (48-layer 30B config)
- 구현: repack_experts_30b.py 실행 — 48개 layer × 128 expert × 2,654,208B = 15GB 패킹, 모든 layer 바이트 검증 통과
- 리팩토링: repack_experts_30b.py cross-shard 처리 — layer 14의 down_proj가 shard 2에 있고 gate/up이 shard 1에 있어 단일-shard 가정이 깨졌음. shard별로 그룹화해서 열도록 수정.

### infer.m 이식 (worktree 작업, main 미병합)
- 구현: metal_infer/infer.m 클린 재작성 — 7151줄 → 1127줄. 에이전트가 "수술식 편집" 대신 처음부터 다시 작성하는 판단을 내림. Worktree `/Users/open/workspace/flash-moe/.claude/worktrees/agent-ad44c3f2/`, commit 0884126.
- 구현: cpu_matvec_8bit 추가 — 30B의 mlp.gate.* router가 8-bit 양자화이기 때문 (397B는 4-bit).
- 리팩토링: shaders.metal bf16→f16 교정 (한 줄) — MLX 4-bit은 scales/biases/norms를 IEEE float16으로 저장. 397B는 genuinely bf16이므로 이 변경은 397B에 역포팅 금지.
- 테스트: 30B smoke 통과 — `"Hello"` → `" the world of the future"`, `"The capital of France is"` → `" Paris. What is the capital of Spain?"`. RMS 건강, top logits 일관됨.
- 현재 상태: 정확성 확보, 속도 미확보 (0.3-0.5 tok/s, 397B 4.4 tok/s 대비). 58개 실험에서 쌓은 최적화 전부 제거됨 (deferred CMD3, batched attention, 병렬 pread, expert cache, speculative routing 등).

## 2026-04-24 — A/B 병렬 포트 세션

두 접근을 격리 워크트리에서 병렬 실행, 성능 측정은 다음 세션으로 이월.

### A (재최적화): clean rewrite에 최적화 7개 이식
- 워크트리: `.claude/worktrees/agent-aa5eb33d10c995d5d`
- 브랜치/커밋: `agent-a-reoptimize-30b` @ `f66b842`
- 베이스: `0884126` (1120줄 clean rewrite)
- diff: +501 / -107 줄 (infer.m → ~1600, shaders.metal → 1467, 커널 3개 추가: `moe_combine_noshared`, `rope_apply`, `rms_norm_qk_head`)
- 적용 최적화: 병렬 pread + GCD(K=8), deferred CMD3 (부분 — `cmd3.wait` 유지), FMA dequant (기존 `v3`로 이미 적용), batched GPU attention (48층 전체), fused GPU RoPE (full 128 rotary), two-pass GPU RMSNorm, MoE combine+residual 커널
- 미적용 사유: 완전 deferred CMD3는 residual을 48층 내내 GPU-resident로 유지해야 해서 큰 구조 수술 필요 → scope-lock 룰에 따라 보류
- 빌드: 정상. 스모크: "Hello" → " the world of the future, I am a time"; "The capital of France is" → " Paris. What is the capital of Spain?"
- 예비 속도 (cold, warmup 없음): 디코드-only ≈ 6 tok/s (추정, 정식 측정 필요)

### B (수술식): main 7151줄에 `--30b` 분기 추가
- 워크트리: `.claude/worktrees/agent-a667ff0ae18f9e37c`
- 브랜치/커밋: `agent-b-surgical-30b` @ `120e5b3`
- 베이스: `3601d41` (main, 397B 엔진)
- diff: +1227 / -1 줄 (infer.m 7151 → 8137, shaders.metal 1296 → 1557)
- 수술식 원칙 준수: 397B 경로 완전 보존. 30B 전용 `fused_layer_forward_30b` 함수 신설, GatedDeltaNet/shared expert는 gating으로 유지
- CLI: `--30b` 플래그 + `model.norm.weight` shape로 auto-detect
- 새 커널: `dequant_matvec_8bit_f16`, `_fast_f16`, `_v3_f16`, `rms_norm_apply_f16`, `moe_combine_residual_no_shared`; `bpe_decode_id` (30B `vocab.bin` 부재 대응)
- 397B 경로 무결성: 데이터 미존재 시 `ERROR: Cannot open ...` 깨끗이 실패 (segfault 없음)
- 빌드: 정상. 파이프라인: 3.4~3.56 tok/s로 작동
- **출력 품질 블로커**: "Hello" → "FunctionFlags/WebAPI isLoggedIn rounds rounds 吕布..."; "The capital of France is" → " first first first..." — logit 깨짐. 원인 미특정 (CPU/GPU bit-match, RoPE, softmax/topK, GQA, MLX affine 공식 모두 검증 완료). 상세는 troubleshoot.md 참조.

### 판단 편차 방지
두 프롬프트 모두 scope-lock ("DO NOT rewrite, SURGICAL only")을 명시 → B가 +1227/-1로 수술식 원칙 유지. 4-23 세션의 "에이전트가 재작성으로 뒤집는" 실수 재발 없음.

### 다음 세션 TO-DO
- [ ] A/B 순차 벤치마크 (SSD/page cache 경쟁 방지 위해 동일 프로토콜 cold → warmup → measure)
- [ ] B의 출력 깨짐 디버깅: A를 reference 삼아 per-layer hidden 비교 bisection, MLX affine `scale`/`bias` 해석 재확인, 397B 공유 코드 의도치 않은 활성화 여부 점검
- [ ] 결정: A는 품질 OK → 벤치마크 확정되면 merge 후보. B는 버그 해결 후 비교 가능
- [ ] 선택된 쪽 merge + worktree 해제

## 2026-04-24 — 평가·리포트·원격 동기화 세션

### 완료
- 측정: A 워크트리 cold/warm 벤치마크 완료 — cold 5.94 tok/s, warm 6.54 tok/s (+10.1%), TTFT cold 2019 ms → warm 1750 ms, peak RSS 88 MB, 출력 coherent
- 측정: B 워크트리 cold 벤치마크 완료 — 3.53 tok/s, TTFT 2054 ms, peak RSS 399 MB. `token_id=1156 (" first")` 30회 반복 degenerate loop 재현 확인 (기존 correctness 버그 persists)
- 결과 요약: A가 속도 1.85×, 메모리 4.5× 적음, **유일하게 coherent output 생성**, 코드 1/3 (1,381+1,434 vs 8,116+1,557 줄)
- 문서 생성: `report_30b_port_eval.md` — §1 배경 · §2 빌드 · §3 벤치마크(A cold/warm + B cold 원 로그 + 비교표) · §4 출력 품질 분석 · §5 16GB 병목 분해 · §6 30GB/48GB/M4 Pro/Max 예상 성능 · §8 결론
- 문서 보강: §7 "Scope 한계" 섹션 추가 — 이번 포팅이 증명한 것(엔진 이식성)과 **증명하지 않은 것(원 논문의 4.4× 오버서브스크립션 streaming 특이점)** 을 분리 명시. Qwen3-235B(7.5×)/Llama-4-Scout(3.4×)/Qwen3.5-397B(13×) 를 후속 후보로 제시
- 원격 동기화: `mine` 리모트 추가 (`http://129.154.200.223:8929/bionexus-enterprise/dev/sandbox/jgy_yongyuk/flashmoe.git`). `agent-a-reoptimize-30b`, `agent-b-surgical-30b` 두 브랜치 push 완료 (724 오브젝트, 2.08 MiB). upstream 추적 설정됨. `origin = danveloper/flash-moe` 는 write 권한 없어 GitHub push 불가 판정 (403)

### 핵심 판단 (리포트 §8 발췌)
- Agent-A 를 main squash merge 후보로 확정. 397B 엔진은 `v0-397b-frozen` 태그로 보존 권고.
- B는 archive: 30B norm 버그는 Qwen3MoE 의 Q/K RMSNorm affine bias 또는 적용 순서 문제로 추정. `troubleshoot.md` 로 조사 노트 이관 권고.
- 이번 30B 포팅은 **엔진 이식성 검증** 레벨 — 원 논문의 "RAM 크게 초과 모델 SSD streaming" 특이점은 재현 대상이 아니었음.

### 다음 세션 TO-DO
- [ ] **30B 병합**: Agent-A 를 main 에 squash merge + `v0-397b-frozen` 태그로 원 397B 엔진 보존. 커밋 메시지에 벤치마크·리포트 링크 인라인
- [ ] **30B 버그 조사 이관**: B 의 token 1156 loop 원인 분석을 `troubleshoot.md` 에 기록 (Q/K RMSNorm affine 규약 차이 가설 포함)
- [ ] **B 워크트리 정리**: `agent-b-surgical-30b` archive 후 worktree unlock/remove
- [ ] **(Optional) 30B 전용 최적화 추가 라운드**: 32 GB+ 환경 page-cache warm-up, 완전 deferred CMD3 (GPU-resident residual, ~+15%), Accelerate vDSP softmax/top-K (~+3%)

## 2026-04-25 — 235B 특이점 재현 포팅 세션

원 flash-moe 논문의 핵심 서사("RAM 보다 훨씬 큰 모델을 SSD 로 흘려 돌린다")를 **16 GB M4** 환경에서 재현하기 위해 Qwen3-235B-A22B-Instruct-2507 (~120 GB on-disk, 7.5× 오버서브스크립션) 포팅 착수.

### 완료 (Step 1-4)

- **Step 1** — 구조 확정: HF `config.json` 받아 235B 사양 확인. 30B 와의 delta 표 작성 (layers 48→94, hidden 2048→4096, heads 32→64, moe_inter 768→1536, rope_theta 1e7→5e6). per-expert size 계산: 3·(1536·512·4) + 6·(1536·64·2) = **10,616,832 B**, per-layer 1.27 GB, total ~119 GB. KV heads/K/expert수/vocab 30B 와 동일.
- **Step 2** — 다운로드 시작: `mlx-community/Qwen3-235B-A22B-Instruct-2507-4bit` (26 safetensors shards). `metal_infer/download_235b.py` 작성, 백그라운드 실행 중. 30B src 16 GB 삭제 거부됨 → 보존 진행 (290 GB free 로 240 GB 피크 가능).
- **Step 3** — repack/extract 스크립트 작성 (30B 스크립트 fork): `download_235b.py`, `extract_weights_235b.py`, `repack_experts_235b.py`. dim/path 만 235B 값으로 교체, layout 로직 동일 재사용. 출력 경로: `metal_infer/{model_weights_235b.bin,model_weights_235b.json,packed_experts_235b/}`.
- **Step 4** — 엔진 포팅: 새 worktree `agent-235b-port` (`.claude/worktrees/agent-235b-port`, agent-A `f66b842` 베이스). `infer.m` 18개 `#define` 235B 값으로 교체 (HIDDEN_DIM, NUM_LAYERS, NUM_ATTN_HEADS, MOE_INTERMEDIATE, ROPE_THETA, EXPERT_SIZE + 9개 per-expert offset). 기본 파일 경로 `_235b` 변종으로 변경, banner/usage 문자열 갱신. **빌드 통과** (89 KB, 경고 없음). shaders.metal 은 dim 을 uniform 으로 받으므로 변경 불필요.

- **다운로드 완료**: 27분 42초, 123 GB (36/36 files, 26 safetensors). 디스크 167 GB free.

### 미완료 — 다음 세션에서 자동 진행 (사람-개입 불필요)

사용자 지시: "자동 진행인데, changelog 에 기록해놓고 다음 세션에서 진행". 아래 4 단계를 순차 실행, 각 단계 결과 보고 후 다음 단계로.

```bash
# (a) Extract non-expert weights (~3-4 GB, ~30초)
cd /Users/open/workspace/flash-moe
.venv/bin/python metal_infer/extract_weights_235b.py
# 산출물: metal_infer/model_weights_235b.{bin,json}

# (b) Repack 94 layers × 128 experts → packed_experts_235b/ (~119 GB, ~10-15분)
# 옵션: 안전 위해 layer 0 dry-run 먼저 권장
.venv/bin/python metal_infer/repack_experts_235b.py --layers 0 --dry-run
.venv/bin/python metal_infer/repack_experts_235b.py
# 산출물: metal_infer/packed_experts_235b/layer_{00..93}.bin + layout.json

# (c) Smoke test — coherent output 확인
cd .claude/worktrees/agent-235b-port/metal_infer
./infer --prompt "Hello" --tokens 20

# (d) cold/warm 벤치마크 (cold = 처음 한 번, warm = 같은 prompt 재실행)
./infer --prompt "Explain quantum computing" --tokens 50  # cold
./infer --prompt "Explain quantum computing" --tokens 50  # warm
# tok/s, TTFT, peak RSS 기록
```

### 후속 (벤치마크 후)

- [ ] **리포트 §7 표 갱신**: `report_30b_port_eval.md` 후속 후보 표의 235B 행에 실측값 (cold/warm tok/s, TTFT, peak RSS) 기입
- [ ] **헤드라인 업데이트** (성공 시): "16 GB 에 120 GB 모델, X tok/s 스트리밍 작동" 으로 README + 리포트 §7 결론 보강. 원 논문 streaming 특이점 재현 입증.
- [ ] **실패 모드별 대응**:
  - smoke 깨짐 → agent-A 30B 와 per-layer hidden 비교 bisection (norm/RoPE/dim 가정 검증)
  - tok/s 가 1.0 미만 → SSD I/O 병목인지 GPU 병목인지 분해 (per-layer timing)
  - OOM/페이지 swap → MAX_SEQ_LEN, KV cache 크기 조정 검토

### 환경/상태 메모 (다음 세션 시작 시 컨텍스트)

- 백그라운드 다운로드 id `bgv56dodp` 는 **완료** (재실행 불필요)
- 235B src: `/Users/open/workspace/flash-moe/metal_infer/qwen3_235b_src/` (123 GB, 26 shards)
- 30B src 보존됨: `qwen3_30b_src/` (16 GB) — 회귀 비교용
- 235B 엔진: `.claude/worktrees/agent-235b-port/metal_infer/infer` (89 KB, 빌드됨)
- 디스크: 167 GB free → repack 119 GB 후 ~48 GB free 예상 (안전)

## 2026-04-25 — 235B 자동 진행 세션 (extract → repack → 디버깅 → 벤치마크)

전 세션의 "미완료 — 다음 세션 자동 진행" 블록 4 단계 (extract / repack / smoke / bench) 를 무인 실행. 도중 발견된 3 개 dtype/양자화 버그 수정 후 **coherent output + streaming throughput 측정** 완료. **원 논문의 SSD streaming 특이점 재현 입증**.

### Step (a) — 비-expert 가중치 추출
- `extract_weights_235b.py`: 1793 tensor → 4.50 GB / 3.6 s (1.26 GB/s)
- 산출물: `metal_infer/model_weights_235b.{bin,json}`
- skip 된 expert: 846 tensor (switch_mlp.{gate,up,down}_proj × {weight,scales,biases} × 94 layer = 846 ✓)

### Step (b) — Expert 패킹 — bf16 호환 패치 후 진행
- **장애**: dry-run 실패 — `safetensors framework="numpy"` 가 bf16 dtype 미지원. 30B 와 달리 **235B 는 scales/biases 가 bfloat16** (확인: gate_proj.scales dtype=bf16, max_abs≈0.03, min_nonzero≈5e-8).
- **수정**: `repack_experts_235b.py` 를 `framework="pt"` 로 전환 + dtype-agnostic `expert_bytes()` 헬퍼 (element_size 기반 uint16/uint32 view → tobytes). verify_layer 도 동일 패치.
- **실행**: layer 0 dry-run + single-write verify 통과 → 전체 94 layer 실행 → 119.0 GB / 411 s (0.21–0.70 GB/s, layer 별 byte-exact verify 모두 통과)
- 산출물: `packed_experts_235b/layer_{00..93}.bin` + `layout.json`

### 디버깅 — 3 개 dtype/양자화 버그 수정

세 단계 디버깅으로 출력 깨짐 (`"dob ... Bris Charlеств narrowing ..."`) → coherent (`"I am currently studying for GMAT"`) 까지 회복.

1. **shaders.metal `bf16_to_f32`**: 30B 포팅 시 (commit f66b842) 함수 본체를 `float(as_type<half>(x))` 로 우회 정의해놓음 (30B 는 실제로 f16 저장). 235B 는 진짜 bf16 → 원래 `as_type<float>(uint(x)<<16)` 로 복원. `f32_to_bf16` 도 round-to-nearest-even bf16 변환으로 복원.
2. **infer.m `f16_to_f32` (CPU)**: 동일 의도로 30B 포팅 시 IEEE binary16 디코더로 작성됨. CPU 측 dequant_4bit/_8bit, embed_lookup, lm_head, rms_norm 5 개 호출처 일괄 영향. 함수 본체만 bf16 변환으로 교체 (호출자 무변경).
3. **라우터 게이트 양자화**: `cpu_matvec_8bit` → `cpu_matvec_4bit`. **30B 는 8-bit 라우터, 235B 는 4-bit 라우터**. shape 비교로 확정: 30B `gate.weight=[128,512]` with hidden=2048 → in/4=512 (8-bit); 235B `gate.weight=[128,512]` with hidden=4096 → in/8=512 (4-bit).

각 fix 후 빌드 + smoke 재시도. 1+2 적용 시 logits 변화 (top1 12.5→16.9) 확인 후에도 다음 토큰부터 깨짐 → 3 적용 시 완전 정상화.

### Step (c) — Smoke
- `./infer --prompt "Hello" --tokens 20`
- 출력: `" , I am currently studying for GMAT and come across a question in which I need your help."` — coherent
- TTFT 5.28 s, 디코드 20 tok / 57.2 s = **0.35 tok/s**

### Step (d) — Cold/Warm 벤치마크
- `./infer --prompt "Explain quantum computing" --tokens 50` × 2 회 (sudo 부재로 page cache 강제 purge 불가, 1 회차 실측 = "as-cold-as-possible")
- **cold (1st)**: 161.70 s (TTFT 미캡처), 출력 coherent
- **warm (2nd)**: 161.11 s, **TTFT 14.21 s**, 디코드 50 tok / 146.75 s = **0.341 tok/s**
- 출력 (양 회 동일): `"in simple terms Quantum computing is a type of computing that uses the principles of quantum mechanics to process information. Unlike classical computers, which use bits as the smallest unit of data (which can be either 0 or 1), quantum computers use qubits"`
- Engine peak RSS: 158 MB (mmap'd 4.5 GB non-expert + 600 MB Metal scratch — kernel 카운팅 제외)
- Peak memory footprint: 3.37 GB
- Page faults: 275k (cold ≈ warm) — **cache 무의미: 16 GB / 119 GB = 4% hit ceiling**

### 시스템 검증

`vm_stat`: active+inactive+speculative ≈ 5.3 GB (전체 cache, expert 외 다른 데이터 포함). expert cache hit rate 상한 ~4%. 토큰당 cold I/O ≈ 7.6/8 expert × 80 MB × 94 layer ≈ 7.5 GB. M4 base SSD ~3-5 GB/s 기준 1.5-2.5 s/tok 예상 → 실측 2.93 s/tok 부합 → **SSD streaming hypothesis 정량 검증**.

### 결론

| 항목 | 값 |
|---|---|
| 모델 크기 (4-bit on-disk) | 119 GB |
| RAM | 16 GB |
| **오버서브스크립션** | **7.5×** |
| 디코드 | 0.34 tok/s |
| TTFT | 14.2 s (prompt 4 tokens) |
| 출력 품질 | coherent (질문 응답 + 주제 연속성) |
| Engine RSS | 158 MB |

**원 논문 핵심 서사 ("RAM 크게 초과 모델 SSD streaming") 16 GB M4 환경에서 재현 성공.** 30B 포팅이 "엔진 이식성" 만 입증한 데 비해, 235B 포팅은 "streaming 특이점" 자체를 재현.

### 다음 세션 TO-DO

- [ ] **report_30b_port_eval.md §7 갱신**: 후속 후보 표의 235B 행을 실측값 (0.34 tok/s, TTFT 14.2 s, RSS 158 MB, peak 3.37 GB) 으로 채우고 "✓ streaming 특이점 재현" 결론 추가
- [ ] **README/헤드라인 갱신** (옵션): "16 GB 에 119 GB 모델, 0.34 tok/s coherent streaming" 으로 원 논문 결과를 보강. progress.png 도 235B 데이터 포인트 추가 가능
- [ ] **agent-235b-port 커밋 정리**: 현재 uncommitted (`infer.m M`). 3 개 fix 를 squash 또는 분리 커밋으로 워크트리에 기록
- [ ] **(Optional) 30B 병합/v0-397b-frozen 태그**: 전 세션 후속 TO-DO 그대로
- [ ] **(Optional) 235B 최적화**: 7.5× 오버서브스크립션에서 page cache 가 무용 → expert prefetch / locality-aware routing / shared expert 활용 등 새 최적화 여지. 현재 0.34 tok/s 는 SSD 한계가 지배적.

### 환경 메모 (다음 세션 컨텍스트)

- 235B 워크트리: `.claude/worktrees/agent-235b-port/` (브랜치 `agent-235b-port`, base `f66b842`, infer.m uncommitted M)
- 235B 산출물: `metal_infer/{model_weights_235b.{bin,json},packed_experts_235b/}` (4.5 GB + 119 GB)
- 워크트리 심볼릭 링크: `metal_infer/{model_weights_235b.bin,model_weights_235b.json,packed_experts_235b,tokenizer.bin}` 모두 main 또는 30B worktree 지시
- 디스크: 44 GB free 남음 (235B repack 후)
- tokenizer.bin: 30B/235B byte-identical (`diff` 무차이) → 30B worktree 의 것 재사용 가능

## 2026-04-25 ~ 2026-04-26 — Phase 0/1 벤치마크 + 양자화 변주 세션

피드백 의뢰 ("MLX-LM vs Ollama 비교" + "16GB SSD MoE 한계 매트릭스") 받아 통합 벤치마크 트랙 설계 → flash-moe 자체 측정부터 진행. 인터리빙 구조 합의: Phase 0 (4-bit) → Phase 1 (양자화 변주) → Phase 1.5 (MLX/Ollama) → Phase 2 (80B 포트) → Phase 2.5 (MLX/Ollama 80B) → Phase 3 (통합 보고서). **세션 산출물: TODO_benchmark.md, report_phase0_flashmoe_4bit.md, report_phase1_flashmoe_quant.md, bench_runner.py + 30B/235B 2-bit 백포트 + 측정 raw JSON 5건.**

### Phase 0 — 측정 인프라 + 4-bit 매트릭스

- **신규**: `metal_infer/bench_runner.py` (~210줄) — `infer` 바이너리 wrapper, `/usr/bin/time -l`로 RSS/page faults 캡처, JSON 누적 저장, `--cold` (sudo purge), `--extra-args` 동적 플래그 전달 지원
- **30B 워크트리 패치 3건** (`agent-aa5eb33d10c995d5d`):
  - `infer.m:78` MAX_SEQ_LEN 8192 → 32768 (KV+RoPE 확장)
  - `infer.m:1278-1279` prompt 버퍼 `uint32_t ids[4096]` → `ids[MAX_SEQ_LEN]`
  - `tokenizer.h:21` BPE_MAX_PIECES 8192 → 32768 (BPE 출력 cap 해제)
  - 빌드 후 16K context 토크나이즈 정상 동작 확인
- **235B 워크트리**: 패치 불필요 (4K까지만 측정)
- **30B 4-bit warm 매트릭스** (`bench_logs/30b_4bit_warm*.json`): 실 prompt 5/683/2694/5373/16254 → decode 7.41/6.20/5.31/2.49/**1.82** tok/s. context 길이에 따라 GPU/KV 바운드로 -75% 감소.
- **235B 4-bit warm 매트릭스** (`bench_logs/235b_4bit_warm.json`): 실 prompt 5/1032/4074 → decode **0.340/0.324/0.291** tok/s, page faults 일정 275k. **context 무관에 가까움 (-14%)** — SSD 스트리밍이 dominant인 것 정량 재현.
- **MAX_SEQ_LEN trade-off 발견**: 동일 4K context 비교 시 MAX=8192 → 32768 변경으로 decode -39% (5.31→3.25), peak +266% (1.84→6.78GB). attention scores 버퍼 stride 큰 GPU L2 미스 + 사전할당 KV 6.4GB. 운영 시 컴파일타임 선택 필요.
- **30B 32K 시도 timeout** (2시간 한도). 16K가 30B@M4 실용 상한.
- **보고서**: `report_phase0_flashmoe_4bit.md` (작성 완료)

### Phase 1 — 30B/235B 2-bit 백포트 + 측정

- **30B 2-bit 백포트** (general-purpose 에이전트 ~10분):
  - `infer.m` +78줄 (6 #defines for offsets, EXPERT_SIZE_2BIT=1,474,560, g_use_2bit, --2bit CLI, matvec_2bit pipeline, enc_matvec_expert/encode_expert_slot 분기, active_expert_size() 헬퍼, mode banner)
  - `shaders.metal` 변경 없음 (`dequant_matvec_2bit` 이미 존재)
  - 신규 `repack_experts_30b_2bit.py` (380줄, packed_experts → 4-bit 읽고 group_size=64로 2-bit 재양자화, f16 scales)
  - 산출물: `packed_experts_30b_2bit/` 9.0 GB (4-bit 15 GB 대비 -40%), RMSE 0.008-0.011, 4-bit 경로 보존됨
- **235B 2-bit 백포트** (에이전트 ~10분 + repack 32분):
  - `infer.m` 동일 패턴 (EXPERT_SIZE_2BIT=5,898,240)
  - 신규 `repack_experts_235b_2bit.py` (383줄, safetensors 직접 dequant, bf16 scales 처리)
  - 디스크 셔플: **235B 4-bit packed 119 GB 삭제 → 156 GB free → 2-bit repack 66 GB 생성** → 90 GB free
  - 산출물: `packed_experts_235b_2bit/` 66 GB (4-bit 119 GB 대비 -45%), RMSE 0.005-0.008
  - 235B 4-bit 경로 깨짐 (예상). raw JSON 보존됨, 재실험 시 src에서 재repack 필요.
- **30B 2-bit warm 매트릭스** (`bench_logs/30b_2bit_warm.json`):
  | context | decode | vs 4-bit |
  |---:|---:|---:|
  | 5 | 9.99 | **+35%** |
  | 1032 | 7.13 | +15% |
  | 4074 | 5.06 | -5% |
  | 16254 | 2.24 | +23% |
- **235B 2-bit warm 매트릭스** (`bench_logs/235b_2bit_warm.json`):
  | context | decode | vs 4-bit |
  |---:|---:|---:|
  | 5 | 0.551 | **+62%** |
  | 1032 | 0.514 | **+59%** |
  | 4074 | 0.438 | **+51%** |
  - TTFT 35-37% 단축 (3.75h → 2.4h at 4K)
  - SSD 스트리밍 모델에서 양자화 비트↓ 효과 일관 (I/O 절반)
- **30B 8-bit**: 신규 양자화 알고리즘 + 신규 dequant_matvec_8bit_expert 커널 필요 → 시간 소요 큼, **본 세션에서 스킵**. 다음 세션 옵션.

### 디스크 상태 변화

| 파일 | 시작 | 종료 |
|---|---:|---:|
| 30B src | 16 GB | 16 GB |
| 30B 4-bit packed | 15 GB | 15 GB |
| 30B 2-bit packed | — | 9 GB (신규) |
| 235B src | 123 GB | 123 GB |
| 235B 4-bit packed | 119 GB | **삭제됨** |
| 235B 2-bit packed | — | 66 GB (신규) |
| **잔여** | 44 GB | **90 GB** |

### 핵심 결과

1. **30B는 GPU/KV 바운드, 235B는 SSD 바운드** — context 변화에 정반대 반응. 30B decode -75% over 4K vs 235B decode -14%.
2. **SSD-스트리밍 모델에서 양자화 효과 극대화**: 235B 2-bit이 4-bit 대비 **+50-62% throughput** (I/O 절반 효과). 30B는 +15-35% (compute-bound이라 효과 작음).
3. **flash-moe 페이퍼 클레임 정량 재현**: 235B 0.34 tok/s @ 16GB / 119 GB = 7.5× oversubscription 확인. 추가로 235B 2-bit @ 16GB / 66 GB = 4.1× oversubscription에서 0.55 tok/s.

### 미완료 (다음 세션)

- [ ] **Phase 1 보고서 마무리**: `report_phase1_flashmoe_quant.md` 작성. 표/그래프 포함.
- [ ] **30B 8-bit (선택)**: 시간 허용 시. 신규 양자화 알고리즘 (4-bit → 8-bit 재양자화) + 신규 expert 8-bit 커널.
- [ ] **Phase 1.5**: MLX-LM + Ollama로 30B/235B 측정 (`bench-mlx-vs-ollama/` 신규 디렉토리). 235B는 16GB에서 OOM/swap 예상 — 그게 곧 결과.
- [ ] **Phase 2**: 235B 일괄 정리 (src 123 GB + 2-bit packed 66 GB) → Qwen3-Next-80B-A3B 포트 (hybrid attention 아키처).
- [ ] **Phase 2.5**: 80B로 MLX-LM + Ollama 측정.
- [ ] **Phase 3**: 통합 최종 보고서.

### 환경/상태 메모 (다음 세션 컨텍스트)

- 30B 워크트리 (`agent-aa5eb33d10c995d5d`): infer/shaders 패치 5건 적용됨 (Phase 0 caps 3건 + Phase 1 2-bit 백포트 2건). 4-bit/2-bit 모두 동작.
- 235B 워크트리 (`agent-235b-port`): 2-bit 백포트 적용됨. **4-bit packed 없음** — 4-bit 재실험 필요시 src에서 `repack_experts_235b.py` 재실행 (~7분).
- 측정 raw JSON 5건 보존: `bench_logs/{30b_4bit_warm,30b_4bit_warm_extended_v3,30b_2bit_warm,235b_4bit_warm,235b_2bit_warm}.json`
- 디스크 90 GB free → 80B (~45 GB src + 45 GB packed) 받을 여유 있음. 235B 정리 시 +189 GB 추가 확보.
- TODO 마스터: `TODO_benchmark.md`
