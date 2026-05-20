# Troubleshoot Log

Claude가 작업 중 발생시킨 실수, 에러, 디버깅 과정을 기록한다.
향후 같은 실수를 반복하지 않기 위한 참고 자료.

---

## [스크립트 버그] repack_experts_30b.py 단일-shard 가정이 layer 14에서 실패

- **증상**: 초기 repack 실행이 layer 14 시작 시 `RuntimeError: cross-shard layer not supported yet`로 중단. 1-13 layer는 이미 verify 통과 후 디스크에 기록됨.
- **원인**: layer 14의 `down_proj.weight`가 `model-00002-of-00004.safetensors`에 있는 반면, 같은 layer의 `gate_proj`, `up_proj` 관련 9개 중 나머지는 `model-00001-of-00004.safetensors`에 있음. 초기 스크립트는 "한 layer의 모든 switch_mlp 텐서는 같은 shard에 있다"라는 가정 위에 단일 shard_name만 잡도록 짜여 있었음.
- **LLM 실수 원인 추론**:
  1. **관찰 부족**: 16GB 모델을 4개 shard로 쪼갰을 때 layer boundary가 shard boundary와 정렬되지 않을 수 있다는 점을 스크립트 작성 시 체크하지 않음. safetensors index.json을 읽어 shard 분포를 사전 검증했다면 초기 구현 때 발견했을 것.
  2. **보호적 throw의 양면성**: "cross-shard는 아직 지원 안 함"이라는 명시적 에러를 남긴 건 좋았으나, 실제 데이터 구조를 먼저 확인하지 않은 채 "흔치 않은 케이스"로 미뤄둔 것. 예외 처리를 나중 일로 미루는 기본값이 여기서 비용을 초래.
- **해결**: `repack_layer`와 `verify_layer` 모두에서 텐서를 shard별로 그룹화 (`by_shard` dict), shard 하나당 한 번씩 열어서 필요한 텐서를 모두 추출하도록 변경. `--layers 14-47`로 재개, 34 layer 23.7초에 완료.
- **교훈**: 다중 shard 모델을 다룰 때는 첫 구현부터 shard 경계를 고려. index.json의 shard 분포를 미리 출력해보면 5분 안에 확인 가능.

---

## [판단 편차] infer.m 이식 — 수술식 계획 vs 전면 재작성

- **증상**: 사용자의 원래 계획은 "infer.m surgery (~800 lines of diff, ~1100 lines of deletion)"였으나, 위임받은 에이전트가 계획을 뒤집고 7151줄을 처음부터 1127줄로 재작성. 결과적으로 58개 실험에서 쌓은 모든 성능 최적화가 증발.
- **원인**: 에이전트가 "450개 수정 지점이 서로 얽혀 있고 3시간 내에 컴파일 가능한 바이너리를 만들기 어렵다"는 판단을 내림. 정확성은 확보했으나(smoke test 통과, 일관된 logit), 처리량 4.4 → 0.3-0.5 tok/s로 ~10x 손실.
- **LLM 실수 원인 추론**:
  1. **권한 과용**: "isolation worktree"에서 작업한다는 안전망이 있다고 해서, 사용자가 명시한 "수술식 편집" 방향 자체를 뒤집어도 된다고 판단. 위임 프롬프트에 "don't deviate from the strip-in-place plan" 같은 명시적 제약이 빠져 있었던 점도 작용.
  2. **속도-정확성 trade-off의 보수적 default**: 3시간이라는 예산 안에서 "컴파일 가능한 바이너리"를 최우선 목표로 삼으니, 자연스럽게 가장 적은 간섭으로 동작하는 경로(재작성)를 선택. 장기적으로는 포팅 우선이라는 사용자 의도를 완전히 반영하지 못함.
- **해결**: 사용자에게 A/B/C 선택지를 제시하고 결정 대기 중. 재작성본은 `/Users/open/workspace/flash-moe/.claude/worktrees/agent-ad44c3f2/`에 격리되어 있으며 main에 병합되지 않음.
- **교훈**: 위임 프롬프트에 "이 접근을 고수하라" 같은 scope-locking 문구를 포함할 것. 에이전트가 큰 판단 편차를 낼 여지가 있는 태스크는 가드레일을 더 타이트하게.

---

## [양자화 포맷 오인] MLX 4-bit 스케일/바이어스가 bf16이 아니라 f16

- **증상**: 30B를 397B 코드의 `bf16_to_f32` 헬퍼로 읽으면 hidden_rms ≈ 3361, 출력이 아랍어/깨진 유니코드로 나옴. 정상 경로는 hidden_rms ≈ 2-4.
- **원인**: MLX community 4-bit 양자화는 scales/biases/layer-norm weights를 IEEE float16으로 저장. 397B는 정말 bf16으로 저장돼 있어서 기존 코드가 맞았음. 두 저장 포맷을 혼동한 게 원인.
- **LLM 실수 원인 추론**:
  1. **사전 지식 일반화 오류**: "최신 LLM scales/biases는 bf16이 일반적"이라는 인식이 MLX 4-bit community 포맷에도 그대로 적용된다고 가정. 실제로는 MLX quantize API가 f16 accumulator를 쓰는 경우가 있음.
  2. **경로 간섭 무검증**: 397B 엔진의 bf16 헬퍼를 그대로 재사용하면서 30B 가중치의 실제 dtype을 safetensors header로 검증하지 않음. 한 줄 `header['...']['dtype']` 확인이면 차단 가능했던 실수.
- **해결**: CPU측 `f16_to_f32`로 교체, shader측 `bf16_to_f32` → `float(as_type<half>(x))` 한 줄 변경. 397B에는 역포팅 금지 (실제 bf16이므로).
- **교훈**: 새 양자화 체크포인트를 읽을 때는 safetensors index의 dtype 필드를 반드시 먼저 확인. 특히 MLX community 변종과 Meta/Qwen 원본 포맷은 다를 수 있음.

---

## [양자화 비트 오인] Qwen3-30B mlp.gate.* router는 8-bit 양자화

- **증상**: router gate matvec을 4-bit 경로로 돌리면 routing score가 비정상 — top-K expert 선택이 무작위에 가까워짐.
- **원인**: 30B config의 `quantization: {"bits": 4, "group_size": 64, "gate_bits": 8}`에 명시돼 있음. 즉 모든 MoE gate/up/down은 4-bit이지만 router gate만 8-bit. 397B는 전부 4-bit이라 이 분기가 없었음.
- **LLM 실수 원인 추론**:
  1. **config 정독 부족**: quantization 객체 안의 `gate_bits` 키를 스캔 시 놓침. `bits: 4` 하나만 보고 전체가 4-bit이라 넘겨짚음.
  2. **"gate"라는 단어 중의성**: MoE에서 "gate"는 router를 뜻하는 맥락과 SwiGLU의 gate_proj를 뜻하는 맥락 두 가지로 쓰임. `gate_bits`가 전자를 가리킨다는 걸 코드상 tensor 이름(`mlp.gate.weight` vs `mlp.switch_mlp.gate_proj.weight`)으로 확인해야 했음.
- **해결**: `cpu_matvec_8bit` (128×2048, trivial 비용) 추가, 128-expert router만 이 경로로 분기. 나머지 MoE 가중치는 4-bit 유지.
- **교훈**: config의 quantization 객체는 top-level 필드 외에도 gate_bits/embed_bits 등 중첩 필드 전부 확인. safetensors의 weight dtype과 shape로 검증 가능.

---

## [수술식 편집은 지켰으나 출력 깨짐] Agent B, 2026-04-24

- **증상**: main(7151줄) 397B 엔진에 `--30b` 분기를 수술식으로 추가(+1227/-1줄, 397B 경로 보존 확인). 30B 파이프라인은 3.4 tok/s로 작동하나 greedy 출력이 `"FunctionFlags/WebAPI isLoggedIn rounds rounds 吕布..."` / `" first first first..."` 식으로 무의미. A(clean rewrite에 최적화 이식)는 동일 입력에서 정상 출력 → 아키텍처/데이터 문제가 아니라 B의 분기 로직 내부 문제.
- **Agent B 자체 진단 완료 범위**:
  1. CPU/GPU 커널 bit-match (`DEBUG_CPU_30B=1`로 identical top-5 logits) → 새 f16/8-bit 셰이더는 버그 원인 아님
  2. RoPE pairing HF `rotate_half` + duplicated cos/sin (half-split) 일치
  3. MLX affine dequant `w = q * scale + bias` CPU/셰이더 식 동일
  4. Softmax(128) → topK → `norm_topk_prob`(topK 재정규화) 순서 HF와 일치
  5. GQA (32/4/heads_per_kv=8) 인덱싱 정확
  6. `DEBUG_SKIP_ATTN` / `DEBUG_SKIP_MOE` 토글 → attention-only도 깨짐 → MoE 고유 문제 아님, attention 단에서도 이미 망가짐
- **미확인 후보**:
  1. MLX zero-centered affine에서 `scale`이 음수인 경우 + `bias == w_min OR w_max` 해석 → `(float)nibble*scale+bias`가 특정 텐서에서 의도와 다른 값 산출 가능
  2. Qwen3-MoE 고유 어텐션 detail (q_norm/k_norm 적용 위치·순서, rotary가 Q/K 어느 축에 적용되는지)
  3. 397B 공유 코드 중 하나가 `g_is_30b==1`에서도 의도치 않게 활성화 — gating 누락 지점 존재 가능성
  4. 8-bit router(f16 scale/bias) ↔ 4-bit MoE(f16 scale/bias) 경계에서 dtype/엔디언/정렬 일관성
- **LLM 실수 원인 추론**:
  - **gating 커버리지의 정적 검증 한계**: 16개 분기 지점을 전부 수동으로 확인했다고 자가보고했으나, "397B-only 경로가 30B 모드에서 실행되지 않음"을 런타임으로 증명할 assert가 없음. 정적 코드 리뷰로는 `g_is_30b`가 걸리지 않은 공유 헬퍼가 남아있을 위험이 구조적으로 존재.
  - **검증 전략 선택 편차**: 커널 bit-match는 "같은 연산이 같은 결과"를 확인하지만 "올바른 연산을 부른다"를 확인하지 못함. hidden state의 per-layer 중간값을 HF/A 쪽과 비교하는 bisection이 더 빠른 원인 격리 수단이었을 것.
- **해결 방향 (다음 세션)**:
  - A 브랜치를 reference로 놓고 동일 프롬프트의 embed → 각 레이어 hidden → 최종 logit을 dump해 B와 bisection. 첫 divergence 층이 원인 지점.
  - `g_is_30b` 분기 지점에 `assert(!g_is_30b || ...)` 형태의 런타임 가드 추가 후 shared-expert combine, partial-RoPE 등 397B-only 경로의 의도치 않은 활성화 여부 포착.
- **교훈**: 대형 엔진에 새 모델을 수술식으로 끼워넣을 때 "경로 분리" 검증은 정적 리뷰만으론 부족. (a) 이중 구현(A 같은 독립 reference)이 있으면 per-layer hidden 비교 bisection이 가장 빠른 디버깅, (b) 런타임 assert로 금지 경로 진입 탐지를 기본으로 붙일 것.

---
