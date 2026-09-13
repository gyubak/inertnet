# MambaHybrid — 프로젝트 리포트

**가림(occlusion) 상황에서 물체의 관성을 유지하는 경로 예측: Mamba+Transformer 하이브리드**

개인 프로젝트, RunPod 단발성 환경(RTX 5090 1장)에서 약 1~2주간 진행. 전체 설계 근거는
[Specification.md](Specification.md), 실행 이력은 [HANDOFF.md](HANDOFF.md), ablation 원본 수치는
[ABLATION.md](ABLATION.md) 참고.

## TL;DR

Mamba(SSM) 기반 물체 상태 복원 + Transformer Decoder의 map 융합 파이프라인을 구현하고,
"Mamba가 gru/attention보다 가림 상황에서 관성을 더 잘 유지한다"는 가설을 mamba/gru/attn
3-way ablation으로 직접 검증했다.

**결과는 가설을 부분적으로만 지지한다.** 전체 지표(minADE)로는 Mamba가 1등이지만, 그건
가려지지 않은 구간(clean) 성능이 좋아서이지 가림 복원력 자체가 뛰어나서가 아니다. **가림
복원력만 따로 떼어 보면(occluded−clean 격차) GRU가 Mamba보다 오히려 낫고, 통계적으로는
Mamba와 GRU가 사실상 구분되지 않는다.** 실제로 지지되는 결론은 "Mamba가 GRU를 이긴다"가
아니라 **"recurrent 구조(Mamba든 GRU든)가 attention보다 가림에 강하다"**는, 원래 가설보다는
좁지만 실제로 측정된 결론이다.

---

## 1. 배경과 가설

자율주행 경로 예측은 최근 대부분 Transformer 기반이다. 주변 오브젝트·맵 사이의 관계를 잘
포착하지만, (1) 물리적 관성 같은 저차원 규칙을 배우는 데는 오히려 비효율적이고, (2) 시간축
장기 기억에 약하며, (3) 프레임 간 센서 가림(occlusion)이 발생하면 예측 궤적이 급격히
불연속해지는 경향이 있다.

이 프로젝트의 가설은: **수학적으로 상태를 재귀 갱신하는 SSM(Mamba)을 앞단에 두면, 가려진
구간에서도 "가려지기 직전의 속도/방향"이라는 관성을 유지한 채 상태를 추정할 수 있고, 이는
Transformer 단독이나 GRU 같은 다른 recurrent 구조보다 유리할 것이다.** 뒤이어 Transformer
Decoder로 맵(차선, 정지선, 신호등 상태)과 융합해 "커브를 따라간다", "정지선 앞에서 선다" 같은
고차원 주행 의도까지 완성한다는 것이 전체 그림이다. 자세한 문제의식은
[Specification.md §1.1](Specification.md)에 있다.

이 가설을 검증하는 가장 정확한 방법은 남의 논문 재구현과의 비교가 아니라, **같은 파이프라인
안에서 시간축 인코더만 Mamba ↔ GRU ↔ Attention으로 바꿔가며 직접 비교**하는 것이라고
판단했다 (Specification.md §3.4.2). 이 리포트는 그 ablation의 결과다.

## 2. 시스템

```
Object GT ──► Embedding ──► Mamba/GRU/Attn(과거 재귀) ──► y_t
                                                           │
Object GT (valid flag 포함) ─────────────────────────────►│
                                                           ▼
                                          Soft Correction Gate (MLP) ──► f_t
                                                           │              │
                                     맵(정적 1회 인코딩+동적 신호) ──► Cross-Attn Decoder
                                                           │              │
                                                    f_t (되먹임) ◄─────────┘
                                                                          │
                                                                          ▼
                                                                    f_t^updated
                                                              ┌──────────┴──────────┐
                                                       GTHead(과거,      TrajectoryHead
                                                       가림 복원)      (t0에서 미래 K=6개
                                                                        모드 one-shot)
```

핵심 설계 포인트 (전부 [Specification.md §3.2](Specification.md)에 근거):

- **Soft Correction Gate**: 매 스텝, Mamba의 예측 `y_t`와 실제 관측 `x_t^raw`를 `valid_t`
  플래그로 블렌딩. `valid=1`이면 관측을 신뢰하고, `valid=0`(가려짐)이면 Mamba의 예측만으로
  상태를 구성 — 하드 스위치가 아니라 학습된 소프트 게이트.
- **재귀는 과거만, 미래는 one-shot**: Mamba/GRU/Attn 재귀(Loop 1)는 관측 구간에서만 돌고,
  `f_t^updated`는 다음 스텝으로 되먹이지 않는다(맵 추론이 재귀 상태를 오염시키는 것 방지).
  미래 경로는 마지막 관측 시점 `t0`의 feature 하나로부터 5초(50스텝) 전체를 한 번에 회귀한다.
- **정적/동적 맵 분리**: 차선·경계·횡단보도 같은 정적 지오메트리는 시나리오당 1회만
  인코딩·캐시하고, 신호등 상태만 매 스텝 갱신 — "안 바뀌는 걸 0.1초마다 재인코딩"하는 낭비를
  피한다.
- **Synthetic occlusion**: Waymo가 원래 가려진 구간은 위치 GT 자체가 없어 복원 성능을
  채점할 수 없다. 그래서 원래 관측된(valid=1) 구간 일부를 학습 중 인위적으로 가리고
  (입력만 0으로, 정답은 그대로 유지), 그 구간에 직접 복원 loss(`L_recon`)를 건다. 가림 길이
  분포는 실제 자연 가림 통계(median 0.3s)에 맞춰 샘플링한다.

## 3. 실험 설계

**데이터**: 공식 WOMD 1000개 학습 shard 중 90개(약 4만~5만 시나리오), 공식 validation
150개 shard 중 10개를 그대로 held-out val로 사용 — 원래 계획(학습 shard 일부를 직접
잘라 val로 씀, Spec §3.3.1)보다 더 엄격한, 진짜 공식 validation 기반 평가다.

**Ablation 3-way**:

| arm | 시간축 인코더 | d_model | depth | 파라미터 수 | batch | 비고 |
|---|---|---:|---:|---:|---:|---|
| **mamba** | Mamba SSM | 256 | 4 | 12.0M | 4 | 제안 구조 |
| **gru** | GRU | 256 | 4 | 11.7M | 4 | "recurrent 구조 일반"과 분리하기 위한 대조군 |
| **attn** | causal self-attention | 128 | 2 | 2.28M | 4 | 이 연구가 반박하려는 대상 그 자체 |

세 arm 모두 Embedding/MLP/Decoder/Head/loss/데이터 파이프라인이 완전히 동일하고, 시간축
인코더만 다르다. 각각 **20,000 스텝을 처음부터(fresh) 학습** — 이전 실험(exp5)의 체크포인트를
재사용하지 않은 이유는, LR 스케줄이 `max_steps` 기준으로 decay를 정규화하기 때문에 재사용하면
"덜 anneal된 mamba" vs "끝까지 anneal된 gru/attn"을 비교하는 꼴이 되어 공정성이 깨지기
때문이다. gru/attn은 각각 lr {5e-5, 1e-4, 2e-4}를 스윕해서 최적값(둘 다 2e-4)을 고른 뒤
본 학습을 돌렸다.

**공정성에서 타협한 지점 (구조적으로 불가피)**: attn은 causal self-attention을 매 스텝(약
90번) 전체 시퀀스에 대해 다시 계산하는 구조라 메모리가 시퀀스 길이의 제곱에 비례한다.
`torch.compile`도, 시퀀스 전체 checkpoint도 쓸 수 없어(재귀 상태가 매 스텝 자라기 때문)
32GB에서 버틸 수 있는 최대 규모가 d_model 128 / depth 2(2.28M 파라미터)였다 — mamba/gru의
약 1/5 크기. 이 격차는 선택이 아니라 attn 구조 자체의 한계이며, 아래 결과에서 attn이 불리한
비교로 보일 수 있는 부분은 이 캐비어트를 감안해서 읽어야 한다.

**엔지니어링 여담**: ablation 도중 pod가 mamba 학습 중(20k 중 4950 스텝, ~25%) 외부
요인으로 죽는 사고가 있었다. 드라이버 스크립트(`scripts/run_ablation.py`)가 `log.jsonl`의
최종 스텝을 보고 이미 끝난 스테이지는 건너뛰도록 설계되어 있어서, gru/attn은 재실행 없이
스킵되고 mamba만 처음부터 재시작하는 것으로 복구했다 (자세한 경위는
[HANDOFF.md](HANDOFF.md) 2026-09-12 항목).

## 4. 결과

### 4.1. 표준 지표 (전체 val split)

| arm | minADE₆ | minFDE₆ | MissRate@2m |
|---|---:|---:|---:|
| **mamba** | **1.323** | 3.193 | 0.607 |
| gru | 1.402 | 3.230 | 0.637 |
| attn | 1.524 | 3.584 | 0.648 |

이 표만 보면 Mamba가 이겼다. 그런데 이건 clean/occluded를 섞은 집계 수치다 — 이 연구가
실제로 검증하려는 "가림 복원력"을 보려면 아래 표가 필요하다.

### 4.2. 가림 슬라이스 — 실제 가설 검증 (n=1418 focal agent @ t0: clean 1248 / synth 125 / natural 45)

| arm | clean minADE | synth-occ minADE | **Δ synth** | natural-occ minADE | **Δ natural** |
|---|---:|---:|---:|---:|---:|
| mamba | 1.259 | 1.733 | +0.474 | 1.786 | +0.527 |
| gru | 1.349 | 1.732 | **+0.383** | 1.776 | **+0.427** |
| attn | 1.479 | 2.114 | +0.635 | 1.972 | +0.493 |

Δ(occluded − clean)가 작을수록 "가려져도 흔들리지 않는다"는 뜻이다. **GRU가 synthetic·
natural 두 축 모두에서 Mamba보다 Δ가 작다** — 즉 가림 자체에 대한 강건성은 GRU가 오히려
근소하게 낫다. Mamba와 GRU의 절대 occluded minADE도 거의 같다(1.733 vs 1.732,
1.786 vs 1.776). Mamba의 표 4.1 우위는 **clean 구간(1.259 vs 1.349)에서 나온 것이지
가림 복원력에서 나온 게 아니다.**

attn은 예상대로 synth 가림에서 가장 약하지만(용량이 가장 작으니 당연), natural 가림에서는
의외로 최악이 아니다 — natural 슬라이스는 n=45로 작아서 신뢰구간이 넓다는 점을 감안해야 한다.

### 4.3. 정성적 예시

같은 focal agent에 대해 mamba/gru/attn을 나란히 비교한 그림이다
(`scripts/visualize_trajectories.py`로 생성, 전체 결과는 `runs/viz/`에 있음 — 용량 문제로
git에는 포함하지 않고 대표 4장만 `docs/figures/`에 커밋함).

#### 가려짐 없는 구간 — 커브 추종

![clean example](docs/figures/clean_example.png)

과거 관측(회색 점)을 따라 차량이 우회전하는 상황. 세 arm 모두 대체로 커브를 따라가지만, 이
개별 사례에서는 오히려 attn의 ADE가 가장 낮게 나온다(mamba 4.78 / gru 4.87 / **attn 3.66**)
— clean 구간의 arm별 우열은 사례마다 갈리며, §4.1의 집계 우위(mamba가 이김)는 이런 개별
사례 수백 개의 평균이라는 점을 짚어둔다. 이 그림은 "누가 이기냐"가 아니라 세 arm 모두 도로
형상을 따라가는 정성적 거동을 보여주려는 목적이다.

#### Synthetic occlusion — 전형적 사례 (gap 0.3초, 3스텝)

![synth occlusion typical](docs/figures/synth_occlusion_typical.png)

주황 ×가 입력에서 가려진 스텝(정답은 알고 있음). mamba 3.59 / gru 3.65 / attn **8.13** —
이 사례가 §4.2의 헤드라인 결론(recurrent 구조끼리는 비슷, attention만 확연히 밀림)을 가장
깔끔하게 보여준다.

#### Synthetic occlusion — 극단적 사례 (gap 1.0초, 10스텝 = 관측창 전체가 가려짐)

![synth occlusion extreme](docs/figures/synth_occlusion_extreme.png)

관측 가능했던 과거 11스텝 중 10스텝이 전부 가려진, 실제 가림 분포의 중앙값(0.3초)보다 훨씬
가혹한 케이스다. mamba 2.59 / gru 8.17 / **attn 9.42(예측이 아예 루프 모양으로 붕괴)**.
헤드라인 이미지로 쓰기는 좋지만, **대표 사례가 아니라 최악의 사례**라는 점을 반드시 함께
밝혀야 한다 — 이 정도 gap은 자연 분포에서 드물다(Spec §3.3.2: median 0.3s, max 2.2s).

#### Natural occlusion — 실제 가림(합성 아님)

![natural occlusion example](docs/figures/natural_occlusion_example.png)

Waymo 트래킹 자체가 중간에 끊긴 실제 케이스(정답 위치는 그 구간에 없음, 재등장 이후만 채점).
mamba 1.62 / gru **1.62**(동률) / attn 4.30 — synthetic과 마찬가지로 recurrent 두 arm은
사실상 동률, attention만 확연히 밀린다.

## 5. 정직한 한계

아래는 코드 리뷰로 발견해 [HANDOFF.md](HANDOFF.md)에 기록해 둔 방법론적 캐비어트다. 다섯
가지 모두 mamba/gru/attn에 **동일하게** 적용되는 코드 경로에서 발생하므로 **arm 간 상대
비교(이 리포트의 핵심 결론)는 유효**하지만, **절대 수치**는 아래 캐비어트를 감안해서 읽어야
한다.

1. **TrajectoryHead의 좌표 anchor가 정답을 누출한다** — 미래 경로의 로컬 오프셋을 scene
   좌표로 되돌릴 때, 모델 자신의 복원 추정치가 아니라 **가려지기 전의 진짜 GT 위치/heading**을
   기준점으로 쓴다(`model/hybrid.py:131-133`). `t0`가 가림 구간 안에 있으면, 미래 예측
   과제만 놓고 보면 "지금 내가 어디 있는가"를 공짜로 받는 셈 — occlusion 복원의 어려운 부분이
   미래 예측 태스크에서는 우회된다. GTHead 자체의 복원 지표(`recon_ade_ft`/`fupd`)는 이
   문제와 무관하게 정확히 격리되어 있다. **재학습 필요**(모델 자신의 GTHead 추정치를
   anchor로 써야 함).
2. **L_recon이 인위적으로 가린 스텝뿐 아니라 원래 valid한 모든 스텝에서 계산된다**
   (`losses.py:36`) — Spec §3.2.6은 "인위적으로 마스킹한 스텝에서만"이라고 명시했는데,
   실제로는 한 번도 가려진 적 없는 자명한 스텝들이 loss의 대부분을 차지해 가림-복원 학습
   신호가 희석된다. 평가지표는 정확히 격리되어 있어(리포트 수치는 문제 없음) 이건 학습
   신호 희석 문제이지 리포팅 버그는 아니다. **재학습 필요.**
3. **Baseline A(등속 외삽)가 가림을 투시한다** (`baselines.py:34`) — 모델 입력이 아니라
   가려지기 전의 진짜 GT 속도를 읽어서 외삽한다. baseline이 실제보다 강해지므로, "모델이
   baseline을 이겼다"는 결론을 오히려 더 보수적으로 만드는 방향의 편향 — 우선순위 낮음.
4. **`subtract_ego_velocity: false`** — 세 arm의 config 전부 이 값이 꺼져 있어, vx/vy가
   순수한 상대속도가 아니라 ego 자신의 t0 속도 성분을 여전히 포함한다. Spec §3.1.1이 요구한
   "순수 상대 운동" 설계 의도에서 벗어난 실제 편차. 세 arm 모두 동일해 상대 비교엔 영향 없음.
   **재학습 필요.**
5. **미래 예측 해상도(10Hz)가 과할 수 있다** — Spec §3.1.3이 "서브샘플링하지 않는다"고 정한
   근거는 *과거 복원* 쪽 얘기다(가림 직후 jerk는 고주파 현상이라 다운샘플하면 측정 대상이
   사라진다). 그런데 이 근거를 **미래 TrajectoryHead의 출력 해상도**에도 그대로 적용해
   5초 전체(50스텝)를 0.1초 단위로 직접 회귀하도록 만들었는데, 이 부분은 같은 정당화가
   성립하지 않는다 — 미래는 매크로 의도(어디로 갈지)가 중요하지, 프레임 단위 미시적 흔들림이
   중요한 게 아니다. 실제로 raw 출력을 100% 그리면(초당 waypoint가 아니라 10Hz 그대로) 아주
   미세하게 삐뚤빼뚤한 궤적이 나오는데, 이는 `L_traj`가 스텝별로 독립적으로 감독될 뿐 인접
   스텝 간 부드러움(smoothness)을 강제하는 항이 없기 때문이다. 이 프로젝트에서는 이미 완료된
   ablation 3종을 무효화하면서까지 구조를 바꿀 실익이 없다고 판단해 **재학습하지 않고 이
   설계 선택 자체를 캐비어트로 남긴다** — 다음에 이 프로젝트를 다시 한다면 미래 해상도는
   과거와 분리해서 정하는 게 맞다.

## 6. 결론

원래 가설("Mamba가 GRU/Transformer보다 가림 상황에서 관성을 더 잘 유지한다")은 **부분적으로만
지지된다.** 실제로 측정된 것은 **"recurrent 구조(Mamba든 GRU든)가 causal attention보다
가림에 강하다"**는, 더 좁지만 더 정직한 결론이다. Mamba가 GRU를 이긴다는 근거는 이 ablation
안에는 없다 — 오히려 가림 복원력만 놓고 보면 GRU가 근소하게 낫다.

개인 프로젝트/포트폴리오 관점에서 "SOTA를 이겼다"는 주장은 애초에 목표가 아니었고
(Spec §3.4.4), 같은 조건에서 모듈을 갈아끼우며 얻은 이 결과 — 그리고 그 결과가 최초 가설과
정확히 일치하지 않는다는 점을 숨기지 않고 보여주는 것 — 이 리포트가 실제로 하려는 일이다.

**다음에 한다면**: (1) TrajectoryHead의 anchor 누출을 고쳐 재학습, (2) L_recon 마스킹을
synth_mask로 좁혀 재학습, (3) 미래 예측 해상도를 과거와 분리해 1초 단위 waypoint로 낮추는
아키텍처 변경, (4) natural occlusion 슬라이스(n=45)를 늘리기 위한 val shard 확장.
