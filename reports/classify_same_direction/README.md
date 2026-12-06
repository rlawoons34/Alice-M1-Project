# 같은 방향 특징으로 성공/실패 분류 검증 (dev 74개, 2026-12-06)

`classify_same_direction.py` → `out/`. `shared/splits/mixed91_v1`의 dev 74개(real 23/17, sim 13/21 성공/실패)만 썼다. holdout 17개는 읽지도 않았다.

## 결론

1. **같은 방향 특징(M1)은 전체 32개(M2)나 Strict5(M3)보다 낫다고 말할 수 없다.** 주 지표 차이는 M1−M2 +1.3%p, M1−M3 −2.1%p이고, 보정 t검정 p는 둘 다 0.75 이상이다.
2. **세 모델 모두 도메인별 에피소드 번호 기준선(0.645)을 넘지 못했다.** 번호 기준선은 수집 순서만 보는 누수 점검용이므로, 지금 특징이 담은 성공/실패 신호는 수집 순서 편향보다 약하다.
3. **sim에서는 거의 맞히지 못한다.** sim BA는 M1 0.56, M2 0.54, M3 0.46이다. M3는 real BA 0.80으로 가장 높지만 sim에서는 0.5 아래다.
4. M1이 자주 쓰는 특징은 어깨 자세 변화(sh_r, sh_y), 접근 중 추종오차 변동, 운반 중 쥠 흔들림이다. 이 4개를 섞으면 주 지표가 각각 2.6~3.3%p 떨어진다.

## 결과표 (외부 검증 fold 100개 = 20반복 × 5)

| 모델 | 특징 수 | real BA | sim BA | 주 지표 (평균 ± fold SD) | 반복별 74개 합산 주 지표 (평균 ± SD) |
|---|---:|---:|---:|---:|---:|
| M1 같은 방향 (주) | 평균 12.8 (8~16) | 0.662 | 0.557 | **0.609 ± 0.126** | 0.607 ± 0.039 |
| M2 전체 32 | 32 | 0.657 | 0.536 | 0.596 ± 0.115 | 0.597 ± 0.030 |
| M3 Strict5 | 5 | 0.803 | 0.457 | 0.630 ± 0.095 | 0.629 ± 0.019 |
| 에피소드 번호 기준선 (참고, 식별자 사용) | 1 | 0.698 | 0.592 | 0.645 ± 0.122 | 0.640 ± 0.030 |
| 상수 기준선 | 0 | 0.500 | 0.500 | 0.500 | 0.500 |

- 주 지표 = (real BA + sim BA) / 2. 합친 데이터 다수 클래스 기준선은 정확도 0.52이고, BA로는 0.5다.
- 도메인별 정확도와 혼동 건수(20반복 합산, 실제 실패→예측 실패 / 실패→성공 / 성공→실패 / 성공→성공)는 `out/summary.csv`에 있다. 예: M1 real 215/125/143/317, sim 236/184/118/142.

### 짝지은 비교 (같은 fold 100개, Nadeau–Bengio 보정)

| 비교 | 평균 차 (%p) | fold SD (%p) | 보정 t | 양측 p | 이김/비김/짐 |
|---|---:|---:|---:|---:|---|
| M1 − M2 | +1.3 | 9.0 | 0.28 | 0.78 | 40/27/33 |
| M1 − M3 | −2.1 | 13.1 | −0.32 | 0.75 | 39/5/56 |
| M1 − 상수 | +10.9 | 12.6 | 1.70 | 0.09 | 79/1/20 |
| M1 − 번호 기준선 | −3.6 | 13.1 | −0.53 | 0.60 | 35/8/57 |

보정 표준오차는 `sqrt((1/100 + 0.25) × 표본분산)`이다. 0.25는 검증/훈련 크기 비다(`shared/eval/README.md`와 같은 식).

## 순열 중요도 (M1, fold 100개 평균, 선택 안 된 fold는 0)

| 특징 | 선택률 | 주 지표 감소 | real BA 감소 | sim BA 감소 |
|---|---:|---:|---:|---:|
| `approach_track_err_std` | 0.90 | 0.033 | 0.047 | 0.019 |
| `transport_grip_sd` | 0.93 | 0.029 | 0.027 | 0.031 |
| `delta_posture_sh_r` | 1.00 | 0.028 | 0.034 | 0.022 |
| `delta_posture_sh_y` | 1.00 | 0.026 | 0.035 | 0.017 |
| `transport_speed_med` | 0.77 | 0.012 | 0.018 | 0.005 |

M2에서도 위 4개가 1~4위다. M2에서는 `novel_lift_closure_slope`와 `carry_right_vy_mean`이 real BA를 올리고 sim BA를 낮춘다. 이 두 특징은 real과 sim의 방향이 반대인 특징이다. 감소량이 음수인 특징은 섞어도 성능이 떨어지지 않은 특징이다(`out/permutation_importance.csv`, `out/fig2`).

## 산점도 읽기 (`out/fig3`)

가장 자주 선택된 4개(`delta_posture_sh_r`, `delta_posture_sh_y`, `delta_posture_wr_y`, `pre_posture_wr_y`)를 도메인별 z-점수로 그렸다.

- `delta_posture_sh_r`이 크고 `delta_posture_sh_y`가 작은 쪽(오른쪽 아래)에 real 실패가 몰린다. sim 실패도 같은 쪽으로 기울지만 성공과 많이 겹친다.
- 20반복 OOF 다수결로 틀린 에피소드는 27개(74개 중)이며, 성공과 실패가 겹치는 가운데(|z| < 1)에 모여 있다. 이 4개 축으로는 경계가 보이지 않는다.

## 과적합 점검

- 특징 수/훈련 표본 수(p/n): M1 평균 0.22(최대 0.27), M2 0.54, M3 0.08.
- 고른 C는 세 모델 모두 0.01이 가장 많다(M1 55회, M2 64회, M3 49회). 가장 강한 규제가 자주 뽑힌다는 것은 특징 신호가 약하다는 뜻이다.
- fold 간 주 지표 SD는 0.10~0.13이다. 평균 차(1~3%p)보다 훨씬 크다.
- M1 선택 일치도: fold 쌍 Jaccard 평균 0.62. 100개 fold 모두에서 규칙을 통과한 특징이 있어 대체 규칙은 한 번도 쓰이지 않았다. 늘 선택된 것은 `delta_posture_sh_r`, `delta_posture_sh_y` 2개뿐이다(`out/fig4`).
- 라우터(원본 CSV 프레임 간격 중앙값 < 0.07 s → real)는 74개 모두 맞았다. real 간격 0.033 s, sim 0.106~0.107 s.

## 방법

- 입력: `reports/eda_direction/out/episode_features.csv`의 27개와 `out_strict5/A_episode_values.csv`의 Strict5 5개. 도메인 안 분산이 0인 `n_cycles`, `pre_still_frac`는 뺐고, 32개가 남았다. 놓은 뒤 특징 4개도 분류에는 넣었다(품질 지표에는 쓰지 않는다).
- 외부 CV: `outer_folds.csv`. C 선택: 각 (repeat, outer_fold)의 `inner_folds.csv` 3 fold 예측을 모아 주 지표를 계산하고, 동점이면 작은 C를 쓴다. 후보는 {0.01, 0.1, 1, 10}이다. `shared/eval`의 `[0.1, 1, 10]`보다 0.01이 하나 더 있다. 재훈 요청에 따른 것이다.
- M1 선택 규칙: 훈련셋 안에서 특징마다 real과 sim 각각의 Cohen's d와 Cliff's delta를 계산한다. 두 지표의 부호가 모두 real과 sim에서 같으면 남긴다. 내부 fold에서도 내부 훈련셋만으로 다시 고른다.
- 전처리: 도메인별 훈련 중앙값으로 결측을 채우고 도메인별로 표준화한다. 훈련은 실제 출처, 검증은 라우터 판정으로 도메인을 정한다. 분류기는 두 도메인을 합친 L2 로지스틱 하나다(class_weight=balanced, lbfgs, max_iter 2000). `shared/eval` 규약의 전문가 모델 2개 구성과는 다르다.
- 순열 중요도: 외부 검증 fold 안에서 도메인별로 한 특징 열을 섞는다(20회). BA 감소량을 평균한다.
- 번호 기준선: `shared/eval/compare.py`와 같은 정의다(도메인별 StandardScaler + LogisticRegression(C=1)). 모델 입력 금지 규칙을 일부러 어긴 누수 점검용이다.
- seed 20261206.

## 한계

- dev 74개만 썼다. holdout 17개는 쓰지 않았으므로 이 숫자는 최종 성능이 아니다.
- Strict5는 real 48개 전체를 보고 고른 특징이다. M3의 real BA 0.80에는 선택 편향이 섞여 있을 수 있다.
- 27개 특징의 놓기 시각 검출과 Strict5의 구간 분할은 에피소드 전체를 보고 계산한다(학습되는 값은 없음). Strict5 정의에는 에피소드 길이 비율 상수가 들어 있다.
- fold마다 검증 표본이 15개 안팎(도메인별 7~8개)이라 fold 단위 BA의 분산이 크다.

## 실행

```
py -3.13 reports/eda_direction/cohens_d_real_vs_sim.py
py -3.13 reports/eda_direction/strict5_direction_real_vs_sim.py
py -3.13 reports/classify_same_direction/classify_same_direction.py
```

필요한 것: numpy, pandas, scipy, scikit-learn, matplotlib, 그리고 라우터용 원본 CSV(`dataset/` 아래). `out/oof_predictions.csv`는 `shared/eval` 제출 형식의 열 구성(M1만, 1,480행)이다. `out/oof_all_methods.csv`에는 M2, M3, 번호 기준선도 들어 있다. `run_meta.json`은 `compare.py`의 메타 형식과 다르므로 그대로 집계기에 넣을 수는 없다.
