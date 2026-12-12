# exp09b__2feat_tilt-closure-sim-agree-labels__decision-tree-d2_vs_logreg-l2_vs_tree-d1

sim 깊이 2 결정 트리(라벨 버전 b). exp08에서 기울기는 실패를, 잡기 닫힘 최대는 성공을 잘 잡았다 → 두 특징을 트리 규칙으로 묶어 성능과 규칙 안정성(바깥 평가 60번의 첫 분기 특징·기준값)을 본다. 비교: 같은 두 특징 L2 로지스틱, 기울기 깊이 1 트리, 단일 특징 로지스틱.

- 실행: `run_20261212_012308_756396` · 설정 파일: `experiments/exp09b__2feat_tilt-closure-sim-agree-labels__decision-tree-d2_vs_logreg-l2_vs_tree-d1.json`
- 특징(2): `release_object_tilt_deg`, `grasp_hand_closure_max_rad`
- 데이터: sim · `../26_2_machinelearning_2nd_data/data` · 목록 `data/manifests/sim_2nd__obs_agree__jaehun.csv` · 작업 팔 설정 auto
- 전체 23개(실패 11 / 성공 12), 제외 0개
- 분할: 반복 중첩 교차검증. 바깥 층화 6-fold × 10회(Test 3~4개씩, 학습 19~20개, 바깥 평가 60번), 안쪽 5-fold(하이퍼파라미터 탐색 모델만), seed 0
- 주 지표: 반복마다 바깥 Test 예측 23개를 모아 계산한 AUC의 중앙값 [5%, 95%]. 'Test 정확도 범위'는 바깥 Test 3~4개 하나하나의 정확도가 Test 구성에 따라 흔들린 범위.

## 모델별 사용 특징

| 모델 | 특징 수 | 특징(순서대로) |
|---|---|---|
| `decision_tree_d2__tilt_closure` | 2 | `release_object_tilt_deg`, `grasp_hand_closure_max_rad` |
| `logistic_regression_l2__tilt_closure` | 2 | `release_object_tilt_deg`, `grasp_hand_closure_max_rad` |
| `decision_tree_d1__tilt` | 1 | `release_object_tilt_deg` |

## 성능 비교

| 항목 | 종류 | AUC(반복별 23개 합산) | 균형정확도 | 실패 재현율 | Test 3~4개 정확도 중앙값 [최저, 최고] | 앞→뒤 AUC | 뒤→앞 AUC |
|---|---|---|---|---|---|---|---|
| `decision_tree_d2__tilt_closure` | model | 0.530 [0.374, 0.595] | 0.527 | 0.545 | 0.500 [0.000, 1.000] | 0.688 | 0.708 |
| `logistic_regression_l2__tilt_closure` | model | 0.765 [0.684, 0.836] | 0.693 | 0.636 | 0.750 [0.250, 1.000] | 0.594 | 0.792 |
| `decision_tree_d1__tilt` | model | 0.538 [0.477, 0.577] | 0.568 | 0.636 | 0.500 [0.000, 1.000] | 0.688 | 0.708 |
| `single__release_object_tilt_deg` | single_feature | 0.595 [0.563, 0.625] | 0.652 | 0.636 | 0.750 [0.250, 1.000] | 0.594 | 0.750 |
| `single__grasp_hand_closure_max_rad` | single_feature | 0.674 [0.643, 0.750] | 0.644 | 0.455 | 0.708 [0.000, 1.000] | 0.562 | 0.625 |
| `baseline__majority_class` | baseline | 0.462 [0.462, 0.462] | 0.462 | 0.091 | 0.500 [0.333, 0.500] | 0.500 | 0.500 |
| `baseline__episode_number(diagnostic)` | baseline | 0.678 [0.647, 0.690] | 0.652 | 0.636 | 0.750 [0.000, 1.000] | 0.500 | 0.625 |

## 실패 유형별 정답률 (바깥 Test 예측 전체, 성공 행은 성공을 맞힌 비율)

| 유형 | 에피소드 수 | `decision_tree_d2__tilt_closure` | `logistic_regression_l2__tilt_closure` | `decision_tree_d1__tilt` | `single__release_object_tilt_deg` | `single__grasp_hand_closure_max_rad` | `baseline__majority_class` | `baseline__episode_number(diagnostic)` |
|---|---|---|---|---|---|---|---|---|
| unlabeled_failure | 11 | 0.545 | 0.618 | 0.645 | 0.636 | 0.455 | 0.091 | 0.645 |
| success | 12 | 0.483 | 0.783 | 0.517 | 0.692 | 0.833 | 0.833 | 0.667 |

## 장면별 정답률 (`data/annotations/sim_scene.csv`, 해석 전용·모델 입력 아님; _fail 행 = 실패를 맞힌 비율, _success 행 = 성공을 맞힌 비율)

| 장면_라벨 | 에피소드 수 | `decision_tree_d2__tilt_closure` | `logistic_regression_l2__tilt_closure` | `decision_tree_d1__tilt` | `single__release_object_tilt_deg` | `single__grasp_hand_closure_max_rad` | `baseline__majority_class` | `baseline__episode_number(diagnostic)` |
|---|---|---|---|---|---|---|---|---|
| A_fail | 3 | 0.267 | 0.400 | 0.667 | 0.667 | 0.333 | 0.133 | 0.000 |
| A_success | 7 | 0.614 | 1.000 | 0.657 | 0.786 | 1.000 | 0.829 | 1.000 |
| B_fail | 8 | 0.650 | 0.700 | 0.637 | 0.625 | 0.500 | 0.075 | 0.887 |
| B_success | 5 | 0.300 | 0.480 | 0.320 | 0.560 | 0.600 | 0.840 | 0.200 |

## 반복별 AUC 차이 (같은 바깥 분할, A − B)

| A | B | 중앙값 | 5% | 95% | 판정 |
|---|---|---|---|---|---|
| `decision_tree_d2__tilt_closure` | `logistic_regression_l2__tilt_closure` | -0.241 | -0.391 | -0.137 | B가 높음(구간<0) |
| `decision_tree_d2__tilt_closure` | `decision_tree_d1__tilt` | -0.025 | -0.143 | +0.080 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__tilt_closure` | `decision_tree_d1__tilt` | +0.241 | +0.121 | +0.288 | A가 높음(구간>0) |
| `decision_tree_d2__tilt_closure` | `single__release_object_tilt_deg` | -0.072 | -0.227 | +0.007 | 차이 불분명(구간이 0 포함) |
| `decision_tree_d2__tilt_closure` | `single__grasp_hand_closure_max_rad` | -0.167 | -0.284 | -0.087 | B가 높음(구간<0) |
| `decision_tree_d2__tilt_closure` | `baseline__episode_number(diagnostic)` | -0.159 | -0.296 | -0.073 | B가 높음(구간<0) |
| `logistic_regression_l2__tilt_closure` | `single__release_object_tilt_deg` | +0.174 | +0.094 | +0.231 | A가 높음(구간>0) |
| `logistic_regression_l2__tilt_closure` | `single__grasp_hand_closure_max_rad` | +0.076 | -0.025 | +0.169 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__tilt_closure` | `baseline__episode_number(diagnostic)` | +0.087 | +0.026 | +0.164 | A가 높음(구간>0) |
| `decision_tree_d1__tilt` | `single__release_object_tilt_deg` | -0.053 | -0.125 | -0.009 | B가 높음(구간<0) |
| `decision_tree_d1__tilt` | `single__grasp_hand_closure_max_rad` | -0.172 | -0.204 | -0.087 | B가 높음(구간<0) |
| `decision_tree_d1__tilt` | `baseline__episode_number(diagnostic)` | -0.146 | -0.201 | -0.075 | B가 높음(구간<0) |

## 특징 진단 (23개)

| 특징 | 성공 중앙값 | 실패 중앙값 | AUC P(성공>실패) | MWU p | ρ(번호) | review_needed |
|---|---|---|---|---|---|---|
| `release_object_tilt_deg` | 31.1457 | 33.9084 | 0.364 | 0.2815 | +0.36 | False |
| `grasp_hand_closure_max_rad` | 0.6984 | 0.7131 | 0.258 | 0.0525 | +0.60 | True |

## 계수 안정성 (표준화 계수, 바깥 평가 60번; 양수 = 값이 클수록 성공 쪽)

| 모델 | 특징 | 양수 | 음수 | 0 | 같은 부호 최대 | 중앙값 [5%, 95%] | 최종 모델 계수 | 방향 |
|---|---|---|---|---|---|---|---|---|
| `logistic_regression_l2__tilt_closure` | `release_object_tilt_deg` | 0/60 | 60/60 | 0/60 | 60/60 | -0.030 [-0.568, -0.011] | -0.023 | 클수록 실패 쪽 |
| `logistic_regression_l2__tilt_closure` | `grasp_hand_closure_max_rad` | 0/60 | 60/60 | 0/60 | 60/60 | -0.040 [-1.054, -0.028] | -0.043 | 클수록 실패 쪽 |

## 계수가 모두 0인 바깥 평가 (L1 등)

| 모델 | 모든 계수가 0인 바깥 평가 |
|---|---|
| `logistic_regression_l2__tilt_closure` | 0/60 |

## 사전 등록

- **작성 시점**: 2026-12-12, exp09a·b 첫 실행 전. 두 파일의 사전 등록은 같다. 결과는 아직 보지 않았다.
- **목적**: 기울기와 잡기 닫힘 최대를 깊이 2 결정 트리로 묶으면 ① sim 실패를 기울기 단일보다 잘 가르는지, ② 학습할 때마다 같은 규칙(같은 특징·비슷한 기준값)이 나오는지 본다. ②가 성립하면 트리 규칙을 '판정 기준'으로 발표에 쓴다.
- **사전에 본 것(낙관 편향 원인)**: exp08a·b·c 결과 전부를 보고 이 두 특징을 골랐다. 특히 바깥 Test 정답 수: 원래 라벨에서 기울기 단일은 실패 19/26·성공 11/17, 닫힘 최대 단일은 실패 11/26·성공 14/17(반복 중앙값). 즉 '기울기는 실패를, 닫힘 최대는 성공을 잘 잡는다'는 관찰이 이 실험의 동기다. b에서 단일 AUC는 기울기 0.595, 닫힘 최대 0.674, 번호 기준선 0.678. 같은 43개(b는 그 부분집합)를 다시 평가하므로 점수는 낙관적이다.
- **모델 선택 근거**: 깊이 2 트리는 분기가 최대 3개라 규칙 문장으로 읽힌다. min_samples_leaf=5(b 학습 19~20개에서 잎 4개 이하), class_weight=balanced(다른 모델과 같은 클래스 균형). 하이퍼파라미터는 고정(탐색 없음)해 규칙 비교를 단순하게 한다. 비교: 같은 두 특징의 L2 로지스틱(트리라서인지 특징 조합 때문인지 가르기), 기울기만 쓴 깊이 1 트리(기울기 임계값 하나 = 가장 단순한 규칙). 트리 점수는 잎의 P(성공)이라 값 종류가 몇 개뿐이어서 AUC에 불리하다.
- **AUC 예측**: b: 깊이 2 트리 AUC 중앙값 0.55~0.70, 트리 − 기울기 단일 차이 구간은 0 포함. 트리 − 같은 특징 L2 로지스틱 차이 중앙값 ≤ 0. L2 2특징 − 기울기 단일 차이 구간 0 포함. a: 트리 AUC 중앙값 0.62~0.75.
- **규칙 안정성 예측**: a: 첫 분기 특징은 기울기가 60번 중 45번 이상. b: 첫 분기 특징이 한쪽으로 54번 이상 모이지 않는다(불안정). 기울기 기준값의 5~95% 폭은 a에서 4° 이하.
- **정답 수 예측**: a: 깊이 2 트리의 성공 정답 수(반복 중앙값)는 기울기 단일(11/17)보다 많고, 실패 정답 수는 닫힘 최대 단일(11/26)보다 많다.
- **판정 규칙**: 주 판정은 b. ① b에서 깊이 2 트리 − 기울기 단일 차이 구간 전체가 0보다 크면 트리를 sim 분류 모델로 고르고, 아니면 기울기 단일을 유지한다. ② L2 2특징도 기울기 단일 대비 구간 전체가 0보다 클 때만 고른다(둘 다 해당하면 트리 − L2 구간이 0을 포함할 때 더 단순한 L2). ③ 설명용 규칙 판정: a와 b 모두에서 첫 분기 특징이 60번 중 54번 이상 같고, 그 기준값 5~95% 폭이 43개 값 범위의 25% 이하(기울기 25.2~40.2° → 3.75°, 닫힘 최대 0.554~1.052 rad → 0.125 rad)이면 '안정된 규칙'으로 보고, 원래 라벨 43개로 학습한 최종 트리의 규칙을 발표의 판정 기준 설명에 쓴다. 이 경우에도 ①이 아니면 분류 모델은 바꾸지 않는다. 조건을 못 맞추면 '규칙이 불안정해 기준으로 쓰지 않음'으로 보고한다. ④ 결과를 보고 깊이·잎 크기·특징·표본·라벨을 바꾸지 않는다.

에피소드별 Test 기록은 각 모델 폴더의 `outer_test_assignments.csv`, 바깥 평가별 지표는 `outer_metrics.csv`.
