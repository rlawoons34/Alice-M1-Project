# exp08b__5feat_cause4-tilt-sim-agree-labels__logreg-l2_vs_shrink-lda_vs_logreg-l1__repeated-nested-cv

sim 전용 원인 모델(라벨 버전 b). 영상에서 본 실패 원인(잡기 불량·움직이며 놓음·손가락 어긋남·엄지)을 궤적 특징 4개로 옮겨, exp07 기울기 단일 모델과 반복 중첩 교차검증으로 비교한다. 같은 설정을 라벨 버전 a(원래)·b(관찰 일치, 주 판정)·c(관찰 재라벨)로 세 번 돌린다.

- 실행: `run_20261212_004613_214803` · 설정 파일: `experiments/exp08b__5feat_cause4-tilt-sim-agree-labels__logreg-l2_vs_shrink-lda_vs_logreg-l1__repeated-nested-cv.json`
- 특징(5): `release_object_tilt_deg`, `grasp_hand_closure_max_rad`, `release_palm_speed_mean_m_s`, `release_finger_async_s`, `release_thumb_speed_max_rad_s`
- 데이터: sim · `../26_2_machinelearning_2nd_data/data` · 목록 `data/manifests/sim_2nd__obs_agree__jaehun.csv` · 작업 팔 설정 auto
- 전체 23개(실패 11 / 성공 12), 제외 0개
- 분할: 반복 중첩 교차검증. 바깥 층화 6-fold × 10회(Test 3~4개씩, 학습 19~20개, 바깥 평가 60번), 안쪽 5-fold(하이퍼파라미터 탐색 모델만), seed 0
- 주 지표: 반복마다 바깥 Test 예측 23개를 모아 계산한 AUC의 중앙값 [5%, 95%]. 'Test 정확도 범위'는 바깥 Test 3~4개 하나하나의 정확도가 Test 구성에 따라 흔들린 범위.

## 모델별 사용 특징

| 모델 | 특징 수 | 특징(순서대로) |
|---|---|---|
| `logistic_regression_l2__cause4` | 4 | `grasp_hand_closure_max_rad`, `release_palm_speed_mean_m_s`, `release_finger_async_s`, `release_thumb_speed_max_rad_s` |
| `shrinkage_lda__cause4` | 4 | `grasp_hand_closure_max_rad`, `release_palm_speed_mean_m_s`, `release_finger_async_s`, `release_thumb_speed_max_rad_s` |
| `logistic_regression_l2__all5` | 5 | `release_object_tilt_deg`, `grasp_hand_closure_max_rad`, `release_palm_speed_mean_m_s`, `release_finger_async_s`, `release_thumb_speed_max_rad_s` |
| `logistic_regression_l1__all5` | 5 | `release_object_tilt_deg`, `grasp_hand_closure_max_rad`, `release_palm_speed_mean_m_s`, `release_finger_async_s`, `release_thumb_speed_max_rad_s` |

## 성능 비교

| 항목 | 종류 | AUC(반복별 23개 합산) | 균형정확도 | 실패 재현율 | Test 3~4개 정확도 중앙값 [최저, 최고] | 앞→뒤 AUC | 뒤→앞 AUC |
|---|---|---|---|---|---|---|---|
| `logistic_regression_l2__cause4` | model | 0.610 [0.498, 0.703] | 0.538 | 0.455 | 0.500 [0.000, 1.000] | 0.562 | 0.500 |
| `shrinkage_lda__cause4` | model | 0.701 [0.616, 0.713] | 0.559 | 0.409 | 0.583 [0.000, 0.750] | 0.562 | 0.542 |
| `logistic_regression_l2__all5` | model | 0.655 [0.533, 0.745] | 0.627 | 0.545 | 0.667 [0.000, 1.000] | 0.594 | 0.500 |
| `logistic_regression_l1__all5` | model | 0.534 [0.366, 0.612] | 0.496 | 0.455 | 0.500 [0.000, 0.750] | 0.500 | 0.500 |
| `single__release_object_tilt_deg` | single_feature | 0.595 [0.563, 0.625] | 0.652 | 0.636 | 0.750 [0.250, 1.000] | 0.594 | 0.750 |
| `single__grasp_hand_closure_max_rad` | single_feature | 0.674 [0.643, 0.750] | 0.644 | 0.455 | 0.708 [0.000, 1.000] | 0.562 | 0.625 |
| `single__release_palm_speed_mean_m_s` | single_feature | 0.568 [0.549, 0.595] | 0.561 | 0.455 | 0.583 [0.250, 1.000] | 0.625 | 0.542 |
| `single__release_finger_async_s` | single_feature | 0.587 [0.382, 0.626] | 0.561 | 0.455 | 0.500 [0.000, 1.000] | 0.344 | 0.167 |
| `single__release_thumb_speed_max_rad_s` | single_feature | 0.629 [0.576, 0.673] | 0.578 | 0.364 | 0.667 [0.000, 1.000] | 0.750 | 0.750 |
| `baseline__majority_class` | baseline | 0.462 [0.462, 0.462] | 0.462 | 0.091 | 0.500 [0.333, 0.500] | 0.500 | 0.500 |
| `baseline__episode_number(diagnostic)` | baseline | 0.678 [0.647, 0.690] | 0.652 | 0.636 | 0.750 [0.000, 1.000] | 0.500 | 0.625 |

## 실패 유형별 정답률 (바깥 Test 예측 전체, 성공 행은 성공을 맞힌 비율)

| 유형 | 에피소드 수 | `logistic_regression_l2__cause4` | `shrinkage_lda__cause4` | `logistic_regression_l2__all5` | `logistic_regression_l1__all5` | `single__release_object_tilt_deg` | `single__grasp_hand_closure_max_rad` | `single__release_palm_speed_mean_m_s` | `single__release_finger_async_s` | `single__release_thumb_speed_max_rad_s` | `baseline__majority_class` | `baseline__episode_number(diagnostic)` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unlabeled_failure | 11 | 0.436 | 0.400 | 0.555 | 0.500 | 0.636 | 0.455 | 0.455 | 0.455 | 0.382 | 0.091 | 0.645 |
| success | 12 | 0.675 | 0.750 | 0.700 | 0.467 | 0.692 | 0.833 | 0.683 | 0.658 | 0.792 | 0.833 | 0.667 |

## 장면별 정답률 (`data/annotations/sim_scene.csv`, 해석 전용·모델 입력 아님; _fail 행 = 실패를 맞힌 비율, _success 행 = 성공을 맞힌 비율)

| 장면_라벨 | 에피소드 수 | `logistic_regression_l2__cause4` | `shrinkage_lda__cause4` | `logistic_regression_l2__all5` | `logistic_regression_l1__all5` | `single__release_object_tilt_deg` | `single__grasp_hand_closure_max_rad` | `single__release_palm_speed_mean_m_s` | `single__release_finger_async_s` | `single__release_thumb_speed_max_rad_s` | `baseline__majority_class` | `baseline__episode_number(diagnostic)` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_fail | 3 | 0.433 | 0.367 | 0.467 | 0.333 | 0.667 | 0.333 | 0.333 | 0.667 | 0.667 | 0.133 | 0.000 |
| A_success | 7 | 0.757 | 0.871 | 0.814 | 0.529 | 0.786 | 1.000 | 0.814 | 0.843 | 0.657 | 0.829 | 1.000 |
| B_fail | 8 | 0.438 | 0.412 | 0.588 | 0.562 | 0.625 | 0.500 | 0.500 | 0.375 | 0.275 | 0.075 | 0.887 |
| B_success | 5 | 0.560 | 0.580 | 0.540 | 0.380 | 0.560 | 0.600 | 0.500 | 0.400 | 0.980 | 0.840 | 0.200 |

## 반복별 AUC 차이 (같은 바깥 분할, A − B)

| A | B | 중앙값 | 5% | 95% | 판정 |
|---|---|---|---|---|---|
| `logistic_regression_l2__cause4` | `shrinkage_lda__cause4` | -0.098 | -0.145 | +0.023 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__cause4` | `logistic_regression_l2__all5` | -0.042 | -0.130 | +0.062 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__cause4` | `logistic_regression_l1__all5` | +0.091 | -0.008 | +0.258 | 차이 불분명(구간이 0 포함) |
| `shrinkage_lda__cause4` | `logistic_regression_l2__all5` | +0.027 | -0.040 | +0.104 | 차이 불분명(구간이 0 포함) |
| `shrinkage_lda__cause4` | `logistic_regression_l1__all5` | +0.163 | +0.075 | +0.305 | A가 높음(구간>0) |
| `logistic_regression_l2__all5` | `logistic_regression_l1__all5` | +0.136 | +0.019 | +0.339 | A가 높음(구간>0) |
| `logistic_regression_l2__cause4` | `single__release_object_tilt_deg` | +0.023 | -0.110 | +0.101 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__cause4` | `single__grasp_hand_closure_max_rad` | -0.098 | -0.168 | +0.017 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__cause4` | `single__release_palm_speed_mean_m_s` | +0.034 | -0.092 | +0.131 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__cause4` | `single__release_finger_async_s` | +0.015 | -0.057 | +0.236 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__cause4` | `single__release_thumb_speed_max_rad_s` | -0.023 | -0.114 | +0.078 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__cause4` | `baseline__episode_number(diagnostic)` | -0.061 | -0.173 | +0.033 | 차이 불분명(구간이 0 포함) |
| `shrinkage_lda__cause4` | `single__release_object_tilt_deg` | +0.091 | +0.029 | +0.134 | A가 높음(구간>0) |
| `shrinkage_lda__cause4` | `single__grasp_hand_closure_max_rad` | -0.019 | -0.078 | +0.061 | 차이 불분명(구간이 0 포함) |
| `shrinkage_lda__cause4` | `single__release_palm_speed_mean_m_s` | +0.121 | +0.038 | +0.164 | A가 높음(구간>0) |
| `shrinkage_lda__cause4` | `single__release_finger_async_s` | +0.102 | +0.060 | +0.237 | A가 높음(구간>0) |
| `shrinkage_lda__cause4` | `single__release_thumb_speed_max_rad_s` | +0.064 | +0.000 | +0.108 | 차이 불분명(구간이 0 포함) |
| `shrinkage_lda__cause4` | `baseline__episode_number(diagnostic)` | +0.015 | -0.050 | +0.038 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__all5` | `single__release_object_tilt_deg` | +0.053 | -0.072 | +0.142 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__all5` | `single__grasp_hand_closure_max_rad` | -0.042 | -0.148 | +0.088 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__all5` | `single__release_palm_speed_mean_m_s` | +0.076 | -0.040 | +0.164 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__all5` | `single__release_finger_async_s` | +0.087 | -0.003 | +0.201 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__all5` | `single__release_thumb_speed_max_rad_s` | +0.019 | -0.077 | +0.145 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__all5` | `baseline__episode_number(diagnostic)` | -0.011 | -0.142 | +0.066 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l1__all5` | `single__release_object_tilt_deg` | -0.068 | -0.240 | +0.027 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l1__all5` | `single__grasp_hand_closure_max_rad` | -0.189 | -0.300 | -0.105 | B가 높음(구간<0) |
| `logistic_regression_l1__all5` | `single__release_palm_speed_mean_m_s` | -0.030 | -0.229 | +0.057 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l1__all5` | `single__release_finger_async_s` | -0.072 | -0.210 | +0.131 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l1__all5` | `single__release_thumb_speed_max_rad_s` | -0.133 | -0.216 | -0.020 | B가 높음(구간<0) |
| `logistic_regression_l1__all5` | `baseline__episode_number(diagnostic)` | -0.152 | -0.303 | -0.066 | B가 높음(구간<0) |

## 특징 진단 (23개)

| 특징 | 성공 중앙값 | 실패 중앙값 | AUC P(성공>실패) | MWU p | ρ(번호) | review_needed |
|---|---|---|---|---|---|---|
| `release_object_tilt_deg` | 31.1457 | 33.9084 | 0.364 | 0.2815 | +0.36 | False |
| `grasp_hand_closure_max_rad` | 0.6984 | 0.7131 | 0.258 | 0.0525 | +0.60 | True |
| `release_palm_speed_mean_m_s` | 0.0349 | 0.0390 | 0.379 | 0.3401 | +0.33 | False |
| `release_finger_async_s` | 0.0713 | 0.0750 | 0.379 | 0.3401 | +0.56 | True |
| `release_thumb_speed_max_rad_s` | 0.3329 | 0.3662 | 0.318 | 0.1481 | -0.01 | False |

## 계수 안정성 (표준화 계수, 바깥 평가 60번; 양수 = 값이 클수록 성공 쪽)

| 모델 | 특징 | 양수 | 음수 | 0 | 같은 부호 최대 | 중앙값 [5%, 95%] | 최종 모델 계수 | 방향 |
|---|---|---|---|---|---|---|---|---|
| `logistic_regression_l2__cause4` | `grasp_hand_closure_max_rad` | 1/60 | 59/60 | 0/60 | 59/60 | -0.038 [-0.997, -0.026] | -0.041 | 클수록 실패 쪽 |
| `logistic_regression_l2__cause4` | `release_palm_speed_mean_m_s` | 0/60 | 60/60 | 0/60 | 60/60 | -0.028 [-0.897, -0.015] | -0.028 | 클수록 실패 쪽 |
| `logistic_regression_l2__cause4` | `release_finger_async_s` | 4/60 | 56/60 | 0/60 | 56/60 | -0.022 [-0.371, +0.000] | -0.023 | 클수록 실패 쪽 |
| `logistic_regression_l2__cause4` | `release_thumb_speed_max_rad_s` | 0/60 | 60/60 | 0/60 | 60/60 | -0.028 [-1.954, -0.016] | -0.030 | 클수록 실패 쪽 |
| `shrinkage_lda__cause4` | `grasp_hand_closure_max_rad` | 0/60 | 60/60 | 0/60 | 60/60 | -0.902 [-1.274, -0.640] | -0.898 | 클수록 실패 쪽 |
| `shrinkage_lda__cause4` | `release_palm_speed_mean_m_s` | 0/60 | 60/60 | 0/60 | 60/60 | -0.506 [-0.860, -0.304] | -0.523 | 클수록 실패 쪽 |
| `shrinkage_lda__cause4` | `release_finger_async_s` | 3/60 | 57/60 | 0/60 | 57/60 | -0.340 [-0.991, -0.026] | -0.356 | 클수록 실패 쪽 |
| `shrinkage_lda__cause4` | `release_thumb_speed_max_rad_s` | 0/60 | 60/60 | 0/60 | 60/60 | -0.694 [-0.899, -0.515] | -0.687 | 클수록 실패 쪽 |
| `logistic_regression_l2__all5` | `release_object_tilt_deg` | 0/60 | 60/60 | 0/60 | 60/60 | -0.024 [-1.044, -0.008] | -0.023 | 클수록 실패 쪽 |
| `logistic_regression_l2__all5` | `grasp_hand_closure_max_rad` | 0/60 | 60/60 | 0/60 | 60/60 | -0.038 [-1.697, -0.026] | -0.042 | 클수록 실패 쪽 |
| `logistic_regression_l2__all5` | `release_palm_speed_mean_m_s` | 0/60 | 60/60 | 0/60 | 60/60 | -0.028 [-1.010, -0.015] | -0.028 | 클수록 실패 쪽 |
| `logistic_regression_l2__all5` | `release_finger_async_s` | 9/60 | 51/60 | 0/60 | 51/60 | -0.019 [-0.223, +0.797] | -0.023 | 클수록 실패 쪽 |
| `logistic_regression_l2__all5` | `release_thumb_speed_max_rad_s` | 0/60 | 60/60 | 0/60 | 60/60 | -0.030 [-1.654, -0.015] | -0.031 | 클수록 실패 쪽 |
| `logistic_regression_l1__all5` | `release_object_tilt_deg` | 0/60 | 51/60 | 9/60 | 51/60 | -0.575 [-2.097, +0.000] | -0.518 | 클수록 실패 쪽 |
| `logistic_regression_l1__all5` | `grasp_hand_closure_max_rad` | 0/60 | 48/60 | 12/60 | 48/60 | -0.784 [-3.191, +0.000] | -0.666 | 클수록 실패 쪽 |
| `logistic_regression_l1__all5` | `release_palm_speed_mean_m_s` | 0/60 | 47/60 | 13/60 | 47/60 | -0.398 [-1.949, +0.000] | -0.288 | 클수록 실패 쪽 |
| `logistic_regression_l1__all5` | `release_finger_async_s` | 12/60 | 10/60 | 38/60 | 12/60 | +0.000 [-0.932, +1.149] | +0.000 | 0 |
| `logistic_regression_l1__all5` | `release_thumb_speed_max_rad_s` | 0/60 | 46/60 | 14/60 | 46/60 | -0.621 [-3.556, +0.000] | -0.451 | 클수록 실패 쪽 |

## 계수가 모두 0인 바깥 평가 (L1 등)

| 모델 | 모든 계수가 0인 바깥 평가 |
|---|---|
| `logistic_regression_l2__cause4` | 0/60 |
| `shrinkage_lda__cause4` | 0/60 |
| `logistic_regression_l2__all5` | 0/60 |
| `logistic_regression_l1__all5` | 9/60 |

## 순열 중요도 (바깥 Test에서 특징 하나를 10번 섞었을 때 AUC 감소의 평균, 바깥 평가 60번)

Test가 3~4개라 AUC 한 칸이 크고, 서로 상관된 특징은 하나만 섞어도 다른 특징이 대신해 감소가 작게 나올 수 있다.

| 모델 | 특징 | 평균 | 중앙값 [5%, 95%] | 최소~최대 | 감소>0 / =0 / <0 |
|---|---|---|---|---|---|
| `logistic_regression_l2__cause4` | `grasp_hand_closure_max_rad` | +0.083 | +0.025 [-0.228, +0.551] | -0.375~+0.700 | 31/11/18 (총 60) |
| `logistic_regression_l2__cause4` | `release_palm_speed_mean_m_s` | +0.053 | +0.013 [-0.226, +0.376] | -0.325~+0.450 | 30/17/13 (총 60) |
| `logistic_regression_l2__cause4` | `release_finger_async_s` | -0.024 | +0.000 [-0.301, +0.176] | -0.525~+0.350 | 17/25/18 (총 60) |
| `logistic_regression_l2__cause4` | `release_thumb_speed_max_rad_s` | +0.041 | +0.025 [-0.279, +0.276] | -0.400~+0.650 | 30/16/14 (총 60) |

## 사전 등록

- **작성 시점**: 2026-12-12, exp08a·b·c 첫 실행 전. 세 파일의 사전 등록은 같다. 중첩 교차검증 결과는 아직 보지 않았다.
- **목적**: ① 영상에서 본 실패 원인을 궤적으로 옮긴 특징(원인 모델)이 exp07 기울기 단일 모델만큼 sim 실패를 가르는가. ② 라벨 정의(원래 / 관찰과 일치 / 관찰로 재라벨)에 따라 결론이 바뀌는가. 승민님 지적(같은 43개를 보고 세운 가설로 같은 43개를 평가하면 낙관적)에 대한 대응으로 이 사전 등록과 '사전에 본 것'을 남긴다.
- **라벨 버전**: a = 원래 43개 / b = 원래 라벨과 관찰이 일치하는 23개(주 판정) / c = 관찰 재라벨 31개(잠정). 규칙은 src/dataset_split/build_obs_label_manifests.py, 관찰 결과(outcome_state)의 기준은 data/annotations/README.md 「팀 판정 규칙 v1」. b를 주 판정으로 하는 이유: 테스트는 교수님 라벨이고 분명한 샘플만 들어간다 → 교수님 라벨과 우리 관찰이 모두 분명하게 같은 쪽인 표본이 테스트에 가장 가깝다. c는 교수님 라벨과 반대로 바꾼 8개가 있어 테스트 기준과 어긋날 위험이 있다. 평평-돎은 팀이 아직 성공/실패를 정하지 않아 b·c 모두에서 뺀다.
- **사전에 본 것(낙관 편향 원인)**: (1) exp07 결과 전부(기울기 단일 0.699 등). (2) 2026-12-12 이 세션에서 김재훈 관찰표와 원래 라벨로 43개 전체 단변량 AUC를 봤다(값이 클수록 실패 방향): 잡기 닫힘 최대 0.68, 엄지 속도(같은 정의) 0.67, 손가락 비동기 0.56, t_o 순간 수평 손 속력 0.55, t_o 순간 하강 속도 0.46, 각속도 0.63. 관찰 항목을 맞히는 AUC: 비동기→'손가락 어긋남' 0.83, 닫힘 최대→'틈 작음' 0.76, 수평 속력→'움직이며 놓음' 0.68, 하강 속도→'하강중' 0.66. 기울기→관찰 회전(돎·뒤집힘 vs 평평-안돎) 0.63, →뒤집힘만 0.50, →'손목 기울어짐' 0.57. (3) 라벨 버전별 표본 수(위). 이번 손바닥 속력 정의([t_o−0.3 s, t_o] 3차원 속력 평균)는 하강·옆이동을 한 특징으로 묶으려고 새로 정했고 이 정의의 AUC는 보지 않았다.
- **특징 선택 근거**: 관찰자가 실패 원인으로 적은 항목을 궤적으로 옮겼다(라벨 AUC가 아니라 관찰→궤적 대응으로 고름): 제대로 못 잡음 → grasp_hand_closure_max_rad(pre), 멈추지 않고 놓음 → release_palm_speed_mean_m_s(pre), 손가락 어긋남 → release_finger_async_s(during, physics 정의 그대로), 엄지가 큐브를 돌림(ep 13·16·27 메모) → release_thumb_speed_max_rad_s(during). 기울기는 exp07 선택 모델이라 비교 기준으로 넣는다. 정의는 src/features/cause.py·physics.py이며 결과를 보고 바꾸지 않는다. 43개에서 다섯 특징의 스피어만 상관은 |ρ| ≤ 0.15(라벨 없이 확인).
- **단일 기울기 예측**: b에서 기울기 단일 AUC 중앙값은 a(0.699)보다 낮을 것이다(관찰 회전과의 관계가 약했기 때문).
- **원인 모델 예측**: logistic_regression_l2__cause4 AUC 중앙값: a에서 0.60~0.72, b에서 0.65 이상. 두 표본 모두 cause4 − 기울기 단일 차이 구간은 0을 포함할 것이다(b는 23개라 구간이 넓다).
- **fold 안 선택 예측**: logistic_regression_l1__all5 − cause4 차이 중앙값 ≤ 0.
- **모델 예측**: shrinkage_lda__cause4 − logistic_l2__cause4 차이 구간은 0을 포함할 것이다.
- **계수 방향 예측**: cause4의 네 계수는 모두 '클수록 실패'(성공 점수에 음수) 방향일 것이다. 안정성(바깥 평가 60번 중 54번 이상 같은 부호)은 a에서 닫힘 최대에 대해서만 예측한다.
- **재라벨 예측**: c에서 cause4 AUC 중앙값은 a보다 높을 것이다.
- **판정 규칙**: 주 지표는 반복별 합산 AUC 중앙값 [5%, 95%]. 주 판정은 b. ① b에서 cause4 − 기울기 단일 차이 구간 전체가 0보다 크면 원인 모델(cause4)을, 0을 포함하면 더 단순한 기울기 단일을 고른다(CLAUDE.md 규칙). ② LDA − L2 구간이 0을 포함하면 L2를 유지한다. ③ all5(기울기+원인 4개)는 cause4와 기울기 단일 모두보다 차이 구간 전체가 0보다 클 때만 고른다. ④ a·c는 민감도 확인용이다. 세 표본에서 중앙값 기준 우열이 같으면 '라벨 정의에 강건', 다르면 '라벨 정의에 따라 달라짐'으로 보고하고 결정은 ①을 따른다. ⑤ 결과를 보고 특징 정의·t_o·모델·임계값·표본·라벨 규칙을 바꾸지 않는다. ⑥ 팀원 관찰이 오면 같은 규칙으로 목록을 다시 만들어 새 파일(exp08b2 등)로 같은 설정을 돌리고, 결정은 같은 규칙으로 다시 낸다. ⑦ 품질 점수에는 pre 특징(기울기·닫힘 최대·손바닥 속력)만 쓴다 — 이 실험은 분류 판정만 다룬다.

에피소드별 Test 기록은 각 모델 폴더의 `outer_test_assignments.csv`, 바깥 평가별 지표는 `outer_metrics.csv`.
