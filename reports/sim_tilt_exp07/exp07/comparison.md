# exp07__4feat_physics-pre-sim__logreg-l2_vs_shrink-lda_vs_logreg-l1__repeated-nested-cv

sim 전용 모델(분기 설계의 sim 쪽). 놓기 시작 순간 손이 물체에 준 초기조건(강체 로킹 이론: 잡은 뒤 기울기 θ0, 수평 각속도 |ω_xy|)으로 sim 43개의 실패를 가를 수 있는지 반복 중첩 교차검증으로 본다. 주 모델은 기울기 + 각속도 2개 L2 로지스틱. 비교: 같은 2개 축소 LDA, 착지 속도를 더한 3개, fold 안에서 L1이 4개 후보 중 고르는 모델(특징을 미리 고른 낙관 편향 점검). 장면 A/B는 결과를 나눠 볼 때만 쓴다.

- 실행: `run_20261211_223407_937345` · 설정 파일: `experiments/claude/exp07__4feat_physics-pre-sim__logreg-l2_vs_shrink-lda_vs_logreg-l1__repeated-nested-cv.json`
- 특징(4): `release_object_tilt_deg`, `release_palm_omegaxy_mean_rad_s`, `release_impact_speed_m_s`, `release_drop_height_m`
- 데이터: sim · `dataset/26_2_machinelearning_2nd_data_sim` · 목록 `data/manifests/sim_2nd.csv` · 작업 팔 설정 auto
- 전체 43개(실패 26 / 성공 17), 제외 0개
- 분할: 반복 중첩 교차검증. 바깥 층화 6-fold × 10회(Test 7~8개씩, 학습 35~36개, 바깥 평가 60번), 안쪽 5-fold(하이퍼파라미터 탐색 모델만), seed 0
- 주 지표: 반복마다 바깥 Test 예측 43개를 모아 계산한 AUC의 중앙값 [5%, 95%]. 'Test 정확도 범위'는 바깥 Test 7~8개 하나하나의 정확도가 Test 구성에 따라 흔들린 범위.

## 모델별 사용 특징

| 모델 | 특징 수 | 특징(순서대로) |
|---|---|---|
| `logistic_regression_l2__tilt_omega` | 2 | `release_object_tilt_deg`, `release_palm_omegaxy_mean_rad_s` |
| `shrinkage_lda__tilt_omega` | 2 | `release_object_tilt_deg`, `release_palm_omegaxy_mean_rad_s` |
| `logistic_regression_l2__tilt_omega_impact` | 3 | `release_object_tilt_deg`, `release_palm_omegaxy_mean_rad_s`, `release_impact_speed_m_s` |
| `logistic_regression_l1__pool4` | 4 | `release_object_tilt_deg`, `release_palm_omegaxy_mean_rad_s`, `release_impact_speed_m_s`, `release_drop_height_m` |

## 성능 비교

| 항목 | 종류 | AUC(반복별 43개 합산) | 균형정확도 | 실패 재현율 | Test 7~8개 정확도 중앙값 [최저, 최고] | 앞→뒤 AUC | 뒤→앞 AUC |
|---|---|---|---|---|---|---|---|
| `logistic_regression_l2__tilt_omega` | model | 0.719 [0.670, 0.734] | 0.680 | 0.654 | 0.714 [0.286, 1.000] | 0.524 | 0.600 |
| `shrinkage_lda__tilt_omega` | model | 0.705 [0.675, 0.727] | 0.680 | 0.654 | 0.714 [0.286, 1.000] | 0.648 | 0.573 |
| `logistic_regression_l2__tilt_omega_impact` | model | 0.692 [0.655, 0.742] | 0.684 | 0.692 | 0.714 [0.375, 1.000] | 0.695 | 0.618 |
| `logistic_regression_l1__pool4` | model | 0.695 [0.631, 0.719] | 0.679 | 0.692 | 0.714 [0.286, 1.000] | 0.705 | 0.645 |
| `single__release_object_tilt_deg` | single_feature | 0.699 [0.669, 0.714] | 0.689 | 0.731 | 0.714 [0.286, 1.000] | 0.657 | 0.782 |
| `single__release_palm_omegaxy_mean_rad_s` | single_feature | 0.589 [0.571, 0.624] | 0.574 | 0.538 | 0.571 [0.286, 0.857] | 0.267 | 0.527 |
| `single__release_impact_speed_m_s` | single_feature | 0.387 [0.292, 0.416] | 0.452 | 0.423 | 0.429 [0.250, 0.714] | 0.448 | 0.355 |
| `single__release_drop_height_m` | single_feature | 0.378 [0.287, 0.424] | 0.442 | 0.423 | 0.429 [0.250, 0.714] | 0.448 | 0.355 |
| `baseline__majority_class` | baseline | 0.500 [0.500, 0.500] | 0.500 | 1.000 | 0.571 [0.571, 0.714] | 0.500 | 0.500 |
| `baseline__episode_number(diagnostic)` | baseline | 0.628 [0.590, 0.645] | 0.583 | 0.577 | 0.571 [0.000, 0.875] | 0.610 | 0.718 |

## 실패 유형별 정답률 (바깥 Test 예측 전체, 성공 행은 성공을 맞힌 비율)

| 유형 | 에피소드 수 | `logistic_regression_l2__tilt_omega` | `shrinkage_lda__tilt_omega` | `logistic_regression_l2__tilt_omega_impact` | `logistic_regression_l1__pool4` | `single__release_object_tilt_deg` | `single__release_palm_omegaxy_mean_rad_s` | `single__release_impact_speed_m_s` | `single__release_drop_height_m` | `baseline__majority_class` | `baseline__episode_number(diagnostic)` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unlabeled_failure | 26 | 0.662 | 0.658 | 0.688 | 0.673 | 0.727 | 0.527 | 0.438 | 0.423 | 1.000 | 0.562 |
| success | 17 | 0.700 | 0.700 | 0.676 | 0.659 | 0.641 | 0.629 | 0.447 | 0.453 | 0.000 | 0.588 |

## 장면별 정답률 (`data/annotations/sim_scene.csv`, 해석 전용·모델 입력 아님; _fail 행 = 실패를 맞힌 비율, _success 행 = 성공을 맞힌 비율)

| 장면_라벨 | 에피소드 수 | `logistic_regression_l2__tilt_omega` | `shrinkage_lda__tilt_omega` | `logistic_regression_l2__tilt_omega_impact` | `logistic_regression_l1__pool4` | `single__release_object_tilt_deg` | `single__release_palm_omegaxy_mean_rad_s` | `single__release_impact_speed_m_s` | `single__release_drop_height_m` | `baseline__majority_class` | `baseline__episode_number(diagnostic)` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_fail | 9 | 0.811 | 0.811 | 0.711 | 0.678 | 0.889 | 0.444 | 0.578 | 0.578 | 1.000 | 0.000 |
| A_success | 9 | 0.633 | 0.633 | 0.622 | 0.589 | 0.767 | 0.556 | 0.389 | 0.389 | 0.000 | 1.000 |
| B_fail | 17 | 0.582 | 0.576 | 0.676 | 0.671 | 0.641 | 0.571 | 0.365 | 0.341 | 1.000 | 0.859 |
| B_success | 8 | 0.775 | 0.775 | 0.738 | 0.738 | 0.500 | 0.713 | 0.512 | 0.525 | 0.000 | 0.125 |

## 반복별 AUC 차이 (같은 바깥 분할, A − B)

| A | B | 중앙값 | 5% | 95% | 판정 |
|---|---|---|---|---|---|
| `logistic_regression_l2__tilt_omega` | `shrinkage_lda__tilt_omega` | -0.002 | -0.028 | +0.043 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__tilt_omega` | `logistic_regression_l2__tilt_omega_impact` | +0.006 | -0.041 | +0.070 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__tilt_omega` | `logistic_regression_l1__pool4` | +0.011 | -0.005 | +0.075 | 차이 불분명(구간이 0 포함) |
| `shrinkage_lda__tilt_omega` | `logistic_regression_l2__tilt_omega_impact` | +0.007 | -0.038 | +0.038 | 차이 불분명(구간이 0 포함) |
| `shrinkage_lda__tilt_omega` | `logistic_regression_l1__pool4` | +0.015 | -0.013 | +0.052 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__tilt_omega_impact` | `logistic_regression_l1__pool4` | +0.008 | -0.013 | +0.040 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__tilt_omega` | `single__release_object_tilt_deg` | +0.011 | -0.012 | +0.045 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__tilt_omega` | `single__release_palm_omegaxy_mean_rad_s` | +0.109 | +0.064 | +0.158 | A가 높음(구간>0) |
| `logistic_regression_l2__tilt_omega` | `single__release_impact_speed_m_s` | +0.339 | +0.267 | +0.414 | A가 높음(구간>0) |
| `logistic_regression_l2__tilt_omega` | `single__release_drop_height_m` | +0.329 | +0.274 | +0.419 | A가 높음(구간>0) |
| `logistic_regression_l2__tilt_omega` | `baseline__episode_number(diagnostic)` | +0.090 | +0.031 | +0.129 | A가 높음(구간>0) |
| `shrinkage_lda__tilt_omega` | `single__release_object_tilt_deg` | +0.012 | -0.024 | +0.028 | 차이 불분명(구간이 0 포함) |
| `shrinkage_lda__tilt_omega` | `single__release_palm_omegaxy_mean_rad_s` | +0.107 | +0.062 | +0.153 | A가 높음(구간>0) |
| `shrinkage_lda__tilt_omega` | `single__release_impact_speed_m_s` | +0.310 | +0.260 | +0.426 | A가 높음(구간>0) |
| `shrinkage_lda__tilt_omega` | `single__release_drop_height_m` | +0.305 | +0.259 | +0.431 | A가 높음(구간>0) |
| `shrinkage_lda__tilt_omega` | `baseline__episode_number(diagnostic)` | +0.080 | +0.050 | +0.117 | A가 높음(구간>0) |
| `logistic_regression_l2__tilt_omega_impact` | `single__release_object_tilt_deg` | +0.002 | -0.025 | +0.050 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l2__tilt_omega_impact` | `single__release_palm_omegaxy_mean_rad_s` | +0.095 | +0.066 | +0.164 | A가 높음(구간>0) |
| `logistic_regression_l2__tilt_omega_impact` | `single__release_impact_speed_m_s` | +0.301 | +0.257 | +0.439 | A가 높음(구간>0) |
| `logistic_regression_l2__tilt_omega_impact` | `single__release_drop_height_m` | +0.305 | +0.255 | +0.442 | A가 높음(구간>0) |
| `logistic_regression_l2__tilt_omega_impact` | `baseline__episode_number(diagnostic)` | +0.071 | +0.024 | +0.122 | A가 높음(구간>0) |
| `logistic_regression_l1__pool4` | `single__release_object_tilt_deg` | -0.005 | -0.038 | +0.019 | 차이 불분명(구간이 0 포함) |
| `logistic_regression_l1__pool4` | `single__release_palm_omegaxy_mean_rad_s` | +0.097 | +0.049 | +0.139 | A가 높음(구간>0) |
| `logistic_regression_l1__pool4` | `single__release_impact_speed_m_s` | +0.296 | +0.245 | +0.408 | A가 높음(구간>0) |
| `logistic_regression_l1__pool4` | `single__release_drop_height_m` | +0.287 | +0.252 | +0.411 | A가 높음(구간>0) |
| `logistic_regression_l1__pool4` | `baseline__episode_number(diagnostic)` | +0.070 | -0.002 | +0.100 | 차이 불분명(구간이 0 포함) |

## 특징 진단 (43개)

| 특징 | 성공 중앙값 | 실패 중앙값 | AUC P(성공>실패) | MWU p | ρ(번호) | review_needed |
|---|---|---|---|---|---|---|
| `release_object_tilt_deg` | 31.7542 | 34.2018 | 0.285 | 0.0189 | +0.16 | False |
| `release_palm_omegaxy_mean_rad_s` | 0.0448 | 0.0553 | 0.371 | 0.1605 | +0.02 | False |
| `release_impact_speed_m_s` | 1.9210 | 1.9214 | 0.473 | 0.7751 | -0.32 | False |
| `release_drop_height_m` | 0.1881 | 0.1881 | 0.473 | 0.7751 | -0.32 | False |

## 계수 안정성 (표준화 계수, 바깥 평가 60번; 양수 = 값이 클수록 성공 쪽)

| 모델 | 특징 | 양수 | 음수 | 0 | 같은 부호 최대 | 중앙값 [5%, 95%] | 최종 모델 계수 | 방향 |
|---|---|---|---|---|---|---|---|---|
| `logistic_regression_l2__tilt_omega` | `release_object_tilt_deg` | 0/60 | 60/60 | 0/60 | 60/60 | -0.071 [-1.019, -0.044] | -0.067 | 클수록 실패 쪽 |
| `logistic_regression_l2__tilt_omega` | `release_palm_omegaxy_mean_rad_s` | 0/60 | 60/60 | 0/60 | 60/60 | -0.055 [-0.523, -0.021] | -0.037 | 클수록 실패 쪽 |
| `shrinkage_lda__tilt_omega` | `release_object_tilt_deg` | 0/60 | 60/60 | 0/60 | 60/60 | -0.770 [-1.348, -0.504] | -0.812 | 클수록 실패 쪽 |
| `shrinkage_lda__tilt_omega` | `release_palm_omegaxy_mean_rad_s` | 0/60 | 60/60 | 0/60 | 60/60 | -0.480 [-0.706, -0.284] | -0.490 | 클수록 실패 쪽 |
| `logistic_regression_l2__tilt_omega_impact` | `release_object_tilt_deg` | 0/60 | 60/60 | 0/60 | 60/60 | -0.729 [-1.434, -0.050] | -0.860 | 클수록 실패 쪽 |
| `logistic_regression_l2__tilt_omega_impact` | `release_palm_omegaxy_mean_rad_s` | 0/60 | 60/60 | 0/60 | 60/60 | -0.264 [-0.579, -0.020] | -0.377 | 클수록 실패 쪽 |
| `logistic_regression_l2__tilt_omega_impact` | `release_impact_speed_m_s` | 52/60 | 8/60 | 0/60 | 52/60 | +0.175 [-0.020, +0.632] | +0.294 | 클수록 성공 쪽 |
| `logistic_regression_l1__pool4` | `release_object_tilt_deg` | 0/60 | 59/60 | 1/60 | 59/60 | -0.886 [-1.586, -0.544] | -1.037 | 클수록 실패 쪽 |
| `logistic_regression_l1__pool4` | `release_palm_omegaxy_mean_rad_s` | 0/60 | 59/60 | 1/60 | 59/60 | -0.358 [-0.676, -0.137] | -0.408 | 클수록 실패 쪽 |
| `logistic_regression_l1__pool4` | `release_impact_speed_m_s` | 46/60 | 0/60 | 14/60 | 46/60 | +0.385 [+0.000, +0.799] | +0.405 | 클수록 성공 쪽 |
| `logistic_regression_l1__pool4` | `release_drop_height_m` | 5/60 | 0/60 | 55/60 | 5/60 | +0.000 [+0.000, +0.048] | +0.000 | 0 |

## 계수가 모두 0인 바깥 평가 (L1 등)

| 모델 | 모든 계수가 0인 바깥 평가 |
|---|---|
| `logistic_regression_l2__tilt_omega` | 0/60 |
| `shrinkage_lda__tilt_omega` | 0/60 |
| `logistic_regression_l2__tilt_omega_impact` | 0/60 |
| `logistic_regression_l1__pool4` | 1/60 |

## 순열 중요도 (바깥 Test에서 특징 하나를 10번 섞었을 때 AUC 감소의 평균, 바깥 평가 60번)

Test가 7~8개라 AUC 한 칸이 크고, 서로 상관된 특징은 하나만 섞어도 다른 특징이 대신해 감소가 작게 나올 수 있다.

| 모델 | 특징 | 평균 | 중앙값 [5%, 95%] | 최소~최대 | 감소>0 / =0 / <0 |
|---|---|---|---|---|---|
| `logistic_regression_l2__tilt_omega` | `release_object_tilt_deg` | +0.149 | +0.123 [-0.118, +0.421] | -0.253~+0.533 | 49/0/11 (총 60) |
| `logistic_regression_l2__tilt_omega` | `release_palm_omegaxy_mean_rad_s` | +0.049 | +0.054 [-0.154, +0.201] | -0.300~+0.240 | 44/2/14 (총 60) |

## 사전 등록

- **작성 시점**: 2026-12-11, 이 실험의 첫 실행 전. 중첩 교차검증 결과는 아직 보지 않았다.
- **사전에 본 것(낙관 편향 원인)**: physics_feature_check(run_20261211_212636_907848)에서 sim 43개 전체 단변량 방향 AUC를 봤다: 기울기 0.71 [0.55, 0.87], 각속도 0.63, 놓은 높이·착지 속도 0.53, 여유도 S 0.70, 비동기 0.56. 장면 B 구분 AUC는 기울기 0.54, 각속도 0.47, 높이·착지 속도 0.25. 추가로 기울기를 재는 시점과 장면을 바꿔 봤다: t_o−0.5 s 0.68, 놓기 완료 t_r 0.50, 장면 A 0.85, 장면 B 0.60. 따라서 기울기를 주 특징으로 고른 데 43개 라벨이 쓰였고, 고정 특징 모델의 점수는 낙관적이다. 이를 재려고 fold 안에서 고르는 L1 모델을 함께 돌린다.
- **특징 선택 근거**: 기울기 θ0와 각속도 |ω_xy|는 강체 로킹 이론(Housner 1963)이 넘어짐을 정하는 두 초기조건이라 짝으로 넣는다(각속도는 이론 때문에 넣고 단변량 성적 때문에 넣지 않는다). 착지 속도는 세 번째 물리 경로(낙하 충격)지만 장면 B와 강하게 겹쳐(구분 AUC 0.25) 비교 모델에만 넣는다. 놓은 높이는 착지 속도와 거의 같은 정보라 L1 후보에만 넣는다. 여유도 S는 가정 치수에 의존해 빼고, 비동기는 during 태그라 뺀다. 모두 pre 태그. 정의는 src/features/physics.py 그대로이며 바꾸지 않는다(t_o = 닫힘이 꼭대기 대비 90% 아래로 내려가기 직전).
- **단일 기울기 예측**: single__release_object_tilt_deg의 AUC 중앙값은 0.60~0.72 사이일 것이다(전체 데이터 단변량 0.71보다 같거나 조금 낮음).
- **각속도 추가 예측**: logistic_regression_l2__tilt_omega − single 기울기의 AUC 차이 구간은 0을 포함할 것이다.
- **착지 속도 추가 예측**: tilt_omega_impact − tilt_omega 차이 구간은 0을 포함하고, 장면 B 실패 정답률이 오르는 대신 장면 B 성공 정답률이 내려갈 것이다.
- **fold 안 선택 예측**: logistic_regression_l1__pool4의 AUC는 tilt_omega보다 같거나 낮을 것이다(차이 중앙값 ≤ 0). 이 차이가 고정 특징 모델의 낙관 편향 크기의 대략적인 지표다.
- **모델 예측**: shrinkage_lda − logistic_l2(같은 2특징) 차이 구간은 0을 포함할 것이다.
- **계수 방향 예측**: 기울기 계수는 '클수록 실패'(성공 점수에 음수) 방향으로 바깥 평가 60번 중 54번 이상 같을 것이다. 각속도도 '클수록 실패' 방향이지만 안정성(54/60)은 예측하지 않는다.
- **기준선 예측**: tilt_omega의 AUC 구간은 에피소드 번호 기준선 구간과 겹칠 것이다(번호 기준선을 확실히 넘는다고 예측하지 않는다).
- **장면 예측**: 기울기 모델의 정답률은 장면 A가 장면 B보다 높을 것이다.
- **판정 규칙**: 주 지표는 반복별 43개 합산 AUC 중앙값 [5%, 95%]. 기준 모델은 L2 로지스틱 tilt_omega. ① tilt_omega − single 기울기 차이 구간이 0을 포함하면 더 단순한 기울기 단일 모델을 sim 모델로 고른다. ② LDA − L2 차이 구간이 0을 포함하면 L2를 유지한다. ③ 3특징은 tilt_omega 대비 차이 구간 전체가 0보다 클 때만 고른다. ④ 결과를 보고 특징 정의·t_o·모델·임계값·표본을 바꾸지 않는다. 장면 라벨은 해석에만 쓴다.

에피소드별 Test 기록은 각 모델 폴더의 `outer_test_assignments.csv`, 바깥 평가별 지표는 `outer_metrics.csv`.
