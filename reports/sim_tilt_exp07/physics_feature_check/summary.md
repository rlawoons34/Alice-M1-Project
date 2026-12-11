# 무차원 물리 특징 점검 (자동 생성 요약)

실행: run_20261211_223407_190351 · 소요 219초 · 스크립트 `src/analysis/physics_feature_check.py` · 특징 `src/features/physics.py`

물체 치수는 **가정값**(data/reference/object_dimensions.json). real=tumbler 폭 7 cm·높이 20 cm → α 19.3°, θ̇_max 2.79 rad/s, pR 0.88 m/s; sim=cube 폭 5 cm·높이 5 cm → α 45.0°, θ̇_max 11.04 rad/s, pR 0.51 m/s

## 한눈에 보기
- 방향 가설 지지(95% 구간 하한 > 0.5): real 1개 ['release_drop_height_m'], sim 3개 ['release_object_tilt_deg', 'release_object_tilt_ratio', 'release_topple_margin_S'], 합친 91개 4개 ['release_object_tilt_deg', 'release_drop_height_m', 'release_impact_speed_m_s', 'release_impact_speed_ratio'].
- 여유도 S 방향 AUC: real 0.44 [0.28, 0.61], sim 0.70 [0.54, 0.86], 합침 0.44. 치수 27조합에서 합친 AUC 범위 0.44~0.46.
- 무차원화가 두 도메인을 한 척도에 올렸는지(합친 91개 real/sim 분리도, 낮을수록 같은 척도): object_tilt_deg 1.00→0.51, palm_omegaxy_mean_rad_s 0.97→1.00, impact_speed_m_s 1.00→1.00, finger_async_s 0.97→1.00.
- 주기 불변성 통과 8/10, 손 교체 최대 차이 1.4e-14. 계산 실패·경고 0건.
- 기준선(에피소드 번호, 작을수록 실패) 방향 AUC: real 0.74, sim 0.34.

## 1. 도메인별 단변량 방향 AUC (가설 방향으로 실패 맞히기, 부트스트랩 95% 구간)

| 특징 | 태그 | 실패 쪽 | real AUC [95%] | sim AUC [95%] | 합친 91 AUC [95%] | real/sim 분리도 | 번호 상관 real / sim | sim 장면 B AUC |
|---|---|---|---|---|---|---|---|---|
| release_object_tilt_deg | pre | high | 0.46 [0.29, 0.63] | 0.71 [0.55, 0.87] ✓ | 0.62 [0.50, 0.73] ✓ | 1.00 | -0.13 / +0.16 | 0.54 |
| release_palm_omegaxy_mean_rad_s | pre | high | 0.46 [0.29, 0.64] | 0.63 [0.44, 0.79] | 0.44 [0.32, 0.55] | 0.97 | +0.12 / +0.02 | 0.47 |
| release_drop_height_m | pre | high | 0.67 [0.50, 0.83] ✓ | 0.53 [0.35, 0.70] | 0.64 [0.52, 0.75] ✓ | 1.00 | -0.52 / -0.32 | 0.25 |
| release_impact_speed_m_s | pre | high | 0.67 [0.49, 0.82] | 0.53 [0.34, 0.70] | 0.64 [0.51, 0.75] ✓ | 1.00 | -0.52 / -0.32 | 0.25 |
| release_finger_async_s | during | high | 0.28 [0.14, 0.43] | 0.56 [0.39, 0.74] | 0.53 [0.41, 0.65] | 0.97 | +0.75 / +0.57 | 0.80 |
| release_object_tilt_ratio | pre | high | 0.46 [0.30, 0.63] | 0.71 [0.54, 0.86] ✓ | 0.58 [0.46, 0.69] | 0.51 | -0.13 / +0.16 | 0.54 |
| release_palm_omegaxy_ratio | pre | high | 0.46 [0.30, 0.62] | 0.63 [0.46, 0.81] | 0.43 [0.32, 0.55] | 1.00 | +0.12 / +0.02 | 0.47 |
| release_impact_speed_ratio | pre | high | 0.67 [0.50, 0.82] | 0.53 [0.35, 0.70] | 0.64 [0.52, 0.75] ✓ | 1.00 | -0.52 / -0.32 | 0.25 |
| release_finger_async_ratio | during | high | 0.28 [0.14, 0.45] | 0.56 [0.39, 0.73] | 0.54 [0.41, 0.66] | 1.00 | +0.75 / +0.57 | 0.80 |
| release_topple_margin_S | pre | low | 0.44 [0.28, 0.61] | 0.70 [0.54, 0.86] ✓ | 0.44 [0.33, 0.57] | 1.00 | +0.09 / -0.08 | 0.53 |

✓ = 구간 하한 > 0.5. 같은 도메인 안에서 원시값과 무차원값(예: tilt_deg와 tilt_ratio)의 AUC는 같다(상수로 나눔). 장면 B AUC가 0.5에서 멀면 그 특징은 sim 장면(빨강/초록 큐브, 수집 시기)과 겹친다.

### 성공·실패 중앙값

| 특징 | real 성공 | real 실패 | sim 성공 | sim 실패 |
|---|---|---|---|---|
| release_object_tilt_deg | 11.6 | 11.1 | 31.8 | 34.2 |
| release_palm_omegaxy_mean_rad_s | 0.215 | 0.227 | 0.0448 | 0.0553 |
| release_drop_height_m | 0.0594 | 0.0941 | 0.188 | 0.188 |
| release_impact_speed_m_s | 1.08 | 1.36 | 1.92 | 1.92 |
| release_finger_async_s | 0.00686 | 0.00343 | 0.0766 | 0.0775 |
| release_object_tilt_ratio | 0.604 | 0.577 | 0.706 | 0.76 |
| release_palm_omegaxy_ratio | 0.077 | 0.0812 | 0.00406 | 0.00501 |
| release_impact_speed_ratio | 1.22 | 1.54 | 3.77 | 3.77 |
| release_finger_async_ratio | 0.0572 | 0.0286 | 1.1 | 1.12 |
| release_topple_margin_S | 0.804 | 0.821 | 0.984 | 0.979 |

## 2. 주기 불변성 (real 48개를 sim 주기 107.4 ms로 솎음)

| 특징 | ρ | 상대오차 | 통과 |
|---|---|---|---|
| release_object_tilt_deg | 0.984 | 0.03 | O |
| release_palm_omegaxy_mean_rad_s | 0.983 | 0.03 | O |
| release_drop_height_m | 0.995 | 0.01 | O |
| release_impact_speed_m_s | 0.995 | 0.01 | O |
| release_finger_async_s | 0.696 | 0.30 | X |
| release_object_tilt_ratio | 0.984 | 0.03 | O |
| release_palm_omegaxy_ratio | 0.983 | 0.03 | O |
| release_impact_speed_ratio | 0.995 | 0.01 | O |
| release_finger_async_ratio | 0.696 | 0.30 | X |
| release_topple_margin_S | 0.984 | 0.03 | O |

## 3. 손 불변성 (원본 vs 좌우 반전 파일)

- real: 최대 차이 0.0e+00, NaN 위치 같음 True, 검출 손 원본 left → 반전 right
- sim: 최대 차이 1.4e-14, NaN 위치 같음 True, 검출 손 원본 right → 반전 left

## 4. 물체 치수 민감도 (27조합, 무차원 특징만 재계산)

| 지표 | 최소 | 중앙값 | 최대 |
|---|---|---|---|
| S__real | 0.42 | 0.44 | 0.47 |
| S__sim | 0.70 | 0.70 | 0.70 |
| release_topple_margin_S__pooled | 0.44 | 0.44 | 0.46 |
| release_object_tilt_ratio__pooled | 0.53 | 0.58 | 0.63 |
| release_impact_speed_ratio__pooled | 0.64 | 0.64 | 0.64 |
| release_object_tilt_ratio__domain_sep | 0.13 | 0.51 | 0.95 |
| release_impact_speed_ratio__domain_sep | 1.00 | 1.00 | 1.00 |
| S_floored_frac__real | 0.00 | 0.02 | 0.29 |
| S_floored_frac__sim | 0.00 | 0.00 | 0.00 |

S__real·S__sim = 각 도메인 안의 S 방향 AUC(치수가 바뀌면 S의 비선형 때문에 조금 달라진다). S_floored_frac = θ₀ ≥ α라 S가 하한 −1로 잘린 비율.

## 해석할 때 주의
- 물체 기울기를 '잡은 뒤 손바닥이 기운 각'으로 대신했다. 쥐는 동안 물체가 손 안에서 미끄러지거나 돌면 틀린다.
- 치수는 가정이다. 같은 도메인 안의 순위·AUC는 치수와 무관하지만, S와 두 도메인을 합친 비교는 치수에 따라 달라진다(4절).
- 텀블러는 원통, 큐브는 정육면체지만 2D 직사각 블록으로 근사했다. 미끄러짐·튐(큐브 충돌, 카드 2)은 이론에 없다.
- sim 라벨은 재판정 전 원래 라벨이다. 단변량 AUC는 표본이 작아(실패 21·26개) 구간이 넓다. 이 표로 특징을 고르지 않는다.

## 파일
- `features.csv`(원본·반전·솎음 전부) / `univariate_auc.csv` / `rate_invariance.csv` / `hand_invariance.csv` / `dimension_sensitivity.csv`
- `figures/01_stability_plane.png`, `figures/02_dimensionless_by_domain_label.png` / `run_config.json`
