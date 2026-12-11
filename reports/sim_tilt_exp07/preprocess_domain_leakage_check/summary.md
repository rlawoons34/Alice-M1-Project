# 공통 전처리 점검 — 기록 주기 불변성과 도메인 누출 (자동 생성 요약)

실행: run_20261211_223903_296846 · 소요 17초 · 스크립트 `src/analysis/preprocess_domain_leakage_check.py` · 전처리 `src/features/preprocess.py`

## 한눈에 보기
- 주기 불변성(같은 real 에피소드를 sim 주기 107.4 ms로 솎음): 공통 전처리 통과 9/10개, 필터 없는 원래 방식 통과 5/10개 (기준 ρ ≥ 0.9, 상대 오차 ≤ 0.25).
- 도메인 누출(분리도 ≥ 0.6): 공통 전처리 8개 [pre1s_palm_speed_mean, pre1s_palm_vz_mean, pre1s_palm_acc_rms, transport_jerk_p95, transport_ldlj_v, transport_sparc_fc3, release_finger_open_rate_peak, release_palm_height_rel], 원래 방식 10개.
- 주기에 강하고 도메인 정보도 약한 특징(다음 단계 공통 모델 후보 풀): pre1s_palm_omega_mean, transport_speed_peak.
- 환경 판별 182/182, 작업 손 판별 182/182 (원본+반전). 공통 전처리 파일당 시간 중앙값 21.9 ms, 최대 41.3 ms(읽기 제외, 판별·필터·FK·미분·이벤트 포함).

## A. 주기 불변성 (real 48개, 30 Hz 값 vs sim 주기로 솎은 값)

| 특징 | 태그 | 공통 ρ | 공통 상대오차 | 공통 솎음/원래 비 | 공통 통과 | 원래 ρ | 원래 상대오차 | 원래 솎음/원래 비 | 원래 통과 |
|---|---|---|---|---|---|---|---|---|---|
| pre1s_palm_speed_mean | pre | 0.994 | 0.04 | 0.99 | O | 0.981 | 0.23 | 0.93 | O |
| pre1s_palm_vz_mean | pre | 0.975 | 0.02 | 0.99 | O | 0.955 | 0.16 | 0.93 | O |
| pre1s_palm_acc_rms | pre | 0.985 | 0.05 | 0.98 | O | 0.702 | 2.11 | 0.41 | X |
| pre1s_palm_omega_mean | pre | 0.998 | 0.03 | 0.99 | O | 0.987 | 0.12 | 0.96 | O |
| transport_speed_peak | pre | 0.995 | 0.04 | 0.98 | O | 0.924 | 0.55 | 0.80 | X |
| transport_jerk_p95 | pre | 0.974 | 0.10 | 0.96 | O | 0.491 | 3.40 | 0.10 | X |
| transport_ldlj_v | pre | 0.988 | 0.05 | 1.00 | O | 0.893 | 2.31 | 0.73 | X |
| transport_sparc_fc3 | pre | 0.971 | 0.06 | 0.99 | O | 0.943 | 0.14 | 0.99 | O |
| release_finger_open_rate_peak | during | 0.917 | 0.26 | 0.96 | X | 0.736 | 1.03 | 0.47 | X |
| release_palm_height_rel | during | 0.997 | 0.02 | 1.01 | O | 0.986 | 0.06 | 1.00 | O |

놓기 시각 차이(솎기 전후) 최대: 공통 0.10 s, 원래 0.10 s. 상대오차 = 중앙값|차이| / IQR(30 Hz 값). 솎음/원래 비 = 에피소드별 비의 중앙값(1이면 크기도 같음).

## B. 도메인 누출 (원본 91개, 특징 하나로 real/sim 가르기)

| 특징 | 공통 AUC(real) | 공통 분리도 | 원래 분리도 | real 중앙값 | sim 중앙값 | 참고: 라벨 AUC real | 참고: 라벨 AUC sim |
|---|---|---|---|---|---|---|---|
| pre1s_palm_speed_mean | 0.95 | 0.90 ⚠ | 0.94 | 0.06784 | 0.03426 | 0.54 | 0.36 |
| pre1s_palm_vz_mean | 0.05 | 0.89 ⚠ | 0.88 | -0.05162 | -0.009077 | 0.47 | 0.54 |
| pre1s_palm_acc_rms | 0.98 | 0.96 ⚠ | 1.00 | 0.2129 | 0.08902 | 0.56 | 0.33 |
| pre1s_palm_omega_mean | 0.79 | 0.58 | 0.65 | 0.2351 | 0.1613 | 0.58 | 0.26 |
| transport_speed_peak | 0.69 | 0.37 | 0.91 | 0.1909 | 0.1697 | 0.60 | 0.38 |
| transport_jerk_p95 | 1.00 | 1.00 ⚠ | 1.00 | 3.279 | 0.979 | 0.64 | 0.39 |
| transport_ldlj_v | 0.05 | 0.90 ⚠ | 1.00 | -10.56 | -8.943 | 0.61 | 0.40 |
| transport_sparc_fc3 | 0.03 | 0.95 ⚠ | 0.97 | -2.265 | -1.747 | 0.59 | 0.59 |
| release_finger_open_rate_peak | 1.00 | 1.00 ⚠ | 1.00 | 4.961 | 0.9734 | 0.34 | 0.51 |
| release_palm_height_rel | 0.00 | 1.00 ⚠ | 0.99 | 0.06051 | 0.1799 | 0.33 | 0.52 |

라벨 AUC는 성공=1 기준(0.5보다 작으면 값이 클수록 실패). 특징 선택에 쓰지 않은 참고값이다.

## C. 손 불변성 (공통 전처리, 원본 vs 좌우 반전 파일)

최대 차이: 4.97e-14, NaN 위치 같음: True → 손을 바꿔도 특징값이 같다.

## D. 환경 판별 규칙 (timestamp 간격 중앙값 < 0.07 s → real)

- 정답 182/182. real 간격 33.3~33.3 ms, sim 106.0~107.4 ms. 경계 70 ms까지 여유: real 36.7 ms, sim 36.0 ms.
- 라벨·물체·손과 무관한 기록 장치 속성 하나만 보므로, 교수 답변(주기는 테스트에서도 유지)이 전제인 한 가장 가볍고 누출 없는 분기 근거다.
- 잡기·놓기 주기 검출 성공(공통, 원본): real 48/48, sim 43/43.

## 해석과 한계
- 주기 불변성은 real을 솎아서만 확인할 수 있다(sim을 30 Hz로 기록한 자료가 없음). 솎은 real은 sim과 같은 주기지만 sim의 추종 오차·잡음은 없다.
- 분리도가 높게 남은 특징은 주기 때문이 아니라 실제 동작 속도·물체·추종 특성 차이일 수 있다. 공통 모델에 넣으려면 도메인별 성공 기준 정규화(카드 5)나 무차원화(카드 1)가 필요하다.
- jerk는 10 Hz·0.7 s 창(7점)에서 3차 미분이라 잡음이 크다(카드 9). 매끄러움 지표는 운반이 2 s 이상인 에피소드만 계산했다.
- 이 표로 모델 특징을 고르지 않는다. 다음 단계(로드맵 3·4)에서 물리 가설로 특징을 정하고 중첩 CV 안에서 평가한다.

## 파일
- `features_long.csv` 모든 에피소드 × 전처리 × 주기의 특징 / `rate_invariance.csv` / `domain_leakage.csv` / `hand_invariance.csv`
- `figures/01_rate_invariance_native_vs_common.png`, `figures/02_domain_separation_by_feature.png` / `run_config.json`
