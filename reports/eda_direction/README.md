# real vs sim 성공-실패 방향 EDA (2026-12-06)

모델 학습 없이 원본 데이터만으로 본 결과다. 표본은 real 48개(성공 27 / 실패 21, 왼팔)와 sim 43개(성공 17 / 실패 26, 오른팔)다.

## 결론

1. **데이터는 성공/실패보다 도메인(real/sim)으로 훨씬 크게 갈린다.** 도메인 차이를 걷어내도 성공/실패 신호는 약하다.
2. **공통 특징 27개에서 real과 sim의 성공-실패 방향은 일치한다는 증거가 없다.** 대부분은 한 도메인 안에서도 방향이 정해지지 않는다.
3. **김세민 Strict5 5개는 real에서는 강하게 갈리지만(|d| 1.0~1.3), sim에서는 4개의 부호가 반대이고 1개는 0 근처다.** real에서 고른 특징의 방향은 sim으로 옮겨가지 않는다.

## 확인한 것

| 분석 | 결과 | 그림 |
|---|---|---|
| Cohen's d + Cliff's delta, 27개 | d_real–d_sim 상관 r = 0.12. 라벨을 섞었을 때 95% 범위가 −0.45~0.47이므로 우연과 구분되지 않음(p = 0.62). 부호 일치 13/27. 판정은 방향 미정 21, 한쪽만 확정 5, 확정 반전 1(`post_disp`, 놓은 뒤 특징) | `out/fig1`, `out/fig2` |
| Strict5, 같은 구현(A) | real은 5개 모두 CI가 0을 넘지 않음. sim은 4개 부호 반대이고, `novel_post_release_omega_max`는 확정 반전. Codex `sim_right_time5` 값(B)으로도 결론 같음 | `out_strict5/fig1~3` |
| 놓기 시각 정렬 궤적 | 놓은 직후 팔 속력이 real은 성공 > 실패, sim은 실패 > 성공. sim 실패는 놓기 직전 0.5초 동안 속력·추종오차가 더 큼 | `out_more/fig1` |
| 도메인 판별 AUC | 32개 중 23개가 AUC 0.8 초과(중앙값 0.94). 도메인 안 라벨 AUC 중앙값은 0.6 | `out_more/fig2` |
| ECDF + KS, Strict5 | real은 5개 모두 p ≤ 0.007. sim은 5개 모두 p > 0.05 | `out_more/fig3` |
| PCA, 32개 | 전체 표준화하면 PC1(분산 52%)의 96%가 도메인으로 설명됨. 도메인별로 표준화하면 PC1·PC2의 라벨 η² ≈ 0.01 | `out_more/fig4` |

- 팔 확인: real은 48개 전부 왼팔·왼손이 작업 팔이다(오른손 닫힘 범위 0). sim은 43개 전부 오른팔·오른손이 작업 팔이다.
- Strict5의 real 값은 세민님 기준값(`data/reference/strict5_semin_cfde247.csv`)과 오차 1e-13 이내로 같다.

## GPT exp09(`analysis/sim/runs/20261206_142046_095466/`)와의 관계

같은 질문을 다른 방식으로 본 결과이고, 결론은 같은 방향이다. 예를 들어 접근 중 추종오차 변동은 real −1.26 / sim −0.26, 놓은 뒤 최대 각속력은 +1.28 / −0.68이다.

차이점은 세 가지다.

| | exp09 | 이 분석 |
|---|---|---|
| 표본 | 개발셋만 (real 40, sim 34) | 전체 (real 48, sim 43) |
| 특징 공식 | 초 단위 공식(exp05) | Strict5 원안 이식 |
| 손바닥 y 좌표 | 좌우 반전 없이 +Y = 왼쪽 | 오른팔을 거울 변환 |

그래서 운반 y속도의 sim 부호는 두 분석에서 뜻이 다르다.

## 해석 (검증 안 됨)

- 도메인마다 표본이 약 45개라서 |d| < 0.6인 효과는 방향을 구분할 수 없다.
- Strict5는 real 데이터를 보고 고른 특징이므로 real 쪽 d는 부풀려져 있을 수 있다(선택 편향).
- 같은 이름의 특징이 도메인마다 다른 현상을 재고 있을 수 있다. 예를 들어 sim의 추종오차는 real의 약 10배다.

## 정의와 한계

- 전처리:
  - 활성 팔은 손가락 4개 평균 닫힘의 범위로 고른다.
  - 오른팔은 sh_r, sh_y, wr_y, wr_r 부호를 반전한다. wr_y 반전은 아직 검증하지 않았다.
  - 10Hz로 보간하고, 닫힘은 에피소드 안에서 0~1로 정규화한다.
  - 놓기 = 마지막 지속 닫힘 구간 뒤 닫힘 ≤ 0.25가 0.3초 지속되기 시작하는 시점.
  - 구간은 초 단위로 자른다. 식별자, 절대 시간, 에피소드 길이는 쓰지 않는다.
- 27개 특징은 관절 공간만 쓴다(FK 미사용). `n_cycles`와 `pre_still_frac`는 real에서 분산이 0이라 뺐다.
- 판정 기준: d와 Cliff 모두의 부트스트랩 95% CI(2000회)가 0을 넘지 않을 때만 "확정"으로 본다.
- 궤적 그림의 |z| > 2 표시는 다중비교 보정을 하지 않았으므로 참고용이다.

## 실행 (저장소 루트에서, 이 순서로)

```
python reports/eda_direction/cohens_d_real_vs_sim.py
python reports/eda_direction/strict5_direction_real_vs_sim.py
python reports/eda_direction/eda_more_real_vs_sim.py
```

필요한 것: numpy, pandas, matplotlib. real은 `dataset/26_2_machinelearning_1st_data_real2sim_fmt`가 있으면 그것을, 없으면 원본 열 이름을 바꿔 읽는다. B는 `analysis/sim/runs/*/sim_episode_features.csv`가 있을 때만 만든다.

## 교수님이 물을 만한 질문

1. 방향이 정해지지 않은 것은 도메인 차이 때문인가, 표본이 작아서인가?
2. real에서 고른 특징의 real 효과 크기를 믿을 수 있나? 선택 편향은 어떻게 뺐나?
3. 도메인을 AUC 0.94로 구분하는 특징을 넣은 혼합 모델은 실제로 무엇을 배우나?

## 추가: real·sim 같은 방향 특징 (dev 74개, 2026-12-06)

`same_direction_dev74.py` → `out_same_direction/`. `shared/splits/mixed91_v1`의 dev 74개만 사용했다(holdout 17개는 사용하지 않음).

- 결론: 양쪽 모두 확정(A)된 특징은 0개다. 부호가 같은 특징은 32개 중 14개로, 라벨을 섞었을 때의 기대치 16개(95% 범위 10~22)와 다르지 않다.
- 등급: A 0, B(한쪽만 확정) 3, C(양쪽 미정) 11, 부호 반대 18.
- 100개 외부 훈련 fold에서 부호가 같은 비율이 89% 이상인 놓기 전 특징 8개: `delta_posture_sh_y`, `delta_posture_sh_r`, `approach_track_err_std`, `delta_posture_wr_y`, `pre_posture_wr_y`, `track_err_transport`, `transport_grip_sd`, `transport_speed_med`. 8개 모두 도메인 판별 AUC가 0.82 이상이다.
- 주의: 이 목록을 미리 고정해 모델에 넣으면 누수가 된다. 각 외부 훈련 fold 안에서 같은 규칙을 다시 적용한다.
- 실행: `python reports/eda_direction/same_direction_dev74.py` (앞의 두 스크립트를 먼저 실행해야 한다)
- 이 규칙으로 분류한 결과는 `reports/classify_same_direction/README.md`에 있다.

## 스크립트별 판단 방법

| 스크립트 | 입력 | 출력 |
|---|---|---|
| `cohens_d_real_vs_sim.py` | `dataset/` 원본 CSV 91개 | `out/` (27개 특징표, d·Cliff 표) |
| `strict5_direction_real_vs_sim.py` | 원본 CSV 91개 + `src/features/strict5.py` | `out_strict5/` (Strict5 값, 방향표) |
| `eda_more_real_vs_sim.py` | 원본 CSV + `out/`, `out_strict5/` | `out_more/` (궤적, 도메인 AUC, KS, PCA) |
| `same_direction_dev74.py` | `out/`, `out_strict5/` + `shared/splits/mixed91_v1` | `out_same_direction/` |
| `../classify_same_direction/classify_same_direction.py` | 위 두 특징표 + 분할표 + 원본 CSV 시간열 | `../classify_same_direction/out/` |

### `cohens_d_real_vs_sim.py`: 27개 특징과 방향

- 작업 팔: 손가락 4개(index, middle, ring, pinky) 평균 닫힘의 범위가 큰 쪽이다. 데이터에 팔 정보가 없고, real은 왼팔, sim은 오른팔이기 때문이다. 엄지는 real↔sim 열 대응이 확정되지 않아 뺐다.
- 거울 변환: 오른팔이면 sh_r, sh_y, wr_y, wr_r의 부호를 바꾼다. 좌우 대칭에서 부호가 바뀌는 축(roll·yaw)이다. pitch 축(sh_p, el_p, wr_p)은 그대로 둔다. wr_y 반전은 검증하지 않았다.
- 시간: 실제 timestamp로 10 Hz 격자에 선형 보간한 뒤 미분한다. real 30 Hz와 sim 약 9.3 Hz를 같은 간격으로 맞추고, 구간을 프레임 수가 아니라 초로 자르기 위해서다.
- 닫힘 c: 손가락 4개 평균을 에피소드 안에서 0~1로 정규화한다. 도메인마다 손가락 각도 범위가 달라서다.
- 잡기·놓기 검출: c ≥ 0.55가 0.3초 이상 이어진 마지막 구간을 잡기로 본다. 그 뒤 c ≤ 0.25가 0.3초 이상 이어지기 시작한 시각이 놓기 t_r이다. 두 임계값 사이를 비워 흔들림에 반응하지 않게 했다. 0.3초 조건은 짧은 깜빡임을 거르기 위한 것이다. 마지막 구간을 쓰는 이유는 다시 잡는 경우에 최종 놓기를 보기 위해서다.
- 구간(초): 잡기 직후 [t_g, t_g+0.5], 운반 [t_g+0.5, t_r−1], 놓기 직전 [t_r−1, t_r), 놓은 뒤 [t_r, t_r+1]. 운반·놓기 직전 구간이 5점(0.5초) 미만이면 특징을 비운다.
- 특징: 관절 공간만 쓴다. 놓기 직전 자세와 잡기→놓기 자세 변화(관절 7개), 손목 범위, 속도비, 운반 속력·저크, 쥠 흔들림, 추종오차 ‖action − state‖, 놓은 뒤 3개다. 이름이 `post_`인 것은 놓은 뒤(결과) 특징이다. 식별자, 절대 시간, 에피소드 길이는 쓰지 않는다(`carry_duration_s`는 잡기~놓기 시간이다).
- 방향 판정: Cohen's d(평균 차/합동 SD)와 Cliff's delta(순위 기반)를 같이 본다. d는 이상값에, Cliff는 분포 모양에 덜 민감해서 둘이 같은 결론일 때만 믿는다. "확정"은 도메인 안 부트스트랩 2000회의 95% CI가 d와 Cliff 모두 0을 넘지 않는 경우다.
- 우연 기준: 도메인 안에서 라벨을 1000번 섞어 d_real–d_sim 상관의 분포를 만든다.

### `strict5_direction_real_vs_sim.py`: Strict5 5개

- 김세민 저장소(cfde247) 정의를 `src/features/strict5.py` 한 구현으로 두 도메인에 적용한다(A). real 값은 기준값과 1e-13 이내로 같음을 확인한다.
- 구간 분할은 원 코드의 프레임 상수를 "30 fps 기준 프레임 수"로 보고 실제 fps(1/프레임 간격 중앙값)로 환산한다. 놓은 뒤 창은 30 fps 기준 12프레임(약 0.4초)이다. 길이 비율 상수(t//80 등)는 원 정의대로 두었다. 오른팔은 FK 손바닥 y 부호를 바꾼다(작업 팔 기준 좌표).
- 확정·판정 기준은 위와 같다. B는 real = 세민 기준값, sim = Codex 저장값으로 같은 판정을 반복한 대조다. 구현 차이로 결론이 바뀌는지 보기 위한 것이다.

### `eda_more_real_vs_sim.py`: 추가 EDA 4종

- 궤적: 위와 같은 전처리 후 놓기 시각에 맞춰 −4~+2초를 평균한다. 성공-실패 차가 Welch |z| > 2인 지점을 표시하지만, 다중비교 보정이 없으므로 참고용이다.
- 도메인 판별 AUC: 특징 하나로 real과 sim을 가르는 AUC, max(AUC, 1−AUC)다. 0.8을 넘으면 그 특징은 도메인을 강하게 드러낸다고 본다(설계안 경고선). 같은 특징의 도메인 안 라벨 AUC와 나란히 비교한다.
- KS: Strict5 성공·실패 ECDF의 최대 간격 D와 순열 2000회 p다. 평균 차만 보는 d를 보완하려고 분포 전체를 비교한다.
- PCA: 전체 표준화와 도메인별 표준화를 비교한다. 축 점수가 도메인/라벨로 얼마나 설명되는지 η²로 잰다.

### `same_direction_dev74.py`: 같은 방향 특징

- dev 74개만 쓴다. 91개 값은 참고 열로만 붙인다.
- 같은 방향: d 부호와 Cliff 부호가 각각 real과 sim에서 같다. 등급은 A(양쪽 확정), B(한쪽 확정), C(양쪽 미정), X(부호 반대)다. "확정"의 정의는 위와 같다.
- 우연 기대치: 도메인 안 라벨 순열 1000회. 순열마다 부트스트랩을 돌리면 너무 오래 걸려서, 순열에서는 |d| > 1.96·SE(근사 표준오차)로 유의를 대신 판정한다.
- fold 안정성: 100개 외부 훈련셋 각각에서 d 부호가 real과 sim에서 같은 비율이다. 목록을 미리 고정하지 않고 fold 안에서 다시 고를 때 얼마나 흔들리는지 보려는 것이다.

### `classify_same_direction.py`: 분류 검증

- 라우터: 원본 CSV timestamp 간격의 중앙값이 0.07초 미만이면 real, 아니면 sim이다. real 0.033초와 sim 약 0.107초의 중간값으로 정했다. 데모 데이터에 출처가 없어서 필요하다.
- 선택 규칙: 각 외부 훈련셋(그리고 각 내부 훈련셋) 안에서 d와 Cliff 부호가 real과 sim에서 모두 같은 특징만 남긴다. 남는 것이 없으면 d 부호가 같은 특징 중 min(|d_real|, |d_sim|)이 가장 큰 1개를 쓰고, 그것도 없으면 전체를 쓴다. 이번 실행에서는 대체 규칙이 한 번도 쓰이지 않았다.
- 전처리·모델: 도메인별 훈련 중앙값 대체와 도메인별 표준화를 한다. 도메인 판별 AUC가 높아서 공통 표준화를 하면 도메인 차이가 라벨 신호를 덮기 때문이다. 그다음 L2 로지스틱(balanced)을 쓴다. C는 내부 3 fold의 (real BA + sim BA)/2로 고르고, 동점이면 작은 C를 쓴다. 표본이 적어 강한 규제 쪽으로 기울게 한 것이다.
- 비교: 같은 파이프라인에 특징 집합만 바꾼 M2(32개), M3(Strict5)를 둔다. 상수 기준선과 도메인별 에피소드 번호 기준선(참고용 누수 점검)도 함께 본다.
