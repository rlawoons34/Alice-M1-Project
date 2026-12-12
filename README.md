# Alice-M1-Project

한양대학교 ERICA 기계학습 팀프로젝트. Alice M1 로봇이 물체를 집어 상자에 놓을 때 기록한 관절 로그로 동작의 성공·실패를 예측하고, 수행 품질을 0~100점으로 설명하는 방법을 연구한다.

이 저장소에는 원본 CSV와 실험 개요, [Real exp03 실행 방법](#real-exp03-실행), [Sim exp04~07 코드·고정 분할·산점도·보고서와 재실행 방법](analysis/sim/README.md)이 있다. [CLAUDE Sim 전용 모델 exp07(놓기 직전 손 기울기)의 결과·코드 안내](reports/sim_tilt_exp07/README.md)도 있다.

**데모 실행 파일(`run_demo.bat`, `src/predict.py`)과 현재 Sim 모델(기울기 + 잡기 닫힘 최대)은 [여기](reports/sim_closure_demo/README.md)에서 설명한다.** CSV 파일이나 폴더를 넣으면 환경·작업 손을 판별해 성공/실패, 0~100점, 이유를 출력한다.

## 데이터

CSV 한 개가 한 번의 동작에 해당한다. 라벨은 `success=1`, `fail=0`이다.

| 구분 | 1차 Real | 2차 Sim |
|---|---|---|
| 원본 위치 | `dataset/26_2_machinelearning_1st_data_real/` | `dataset/26_2_machinelearning_2nd_data_sim/` |
| 에피소드 | 48개 · 성공 27, 실패 21 | 43개 · 성공 17, 실패 26 |
| 관찰된 주 작업 팔 | 왼팔 | 오른팔 |
| 대표 기록률 | 약 30 Hz | 약 9.3 Hz |
| 측정 상태 / 명령 | `state.*` / `action.*` | `observation.state.*` / `action.*` |

1차 Real은 실패가 앞쪽 에피소드에 몰려 있어(1~21번 중 16개가 실패) 에피소드 번호만으로도 성공·실패가 어느 정도 맞는다. 그래서 식별자 열, 에피소드 번호, 절대 시간, 에피소드 전체 길이는 모델 입력에서 제외하고, 성능은 다수 클래스·에피소드 번호 기준선과 함께 보고한다.

두 데이터셋 모두 관절 상태 26열, 관절 명령 26열, 시간·식별자 5열로 구성된다. 열 순서와 손가락 이름이 달라 헤더 이름으로 대응한다. 도메인 간 파일명이 겹치므로 데이터셋과 파일명을 함께 사용해 에피소드를 식별한다.

Real과 Sim은 수집 환경과 물체 형상이 다르다. Sim에서는 물체가 낙하 중이거나 상자에 놓인 뒤 크게 회전하거나 기울어지면 실패로 판정한다. 데모 입력은 2차 Sim CSV의 열 구조를 따른다.

## 특징을 계산하는 방법

손가락 굽힘과 손바닥 궤적으로 동작 구간을 추정한 뒤 에피소드당 특징 벡터 한 행을 만든다. 손바닥 위치와 방향은 관절각과 URDF 기반 순기구학으로 계산하며, 기준 좌표계는 로봇 몸통인 `torso_link`다.

| 관찰량 | Real Strict5 특징 ID | GPT Sim 시간 기준 특징 ID | 의미 |
|---|---|---|---|
| 접근 중 추종 오차 | `approach_track_err_std` | `approach_right_arm_tracking_norm_std_rad` | 팔 7관절의 명령−측정 오차 크기가 시간에 따라 얼마나 변하는지 나타낸다(rad). |
| 잡기·들기 중 손가락 차이 | `novel_finger_sync_at_grasplift_mean` | `grasplift_right_four_finger_spread_mean_rad` | 네 손가락 굽힘각 절댓값의 손가락 간 표준편차를 시간 평균한다(rad). |
| 들기 중 손 닫힘 기울기 | `novel_lift_closure_slope` | `lift_right_hand_closure_slope_rad_s` | 손 6관절의 평균 닫힘이 증가하거나 감소하는 속도다. Real은 rad/frame, GPT Sim은 실제 시간 기준 rad/s다. |
| 운반 중 손바닥 Y속도 | `carry_right_vy_mean` | `carry_right_palm_signed_vy_mean_m_s` | 운반 구간에서 손바닥의 부호 있는 좌우 평균속도를 구한다(m/s). |
| 놓은 직후 최대 회전속도 | `novel_post_release_omega_max` | `postrelease_right_palm_omega_max_040s_rad_s` | 열림 직후 손바닥 회전속도 크기의 최댓값이다(rad/s). Real은 최대 12프레임, GPT Sim은 0.40초를 관찰한다. |

Sim exp05~07에서는 오른팔·오른손의 동작을 에피소드당 185개 특징으로 요약했다. [7개 종류별 개수와 측정 방법, 43개 에피소드의 특징값](analysis/sim/README.md#sim-185개-특징의-구성)

처음 네 특징은 놓기 전(원인), 다섯 번째는 놓은 뒤(결과) 값이다. `strict4_pre`는 놓기 전 네 특징만 쓰며, 품질 점수에는 놓기 전 특징만 사용한다. CLAUDE의 Sim 이식은 오른팔 Y축을 좌우 대칭으로 바꾸고 들기 기울기를 30 Hz 환산 프레임당 변화량으로 계산한다. GPT Sim 구현은 몸통 Y축의 원래 부호와 실제 시간을 사용한다.

초기 실험에서는 잡기 완료 대비 손 열림 시작의 손바닥 상대 높이(m)와, 잡기 완료부터 손 열림 직전까지의 손바닥 평균 Y속도(m/s)도 평가했다.

## 군집과 수행 품질

기존 연구 코드에는 K-means 군집과 잠정 품질 점수 `Q_motion`의 초기 구현이 있다. `Q_motion`은 학습 데이터의 기준 분포에서 구한 움직임 매끄러움(SPARC) 백분위와 중단 비율의 역백분위를 같은 가중치로 합쳐 0~100점으로 표시한다. 성공 확률은 별도로 출력한다. 독립적인 사람 품질 평가와 통합 데모 검증은 남아 있다.

## Real exp03 실행

Real 48개에서 Strict5(5개)와 strict4_pre(놓기 전 4개)를 L2 로지스틱·축소 LDA로 비교하는 반복 중첩 교차검증(바깥 층화 6-fold × 10회, seed 0)이다. 저장소 밖의 폴더를 참조하지 않으며, 모든 경로는 저장소 루트 기준이다.

```text
├── dataset/26_2_machinelearning_1st_data_real/   # Real 원본 CSV (읽기 전용)
├── data/
│   ├── splits/            # 에피소드 목록(development 40 + test 8, 염승민 저장소 a9b63db). exp03은 목록으로만 사용
│   ├── annotations/       # 실패 유형 라벨(결과를 나눠 보는 데만 사용, 모델 입력 금지)
│   └── reference/         # Strict5 기준값(김세민 저장소 cfde247, 48개 × 5특징)
├── experiments/claude/    # 실험 설정 JSON
├── src/
│   ├── run_experiment.py          # 실험 실행
│   ├── check_strict5_reference.py # 특징값을 기준값과 대조
│   ├── compare_runs.py            # 두 실행 결과 CSV 대조
│   ├── make_report.py             # 실행 결과 → PDF 보고서(report/)
│   └── experiment/ features/ robot/ models/ training/ visualization/ reporting/
├── tests/
└── output_v2/             # 실행 결과(Git 제외)
```

설치와 실행(Windows PowerShell, 저장소 루트에서). `-E`는 PC에 설정된 `PYTHONPATH`를 무시해 다른 Python의 패키지가 섞이지 않게 한다.

```powershell
py -3.13 -m venv .venv                                   # Python 3.13.14
.\.venv\Scripts\python.exe -E -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -E -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -E src/check_strict5_reference.py
.\.venv\Scripts\python.exe -E src/run_experiment.py experiments/claude/exp03__5feat_strict5__shrink-lda_vs_logreg-l2__repeated-nested-cv.json
.\.venv\Scripts\python.exe -E src/make_report.py --latest   # 선택: PDF 보고서
```

결과는 `output_v2/exp03__5feat_strict5__shrink-lda_vs_logreg-l2__repeated-nested-cv/run_<시각>/`에 생기며 `comparison.md`부터 읽는다.

이식 검증(2026-12-04, Linux, Python 3.13.14·scikit-learn 1.7.2, 팀프로젝트 폴더가 없는 위치에 저장소만 복사해 위와 같은 명령으로 실행. 기존 결과는 Windows 실행):

- 테스트 16개 통과
- Strict5 특징값 48개 × 5개가 기준값과 최대 절대차 5.4e-14 이내로 일치(허용 1e-6)
- 기존 exp03 실행과 비교해 바깥 fold 배정 480행, 11개 항목의 에피소드별 예측 5,280행이 모두 같음. 결정 점수 차이는 최대 1.2e-13

## 기존 실험 환경

- GPT exp02~04 — Windows, Python 3.10.11, scikit-learn 1.7.2
- CLAUDE — Windows, Python 3.13.14, scikit-learn 1.7.2

공통 분할은 염승민 팀원의 `onlymi/alice-action-project`를, Strict5 정의는 김세민 팀원의 `diagolden-k/Alice-M1-pick-place-analysis`를 참고했다.
