# Sim exp04~07 재실행

## exp09 · Real과 Sim 작업 손의 특징 영향도

Real 왼손과 Sim 오른손의 65개 특징을 같은 시간창으로 측정했다. 각 환경의 개발 에피소드에서 별도로 학습한 모델의 표준화 계수, 성공·실패 평균 차이, 검증 균형 정확도 기준 순열 중요도를 비교한다. 보고서 후반에는 기존 Sim 고정 시험 9개에서 오판을 이끈 특징을 에피소드별로 정리했다.

[한국어 결과보고서](runs/20261206_142046_095466/real_sim_report.md) · [통합 요약 그림](runs/20261206_142046_095466/real_sim_overview.png) · [전체 65개 통합 그림](runs/20261206_142046_095466/real_sim_all_features.png)

아래 가상환경 설치 후 `analysis/sim`에서 `..\..\.venv-sim\Scripts\python.exe -E -s -B -X utf8 -m src.experiment.run_real_sim_influence`로 재실행한다. 보관한 결과를 검증하려면 같은 명령 뒤에 `--verify runs/20261206_142046_095466`을 붙인다.

## exp04~07 실행 환경과 절차

저장소 루트에서 Windows PowerShell과 64비트 Python 3.10을 사용한다. 최초 실험 환경은 Python 3.10.11이며, 한국어 산점도는 Windows의 맑은 고딕을 사용한다. 가상환경과 패키지 설치 후 마지막 줄을 실행할 때마다 새 배치 두 개를 만든다.

```powershell
python -m venv .venv-sim
.\.venv-sim\Scripts\python.exe -I -m pip install -r .\analysis\sim\requirements-sim.txt
powershell -NoProfile -ExecutionPolicy Bypass -File .\analysis\sim\run_sim.ps1 -Python .\.venv-sim\Scripts\python.exe
```

Python에서 직접 실행하려면 저장소의 `analysis/sim`을 현재 디렉터리로 두고 `..\..\.venv-sim\Scripts\python.exe -E -s -B -X utf8 -m src.experiment.run_sim`을 실행한다.

| 실험 | 학습과 검증 | 확인할 결과 |
|---|---|---|
| exp04 | Sim 43개의 외부 층화 5분할과 내부 3분할. 다섯 특징을 모두 측정한 에피소드에 LDA·L1·L2 적용 | `comparison.md`, 모델별 `oof_predictions.csv`, 원단위 특징 쌍과 오분류 산점도 |
| exp05 | 개발 34개에서 185개 특징의 그룹 비교 | `report/exp05_sim_report.md` |
| exp06 | 같은 개발 분할에서 물리적 조합 8쌍과 시드 204의 무작위 짝짓기를 합친 고유 194쌍 비교 | `report/exp06_sim_report.md` |
| exp07 | 내부 검증에서 상위 특징 쌍에 하나를 추가하거나 제거. 개발 34개로 최종 조합을 잠근 뒤 시험 9개 평가 | `report/exp07_sim_report.md`, `report/sim_summary_report.md`, 시험 예측 CSV |

입력 CSV는 저장소의 `dataset/26_2_machinelearning_2nd_data_sim`, 기구학은 `assets/alice_m1.urdf`, 분할은 `data/splits`에서 읽는다. Real CSV는 원래 특징 추출기 40행 × 5열의 회귀 검증에만 쓴다. exp05~07은 방금 생성한 exp04 특징표에서 같은 다섯 열의 값을 검산한 뒤 학습한다. 검산에는 에피소드 ID와 특징값만 읽는다. exp04에서 43개를 먼저 살펴본 이력이 있으므로 마지막 9개의 결과를 새로운 수집 환경에서의 성능으로 일반화할 수 없다.

## Sim 185개 특징의 구성

Sim CSV 한 파일은 한 번의 집기·운반·놓기 동작이다. exp05~07의 특징표는 **43개 에피소드(행) × 185개 특징(열)**이며, 에피소드 ID·분할·성공/실패 라벨은 별도 열이다. 개발 34개와 보류시험 9개가 모두 포함된다. 특징의 개수와 각 특징을 실제로 측정한 에피소드 수는 따로 센다.

| 종류 (특징 사전 그룹) | 개수 | 무엇을 측정했나 | 대표 특징 ID | 단위·구간 |
|---|---:|---|---|---|
| 기존 다섯 물리량 (`strict5`) | 5 | 접근 중 오른팔 추종오차 변동, 잡기·들기 중 네 손가락 굽힘 차이, 들기 중 손 닫힘 기울기, 운반 중 손바닥 Y속도, 손을 연 직후 손바닥 최대 각속도 | `postrelease_right_palm_omega_max_040s_rad_s` | rad, rad/s, m/s. 각 동작 구간 및 개방 직후 0.40초 |
| 동작 구간 지속시간 (`phase`) | 6 | 접근·잡기·들기·운반·놓기·후퇴에 각각 걸린 시간 | `approach_duration_s` | s. 원본 timestamp로 계산 |
| 오른손바닥 운동 (`palm`) | 45 | 몸통 기준 손바닥의 속력·가속도·저크(가속도의 시간 변화율)의 평균과 표준편차 42개, 전체 경로 길이와 Y·Z 변위 3개 | `carry_palm_speed_mean` | m/s, m/s², m/s³, m. 전체 및 여섯 구간 |
| 오른팔 관절 운동과 추종오차 (`arm`) | 55 | 7관절 속도·가속도·저크·명령과 실측 간 오차의 벡터 크기를 평균과 표준편차로 요약. 접근 중 추종오차 표준편차는 위 `strict5`에서 한 번 집계 | `global_arm_tracking_mean` | rad/s, rad/s², rad/s³, rad. 전체 및 여섯 구간 |
| 구간별 오른손 닫힘 (`hand`) | 14 | 매 시각 여섯 채널의 측정각 절댓값을 평균한 뒤, 전체 및 여섯 구간 각각에서 시간 평균과 표준편차를 계산 | `grasp_hand_closure_mean` | rad. 7개 구간 집계 × 2개 통계 |
| 손가락 채널별 개방 동작 (`fingers`) | 48 | 검지·중지·약지·새끼·엄지·엄지 보조축마다 개방 전 평균각·각도 변동·추종오차, 개방 순간 각도, 개방 후 평균·최대 각속력·순변위·왕복 각이동량을 계산 | `right_pinky_pre_track`, `right_thumb_at_release` | rad, rad/s. 개방 전 0.40초·개방 순간·개방 후 0.40초 |
| 개방 시점과 전후의 손가락·손목·손바닥 (`release`) | 12 | 개방 시 손바닥 속도의 X·Y·Z 성분과 크기 4개, 개방 전후로 네 손가락 굽힘 차이·엄지와의 굽힘 차이·손목 속력·손바닥 속력을 각각 집계한 8개 | `release_palm_vnorm`, `pre_thumb_gap_avg` | m/s, rad, rad/s. 개방 순간 및 전후 각 0.40초 |
| **합계** | **185** | | | |

손바닥 위치와 회전은 오른팔 관절각과 URDF로 계산한 **로봇 손바닥**의 운동이다. 영상에서 판정하는 물체의 회전·기울기는 이 특징표에서 직접 측정하지 않는다. 구간을 검출할 수 없거나 관측이 부족하면 해당 특징값은 결측으로 남는다. 예를 들어 운반 중 손바닥 Y속도는 43개 중 41개에서 관측됐다.

- 특징별 정의·원천·공식·단위·시간창은 [185개 특징 사전](runs/20261204_181235_344010/sim_feature_dictionary.json)에서 확인한다.
- 에피소드별 값은 [43행 특징표](runs/20261204_181235_344010/sim_episode_features.csv), 개발·보류시험별 유효 수와 결측 수는 [특징별 관측 수](runs/20261204_181235_344010/sim_all_feature_coverage.csv)에서 확인한다.

## 결과와 재현 판정

새 결과는 `output_v2/baseline/batch_cv/<실행시각>/`에 쓴다. 마지막에 출력되는 `sim_reproduction_<실행시각>.json`의 `passed`가 참이면 보관본과 대조를 통과한 것이다. 이 파일에 두 실행 경로, 비교한 표의 행 수, PDF 페이지 수, 시험 지표가 들어 있다. 네 실험 보고서는 해당 배치에서 새로 생성한다.

대조 항목은 특징값과 결측 위치, 에피소드별 외부 예측과 성공 점수, fold별 후보·최종 선택, 전체 지표, 산점도 원자료·페이지 수다. 수치 표는 절대 허용오차 `1e-9`와 상대 허용오차 `1e-10`으로 비교한다. 날짜, PDF 메타데이터, 학습 모델의 직렬화 바이트는 실행마다 달라질 수 있다.

- [exp04 원래 보고서](runs/20261203_224458_058877/comparison.md) · [다섯 특징의 원단위 산점도](runs/20261203_224458_058877/scatter/20261204_135202_438177/sim_feature_pairs.pdf)
- [exp05~07 원래 종합 보고서](runs/20261204_181235_344010/report/sim_summary_report.md) · [개발·시험 군집도](runs/20261204_181235_344010/report/sim_cluster_plots.pdf)
- [코드·검증 자료 출처](SOURCES.md)

`runs/`의 파일은 당시 실행의 원본이다. 그 안에 기록된 예전 GPT 작업 경로는 이력으로 남겼다. 재실행에는 위의 저장소 루트 명령을 사용한다. 성공 클래스 점수는 분류기의 성공 확률 추정치 또는 훈련 군집의 성공 비율이다. 수행 품질을 평가하려면 별도 기준이 필요하다.
