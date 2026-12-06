# Sim exp04~07 재실행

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

## 결과와 재현 판정

새 결과는 `output_v2/baseline/batch_cv/<실행시각>/`에 쓴다. 마지막에 출력되는 `sim_reproduction_<실행시각>.json`의 `passed`가 참이면 보관본과 대조를 통과한 것이다. 이 파일에 두 실행 경로, 비교한 표의 행 수, PDF 페이지 수, 시험 지표가 들어 있다. 네 실험 보고서는 해당 배치에서 새로 생성한다.

대조 항목은 특징값과 결측 위치, 에피소드별 외부 예측과 성공 점수, fold별 후보·최종 선택, 전체 지표, 산점도 원자료·페이지 수다. 수치 표는 절대 허용오차 `1e-9`와 상대 허용오차 `1e-10`으로 비교한다. 날짜, PDF 메타데이터, 학습 모델의 직렬화 바이트는 실행마다 달라질 수 있다.

- [exp04 원래 보고서](runs/20261203_224458_058877/comparison.md) · [다섯 특징의 원단위 산점도](runs/20261203_224458_058877/scatter/20261204_135202_438177/sim_feature_pairs.pdf)
- [exp05~07 원래 종합 보고서](runs/20261204_181235_344010/report/sim_summary_report.md) · [개발·시험 군집도](runs/20261204_181235_344010/report/sim_cluster_plots.pdf)
- [코드·검증 자료 출처](SOURCES.md)

`runs/`의 파일은 당시 실행의 원본이다. 그 안에 기록된 예전 GPT 작업 경로는 이력으로 남겼다. 재실행에는 위의 저장소 루트 명령을 사용한다. 성공 클래스 점수는 분류기의 성공 확률 추정치 또는 훈련 군집의 성공 비율이다. 수행 품질을 평가하려면 별도 기준이 필요하다.
