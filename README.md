# Alice M1 | 로봇 물체 놓기 성공·실패 예측과 수행 품질 평가

한양대학교 ERICA · 2026년 2학기 기계학습 팀프로젝트

Alice M1이 물체를 집어 상자에 놓는 동안 기록한 **관절 로그로 성공·실패를 예측하고 0–100점의 수행 점수와 판정 근거를 제시합니다.** 프로그램이 파일마다 실물 로봇(Real)과 시뮬레이션(Sim), 왼손과 오른손을 구분합니다. 저장소에 학습된 모델이 포함돼 있어 CSV만 준비하면 됩니다.

[데모 실행](#데모-실행) · [실행 결과](#실행-결과) · [파이프라인](#파이프라인) · [최종 모델](#최종-모델) · [점수 해석](#점수-해석) · [검증](#검증) · [연구 과정](#연구-과정과-주요-실험) · [보고서와 그림](#보고서와-시각화) · [실험 재현](#실험-재현)

**Sim 데모는 손바닥 기울기와 최대 닫힘을 쓰는 M1으로 판정합니다.** [모델 비교와 판정 근거 PDF](analysis/sim_motion64/team_review.pdf)에서 같은 동작을 다른 모델이 어떻게 판단했는지 영상과 관절값으로 확인할 수 있습니다.

## 데모 실행

**Windows에서 저장소 전체를 내려받은 뒤** `run_demo.bat`과 `requirements.txt`가 있는 폴더에서 PowerShell을 엽니다. Python 3.13.14와 [requirements.txt](requirements.txt)의 패키지 버전으로 검증했습니다.

**1. 처음 한 번만** 실행에 필요한 패키지를 설치합니다.

```powershell
py -3.13 -m pip install -r requirements.txt
```

**2.** [run_demo.bat](run_demo.bat)에 CSV 파일이나 폴더를 끌어다 놓습니다. 더블클릭한 뒤 경로를 입력해도 됩니다. 아래 명령으로 저장소에 포함된 예제 한 편을 바로 실행할 수 있습니다.

```powershell
py -3.13 src/predict.py dataset/26_2_machinelearning_2nd_data_sim/success/episode_000003.csv
```

**3.** 콘솔에서 판정을 확인합니다. 실행할 때마다 `output_v2/demo_predict/run_<실행시각>/`에 파일별 결과인 `predictions.csv`와 모델 경로·처리 시간·건수를 담은 `run_info.json`이 생성됩니다.

<details>
<summary>여러 폴더를 한 번에 처리하거나 가상환경에서 실행하기</summary>

CSV 한 개에 한 번의 동작을 담습니다. 폴더를 지정하면 하위 폴더의 CSV도 모두 읽습니다. 다음 명령은 데모 입력 형식에 맞춘 Real 48개와 Sim 43개를 함께 처리합니다.

```powershell
py -3.13 src/predict.py dataset/26_2_machinelearning_1st_data_real2sim_fmt dataset/26_2_machinelearning_2nd_data_sim
```

`dataset/`에는 같은 Real 동작의 원본과 열 이름을 변환한 사본이 함께 있습니다. 중복 집계를 피하려면 위 두 폴더를 지정합니다. 출력 위치를 직접 정할 때는 명령 끝에 `--out "results/predictions.csv"`를 붙입니다.

검증 환경은 NumPy 2.2.6, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.7.2, joblib 1.5.2입니다. 배치 파일은 `py -3.13`을 호출합니다. 격리된 환경을 선호한다면 다음과 같이 가상환경의 Python으로 설치와 실행을 모두 진행합니다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -E -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -E src/predict.py dataset/26_2_machinelearning_2nd_data_sim
```

</details>

## 실행 결과

[Sim 3번 CSV](dataset/26_2_machinelearning_2nd_data_sim/success/episode_000003.csv)를 실행하면 다음과 같이 표시됩니다.

```text
파일                 | 환경 | 손    | 판정      | 점수   | 이유 (위 = 1, 아래 = 2)
episode_000003.csv   | sim  | right | 성공      |   94.1 | 1) 잡은 뒤 놓을 때까지 손이 덜 기울어짐
                     |      |       |           |        | 2) 잡는 동안 손이 덜 닫힘
```

두 환경에 이름이 같은 파일이 있습니다. 아래는 `predictions.csv`의 두 행을 요약한 예입니다. 원본은 `path`로 구분합니다.

| 입력 | 작업 손 | 판정 | 점수 | 모델의 성공 예측 확률 | 판정에 가장 크게 기여한 관찰값 |
|---|---|---|---:|---:|---|
| [Real 3번](dataset/26_2_machinelearning_1st_data_real2sim_fmt/fail/episode_000003.csv) | 왼손 | 실패 | 17.7 | 17.7% | 들어 올리는 동안 손이 풀림 |
| [Sim 3번](dataset/26_2_machinelearning_2nd_data_sim/success/episode_000003.csv) | 오른손 | 성공 | 94.1 | 53.7% | 파지 이후 손바닥이 기울어진 각도가 평균보다 작음 |

**Sim 3번의 94.1점은 학습 동작 사이에서의 상대적 위치입니다.** 성공 예측 확률은 53.7%로 판정 경계에 가깝습니다. 결과의 `score_kind`에서 [점수의 의미](#점수-해석)를, `reason1`과 `reason2`에서 기여한 특징과 수치를 확인할 수 있습니다.

파일이 손상됐거나 필수 열이 없어 특징을 계산할 수 없으면 `판정 불가`와 `fail_reason`을 기록하고 다음 파일을 처리합니다.

## 파이프라인

```mermaid
flowchart TD
    A["에피소드 CSV"] --> B["열 이름과 시간 간격 확인"]
    B --> C["기록 주기로 환경 판별 · 손가락 움직임으로 작업 손 선택"]
    C --> D["Real · 작업 팔 순기구학과 동작 구간 추출"]
    C --> E["Sim · 좌우 정렬, 필터링, 보간과 순기구학"]
    D --> F["Strict4 Pre · 특징 4개"]
    E --> G["M1 · 특징 2개"]
    F --> H["Real L2 로지스틱 회귀"]
    G --> I["Sim L2 로지스틱 회귀"]
    H --> J["성공 예측 확률 × 100"]
    I --> K["학습 동작 기준 상대 순위 점수"]
    J --> L["판정 · 점수 · 기여한 특징을 화면과 CSV에 출력"]
    K --> L
```

### 데이터와 실패 기준

| 항목 | [Real 원본](dataset/26_2_machinelearning_1st_data_real/) | [Sim 원본](dataset/26_2_machinelearning_2nd_data_sim/) |
|---|---|---|
| 조작 대상 | 텀블러 | 장면 A는 빨간 큐브, 장면 B는 초록 큐브 |
| 원본 에피소드 | 48개 · 성공 27, 실패 21 | 43개 · 성공 17, 실패 26 |
| 수집 시 작업 손 | 왼손 | 오른손 |
| 기록률 | 약 30 Hz | 약 9.3 Hz |
| 원본 열 이름 | `state.*`, `action.*` | `observation.state.*`, `action.*` |

- **Real**에서는 제공된 성공·실패 라벨을 사용합니다. 실패 사례에는 높은 곳에서 놓기, 놓는 중 상자 밀림, 착지 후 넘어짐 등이 관찰됐습니다. [실패 유형 기록](data/annotations/README.md)은 결과 해석에만 사용합니다.
- **Sim**에서는 낙하 중이나 착지 후 큐브 자체가 크게 회전하거나 기울면 실패로 분류한 원본 라벨을 사용합니다. 관절 로그에서 큐브의 자세를 직접 볼 수 없어 손바닥의 자세 변화를 대리값으로 사용합니다.

물체 형상과 실패 양상이 달라 같은 손동작도 환경에 따라 다르게 해석될 수 있습니다. [두 환경의 특징과 성공 방향을 비교](reports/eda_direction/)한 뒤, 환경별로 특징과 모델을 따로 정했습니다. 파일명, 경로, 에피소드 번호, 장면, 영상 판독값은 분류기의 입력에서 제외했습니다.

### 환경 판별과 전처리

1. **열과 기록 주기** — 데모 입력은 두 환경 모두 2차 CSV 형식입니다. 열 이름으로 관절을 찾습니다. `timestamp`에서 유효한 양수 간격만 골라 중앙값이 0.07초 미만이면 Real, 0.07초 이상이면 Sim으로 분기합니다. [환경·작업 손 판별 코드](src/pipeline/routing.py)
2. **작업 손** — 좌우 각각 검지·중지·약지·소지 실측각의 시간축 표준편차를 구해 평균이 큰 손을 선택합니다. 환경과 독립적으로 매 파일에서 계산합니다.
3. **좌우 정렬과 동작 구간** — URDF와 관절각으로 손바닥의 위치와 자세를 계산합니다. Real은 오른손을 쓸 때 손바닥 Y축 부호를 반전합니다. Sim은 오른팔 관절각을 왼팔 기준으로 변환하고 3 Hz 저역통과 필터와 10 Hz 선형 보간을 적용합니다. Sim에서 닫고 여는 주기가 여럿이면 손바닥의 누적 이동 거리가 가장 긴 주기를 사용합니다. [Real 특징 계산](src/features/strict5.py) · [Sim 전처리](src/features/preprocess.py)

모델은 완료된 CSV를 분석합니다. Sim은 놓은 뒤 최대 1.5초의 손 닫힘을 참고해 개방 시작 시점을 추정하므로 실시간 사전 경보로 사용하려면 별도 검증이 필요합니다.

## 최종 모델

[Real 학습 코드](src/pipeline/train_real.py)와 [Sim 학습 코드](src/pipeline/train_sim_logreg.py)는 모두 원본 라벨(실패 0, 성공 1)과 증강하지 않은 에피소드를 사용합니다. `StandardScaler`로 특징을 표준화하고 클래스별 가중치를 `balanced`로 설정한 L2 로지스틱 회귀를 사용합니다. 표의 `C`는 저장된 최종 모델의 규제 강도 역수입니다.

| 환경 | 특징 조합 | 학습 수 | C | 저장 모델 |
|---|---|---:|---:|---|
| Real | [Strict4 Pre](src/pipeline/real_logreg.py) | 48 | 1.0 | [real_logreg_strict4_pre.joblib](artifacts/real_logreg_strict4_pre.joblib) |
| Sim | [M1 · 기울기와 최대 닫힘](src/pipeline/sim_logreg.py) | 43 | 0.01 | [sim_logreg_tilt_closure.joblib](artifacts/sim_logreg_tilt_closure.joblib) |

### Real · 접근부터 운반까지의 네 특징

| 동작 구간 | 특징 ID | 계산 방법 |
|---|---|---|
| 접근 | `approach_track_err_std` | 팔 7관절의 명령과 실측 차이를 벡터 길이로 구한 뒤 시간축 표준편차 계산 (rad) |
| 파지·들기 | `novel_finger_sync_at_grasplift_mean` | 매 시점 네 손가락 굽힘각 절댓값의 표준편차를 구한 뒤 시간 평균 (rad) |
| 들기 | `novel_lift_closure_slope` | 손 6관절의 평균 닫힘에 직선을 맞춘 기울기 (rad/30 Hz 환산 프레임) |
| 운반 | `carry_right_vy_mean` | 로봇 몸통 기준 손바닥 좌우 속도의 평균 (m/s) |

놓은 뒤의 최대 회전속도를 추가한 Strict5와 네 특징의 AUC 차이가 반복 분할에 따라 달라졌습니다. [exp03의 사전 선택 기준](experiments/claude/exp03__5feat_strict5__shrink-lda_vs_logreg-l2__repeated-nested-cv.json)에 따라 놓기 전 동작만으로 설명할 수 있는 네 특징을 채택했습니다.

### Sim · 파지와 개방을 연결하는 두 특징

| 특징 ID | 측정하는 값 | 해석할 때 주의할 점 |
|---|---|---|
| [`release_object_tilt_deg`](src/features/physics.py) | 파지 기준 시점에서 개방 시작까지 손바닥의 상대 기울기 (°) | 물체가 손안에서 움직이면 실제 큐브의 기울기와 차이가 납니다. |
| [`grasp_hand_closure_max_rad`](src/features/cause.py) | 파지부터 놓기까지 손 6관절의 실측각 절댓값 평균이 가장 큰 값 (rad) | 손이 얼마나 닫혔는지 나타냅니다. 접촉력이나 미끄러짐은 직접 측정하지 않습니다. |

![Sim 3번의 손 닫힘과 기울기 시계열. 26.0초의 닫힘 최대 0.701 rad와 28.8초의 기울기 27.0도를 표시했다.](docs/demo/sim-episode-03.svg)

[Sim 3번](dataset/26_2_machinelearning_2nd_data_sim/success/episode_000003.csv)에서 손이 가장 많이 닫힌 시점은 **26.0초**입니다. 기울기는 손을 펴기 시작한 **28.8초**에 읽습니다. 운반 중 기울기가 더 컸던 순간에도 이 모델은 개방 시작 시점의 값을 사용합니다.

<details>
<summary>두 특징의 결정경계와 모델 선택 근거 보기</summary>

![원본 Sim 43개에서 기울기와 최대 닫힘에 따른 L2 로지스틱 회귀의 결정경계](reports/sim_closure_demo/share/f4_scatter.png)

검은 실선은 43개 전체로 학습한 M1의 판정 경계입니다. 실선 아래는 성공, 위는 실패로 예측합니다. 파란 원과 주황색 ×는 실제 라벨이고, 점선은 비교용 결정 트리의 분기입니다. 채운 기호는 영상 관찰과 제공 라벨이 일치한 부분집합 23개를 뜻합니다. 이 그림은 학습 데이터에서의 판정 구조를 보여 줍니다.

[모델 선택용 비교](reports/sim_closure_demo/exp09b/interpretation.md)에서 관찰 일치 23개의 AUC 중앙값은 기울기 단독 0.595, 깊이 2 결정 트리 0.530, 두 특징 L2 로지스틱 회귀 0.765였습니다. 이 비교를 거쳐 두 특징을 채택하고, 배포용 모델은 [원본 라벨 43개](data/manifests/sim_2nd.csv)로 학습했습니다.

</details>

## 점수 해석

분류기는 표준화한 특징 $z_i$를 사용해 결정값 $d$와 성공 예측 확률 $p$를 계산합니다.

$$
d = \beta_0 + \sum_i \beta_i z_i, \qquad p = \frac{1}{1+e^{-d}}
$$

판정은 `model.predict`를 따릅니다. 결정값이 양수이면 성공, 그 외에는 실패입니다. 각 특징의 기여도 $\beta_i z_i$가 양수면 성공 쪽, 음수면 실패 쪽으로 작용합니다. 화면에는 판정에 기여한 특징을 최대 두 개 표시합니다. 이 설명은 모델이 사용한 근거이며 물리적 실패 원인을 확정하지 않습니다.

| | Real | Sim |
|---|---|---|
| 점수 산출 | $100 \times p$ | 학습 43개의 결정값을 기준으로 실패 쪽은 0–50점, 성공 쪽은 50–100점에 배치하고 사이를 선형 보간 |
| 해석 | 모델이 예측한 성공 확률을 백분율로 표시 | 같은 환경의 학습 동작과 비교한 상대적 위치 |

Sim에서는 강한 규제로 학습 표본의 성공 예측 확률이 약 0.455–0.545에 모여 있어 작은 차이를 순위 점수로 펼쳤습니다. **두 환경의 점수는 서로 직접 비교할 수 없습니다.** 50점 부근에서는 화면 반올림이 있으므로 `judgment` 열로 판정을 확인합니다. Sim의 원래 확률은 `p_success`에 있습니다.

## 검증

### 에피소드 단위 교차검증

성공·실패 비율을 유지하면서 에피소드를 6개 폴드로 나누고, 한 폴드씩 번갈아 평가했습니다. 이 과정을 10회 반복했습니다(시드 0). Real은 `C=1`로 고정하고 Sim은 각 훈련 폴드 안에서 5겹 교차검증으로 `C`를 골랐습니다. 표는 매 반복의 평가 예측 전체로 계산한 지표의 10회 중앙값입니다.

| 환경 및 조건 | ROC-AUC | 정확도 | 균형 정확도 | 실패 재현율 |
|---|---:|---:|---:|---:|
| Real 48개 · Strict4 Pre | 0.916 | 86.46% | 86.90% | 90.48% |
| [Sim 43개 · M1 두 특징 고정](reports/sim_closure_demo/exp09a/summary.csv) | 0.794 | 75.58% | 74.72% | 78.85% |

실패 재현율은 실제 실패 중 실패로 판정한 비율입니다. 균형 정확도는 성공 재현율과 실패 재현율의 평균입니다.

> **특징 선택에 따른 한계** · 두 환경 모두 같은 데이터에서 특징을 미리 검토했으므로 위 수치는 낙관적일 수 있습니다. Sim에서 후보 8개 중 두 특징을 고르는 과정까지 훈련 폴드 안에서 반복하면 AUC 중앙값은 **0.660**입니다. [특징 선택과 수집 순서 점검 결과](reports/sim_closure_demo/leakage_check/summary.json)

<details>
<summary>혼동행렬과 집계 방법 보기</summary>

| 환경 | 실제 라벨 | 실패로 예측 | 성공으로 예측 |
|---|---|---:|---:|
| Real | 실패 | **190** | 20 |
| Real | 성공 | 45 | **225** |
| Sim | 실패 | **203** | 57 |
| Sim | 성공 | 52 | **118** |

두 모델의 `outer_test_assignments.csv`에서 실제 라벨과 예측을 집계했습니다. 에피소드마다 반복별 예측이 10개씩 있으므로 Real은 480건, Sim은 430건입니다. 누적 건수로 계산한 비율과 위 표의 반복별 중앙값은 다를 수 있습니다.

</details>

### 데모 동작 검증

Windows와 Python 3.13.14 환경에서 [통합 테스트](tests/test_demo_predict.py) 8개를 포함한 전체 테스트 59개를 통과했습니다. 아래 수치는 저장된 모델과 프로그램의 동작을 대조한 결과입니다.

| 점검 항목 | 확인 결과 |
|---|---|
| Real의 열 이름을 2차 형식으로 변경 | 48/48개 판정·점수 동일 |
| 좌우를 반전해 작업 손 변경 | 91/91쌍의 판정 동일 |
| 실험 모델과 배포 모델 비교 | Real 48/48개, Sim 43/43개 판정 동일 |
| 정상 파일 91개와 오류 파일 5개 혼합 | 96개 처리 완료, 오류 파일별 사유 기록 |

### 한계와 다음 검증

- **장면 변화** — Sim의 장면 내 AUC 중앙값은 A 0.938, B 0.647입니다. 최대 닫힘과 에피소드 번호의 순위상관도 0.59입니다. [수집 순서에 따른 분포](reports/sim_closure_demo/share/f7_order.png)를 바탕으로 새 장면과 별도 수집 회차에서 확인할 필요가 있습니다.
- **점수의 용도** — 실제 성공한 Sim 52번은 0점, 실제 실패한 37번은 76.5점을 받았습니다. 독립적인 사람 평가와 대조해 수행 품질을 얼마나 잘 반영하는지 검증해야 합니다.
- **작업 손** — 반전한 데이터로 좌우 처리의 일관성을 확인했습니다. 사람이 실제로 반대 손을 사용해 수집한 동작에서도 같은 성능을 내는지는 추가 검증이 필요합니다.

## 연구 과정과 주요 실험

손의 움직임이 비슷하면 결과도 비슷할까요? 초기 군집 모델은 보류한 Sim 9편을 모두 실패로 판정해 실제 성공 4편을 전부 놓쳤습니다. 이후 **언제 어떤 관절이 움직였는지** 구간별로 살펴보고, 모델이 판정을 내린 이유를 영상과 대조했습니다.

| 연구 질문 | 시도한 방법 | 확인한 결과 |
|---|---|---|
| 한 동작에서 무엇을 측정할 수 있을까? | 손바닥 궤적, 팔과 손가락 관절, 개방 전후 움직임을 분석했습니다. | [185개 특징](analysis/sim/README.md)에 측정 구간·계산식·단위를 기록했습니다. |
| 비슷한 동작끼리 묶으면 성공과 실패가 나뉠까? | K-means로 동작을 묶고 훈련 자료의 다수 라벨로 각 군집을 해석했습니다. | [개발 34편의 균형 정확도는 60.8%](analysis/sim/runs/20261204_181235_344010/report/sim_summary_report.md)였습니다. |
| Real과 Sim에서 같은 신호가 중요할까? | 65개 특징의 순열 중요도를 비교하고 [두 환경에서 성공 방향이 같은 특징](analysis/mixed_direction/README.md)을 따로 평가했습니다. | Real은 접근 중 팔의 추종 오차, Sim은 개방 전 엄지 보조 관절의 추종 오차를 섞었을 때 성능이 가장 많이 떨어졌습니다. |
| 손의 기울기만으로 충분할까? | 관절각과 URDF로 손바닥 자세를 계산하고 [기울기 단독 모델](reports/sim_tilt_exp07/README.md), 최대 닫힘을 더한 M1, 결정 트리를 비교했습니다. | 파지와 개방 시점을 연결해 설명할 수 있는 [두 특징을 데모에 채택했습니다](reports/sim_closure_demo/README.md). |
| 손가락을 더 자세히 보면 달라질까? | 운반 중 추가 닫힘과 개방 직전 손가락의 비대칭을 측정했습니다. | [실험 26~27](analysis/sim_held/README.md)에서 추가 특징은 개발 34편의 M1 균형 정확도 76.4%를 넘지 못했습니다. |
| M1이 놓친 성공을 다시 찾을 수 있을까? | 위험 신호가 둘 이상이면 실패로 판단하는 FAIL_TWO와, 판정 경계 부근에서 동작을 다시 확인하는 F_NEAR를 비교했습니다. | [같은 분할에서](analysis/sim_motion64/paired_metrics.csv) F_NEAR는 M1보다 반복당 실제 성공을 평균 2.3편 더 찾았습니다. |
| 더 복잡한 모델이 필요할까? | 세 운동 특징을 고정하고 [19개 모델 계열과 39개 설정](analysis/sim_motion64/models.md)을 비교했습니다. | 실패 재현율 80%를 목표로 한 조건에서 tanh 평균의 균형 정확도가 78.0%였고, 동등 가중은 10회 모두 목표를 지켰습니다. |

### 세 가지 움직임으로 본 성공과 실패

파지할 때와 놓을 때의 **수직축 변화각**, 들어 올릴 때의 **누적 회전량**, 개방 시 **세 손가락 풀림 차이**를 두 개씩 짝지었습니다. 점 하나가 Sim 동작 한 편입니다. 원과 마름모는 큐브 색으로 구분한 두 장면이며, 두 장면을 합쳐 평가했습니다.

![Sim 43편의 세 특징을 두 축씩 비교한 산점도. 각 조합에서 직선으로 최소 9편, 8편, 10편을 잘못 분류했다.](analysis/sim_motion64/geometry/pairs.png)

세 값을 함께 써도 43편 전체에 가장 잘 맞는 평면은 [최소 7편을 틀렸습니다](analysis/sim_motion64/geometry/geometry.md). [사례 해설 PDF 5·11·13쪽](analysis/sim_motion64/team_review.pdf)에서는 실제 영상과 점수 계산을 다음 두 동작의 검증 결과와 함께 살펴봅니다.

- **실패 38번**은 손의 움직임이 작았지만 큐브가 낙하 중 회전했습니다. 동등 가중 모델은 10회 모두 성공으로 오판했고, F_NEAR는 1회 오판했습니다.
- **성공 49번**은 동등 가중 모델이 10회 중 9회 맞혔고, F_NEAR는 10회 모두 놓쳤습니다.

<details>
<summary>실험 64의 주요 모델 10개 비교 · 성공 재현율, 실패 재현율, 균형 정확도</summary>

Sim 43편을 외부 6겹으로 나누고 10회 반복한 **평균**입니다. 위 데모 검증 표는 별도 실험의 **중앙값**입니다. 같은 M1도 집계 방식에 따라 숫자가 다릅니다. 모델명 뒤의 B는 내부 5겹 검증에서 실패 재현율 80% 이상인 후보 중 성공 재현율이 가장 높은 문턱을 고르는 조건입니다. 두 색상의 데이터를 모두 사용했습니다.

| 모델 | 성공 재현율 | 실패 재현율 | 균형 정확도 |
|---|---:|---:|---:|
| M1 | 69.4% | 78.1% | 73.7% |
| FAIL_TWO | 69.4% | 85.0% | 77.2% |
| F_NEAR | 82.9% | 83.1% | 83.0% |
| 동등 가중 B | 64.7% | 87.3% | 76.0% |
| tanh 평균 B | 71.8% | 84.2% | 78.0% |
| 순위 평균 B | 71.2% | 84.2% | 77.7% |
| 로지스틱 회귀 B | 57.1% | 81.9% | 69.5% |
| 선형 SVM B | 53.5% | 84.6% | 69.1% |
| RBF SVM B | 50.0% | 82.7% | 66.3% |
| 결정 트리 B | 34.7% | 77.7% | 56.2% |

M1, FAIL_TWO, F_NEAR는 세 특징 모델과 입력 및 판정 규칙이 다릅니다. 같은 43편에서 특징을 탐색하고 성능도 비교했으므로 새 동작에서의 성능은 아직 불확실합니다. [모델별 수치](analysis/sim_motion64/paired_metrics.csv) · [에피소드별 판정 횟수](analysis/sim_motion64/episode_votes.csv) · [반복별 검증 지표](analysis/sim_motion64/oof_metrics.csv)

</details>

## 보고서와 시각화

| 주제 | 실험 기록 | 그림과 보고서 |
|---|---|---|
| 특징 탐색과 군집 | [Sim 실험 04~07](analysis/sim/README.md) | [개발·보류 군집도 PDF](analysis/sim/runs/20261204_181235_344010/report/sim_cluster_plots.pdf) |
| 환경별 특징 중요도 | [Real·Sim 비교 보고서](analysis/sim/runs/20261206_142046_095466/real_sim_report.md) | [65개 특징 비교 그림](analysis/sim/runs/20261206_142046_095466/real_sim_all_features.png) |
| 두 환경에 공통인 신호 | [환경별 분포](reports/eda_direction/) · [공통 특징 분류](reports/classify_same_direction/) | [오분류 산점도 PDF](analysis/mixed_direction/runs/20261206_202843_095296/scatter/20261206_202843_095296/pairwise_oof_errors.pdf) |
| 손가락 운동학 | [운반과 개방 분석](analysis/sim_held/README.md) | [동작별 검토 화면](analysis/sim_held/review/index.html) |
| Sim 데모 M1 | [두 특징과 결정 트리 비교](reports/sim_closure_demo/exp09a/comparison.md) · [점수 민감도](reports/sim_closure_demo/demo_model/score_check.json) | [결정 경계](reports/sim_closure_demo/share/f4_scatter.png) |
| 세 특징과 모델 비교 | [실험 64 전체 색인](analysis/sim_motion64/INDEX.md) · [3D 결정 경계](analysis/sim_motion64/interactive/index.html) | [2쪽 요약](analysis/sim_motion64/brief.pdf) · [16쪽 사례 해설](analysis/sim_motion64/team_review.pdf) · [종합 보고서](analysis/sim_motion64/report.pdf) |

HTML 화면은 저장소를 내려받아 브라우저에서 엽니다. 초기 실험의 `Q_motion`과 `sim_novelty_release5.joblib`은 과거 비교 방법입니다. 현재 기본 모델은 [통합 실행 코드](src/predict.py)의 `DEFAULT_REAL`과 `DEFAULT_SIM`에서 확인할 수 있습니다.

## 실험 재현

데모는 저장된 모델을 바로 사용합니다. 아래 명령은 검증 수치를 다시 구하거나 구현을 대조할 때 사용합니다.

<details>
<summary>Real exp03 · Sim exp09a 교차검증과 통합 테스트 8개 재현</summary>

저장소 루트에서 순서대로 실행합니다. `-E`는 외부 Python 환경 변수의 영향을 줄이고, `--no-figures`는 그래프 생성을 생략합니다.

```powershell
py -3.13 -E src/check_strict5_reference.py
py -3.13 -E src/run_experiment.py experiments/claude/exp03__5feat_strict5__shrink-lda_vs_logreg-l2__repeated-nested-cv.json --no-figures
py -3.13 -E src/run_experiment.py experiments/claude/exp09a__2feat_tilt-closure-sim-orig-labels__decision-tree-d2_vs_logreg-l2_vs_tree-d1.json --no-figures
py -3.13 -E src/dataset_split/build_mirrored_data.py
py -3.13 -E -m unittest discover -s tests -p "test_demo_predict.py" -v
```

- Real exp03은 공통 분할표의 개발 40개와 테스트 8개를 합쳐 에피소드 목록으로만 사용합니다. 위 검증 표는 이 48개를 다시 분할한 결과입니다.
- `output_v2/<실험명>/run_<시각>/`에서 `comparison.md`와 `summary.csv`를 먼저 엽니다. 위 표는 `rep_`로 시작하는 지표의 중앙값 열을 사용합니다.
- Real은 `logistic_regression_l2__strict4_pre/`, Sim은 `logistic_regression_l2__tilt_closure/`에서 `repeat_pooled_metrics.csv`와 `outer_test_assignments.csv`를 확인합니다.
- 새로 받은 저장소에는 `output_v2/`와 `data/mirrored/`가 없습니다. 두 실험과 반전 데이터 생성을 생략하면 관련 테스트는 건너뜁니다.
- 전체 테스트는 `py -3.13 -E -m unittest discover -s tests -v`로 실행합니다. 그래프와 PDF가 필요하면 실험 명령에서 `--no-figures`를 빼고 실행한 뒤 `py -3.13 -E src/make_report.py --latest`를 사용합니다.

</details>

## 저장소 구조

```text
run_demo.bat                 Windows 데모 시작
requirements.txt             Python 패키지 버전
artifacts/                   학습된 Real·Sim 모델과 이전 Sim 모델
src/
  predict.py                 CSV 입력, 모델 선택, 결과 저장
  pipeline/                  환경·손 판별, 환경별 추론 및 학습
  features/  robot/          동작 구간, 특징 추출, 순기구학
dataset/                     원본 CSV와 Real의 2차 형식 사본
data/                        분할 목록, 관찰 기록, 계산 기준값
experiments/claude/          exp03, exp09a 등 실험 설정
analysis/  reports/  docs/   연구 코드, 결과, 설계 문서
tests/                       자동 검증
output_v2/                   실행 시 생성되는 결과 (Git 제외)
```

## 팀원별 기여와 자료 출처

이 저장소에서 사용한 자료와 실험 기록을 기준으로 정리했습니다.

| 팀원 | 기여 및 관련 자료 |
|---|---|
| 김세민 | [Strict5 특징 정의와 48개 에피소드의 기준값](data/reference/README.md), [팔 순기구학·동작 구간 분할 코드](analysis/sim/SOURCES.md) |
| 염승민 | [Real 공통 분할](data/splits/), [관절 이름 매핑·군집 분석·특징 산점도 코드](analysis/sim/SOURCES.md) |
| 김재훈 | [영상 관찰과 실패 유형 분류](data/annotations/README.md), [Real·Sim 모델 비교 실험 설계](experiments/claude/), [환경별 특징 중요도 분석](analysis/mixed_direction/README.md), [Sim 손동작 분석](analysis/sim_held/README.md), [세 운동 특징과 19개 모델 비교](analysis/sim_motion64/README.md) |

공통 분할은 [onlymi/alice-action-project](https://github.com/onlymi/alice-action-project), Strict5 기준값은 [diagolden-k/Alice-M1-pick-place-analysis](https://github.com/diagolden-k/Alice-M1-pick-place-analysis)를 참고했습니다. 실험별 작성자와 구현 도구는 [설정 파일](experiments/claude/)에 명시돼 있습니다.
