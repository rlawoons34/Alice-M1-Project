# Sim 운반과 개방 과정의 손동작 분석 · exp26–27

[개발 결과](runs/20261212_155514_569429/comparison.md) · [개방 전 1.2초 분석](runs/20261212_155642_509912/comparison.md) · [보류 9개 판정](runs/20261212_155514_569429/reference_test/test_predictions.csv) · [오프라인 검토 화면](review/index.html)

개발 34개에서 기울기와 파지 구간의 최대 닫힘을 결합한 기존 모델이 가장 높은 균형정확도 76.4%를 기록했다. 추가한 손가락 특징은 이 모델의 성능을 넘지 못했다. 이 폴더는 실험과 검토를 위한 것으로 통합 데모와 학습 파일은 변경하지 않는다.

## 결과 읽기

| 조건 | 균형정확도 | AUC | 성공 재현율 | 실패 재현율 |
|---|---:|---:|---:|---:|
| 기울기 단독 M0 | 74.2% | 0.729 | 73.1% | 75.2% |
| 기울기와 최대 닫힘 M1 | 76.4% | 0.805 | 70.0% | 82.9% |
| 훈련 안에서 후보 선택까지 반복 | 69.1% | 0.710 | 63.8% | 74.3% |
| 개발 34개로 고정한 M1의 보류 9개 참고 평가 | 65.0% | 0.750 | 50.0% | 80.0% |

- 교수 제공 원본 라벨과 [공유 분할](../../shared/splits/mixed91_v1/episodes.csv)을 사용했다. 개발 34개는 성공 13개와 실패 21개다. 각 반복에서 6개 검증 fold를 합쳐 지표를 구한 뒤 10회를 평균했다. 반복 횟수는 독립 표본 수에 포함하지 않는다.
- exp26의 8개 후보는 동일한 훈련 분할에서 표준화하고 클래스 가중치를 균형화한 L2 로지스틱 회귀로 평가했다. C는 0.01로 고정했다. 전체 최고 균형정확도에서 2%p 이내이면 더 단순한 모델을 우선했다. [중첩 검증](runs/20261212_155514_569429/inner_selection.csv)에서는 바깥 훈련 60회 중 M0를 32회, M1을 28회 골랐다.
- 장면 B의 성공 재현율은 M0가 60%, M1이 24%였다. 한 장면만 학습한 [장면 간 전이](runs/20261212_155514_569429/scene_transfer.csv)에서도 M0가 두 방향 모두 M1보다 높았다. [특징 진단](runs/20261212_155514_569429/feature_diagnostics.csv)에서 닫힘 최대와 개방 비대칭 가중 회전의 에피소드 번호 순위 상관은 각각 0.586과 0.795였다. 장면과 번호는 분류 입력에서 제외했다.
- [기존 시험 분할](../sim/src/dataset_split/sim_hand_holdout.py)은 원본 성공·실패 비율을 고려해 시드 42로 뽑았다. 9개 중 6개를 맞혔다. 이전 분석에서 43개를 열람했고, 49·51번 등 사례를 보고 새 가설을 세웠다. 중첩 검증으로도 가설을 발굴한 과정의 영향은 남는다. 시험은 후보 선택에 사용하지 않았다.

## 팀원이 직접 확인할 순서

[검토 페이지](review/index.html)를 다운로드해 브라우저로 연다. 별도 서버가 필요 없다. 31번과 37번은 기울기와 닫힘이 비슷해서 모두 높은 점수를 받았으나 실제 결과는 다르다. 개발 사례는 검증 반복에 따라 달라지는 판정과 기여도를 볼 수 있다. 점수는 훈련 모델의 성공 방향 순위로, 보정된 확률이나 실측 물체 자세로 해석할 수 없다.

![31번 예측의 기여도](review/decision.png)

[특징 계산](src/features/sim_held_fk.py)에서 손가락 명령이 일정한 구간의 실측 증가량 중 두 번째 큰 값, 네 손끝의 가상 원점 이동과 축 회전, 개방 진행률의 불균형을 가중한 손바닥 회전을 구했다. URDF의 네 손가락을 왼손 표준 기하로 계산했고 엄지 두 축은 가상 좌표계에서 제외했다. 손끝 형상을 큐브의 자세로 간주하지 않는다.

![49번과 51번의 실제 손가락 움직임](review/signals.png)

전체 파지 구간에서 34개 중 32개는 최대 동시 닫힘이 개방 1.2초 전보다 일찍 끝났다. exp27은 이 관찰 뒤 수행한 보조 분석이다. 개방 직전 1.2초에 51번은 0.4946 rad로 두드러졌고 나머지 유효 사례의 최댓값은 0.0200 rad였다. 4번은 적격 구간이 없어 분할별 훈련 중앙값을 사용했다. 기울기와 이 특징을 쓴 모델은 51번을 10회 중 2회만 맞혔다. 이 사례의 신호만으로 일반적인 실패 규칙을 확정하기 어렵다.

## 실행과 재현

저장소 루트에서 [공통 의존성](../../requirements.txt)을 설치한 Python을 사용한다. 저장된 실행은 Python 3.10.11과 SciPy 1.15.3에서 생성했으며 상세 버전은 각 실행 폴더의 JSON에 기록했다. 아래 명령은 PowerShell 기준이다.

```powershell
$analysis = "analysis/sim_held"
$run = "20261212_155514_569429"
python -I -B -X utf8 "$analysis/tests/verify_sim_held_fk.py" $run --test
python -I -B -X utf8 "$analysis/src/comparison/sim_held_fk.py" predict $run "dataset/26_2_machinelearning_2nd_data_sim/fail/episode_000037.csv"
python -I -B -X utf8 "$analysis/src/visualization/held_review.py"
```

검증기는 [저장된 모델](runs/20261212_155514_569429/frozen.json), 판정 기여도, 지표, 산점도, 가상 좌표계와 개발 34개 좌우 반전을 검사한다. 화면 생성기는 이 보고서의 두 실행 ID를 사용한다. 단일 CSV 예측은 원본 Sim 형식과 작업 손의 명령·실측값을 요구한다.

```powershell
python -I -B -X utf8 "$analysis/src/comparison/sim_held_fk.py" dev
```

새 실행을 재현할 때는 출력된 폴더 이름으로 `$run`을 바꾼 후 아래 명령을 실행한다. 기존 시험 폴더는 덮어쓰지 않는다.

```powershell
python -I -B -X utf8 "$analysis/src/comparison/late_held_check.py" $run
python -I -B -X utf8 "$analysis/src/comparison/sim_held_fk.py" test $run
```

[exp26 설정](experiments/exp26__6feat_sim-held-fk-opening__logreg-l2__dev34-nested-cv6x10.json)과 [exp27 설정](experiments/exp27__3feat_sim-late-held__logreg-l2__dev34-cv6x10.json)에 측정 구간과 계산식을 기록했다. [기존 외부 분할](inputs/outer_splits.csv)은 exp22에서 고정한 개발 34개 분할이다. [과거 기울기 단독 예측](inputs/exp23_tilt_oof.csv)은 C=1 재현 확인에만 사용한다.
