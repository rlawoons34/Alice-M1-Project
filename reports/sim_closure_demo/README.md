# Sim 모델 교체와 데모: 기울기 + 잡기 닫힘 최대 (CLAUDE exp08·exp09)

> 이름 주의: `experiments/claude/`의 **CLAUDE exp08·exp09**이다. `analysis/sim/`의 GPT Sim 실험과 다르다.
>
> **sim 영상을 두 번째로 관찰할 사람은 관찰을 마칠 때까지 이 폴더와 `data/manifests/sim_2nd__obs_*.csv`, exp08·exp09 설정 파일을 열지 않는다.** 첫 관찰자의 판단이 드러난다. 첫 관찰표 원본은 일부러 저장소에 넣지 않았다.

## 결론
- sim 모델을 **잡은 뒤 손 기울기 + 잡는 동안 손 닫힘 최대**의 L2 로지스틱으로 바꿨다. exp09를 실행하기 전에 적어 둔 규칙 ②에 따른 선택이다.
- 교차검증 AUC는 원래 라벨 43개에서 0.794, 관찰과 라벨이 일치하는 23개에서 0.765다. **이 숫자는 낙관적이다.** 두 특징을 같은 데이터로 보고 골랐기 때문이다.
- 특징 짝 고르기까지 fold 안에서 하면 **0.660 / 0.576**이다. 발표에서는 이 값을 함께 말한다.
- 이전 데모 모델(release5 품질 점수, 0.656)보다 성능이 좋다고 말할 근거는 없다. 바꾼 이유는 사전 등록 규칙과 설명하기 쉬운 특징 2개다.

| 모델 (반복 중첩 CV AUC [5%, 95%]) | a 원래 라벨 43개 | b 관찰 일치 23개 (주 판정) |
|---|---|---|
| 기울기 하나 (exp07) | 0.699 [0.669, 0.714] | 0.595 [0.563, 0.625] |
| 깊이 2 결정 트리 | 0.523 [0.476, 0.610] | 0.530 [0.374, 0.595] |
| **기울기 + 닫힘 최대 L2** | **0.794 [0.746, 0.815]** | **0.765 [0.684, 0.836]** |
| 짝 고르기까지 fold 안 | 0.660 [0.578, 0.750] | 0.576 [0.431, 0.706] |
| 에피소드 번호 기준선 | 0.628 [0.590, 0.645] | 0.678 [0.647, 0.690] |

## 데모 실행 (저장소 루트에서)
`run_demo.bat`에 CSV 파일이나 폴더를 끌어다 놓거나, 아래처럼 실행한다. 라이브러리는 `requirements.txt` 버전을 쓴다.
```powershell
py -3.13 src/predict.py <CSV 또는 폴더> [--out 결과.csv]
```
- 환경(real/sim)과 작업 손을 파일에서 스스로 판별한다. 깨진 파일은 멈추지 않고 '판정 불가'와 사유를 남긴다.
- **real 점수와 sim 점수는 의미가 다르다.** 둘 다 50 이상이면 성공이다.
  - real: 100 × 성공 확률
  - sim: 순위 점수. 학습한 43개를 성공 가능성 순서로 세워 실패 쪽은 0~50, 성공 쪽은 50~100에 고르게 놓은 상대 위치다. 확률이 아니며, 원래 확률은 결과 CSV의 `p_success` 열에 있다.
- 이전 sim 모델로 되돌리기: `--sim-model artifacts/sim_novelty_release5.joblib`

## 먼저 볼 것
| 순서 | 파일 | 내용 |
|---|---|---|
| 1 | `share/index.html` | 왜 이 모델인지 그림 7개로 설명, 누수 점검, 발표 문장. 폴더째 내려받아 브라우저로 연다 |
| 2 | `exp09b/interpretation.md` | 모델 선택 해석(주 판정), 사전 예측 대조, 한계 |
| 3 | `exp08b/interpretation.md` | 영상에서 본 실패 원인을 특징 4개로 옮긴 실험. 기울기 하나가 관찰 결과와 잘 맞지 않음을 확인 |
| 4 | `exp09b_report.pdf`, `exp09a_report.pdf`, `exp08b_report.pdf` | 실험 보고서 |
| 5 | `leakage_check/summary.json` | 라벨 섞기 200번, fold 안 짝 고르기, 장면별, 수집 순서, 특징 섞기 |
| 6 | `demo_model/` | 저장 모델이 exp09a와 같은지 대조, 한 개씩 빼고 매긴 sim 점수 |

## 발표 전에 알아 둘 약점
- **선택 편향**: 위의 0.660 / 0.576. 관찰 일치 23개에서는 번호 기준선 0.678보다 낮다.
- **수집 순서와 겹침**: 닫힘 최대와 에피소드 번호의 상관이 0.59다. ep 45 이후는 성공 3개도 모두 0.78 rad 이상이다.
- **장면 B에서 약함**: 장면 안 AUC가 A 0.938, B 0.647이다(원래 라벨).
- **크게 틀린 사례**: 성공 ep 52가 0점, 실패 ep 37이 76점이다.
- **작은 차이에 민감**: 기울기 1° 변화에 sim 점수가 중앙값 8점, 최대 20점 움직인다.
- **가설**: "닫힘이 크면 잡기 불량"은 가설이다. 관찰 메모로 뒷받침되는 것은 ep 51 하나다.
- 관찰자는 한 명이다. b의 구성은 두 번째 관찰로 바뀔 수 있다. 관찰대로 라벨을 다시 매긴 c(exp08c)는 잠정이다.

## 코드
| 파일 | 역할 |
|---|---|
| `src/predict.py`, `run_demo.bat` | 데모 진입점 |
| `src/pipeline/sim_logreg.py`, `train_sim_logreg.py` | 현재 sim 모델(판정·순위 점수·이유)과 학습 |
| `src/pipeline/real_logreg.py`, `train_real.py` | real 모델(exp03 strict4_pre)과 학습 |
| `src/pipeline/sim_novelty.py`, `train_sim.py`, `predict_sim.py`, `src/models/novelty.py` | 이전 sim 모델(되돌리기용) |
| `artifacts/*.joblib` | 저장 모델 3개(각 5 KB 이하). 저장소에서 학습한 것 |
| `src/features/cause.py` | 원인 특징 3개(닫힘 최대, 놓기 직전 속력, 엄지 속도) |
| `src/dataset_split/build_obs_label_manifests.py` | 관찰표 → 라벨 목록 b·c. 관찰표는 저장소에 없으므로 경로를 인자로 준다 |
| `src/analysis/sim_tilt_closure_leakage_check.py`, `sim_tilt_closure_story_figures.py` | 누수 점검, 설명 그림 |

## 다시 돌리기 (저장소 루트에서)
```powershell
py -3.13 src/run_experiment.py experiments/claude/exp09a__2feat_tilt-closure-sim-orig-labels__decision-tree-d2_vs_logreg-l2_vs_tree-d1.json
py -3.13 src/pipeline/train_sim_logreg.py        # exp09a 결과와 같은 모델인지 대조한 뒤 artifacts/에 저장
py -3.13 src/dataset_split/build_mirrored_data.py   # 좌우 반전 점검용, 한 번만
py -3.13 -m unittest discover -s tests
```
`output_v2/`는 저장소에 올라가지 않는다. 그래서 exp03·exp09a를 돌리지 않았거나 좌우 반전 데이터가 없으면 해당 데모 테스트는 건너뛴다.

누수 점검은 exp07, exp08a, exp09a, exp09b를 먼저 돌린 뒤 `py -3.13 src/analysis/sim_tilt_closure_leakage_check.py --perm 200 --jobs 6`으로 실행한다(약 40분).
