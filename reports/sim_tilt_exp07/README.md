# Sim 전용 모델: 놓기 직전 손 기울기 (CLAUDE exp07)

> 이름 주의: 이 실험은 `experiments/claude/`의 **CLAUDE exp07**이다. `analysis/sim/`의 GPT Sim exp04~07과는 다른 실험이다.

## 결론
- 손을 펴기 시작하는 순간까지 **잡은 뒤 손바닥이 기운 각** 하나로 sim 43개(성공 17, 실패 26)의 실패를 가를 수 있었다.
  반복 중첩 교차검증 AUC **0.699 [0.669, 0.714]**.
- 각속도를 더한 2특징 L2 로지스틱은 0.719 [0.670, 0.734]이다. 단일 기울기와의 차이 +0.011 [−0.012, +0.045]가 0을 포함한다.
  그래서 실행 전에 적어 둔 규칙대로 **기울기 단일 로지스틱을 sim 모델로 고른다**.
- 에피소드 번호 기준선은 0.628 [0.590, 0.645]이다. 2특징 모델과의 차이는 +0.090 [+0.031, +0.129]로, sim에서 번호 기준선을 넘은 첫 결과다.
  이전 시도(real Strict5를 sim에 이식, exp06)는 0.505였다.
- 기울기 계수는 바깥 평가 60번 모두 "클수록 실패" 방향이다. 성공 중앙값 31.8°, 실패 34.2°.

## 먼저 볼 것
| 순서 | 파일 | 내용 |
|---|---|---|
| 1 | `share/index.html` | 한 페이지 요약: 결론, 에피소드별 기울기 점 그림, 점수 표, 방법, 근거 논문, 회의 안건. 내려받아 브라우저로 연다 |
| 2 | `exp07_report.pdf` | 실험 보고서(해석은 15쪽) |
| 3 | `exp07/interpretation.md` | 해석, 사전 예측 대조(8개 중 7개 적중), 한계, 다음 단계 |
| 4 | `exp07/comparison.md` | 모델별 AUC, 장면별 정답률, AUC 차이, 계수 안정성, 사전 등록 전문 |
| 5 | `exp07/figures/` | 01 결정 경계 산점도, 05 반복 AUC 분포, 11 장면별 정답률 등 |
| 6 | `physics_feature_check/summary.md` | 물리 특징 10개의 real·sim 단변량 AUC, 주기·손 교체 불변성, 물체 치수 민감도 |
| 7 | `preprocess_domain_leakage_check/summary.md` | 공통 전처리(3 Hz 필터 → 10 Hz 격자)의 주기 불변성과 real/sim 누설 점검 |
| 8 | `mirror_fk_check/summary.md` | 좌우 거울 변환 검증(URDF 축으로 정한 부호, FK 위치·자세 오차 0) |

근거 논문 조사: `docs/research/관절궤적 기반 놓기 판정 논문 조사.md`(카드 18개), 질문별 노트는 `docs/research/notes/`.

## 코드
| 파일 | 역할 |
|---|---|
| `src/pipeline/routing.py` | 환경 판별(기록 간격 중앙값 < 0.07 s → real), 작업 손 판별(손가락 4개 표준편차) |
| `src/robot/mirror.py` | 좌우 거울. URDF 축에서 부호 자동 결정(sh_r·sh_y·wr_y·wr_r 반전), 자세는 S·R·S |
| `src/features/preprocess.py` | real·sim 공통 전처리: 손 판별 → 오른손이면 왼팔로 거울 → 3 Hz 필터 → 10 Hz 격자 → FK → 0.7 s 미분 → 잡기·놓기 |
| `src/features/release.py`, `smoothness.py` | 잡기·놓기 주기 검출, SPARC·LDLJ-V |
| `src/features/physics.py` | 물리 특징 10개(기울기, 수평 각속도, 놓은 높이, 착지 속도, 손가락 비동기, 무차원값, 넘어짐 여유도 S). `extractor.py`에 등록 |
| `src/dataset_split/build_mirrored_data.py` | 좌우 반전 CSV 생성(`data/mirrored/`, Git 제외) |
| `src/analysis/*_check.py` | 위 점검 3개 |
| `tests/test_{mirror,preprocess,physics}.py` | 합성 궤적·실제 파일 테스트 |
| `data/manifests/sim_2nd.csv`, `data/annotations/sim_scene.csv`, `data/reference/object_dimensions.json` | sim 목록, 장면 A/B(진단 전용), 물체 치수(**가정값**) |

## 다시 돌리기 (저장소 루트에서)
```bash
py -3.13 src/dataset_split/build_mirrored_data.py      # 반전 CSV(점검·테스트용), 한 번만
py -3.13 -m unittest discover -s tests
py -3.13 src/run_experiment.py experiments/claude/exp07__4feat_physics-pre-sim__logreg-l2_vs_shrink-lda_vs_logreg-l1__repeated-nested-cv.json
py -3.13 src/analysis/physics_feature_check.py
```
결과는 `output_v2/`(Git 제외)에 생긴다. 이 폴더의 파일은 저장소에서 다시 돌린 결과(2026-12-11)다.
CLAUDE 작업 폴더의 원래 실행과 비교했다. 요약 표(summary.csv)와 AUC 차이 표는 바이트 단위로 같다.
L1 로지스틱(liblinear, 난수 고정 없음)의 바깥 평가별 계수만 최대 0.057 다르고, AUC는 같다.

## 조심할 점
- **선택 편향**: 기울기는 같은 43개의 단변량 결과(0.71)를 보고 골랐다. fold 안에서 4개 중 고르는 L1 모델은 0.695로 차이가 약 0.01이지만, 독립 성능은 새 데이터로만 확인된다.
- **재는 시점에 민감**: 손을 다 편 뒤(t_r)에 재면 단변량 AUC 0.50, 0.5 s 전이면 0.68.
- **장면 B에서 약함**: 기울기 단일 정답률은 장면 A 실패 0.889·성공 0.767, 장면 B 실패 0.641·성공 0.500.
- **가설 미확인**: "손이 기운 만큼 큐브가 기울었다"는 영상으로 아직 확인하지 않았다.
- **라벨**: sim은 교수 제공 원래 라벨(재판정 전)이다.
