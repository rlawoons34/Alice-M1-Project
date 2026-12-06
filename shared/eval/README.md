# GPT·Claude Real/Sim 통합 분류 제출 규약

개발 74개에서 같은 에피소드의 외부 검증 예측을 비교한다. 두 방법과 파라미터 선택 절차를 고정한 뒤 기존 보류 17개를 한 번씩 평가한다. 주 지표는 Real 균형 정확도와 Sim 균형 정확도의 단순 평균이다. 추론 시 두 환경의 비율을 알 수 없으므로 각각 절반의 비중을 준다.

## 공통 파일과 작업트리

로컬 `Alice-M1-Project`의 `shared/eval-v1` 브랜치에 있는 파일을 공통 원본으로 사용한다. `work-claude`와 `work-codex`에서는 `../Alice-M1-Project/shared/splits/mixed91_v1/`을 읽고, 자기 작업트리의 `output_v2/<실행 ID>/`에 예측을 쓴다. 다른 컴퓨터에서는 승인된 동일 버전을 체크아웃하고 분할 해시를 확인한다.

| 파일 | 행 | 사용법 |
|---|---:|---|
| `episodes.csv` | 91 | `(source,file_name)`이 유일 키. `split_role`은 `dev` 또는 `holdout`. `csv_sha256`은 실제 모델 입력 CSV의 바이트 해시 |
| `outer_folds.csv` | 1,480 | repeat 0~19, fold 0~4. 같은 repeat에서 fold=k인 행이 외부 검증, 나머지가 외부 훈련 |
| `inner_folds.csv` | 5,920 | 먼저 (repeat,outer_fold)를 고른다. 이 집합 안에서 inner_fold=j가 내부 검증, 나머지가 내부 훈련. j는 0~2 |
| `metadata.json` | 1개 | 원래 분할표 경로, seed 식, 입력 정렬, 라벨 버전, 생성 시각(UTC), 생성기 이력과 표별 해시 |

분할 버전은 `mixed91_v1`, 공통 `split_sha256`은 `7b5ff23a3052dd41b8ae0f0857154e7ed1f52318b24176d67f127fe568b131da`다. 이 값은 라벨 버전·분할 버전·세 CSV 해시를 묶은 값이다. 생성 시각이 달라도 같은 배정이면 같다. 생성기는 저장소 안의 기존 분할표를 재사용한다. 두 보류 명단이 `work-codex`의 지정 파일과 바이트 단위로 같음을 확인했다.

| 역할 | Real 성공 / 실패 | Sim 성공 / 실패 |
|---|---:|---:|
| 개발 | 23 / 17 | 13 / 21 |
| 보류 | 4 / 4 | 4 / 5 |

Real 원천은 `dataset/26_2_machinelearning_1st_data_real2sim_fmt`, Sim 원천은 `dataset/26_2_machinelearning_2nd_data_sim`이다. 폴더 라벨은 `success=1`, `fail=0`이다. 원천 폴더 아래 `success|fail/file_name`으로 CSV를 찾는다. 원래 제공 라벨을 유지했다. 보류는 모델 선택에서 제외한 기존 시험 파일을 뜻하며 Sim 9개는 성공·실패 층화 추출로 선정됐다. 영상 판독 모호성은 별도 정보다. 과거 Sim 보류 예측을 검토한 이력이 있어 결과에는 ‘기존 고정 보류셋 재평가’라고 표시한다.

## 양쪽 학습자가 지킬 조건

1. 특징 ID·순서·물리량·시간창·결측 대체 방식을 먼저 맞추고 같은 `feature_spec_id`를 기록한다. 파일명, 폴더명, 에피소드 번호, 전체 길이, 실제 출처는 분류기와 라우터의 추론 입력에서 제외한다. 출처와 라벨은 분할·채점을 맡는 바깥 코드에서 관리한다.
2. 내부 훈련 부분에서 결측 대체·학습형 특징 선택·스케일러를 적합한다. 모델은 L2 로지스틱, `solver=lbfgs`, `class_weight=balanced`, `max_iter=2000`이다. GPT는 혼합 훈련 부분에 공통 StandardScaler와 모델 하나를 적합한다. Claude는 훈련 부분의 실제 출처를 이용해 도메인별 StandardScaler와 전문가 모델 두 개를 적합하고, 검증·데모에서는 로그에서 추정한 경로로 예측한다. 라우터 버전, 판단 규칙, 유보 시 대체 경로를 기록한다.
3. C 후보 순서는 `[0.1,1,10]`이다. 같은 외부 훈련셋의 내부 검증 세 부분에서 얻은 예측을 모아 `domain_macro_ba`를 계산한다. Claude의 내부 점수도 추정 라우팅 결과를 사용한다. 전문가별 C를 따로 선택할 때는 (Real C, Sim C)의 후보 쌍을 후보 순서대로 평가한다. 동점은 앞선 후보로 정한다. 선택 후 외부 훈련 전체에서 재적합하고 외부 검증에 한 번 적용한다. 판정 임계값은 항상 0.5다.
4. 최종 74개 재적합에 쓸 설정도 보류 예측 전에 고정한다. 별도 최종 내부 분할표를 만들지 않는 v1에서는 100개 외부 훈련에서 선택된 C(Claude는 C 쌍)의 최빈값을 쓰고 동률이면 같은 후보 순서를 쓰는 방식을 권한다. 확정한 규칙과 실제 최종 C를 `run_meta.json`에 남긴다. 보류 17개 전체를 채점하고 라우팅 오류와 대체 경로 사용도 포함한다.

## 제출물

실행마다 개발 예측 CSV 1개(1,480행)와 `run_meta.json`을 제출한다. 보류 평가 때는 동일 실행 ID로 보류 예측 CSV 1개(17행)를 추가하고 실행 기록에 `final`을 포함한다. 파일 이름은 자유이며 CLI에 실제 경로를 넘긴다. 각 CSV는 아래 헤더를 가진 UTF-8 파일이다. 예시 행은 규약 설명용 가상 예측이다.

```csv
run_id,method,split_version,repeat,fold,source,file_name,y_true,p_success,y_pred,route_pred,fallback_used
run_g,gpt,mixed91_v1,0,0,real,episode_000001.csv,0,0.34,0,,
```

```csv
run_id,method,split_version,repeat,fold,source,file_name,y_true,p_success,y_pred,route_pred,fallback_used
run_c,claude,mixed91_v1,,,sim,episode_000012.csv,1,0.26,0,real,false
```

`source`는 채점용 실제 출처다. `p_success`는 성공 확률이며 반올림 전 정밀도로 저장한다. `y_pred = int(p_success >= 0.5)`다. GPT의 라우팅 두 칸과 보류 CSV의 repeat·fold는 빈 칸이다. Claude의 `route_pred`는 `real|sim`, `fallback_used`는 `true|false`다. 판단 유보 후 대체 경로가 작동한 경우 `unknown,true`도 허용한다.

아래 Claude 실행 기록은 일부 fold만 보인 축약 예시다. 실제 OOF 제출에는 `r00_f00`부터 `r19_f04`까지 모두 필요하다. GPT는 `method=gpt`, `scaler_scope=common`이고 fit 하나는 `{"C":1,"threshold":0.5}` 형태다. 두 실행은 같은 `feature_ids`, `feature_spec_id`, `imputation` 값을 기록한다.

```json
{
  "run_id": "run_c",
  "method": "claude",
  "code_commit": "<실제 모델 코드 커밋>",
  "split_version": "mixed91_v1",
  "split_sha256": "7b5ff23a3052dd41b8ae0f0857154e7ed1f52318b24176d67f127fe568b131da",
  "feature_ids": ["<공통 특징 1>", "<공통 특징 2>"],
  "feature_spec_id": "<공통 특징 정의 버전>",
  "model": {"family":"logistic_regression","penalty":"l2","solver":"lbfgs","class_weight":"balanced","max_iter":2000},
  "scaler": "StandardScaler", "scaler_scope": "per_domain", "imputation": "train_median",
  "inner_metric": "domain_macro_ba", "c_grid": [0.1,1,10], "decision_threshold": 0.5,
  "router_version": "<버전>", "router_rule": "<로그 기반 규칙과 대체 경로>",
  "final_selection_rule": "outer_mode_first_grid_tie",
  "fits": {"r00_f00":{"real_C":1,"sim_C":0.1,"threshold":0.5},"final":{"real_C":1,"sim_C":1,"threshold":0.5}}
}
```

## 실행과 결과

Windows PowerShell에서 `Alice-M1-Project`를 현재 폴더로 둔다. 프로젝트의 Python 의존성은 저장소 루트의 `requirements.txt`에 있다.

```powershell
py -3.13 -B shared/make_splits.py --check
py -3.13 -B -m unittest discover -s shared/eval -p test_compare.py -v
py -3.13 -B shared/eval/test_compare.py --smoke smoke_review_02
```

세 번째 명령은 seed 20261206의 무작위 예측과 완벽한 정답 예측으로 실제 집계 경로를 실행한다. `shared/results/smoke_review_02/`에 가상 결과임을 표시한다. 실행마다 새 comparison ID를 쓴다.

```powershell
$g = '..\work-codex\output_v2\mixed\run_g'
$c = '..\work-claude\output_v2\mixed\run_c'
py -3.13 -B shared/eval/compare.py --comparison-id dev_01 --gpt-dev "$g/oof_predictions.csv" --claude-dev "$c/oof_predictions.csv"
py -3.13 -B shared/eval/compare.py --comparison-id final_01 --gpt-dev "$g/oof_predictions.csv" --claude-dev "$c/oof_predictions.csv" --gpt-holdout "$g/holdout_predictions.csv" --claude-holdout "$c/holdout_predictions.csv"
```

기본 메타데이터 경로는 각 개발 CSV 옆의 `run_meta.json`이다. 필요하면 `--gpt-meta`, `--claude-meta`로 지정한다. 집계기는 제출물 하나라도 불완전하면 메시지를 출력하고 0이 아닌 종료 코드로 중단한다. 검증과 집계가 끝나면 새 결과 디렉터리를 한꺼번에 공개한다.

| `shared/results/<comparison_id>/` 파일 | 내용 |
|---|---|
| `summary.csv` | 방법·지표별 평균/표준편차/범위, 짝지은 차이(%p)와 우세 횟수, 보정 t검정, 보류 결과. `fraction`은 0~1, `pp`는 퍼센트포인트 |
| `per_repeat.csv` | 반복마다 74개 전체에서 계산한 5개 방법의 점수와 Claude−GPT 주 지표 차이. 실패 탐지 건수는 `fail_detected / fail_n`, 놓친 실패는 `fail_missed`. `cm_ij`는 실제 i·예측 j 건수 |
| `paired_episodes.csv` | 1,480개 짝의 두 확률·판정·정오·라우팅 기록 |
| `holdout_table.csv` | 양쪽 보류 파일 제출 시 생성. 17개 각각의 정오와 `gpt_only`, `claude_only` 등 정오 조합 |
| `report.md` | 한국어 결과, 실제 출처 × Claude 추정 출처 표, 보류 불일치 사례 명단과 exact McNemar p값, 입력 해시 |
| `baseline_predictions.csv` | 같은 제출 열의 전체 다수·실제 출처별 다수·실제 출처별 번호 기준선. 각 외부 훈련 부분에서만 적합하고 보류에서는 개발 전체를 사용한다. 다수 기준선은 훈련 성공률, 번호 기준선은 출처별 번호 1개를 쓴 표준화 로지스틱의 성공 확률을 낸다. 모두 0.5 이상이면 성공이다. |

반복별 주 지표 차이의 표준편차는 분할 민감도를 보여준다. Nadeau–Bengio 근사 검정에는 **100개 외부 fold** 각각의 `Claude−GPT` 주 지표 차이(%p)를 넣는다. 보정 표준오차는 `sqrt((1/100 + mean(n_valid/n_train)) × sample_variance(d))`이며 표본분산의 분모와 t분포 자유도는 99다. 양측 p값과 근사 95% 구간을 보고한다. fold 평균과 74개 예측을 합친 반복별 지표는 가중치 차이로 달라질 수 있다. 차이 분산이 0이면 검정값은 산출 불가로 표시한다. 보류의 양측 exact McNemar는 불일치 b+c건 중 b건에 대한 이항 검정으로, b+c=0이면 p=1이다. [scikit-learn의 반복 CV 분산 보정 예제](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html)

도메인 AUC는 Sim을 양성, 성공 확률을 점수로 고정한다. 전체·실제 성공 내·실제 실패 내 값을 함께 읽는다. 라우터의 정확도는 실제 출처와 추정 출처의 대응표로 확인한다.

### 생성 이력과 승인

`generated_utc`는 최초 생성 시각이다. `base_commit`은 생성 당시 HEAD이고 `generator_sha256`은 실제 생성기 코드의 바이트 해시다. 생성기가 아직 커밋되지 않은 검토본은 `generator_commit=null`로 기록한다. 승인 후 해당 생성기가 커밋된 시점에 `py -3.13 -B shared/make_splits.py --record-generator-commit`을 실행하면 원본에서 재생성한 세 표와 코드 바이트를 대조한 뒤 실제 커밋을 기록한다. 이 작업은 분할 해시를 유지한다. 시험 배포 후 라벨이나 배정이 바뀌면 새 분할 버전을 발행한다.
