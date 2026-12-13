# Alice M1 | Sim 분류 모델 이식

김재훈 · 2026년 12월 14일 · [팀 제출용 코드 기준 f0f479a](https://github.com/onlymi/team-eros-alice-m1-demo/tree/f0f479ad8624d80fdc8e6a882dd1f20f3dc61005)

**[ZIP 내려받기](./Alice_M1_Sim.zip?raw=1)** · [특징 계산](overlay/src/features/sim71/__init__.py) · [판정 코드](overlay/src/models/sim71.py) · [연결 부분](sim71.patch) · [검증 코드](overlay/tests/test_sim71.py)

이 브랜치에서 제출용 프로그램에 옮길 파일은 이 폴더에 모았습니다. 저장소 루트의 기존 개인 데모는 그대로 두었습니다. 팀이 최종 후보를 선택하면 아래 표에서 실행 ID를 골라 사용하세요. 모델 파일과 특징 추출 코드를 함께 옮겨야 합니다.

## 모델 선택

|기존 모델명과 설명|실험 근거|실행 ID|저장 파일|
|---|---|---|---|
|F_QUIET 고정형 · 위험·안정 규칙|exp50·53 → exp71|Quiet|[기본 파일](overlay/artifacts/sim/model.joblib)|
|EqualSec · 시간 보정 세 신호 평균|exp66 E02 → exp71|EqualSec|[대안](alternatives/EqualSec.joblib)|
|plus_A · M1에 누적 자전 추가|exp61 → exp71|plus_A|[대안](alternatives/plus_A.joblib)|
|M1 · 기울기와 최대 닫힘|exp26·70 → exp71|M1|[대안](alternatives/M1.joblib)|
|F_NEAR · 경계 부근 성공 복원|exp53·70 → exp71|F_NEAR|[대안](alternatives/F_NEAR.joblib)|
|GateCV · 규제 선택과 근접 보정|exp66·70 → exp71|GateCV|[대안](alternatives/GateCV.joblib)|
|EqualB · 원표본 동등 가중 평균|exp64 equal_B · exp70 → exp71|EqualB|[대안](alternatives/EqualB.joblib)|
|TanhB · 포화 평균|exp64 saturate_B · exp70 → exp71|TanhB|[대안](alternatives/TanhB.joblib)|
|knn_B 변형 · 가까운 이웃의 투표|exp64 → exp71 내부 평균 균형 정확도로 이웃 수 선택|64-knn|[대안](alternatives/64-knn.joblib)|

F_QUIET 원형은 내부 검증의 평균 AUC가 가장 높은 C를 0.01, 0.1, 1, 10 중 골랐습니다. 이번 Quiet은 C를 0.01로 고정했습니다. 여덟 특징과 위험·안정 규칙은 유지하고 계수와 경계값은 훈련 데이터에서 다시 구했습니다. 이 폴더의 파일은 모두 팀 개발 35편으로 다시 학습한 exp71 분류기입니다. 개인 데모의 [M1 원본](../../src/pipeline/sim_logreg.py)은 43편을 사용합니다.

## 적용 방법

1. ZIP을 풀고 apply_sim71.py가 있는 폴더를 sim71로 둡니다. 팀 제출용 저장소의 깨끗한 사본과 sim71 폴더를 같은 상위 폴더에 둡니다. 아래 명령은 팀 제출용 사본의 main.py가 있는 위치에서 실행합니다.
2. 팀 프로그램 의존성을 준비합니다. 검증에는 Python 3.14.4, scikit-learn 1.9.1, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, joblib 1.6.0, wittgenstein 0.3.5를 사용했습니다. 신뢰할 수 있는 joblib만 여세요.
3. 첫 줄은 호환성만 확인합니다. 두 번째 줄에 --apply가 있어야 파일이 변경됩니다. 다른 후보라면 두 줄의 Quiet를 동일한 실행 ID로 바꾸세요. sample_input은 확인할 2차 형식 CSV 폴더의 경로로 바꿉니다.

~~~powershell
python ../sim71/apply_sim71.py --model Quiet
python ../sim71/apply_sim71.py --model Quiet --apply
python -m unittest discover -s tests -p test_sim71.py
python main.py --input ./sample_input --output ./sim_result.csv
git status --short
~~~

기준 코드나 설정이 다르거나 기존 Sim 파일이 있으면 중단합니다. 후보를 바꾸려면 새 사본을 사용하세요. 커밋하거나 원격에 게시하는 기능은 없습니다.

## 변경 경로

- src/features/extractor.py 안에 입력 열 순서가 일치할 때만 별도 추출 함수를 부르는 세 줄을 넣습니다. sim71.patch는 그 차이를 확인하는 용도입니다. 스크립트를 실행했다면 다시 패치를 적용하지 마세요.
- src/features/sim71/에 양손 기구학 정의와 후보용 특징 계산을 추가합니다. src/models/sim71.py는 저장된 규칙과 계수로 분류합니다.
- artifacts/sim/model.joblib에 선택한 모델을 두고 tests/test_sim71.py를 추가합니다. 선택 외의 파일은 alternatives/에 남습니다. 저장소에 옮길 필요가 없습니다. config/demo.json, main.py, Real 모델과 분류 경로는 유지합니다.
- 아티팩트는 feature_names, feature_config, class_mapping, pipeline, training_metadata를 포함합니다. 이 모델들은 predict만 제공합니다. 성공·실패 확률이 비어 있는 것은 의도한 동작입니다. 점수나 문턱을 성공 확률로 읽지 않습니다.

## 확인 범위

제출 코드 사본에서 9종 모두 원본 43편의 연구 판정과 일치했습니다. 좌우 반전한 43편에서도 손과 판정을 대조했습니다. 인위적 반전은 실제 왼손 동작의 성능 근거로 쓸 수 없습니다. 이 대조에는 학습에 사용한 동작도 들어갑니다. 일반화 성능은 보고서의 교차검증을 사용합니다. 군집·과정 점수는 별도 연구 결과로 제공됩니다.
