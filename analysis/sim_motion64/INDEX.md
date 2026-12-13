# ALICE M1 · 세 특징으로 배치 성공 판정하기

**빠르게 읽으려면 [팀 요약](brief.pdf)을 연다.** [3D 그래프](interactive/index.html)에서 tanh 평균 B를 선택하고 3번과 38번을 번갈아 보면 같은 크기의 오차라도 왜 다른 신호가 필요한지 볼 수 있다. 파일을 로컬 브라우저로 연다.

## 보고서와 근거

- 종합 보고서 [PDF](report.pdf) · [편집 가능한 Word](report.docx) · [Markdown](report.md)
- 발표용 요약 [PDF](brief.pdf) · [Word](brief.docx)
- [모델 비교와 판정 근거 PDF · 16쪽](team_review.pdf)에서 49번의 점수 계산(5쪽), 성공과 실패의 영상 비교(11·13쪽), 전체 43편의 판정 횟수(16쪽)를 확인할 수 있다.
- [연구 진행](progress.md) · [사전 가설](code/docs/analysis/sim64/protocol.md) · [원문 12편](literature.md) · [모델별 원리와 사례](models.md)
- [기하 분석](geometry/geometry.md) · [선형 상한](geometry/linear_ceiling.csv) · [단조 상한 증명](geometry/monotone_bound.json) · [가까운 반대 라벨](geometry/distances.csv)

## 성능과 사례

- [비교와 결론](comparison.md) · [168개 절차](comparison.csv) · [조건 A~G](conditions.csv) · [기존 모델까지 포함](paired_metrics.csv)
- [43개 판정표](episode_votes.csv) · [오분류별 횟수](errors.csv) · [모델군별 사례](casebook.csv) · [추가·누락과 한 편 제외](episode_deltas.csv)
- [원자료 재계산](source_check.json) · [특징 43행](features.csv) · [이벤트](events.csv) · [시점 이동](windows.csv) · [모든 분할](splits.json)
- [외부 검증 예측](oof_predictions.csv) · [반복별 지표](oof_metrics.csv) · [전체 요약 분포](summary.csv) · [외부 폴드별](cv_metrics.csv) · [훈련 성능](train_metrics.csv)
- [39개 설정 성능](grid_summary_B.csv) · [내부 탐색](search.csv) · [최종 선택](choices.csv) · [선택 빈도](choice_counts.csv) · [모델 순위](rank_B.csv)
- [짝 비교와 95% 구간](paired.csv) · [반복별 차이](paired_repeats.csv) · [순열 검정](permutation.json) · [라벨을 바꾼 재학습 결과](null.csv)
- [계수와 법선](coefficients.csv) · [반복별 가중치](coefficient_repeats.csv) · [계수 통계](coefficient_summary.csv) · [공통 좌표계 안정성](boundary_consistency.csv) · [부호 거리](distances.csv) · [지지점](support.csv) · [제거 후 재학습](influence.csv)

## 그림과 실행

- [인터랙티브 조작과 해석](interactive/guide.md) · [성능 그림 8종](performance/performance.md) · [단면 그림 11종](boundary/guide.md)
- [실제 라벨](scatter/20261213_162107_638503/pairwise_labels.pdf) · [조건 B의 오분류](scatter/20261213_162107_638503/pairwise_oof_errors.pdf) · [그림에 연결한 점](scatter/20261213_162107_638503/scatter_points.csv)
- [재현 방법](README.md) · [훈련 코드](code/src/training/sim64_train.py) · [예측 코드](code/src/models/sim64_predict.py) · [모델 재생성](reproduce.py) · [문턱](model.json) · [실행 예시](example.json)
- [입력 설정](batch_config.json) · [실행 기록과 전체 경로](exp64__3feat_tilt-lift-unwind__linear_vs_kernel_vs_tree__nested6x10__run.json) · [검증 요약](verification.json) · [독립 계산](cv_verification.json) · [한 편 입력](inference_check.json) · [브라우저 시험](interactive/browser_qa.json)

원 표기 A·B는 장면이다. 모델명 맨 끝 A~G는 운용 목적이다. 평가용 표와 전체 재학습 예측은 따로 보관했다. 모델 파일은 README에 따라 저장소의 Sim CSV에서 다시 생성한다.
