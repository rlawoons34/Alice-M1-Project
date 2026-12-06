# exp07 · 상위 쌍에서 하나를 더하거나 빼면 어떻게 되는가

## 질문과 설계

각 외부 훈련 집합 안에서 내부 점수가 높은 서로 다른 4쌍을 골랐다. 한 특징만 남긴 경우와, 상위 쌍의 다른 특징 또는 사전 지정 앵커를 하나 더한 경우를 같은 내부 분할에서 다시 평가했다.

개발 34개에서 외부 층화 5분할, 각 외부 훈련 내부 층화 3분할을 사용했다. 결측이 40%를 넘는 열과 사실상 상수인 열을 각 훈련 부분에서 거른 뒤 중앙값 대치와 표준화를 적용했다. 검증 에피소드는 해당 학습 모델의 가장 가까운 중심으로 배정했다. 군집별 성공·실패 대응은 훈련 다수표로 정했다. 묶음 선택에는 내부 평균 균형 정확도, macro F1, 작은 차원, 작은 k, 후보 순서를 차례로 사용했다.

## 개발 결과

| 조건 | 실패 탐지 | 성공 오경보 | 균형 정확도 | macro F1 | 성공 F1 | 정확도 |
|---|---|---|---|---|---|---|
| exp07 | 11/21 | 4/13 | 60.8% | 0.587 | 0.562 | 58.8% |

외부 fold별 단순 평균은 ARI 0.000, NMI 0.186, 실루엣 0.423였다. 실루엣은 계산 가능한 4/5개 fold의 평균이다. 군집 번호가 fold마다 달라 ARI·NMI를 OOF 전체에 합쳐 계산하지 않았다.

## 외부 fold별 실제 선택

| fold | 특징 또는 그룹 | 차원 | k | 내부 균형 정확도 | 외부 균형 정확도 |
|---|---|---|---|---|---|
| 1 | right_thumb_aux 개방 전 각도 변동 | 1 | 3 | 79.4% | 50.0% |
| 2 | right_thumb_aux 개방 전 추종오차 | 1 | 2 | 76.7% | 83.3% |
| 3 | right_thumb_aux 개방 전 추종오차 | 1 | 2 | 80.6% | 62.5% |
| 4 | 잡기 손바닥 저크 크기 평균 + 들기 손 닫힘 평균 + 운반 손바닥 가속도 크기 표준편차 | 3 | 3 | 81.7% | 30.0% |
| 5 | 잡기 손바닥 저크 크기 표준편차 + right_pinky 개방 후 왕복 각이동량 + 개방 시 손바닥 병진속도 norm | 3 | 3 | 82.2% | 62.5% |

## 개발 전체 재적합에서의 선택 근거

후보×k 88개 중 세 내부 fold 모두에서 평가 가능한 후보는 88개였다. 선택은 right_pinky 개방 전 추종오차 + right_thumb 개방 시 각도 + 개방 시 손바닥 병진속도 norm (k=3, 내부 균형 정확도 78.7%)였다. pair_047에 right_thumb_at_release 추가. 기존 쌍에 보완 정보가 있는지 평가.

| 상위 후보 | k | 내부 균형 정확도 | 내부 macro F1 |
|---|---|---|---|
| edit_right_pinky_pre_track+right_thumb_at_release+release_palm_vnorm | 3 | 78.7% | 0.774 |
| edit_right_pinky_pre_track+right_thumb_post_rate+release_palm_vnorm | 3 | 78.7% | 0.774 |
| edit_right_pinky_pre_track+right_thumb_aux_pre_track+release_palm_vnorm | 3 | 74.0% | 0.729 |
| edit_grasp_hand_closure_mean+right_index_post_rate+right_thumb_aux_pre_track | 3 | 73.5% | 0.701 |
| edit_grasp_hand_closure_mean+right_thumb_aux_pre_track+release_palm_vnorm | 3 | 72.6% | 0.700 |

## 특징 추가·제거 판단

가장 좋은 원래 쌍의 내부 균형 정확도는 69.3%, 최종 후보는 78.7%였다. 같은 개발자료에서 반복 탐색한 수치다. 다음 표는 최종 조합에 포함된 특징만 남긴 후보의 내부 최고값이다.

| 특징 | 내부 최고 균형 정확도 |
|---|---|
| right_pinky 개방 전 추종오차 + right_thumb 개방 시 각도 + 개방 시 손바닥 병진속도 norm | 78.7% |
| right_thumb 개방 시 각도 | 65.0% |
| right_pinky 개방 전 추종오차 | 54.2% |
| 개방 시 손바닥 병진속도 norm | 52.4% |

외부 5개 fold에서 최종 절차가 선택한 서로 다른 조합은 4개다. 시험을 열기 전에 최종 후보·중심·대치값·라벨 대응을 잠갔다. [보류 시험을 포함한 결론](sim_summary_report.md)

[후보별 판단 근거 · 내부 3개 점수 · 평가 가능 여부](../sim_dev_refit/sim_inner_candidates.csv) · [외부 OOF 예측](../sim_oof_predictions.csv) · [군집 산점도](sim_cluster_plots.pdf)
