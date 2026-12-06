"""Write the review report from the paired feature table and saved OOF evaluations."""

from src.visualization.real_sim_influence import overview_ids


def report(out, wide, scores, diagnostics, cfg, fixed_test_text):
    def lines(items):
        return "\n".join(items)

    def signed(v):
        return f"{v:+.2f}"

    top = overview_ids(wide)
    examples = lines(
        f"| {r.name_ko} | {signed(r.Real_beta)} / {signed(r.Sim_beta)} | {signed(r.Real_d)} / {signed(r.Sim_d)} | {signed(r.Real_pfi_pp)} / {signed(r.Sim_pfi_pp)} |"
        for r in wide.loc[top].itertuples()
    )
    perf = []
    coverage = []
    for dom, s in scores.items():
        f, t = s["classes"]
        perf.append(
            f"| {dom} | {s['n']} ({f}/{t}) | {s['fail_as_fail']}/{f} | {s['success_as_fail']}/{t} | {s['balanced_accuracy']:.3f} | {s['macro_f1']:.3f} | {s['final_C']:g} |"
        )
        d = diagnostics[dom]
        coverage.append(
            f"| {dom} | {s['complete']}/{s['n']} | {d['release_s'].notna().sum()}/{len(d)} | {1 / d['median_dt'].median():.1f} Hz |"
        )
    group = lines(
        f"| {label} | {scores['Real']['group_pfi_pp'][k]:+.2f} | {scores['Sim']['group_pfi_pp'][k]:+.2f} |"
        for k, label in [
            ("strict5", "단계별 기본 5개"),
            ("fingers", "손가락별 48개"),
            ("release", "개방 전후 12개"),
        ]
    )
    positive = (wide.Real_pfi_pp.round(9) > 0) & (wide.Sim_pfi_pp.round(9) > 0)
    shared = wide.loc[positive, "name_ko"].tolist()
    thumb = "right_thumb_aux_pre_track"
    idx = "right_index_post_retrace"
    body = f"""# Real과 Sim에서 작업 손의 어떤 특징이 성공·실패를 구분했나

개발 OOF에서 Real은 **접근 중 팔 추종오차 변동**을 섞었을 때 균형 정확도가 {wide.loc[cfg["source_feature_ids"][0], "Real_pfi_pp"]:.2f}%p 떨어졌다. Sim에서 하락폭이 가장 컸던 항목은 **개방 전 엄지 보조 추종오차**({wide.loc[thumb, "Sim_pfi_pp"]:.2f}%p)였다. 손가락 특징 48개를 함께 섞으면 두 환경 모두 성능이 하락했다. 개별 신호의 순위와 방향은 달라졌다.

![Real·Sim 특징 영향도 비교 요약](real_sim_overview.png)

각 환경에서 순열 중요도가 큰 네 특징의 합집합을 요약 그림에 표시했다. 동률은 소수점 9자리에서 판정하고 사전 특징 순서를 사용했다. 전체 그림은 **같은 65개 행과 같은 축 범위**를 사용한다.

[Real 전체 그림](real_features.png) · [Sim 전체 그림](sim_features.png) · [Real·Sim 통합 전체 그림](real_sim_all_features.png) · [수치 비교표](feature_comparison.csv)

## 같은 막대의 세 가지 의미

- **표준화 계수 β**는 해당 환경의 다른 입력을 고정하고 한 특징을 학습 표준편차 1개만큼 높일 때 성공 로그 오즈가 얼마나 변하는지 나타낸다. 오른쪽은 성공 점수 증가다. 최종 계수는 각 개발셋 전체로 적합했다.
- **Cohen’s d**는 해당 특징의 관측값에서 성공 평균과 실패 평균의 차이를 두 집단의 합동 표준편차로 나눈 값이다. 오른쪽은 성공 평균이 더 큼을 뜻한다. 특징별 분모와 원단위 평균은 각 환경의 influence.csv에 있다.
- **순열 중요도**의 단위는 %p다. 각 에피소드는 자신을 학습에 쓰지 않은 외부 fold 모델로 평가했다. 같은 검증 fold 안에서 한 열의 가능한 제공 에피소드를 모두 대입해 기대 균형 정확도를 계산하고, 원래 OOF 균형 정확도에서 뺐다. 양수는 섞을 때 성능이 낮아진다는 뜻이다. 음수는 해당 특징을 제거하고 재학습할 때 얻을 성능과 구분해야 한다.

β가 −0.33이면 다른 입력이 같을 때 해당 특징이 1 표준편차 큰 에피소드의 성공 오즈는 약 0.72배다. 성공 확률 변화량은 출발 확률에 따라 달라진다. β는 여러 특징을 함께 사용한 모델의 판단을 설명할 때, d는 모델 학습 전에 두 집단의 측정 차이를 살펴볼 때, 순열 중요도는 학습에서 제외한 에피소드에서 모델이 실제로 어떤 입력에 의존했는지 확인할 때 적합하다. 비슷한 입력끼리는 서로 대신할 수 있어 개별 순열 중요도가 작게 나올 수 있다.

한국어 참고 자료로 회귀계수와 승산비, 합동 표준편차로 계산한 평균 차이, 순열 중요도의 계산을 각각 확인할 수 있다. [Minitab · 로지스틱 회귀계수](https://support.minitab.com/ko-kr/minitab/help-and-how-to/statistical-modeling/regression/how-to/fit-binary-logistic-model/interpret-the-results/all-statistics-and-graphs/coefficients-and-regression-equation/) · [한국자료분석학회 · 효과크기 계산](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART002238763) · [Microsoft Learn · 순열 중요도](https://learn.microsoft.com/ko-kr/dotnet/machine-learning/how-to-guides/explain-machine-learning-model-permutation-feature-importance-ml-net)

## 특징별 방향과 중요도

아래 각 칸의 순서는 **Real / Sim**이다. 예를 들어 검지의 개방 후 왕복 각이동량은 Real {signed(wide.loc[idx, "Real_pfi_pp"])}%p, Sim {signed(wide.loc[idx, "Sim_pfi_pp"])}%p였다. 계수와 집단 평균 차이에 더해, 실제 검증 판정의 변화를 같이 읽어야 한다.

| 특징 | β | d | 순열 중요도 (%p) |
|---|---:|---:|---:|
{examples}

개별 순열 중요도가 양쪽 모두 양수인 특징은 {len(shared)}개다. {", ".join(shared) if shared else "해당 항목 없음"}. 표본 수와 선택한 성능 지표에 따른 관찰값이며, 통계적 유의성이나 양쪽에서 쓸 최적 조합을 검증한 결과로 볼 수 없다.

### 묶음 전체를 같은 에피소드에서 가져왔을 때

| 특징 묶음 | Real 하락폭 (%p) | Sim 하락폭 (%p) |
|---|---:|---:|
{group}

같은 행의 여러 특징을 함께 옮겨 묶음 내부의 상관을 유지했다. 묶음 중요도는 개별 중요도의 합과 다를 수 있다. 음수인 묶음은 해당 개발 검증에서 섞은 점수가 더 높았다는 뜻이다.

## 평가 표본과 측정 조건

| 도메인 | 개발 수 (실패/성공) | 실패 탐지 | 성공 오경보 | 균형 정확도 | macro F1 | 최종 C |
|---|---:|---:|---:|---:|---:|---:|
{lines(perf)}

| 도메인 | 65개 모두 관측 | 원시 개방 검출 | 대표 기록률¹ |
|---|---:|---:|---:|
{lines(coverage)}

¹ 에피소드별 중앙 프레임 간격의 중앙값을 역수로 바꿨다. Real은 기존 개발 40개와 외부 5분할, Sim은 sim_hand_holdout42의 개발 34개와 외부 5분할을 사용했다. Real 시험 8개·Sim 시험 9개는 이 분석의 지표 및 특징 순위 산출에서 제외했다. 에피소드 번호와 성공·실패 폴더명은 모델 입력에서 제외했다. 이전 Sim exp08에서 같은 B 모델은 고정 시험 9개 모두를 오판했다. Sim OOF에서 얻은 중요도의 일반화에는 이 반대 근거도 함께 고려해야 한다.

- **시간과 좌표**. Real 왼손과 Sim 오른손에 동일한 exp05 시간 기반 계산식을 적용했다. 엄지·엄지 보조를 포함한 6채널 각각의 8개 손가락 요약, 5개 기본 특징과 개방 전후 12개를 쓴다. 김세민의 Real 원안에서 유래한 것은 기본 5개다. 이번 Real 값은 두 환경의 시간을 맞추려고 초 단위 공식을 새로 적용한 값이다. 기존 Real Strict5의 rad/frame 값이나 12프레임 측정값과 구분된다.
- **손가락과 손바닥**. 검지·중지·약지·소지는 열 이름으로 정렬했다. † Real thumb_p ↔ Sim thumb, Real thumb_y ↔ Sim thumb_aux는 저장소 변환 스크립트의 추정 대응이다. 두 엄지의 개별 16개 특징은 대응을 전제로 비교한다. 몸통 기준 +Y는 양쪽 모두 왼쪽이다. 좌우 반전 없이 원래 속도와 관절각 부호를 사용해 동일한 관절각 변화가 양손에서 동일한 물리 동작을 보장하지 않는다. 왼팔 원자료의 모든 프레임에서 URDF 왼팔 정기구학과 계산 경로의 고정 좌표 차이를 검산했다.
- **관측 조건**. 개방 전후 0.40초에서도 기록률에 따라 관측한 속도 피크가 다를 수 있다. Real과 Sim은 물체 형상과 수집 환경이 다르다. Sim 실패는 낙하·착지 과정에서 물체 자체가 크게 회전하거나 기울어진 경우를 포함한다. 물체 자세·접촉력은 이 특징으로 직접 측정하지 않는다. 이 분석은 환경별 성공 라벨과 로봇 로그의 관계를 비교한다.
- **학습과 선택**. 각 환경에서 독립적으로 L2 로지스틱 회귀(lbfgs, balanced, 최대 2000회)를 적합했다. 각 외부 학습셋 내부의 층화 3분할(seed 42)에서 C ∈ {{0.1, 1, 10}}의 평균 균형 정확도를 비교하고 동률 시 앞 후보를 채택했다. 중앙값 대체와 표준화는 해당 학습 데이터에서만 적합했다. 각 환경의 표준편차 1개는 서로 다른 원단위 변화일 수 있다. 임계값은 성공 확률 0.5다.
- **표본과 적용 범위**. 모델당 입력은 65개지만 개발 표본은 40개·34개다. 서로 비슷한 손가락 특징은 예측 정보를 공유한다. 작은 순위 차이나 부호 변화 하나를 새 환경의 실패 원인으로 단정하기 어렵다. 두 도메인을 합치거나 한 모델을 다른 도메인에 적용한 평가는 수행하지 않았다. 개방 후 0.40초를 보는 동작 후 판정이며, 성공 확률을 수행 품질 점수로 쓰려면 별도 검증이 필요하다.

특징 CSV의 `right_` 표기는 기존 Sim B와 대조하기 위한 ID다. Real 측정에 사용한 왼쪽 관절 열 이름은 특징 사전의 `real_signal`에 기록했다.

{fixed_test_text}

## 수치와 재실행

[특징 ID·정의·단위·출처](feature_dictionary.csv) · [Real 관측 수·영향도](Real/influence.csv) · [Sim 관측 수·영향도](Sim/influence.csv) · [Real OOF](Real/oof_predictions.csv) · [Sim OOF](Sim/oof_predictions.csv) · [실행 매니페스트]({cfg["experiment_name"]}__run.json)

작업환경은 analysis/sim/requirements-sim.txt를 따른다. 한국어 글꼴을 사용할 수 있는 환경에서 저장소 루트를 기준으로 실행한다.

```powershell
Push-Location analysis/sim
try {{ python -E -s -B -X utf8 -m src.experiment.run_real_sim_influence }} finally {{ Pop-Location }}
```

각 실행은 output_v2/baseline/batch_cv에 새 폴더를 만든다. Git에 동봉한 runs 사본과 재실행 표는 특징 ID·도메인·에피소드 ID로 맞춰 비교할 수 있다.
"""
    (out / "real_sim_report.md").write_text(body, encoding="utf-8")
