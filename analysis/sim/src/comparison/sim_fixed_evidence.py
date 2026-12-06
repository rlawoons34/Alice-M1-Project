"""Explain the previously reported Sim B errors with its locked development fit."""

import numpy as np
import pandas as pd
from scipy.special import expit

from src.comparison.real_sim_inputs import ROOT, REPO, read, verify, write
from src.experiment.sim_common import digest

TEST_FEATURES = ROOT / "runs/20261204_181235_344010/sim_test_features.csv"


def fixed_evidence(out, cfg, names):
    folder = out / "Sim"
    setup = cfg["sim"]
    split = pd.read_csv(ROOT / setup["split"] / "sim_test.csv", index_col="episode_id")
    test = pd.read_csv(TEST_FEATURES, index_col="episode_id", float_precision="round_trip")
    pd.testing.assert_index_equal(test.index, split.index)
    # Raw test data have already been used for a published evaluation. Check only provenance here.
    for row in split.itertuples():
        verify(digest(REPO / setup["root"] / row.path) == row.sha256, "Unexpected test data")

    model = read(folder / "models.json")["final"]["model"]
    ids = model["kept"]
    dev = pd.read_csv(folder / "features.csv", index_col="episode_id", float_precision="round_trip")
    test = test[ids]
    train = dev[ids]
    rows = []
    for feature in ids:
        x, y = train[feature], test[feature]
        rows.append(
            dict(
                feature_id=feature,
                name_ko=names[feature],
                dev_n=x.count(),
                test_n=y.count(),
                dev_fail_mean=x[dev.label == 0].mean(),
                dev_success_mean=x[dev.label == 1].mean(),
                test_fail_mean=y[split.label == 0].mean(),
                test_success_mean=y[split.label == 1].mean(),
                dev_min=x.min(),
                dev_max=x.max(),
                test_min=y.min(),
                test_max=y.max(),
                test_outside_dev_range=((y < x.min()) | (y > x.max())).sum(),
            )
        )
    shifts = pd.DataFrame(rows).set_index("feature_id")
    shifts["class_mean_sign_reversed"] = (shifts.dev_success_mean - shifts.dev_fail_mean) * (
        shifts.test_success_mean - shifts.test_fail_mean
    ) < 0
    write(shifts.reset_index(), folder / "development_test_distributions.csv")

    tables = {}
    for cohort, frame in (("development", train), ("test", test)):
        filled = frame.fillna(pd.Series(model["median"], index=ids))
        terms = (filled - model["mean"]) / model["scale"] * model["beta"]
        logit = terms.sum(axis=1) + model["intercept"]
        p = expit(logit)
        info = pd.DataFrame(
            dict(
                episode_id=frame.index,
                split=cohort,
                label=(dev if cohort == "development" else split).label.to_numpy(),
                intercept=model["intercept"],
                logit=logit,
                success_probability=p,
                prediction=(p >= cfg["threshold"]).astype(int),
                largest_positive=terms.idxmax(axis=1),
                largest_positive_term=terms.max(axis=1),
                largest_negative=terms.idxmin(axis=1),
                largest_negative_term=terms.min(axis=1),
            )
        )
        tables[cohort] = info
        write(terms.rename_axis("episode_id").reset_index(), folder / (cohort + "_logit_terms.csv"))
    write(pd.concat(tables.values(), ignore_index=True), folder / "fixed_model_evidence.csv")
    t = tables["test"]
    verify((t.label != t.prediction).sum() == 9, "Frozen test result differs from exp08")
    return t, shifts


def evidence_text(test, shifts, names):
    rows = []
    for r in test.itertuples():
        key = r.largest_positive if r.prediction else r.largest_negative
        term = r.largest_positive_term if r.prediction else r.largest_negative_term
        rows.append(
            f"| {r.episode_id} | {'성공' if r.label else '실패'} | {r.success_probability:.3f} | {names[key]} ({term:+.2f}) |"
        )
    feature = shifts.loc["right_thumb_aux_pre_track"]
    return (
        f"""## 기존 Sim 고정 시험 9개의 오판

개발 전체에서 고정한 B의 중앙값·표준화·계수와 임계값 0.5로 기존 시험 예측을 복원했다. 시험의 실제 실패 {int((test.label == 0).sum())}개는 모두 성공으로, 실제 성공 {int((test.label == 1).sum())}개는 모두 실패로 판정했다. 아래는 각 오판 방향으로 로그 오즈를 가장 크게 움직인 항이다. 절편에 65개 항을 모두 더해야 해당 확률을 얻는다.

| 시험 에피소드 | 실제 | 성공 확률 | 오판 방향으로 가장 크게 기여한 특징 (β × 표준화값) |
|---|---|---:|---|
"""
        + "\n".join(rows)
        + f"""

65개 중 {int(shifts.class_mean_sign_reversed.sum())}개에서 성공 평균과 실패 평균의 순서가 개발과 시험 사이에 뒤집혔다. 시험값이 개발의 전체 관측 범위를 한 번이라도 벗어난 특징은 {int((shifts.test_outside_dev_range > 0).sum())}개였다. 예를 들어 Sim 개발에서 순열 중요도가 가장 큰 **개방 전 엄지 보조 추종오차**의 평균은 개발 실패 {feature.dev_fail_mean:.3f} rad·성공 {feature.dev_success_mean:.3f} rad, 시험 실패 {feature.test_fail_mean:.3f} rad·성공 {feature.test_success_mean:.3f} rad였다. 이 비교는 관측된 값만 사용했다.

확인된 것은 이 아홉 사례에서 어떤 입력이 고정 예측을 어느 쪽으로 움직였는지다. 표본이 작고 특징끼리 상관되어 있어, 우연한 표본 구성·과적합·관측하지 않은 물체 동작 각각의 기여도는 분리할 수 없다. 개발 에피소드의 항도 동일한 최종 모델로 저장했다. 이때 개발 예측은 학습 내 예측이므로 개발 성능은 별도 OOF 표에서 읽는다. 시험은 모델이나 특징 순위 선택에 사용하지 않았다.

[65개 개발·시험 분포](Sim/development_test_distributions.csv) · [에피소드별 고정 모델 예측 근거](Sim/fixed_model_evidence.csv) · [개발의 전체 기여항](Sim/development_logit_terms.csv) · [시험의 전체 기여항](Sim/test_logit_terms.csv)"""
    )
