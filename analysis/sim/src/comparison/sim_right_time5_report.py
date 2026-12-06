"""Verify saved fold memberships, scores and plotted points; write the Korean report."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.metrics import confusion_matrix, f1_score

from src.features.sim_right_time5 import FEATURES, ROOT, SPEC
from src.experiment.sim_common import digest, save_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def indexed(path):
    return pd.read_csv(path).set_index("episode_id", verify_integrity=True).sort_index()


def verify(out, record):
    data = indexed(out / "episode_features.csv")
    split_dir = ROOT / SPEC["split_dir"]
    meta = read(split_dir / "metadata.json")
    pd.testing.assert_index_equal(indexed(split_dir / "development.csv").index, data.index)
    assert len(data) == 43 and data.label.value_counts().to_dict() == {0: 26, 1: 17}
    summary = pd.read_csv(out / "summary.csv").set_index("model")
    checks, predictions = {}, {}
    for model, chart_path in record["scatter"].items():
        chart = out / chart_path
        source = read(chart / "source.json")
        pred_path = (chart / source["input_csv"]).resolve()
        folder = out / "sim-right-time5" / model
        assert pred_path == (folder / "oof_predictions.csv").resolve()
        oof = indexed(pred_path)
        pd.testing.assert_frame_equal(oof[["label", "status", *FEATURES]], data[["label", "status", *FEATURES]])
        valid = oof[oof.status == "판정"]
        assert oof.loc[oof.status == "미판정", ["success_score", "prediction"]].isna().all().all()
        assert valid.success_score.between(0, 1).all()
        assert (valid.prediction == (valid.success_score > .5).astype(int)).all()
        assert set(oof.fold) == set(range(1, 6))
        model_cfg = read(folder / "model_config.json")
        assert model_cfg["feature_order"] == FEATURES and list(model_cfg["grid"].values()) == list(SPEC["models"][model]["grid"].values())
        cv = pd.read_csv(folder / "cv_metrics.csv").set_index("fold")
        for fold, expected in meta["folds"].items():
            i = int(fold)
            detail = read(folder / f"fold_{i}/model.json")
            tr, va = (set(expected[k]) for k in ("train", "valid"))
            active_tr = {j for j in tr if data.at[j, "status"] == "판정"}
            assert (not tr & va and tr | va == set(data.index) and len(va) in (8, 9)
                    and va == set(oof.index[oof.fold == i]) and active_tr == set(detail["fit_ids"]))
            for part, members in (("train", tr), ("valid", va)):
                assert members == set(indexed(split_dir / f"fold_{i}" / f"{part}.csv").index)
                assert members == set(detail[part + "_ids"])
            inner = read(split_dir / f"fold_{i}/inner_splits.json")
            assert inner == expected["inner"] == detail["inner_splits"]
            seen = []
            for pair in inner:
                a, b = map(set, (pair["train"], pair["valid"]))
                assert not a & b and a | b == active_tr and not (a | b) & va
                seen.extend(b)
            assert sorted(seen) == sorted(active_tr)
            candidates = detail["inner_candidates"]
            best = max(candidates, key=lambda x: x["mean_balanced_accuracy"])
            assert best["parameters"] == detail["selected"] == model_cfg["selected_by_fold"][fold]
            np.testing.assert_allclose(detail["scaler_mean"], data.loc[sorted(active_tr), FEATURES].mean())
            saved = indexed(folder / f"fold_{i}/valid_predictions.csv")
            pd.testing.assert_frame_equal(saved, oof[oof.fold == i], check_dtype=False)
            observed = valid[valid.fold == i]
            np.testing.assert_array_equal(confusion_matrix(observed.label, observed.prediction, labels=[0, 1]).ravel(),
                cv.loc[i, ["fail_as_fail","fail_as_success","success_as_fail","success_as_success"]].to_numpy())
        matrix = confusion_matrix(valid.label, valid.prediction, labels=[0, 1])
        ff, fs, sf, ss = map(int, matrix.ravel())
        score_row = pd.read_csv(folder / "oof_metrics.csv").iloc[0]
        for metrics in (summary.loc[model], score_row):
            np.testing.assert_allclose([metrics.fail_as_fail, metrics.fail_as_success, metrics.success_as_fail,
                metrics.success_as_success, metrics.balanced_accuracy, metrics.macro_f1, metrics.accuracy,
                metrics.abstained, metrics.coverage], [ff, fs, sf, ss, (ff / (ff+fs) + ss / (ss+sf))/2,
                f1_score(valid.label, valid.prediction, average="macro"), (ff+ss)/len(valid),
                len(oof)-len(valid), len(valid)/len(oof)])
        points = indexed(chart / "scatter_points.csv")
        pd.testing.assert_frame_equal(points[["label", "prediction", "fold", *FEATURES]],
                                      valid[["label", "prediction", "fold", *FEATURES]], check_dtype=False)
        wrong = valid.label != valid.prediction
        assert np.array_equal(points.misclassified, wrong)
        assert len(points) == source["point_count"] and fs+sf == source["oof_error_count"] == int(wrong.sum())
        pairs = pd.read_csv(chart / "pair_index.csv")
        assert list(zip(pairs.x_feature, pairs.y_feature)) == list(combinations(FEATURES, 2))
        for name in ("pairwise_labels", "pairwise_oof_errors"):
            pdf = PdfReader(chart / (name + ".pdf"))
            assert len(pdf.pages) == source["page_count_per_pdf"]
            for j, page in enumerate(pdf.pages, 1):
                s = " ".join(page.extract_text().split())
                for pair in pairs.loc[pairs.pdf_page == j, "pair"]:
                    assert f"Pair {pair}" in s
                assert "Black rings" in s
                if name.endswith("errors"):
                    assert f"OOF errors: {fs+sf}" in s
        predictions[model] = oof.prediction
        checks[model] = dict(oof_rows=len(oof), unique_ids=oof.index.nunique(), named_folds_verified=5,
                             inner_folds_verified=15, confusion=matrix.tolist(), point_count=len(points),
                             plotted_errors=fs+sf, pairs=len(pairs), pdf_pages_per_file=len(pdf.pages))
    disagreement = pd.DataFrame(predictions).dropna()
    disagreement = disagreement[disagreement.nunique(axis=1) > 1].astype(int)
    data[["episode_index", "label"]].join(disagreement, how="inner").to_csv(out / "disagreements.csv")
    return dict(passed=True, total=43, labels={"0":26, "1":17}, models=checks,
                disagreement_count=len(disagreement))


def write_report(out, record, validation):
    data = indexed(out / "episode_features.csv")
    diag = indexed(out / "phase_diagnostics.csv")
    complete = data.status == "판정"
    counts = data.loc[complete, "label"].value_counts()
    summary = pd.read_csv(out / "summary.csv")
    headings = ["접근 추종 오차 변동", "잡기·들기 네 손가락 차이", "들기 닫힘 기울기",
                "운반 손바닥 Y속도", "열림 직후 손바닥 최대 각속도"]
    lines = ["# 2차 Sim 오른팔·오른손 분류 실험", "", "## ① Real에서 Sim으로 옮긴 물리량", "",
             "| 물리량 | 계산 구간·변경점 | 단위 |", "|---|---|---|"]
    for name, s in zip(headings, SPEC["feature_definitions"].values()):
        lines.append(f"| {name} | {s['real_change']} | {s['unit']} |")
    lines.extend(["", SPEC["phase_rules"]["sim"], "",
                  "## ② 특징 추출 성공률과 미검출", "",
                  f"특징별 유효 수는 순서대로 {', '.join(map(str, data[FEATURES].count()))}개다. "
                  f"다섯 값이 모두 있는 에피소드는 {sum(complete)}/43개({complete.mean():.1%})이며 "
                  f"실패 {counts[0]}개, 성공 {counts[1]}개다.",
                  f"열림 직후 창의 관측 수는 {diag.release_window_n.min()}~{diag.release_window_n.max()}개다.",
                  "", "| 미판정 ID | 제공 라벨 | 사유 |", "|---|---:|---|"])
    for _, row in data[~complete].iterrows():
        lines.append(f"| {row.episode_index} | {row.label} | {row.missing_reason} |")
    audit = read(out / "input_audit.json")
    dt = audit["dt_min_median_max_s"]
    lines += ["", f"43개 CSV의 {len(audit['header'])}열 헤더가 동일하고 전체 {audit['total_frames']:,}프레임의 "
              f"timestamp가 파일 안에서 증가했다. Δt 최소·중앙·최대는 {dt[0]:.9f}, {dt[1]:.9f}, {dt[2]:.9f}초다. "
              f"누락·중복 frame_index는 {audit['missing_frame_indices']}·{audit['duplicate_frame_indices']}개다.",
              "", "[특징표](episode_features.csv) · [에피소드별 검출 구간과 사유](phase_diagnostics.csv) · "
              "[입력·좌표계 감사](input_audit.json) · [독립 검산](feature_validation.json)",
              "", "## ③ 세 모델의 합산 OOF 비교", "",
              "| 모델 | 실패 탐지 | 성공 오경보 | 균형 정확도 | macro F1 | 전체 정확도(판정분) | 미판정 | 정답/43 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        lines.append(f"| {row.model} | {row.fail_as_fail}/{counts[0]} | {row.success_as_fail}/{counts[1]} | "
                     f"{row.balanced_accuracy:.2%} | {row.macro_f1:.4f} | {row.accuracy:.2%} | "
                     f"{row.abstained} | {row.fail_as_fail + row.success_as_success}/43 |")
    lines += ["", "## ④ 외부 fold별 선택과 판정 불일치", "",
              "| fold | 전체 검증 수 | 유효 검증 수 | LDA shrinkage | L1 C | L2 C |", "|---:|---:|---:|---|---:|---:|"]
    folds = record["selected"]
    first = pd.read_csv(out / "sim-right-time5/lda/oof_predictions.csv")
    for i in range(1, 6):
        va = first[first.fold == i]
        settings = [next(iter(folds[k][str(i)].values())) for k in SPEC["models"]]
        lines.append(f"| {i} | {len(va)} | {va.prediction.notna().sum()} | " + " | ".join(map(str, settings)) + " |")
    lines.extend(["", "| ID | 실제 | LDA | L1 | L2 |", "|---:|---:|---:|---:|---:|"])
    for row in pd.read_csv(out / "disagreements.csv").to_dict("records"):
        lines.append("| " + " | ".join(str(row[k]) for k in ["episode_index","label",*SPEC["models"]]) + " |")
    lines.extend(["", f"불일치 {validation['disagreement_count']}개. 각 모델의 fold_N/model.json에 내부 후보별 3개 점수·평균과 선택 근거가 있다.",
        "", "## ⑤ 해석 한계와 재실행", "",
        "외부 층화 5분할 한 번의 개발 비교다. 클래스별 분모에서 미판정이 빠지므로 43개에 대한 판정률과 함께 읽어야 한다. "
        "손바닥 FK는 몸통 기준 로봇 자세를 추정한다. 제공 라벨의 물체 회전·기울기는 로그에서 직접 관측되지 않는다. "
        "낮은 샘플링률에서 표본 사이의 각속도 피크는 알 수 없다. 성공 클래스 점수는 분류기의 predict_proba(1)이다. "
        "동작의 수행 품질을 수치화하려면 품질 기준과 별도 검증이 필요하다.",
        "", f"실행 ID `{out.name}` · [검증 기록](validation.json) · [전체 지표](summary.csv)", "",
        "analysis/sim 폴더에서 실행한다.", "", "```powershell", record["command"], "```", ""])
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
