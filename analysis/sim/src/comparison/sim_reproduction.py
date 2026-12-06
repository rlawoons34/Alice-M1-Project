"""Compare regenerated values, fold choices, predictions and plotted data to the archive."""

import pandas as pd
from pypdf import PdfReader

from src.experiment.sim_common import ROOT, digest
from src.training.sim_hand_nested import read


def compare_csv(left, right):
    a, b = (pd.read_csv(path) for path in (left, right))
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-9, rtol=1e-10)
    return len(a)


def check_pdf(left, right):
    a, b = (len(PdfReader(p).pages) for p in (left, right))
    if a != b or a < 1:
        raise ValueError(f"PDF page count differs: {right}")
    return a


def compare(strict, hand):
    original = ROOT / "runs"
    old_strict = original / "20261203_224458_058877"
    old_hand = original / "20261204_181235_344010"
    comparisons = {}
    pages = {}
    for name in ("episode_features.csv", "phase_diagnostics.csv", "summary.csv", "disagreements.csv"):
        comparisons["exp04/" + name] = compare_csv(old_strict / name, strict / name)
    models = list(read(strict / "validation.json")["models"])
    for model in models:
        old, new = (r / "sim-right-time5" / model for r in (old_strict, strict))
        for name in ("cv_metrics.csv", "oof_metrics.csv", "oof_predictions.csv"):
            comparisons[f"{model}/{name}"] = compare_csv(old / name, new / name)
        for i in range(1, 6):
            p = f"fold_{i}/model.json"
            a, b = (read(d / p) for d in (old, new))
            for key in ("train_ids", "valid_ids", "fit_ids", "inner_splits", "inner_candidates", "selected"):
                if a[key] != b[key]:
                    raise ValueError(f"{model} fold {i}: {key}")
        charts = [next(d.glob("scatter/*/source.json")).parent for d in (old, new)]
        for name in ("scatter_points.csv", "pair_index.csv"):
            compare_csv(*(p / name for p in charts))
        for name in ("pairwise_labels.pdf", "pairwise_oof_errors.pdf"):
            pages[f"{model}/{name}"] = check_pdf(*(p / name for p in charts))
    raw = [next(d.glob("scatter/*/sim_feature_pairs.pdf")).parent for d in (old_strict, strict)]
    for name in ("scatter_points.csv", "pair_index.csv"):
        compare_csv(*(p / name for p in raw))
    pages["sim_feature_pairs.pdf"] = check_pdf(*(p / "sim_feature_pairs.pdf" for p in raw))
    for name in ("sim_episode_features.csv", "sim_oof_predictions.csv", "sim_cv_metrics.csv",
                 "sim_summary.csv", "sim_test_predictions.csv", "sim_test_prediction_lock.csv",
                 "report/sim_cluster_plot_points.csv", "report/sim_cluster_page_index.csv"):
        comparisons[name] = compare_csv(old_hand / name, hand / name)
    for folder in [*(f"fold_{i}" for i in range(1, 6)), "sim_dev_refit"]:
        evidence = "sim_fold_evidence.json"
        old, new = (read(root / folder / evidence) for root in (old_hand, hand))
        for key in ("train", "valid", "inner", "inner_train_audit"):
            if old[key] != new[key]:
                raise ValueError(f"Partition or preprocessing differs: {folder}/{key}")
        for model, expected in old["choices"].items():
            actual = new["choices"][model]
            for key in ("feature_order", "k", "tag", "stage", "cluster_labels"):
                if actual[key] != expected[key]:
                    raise ValueError(f"Selection differs: {folder}/{model}/{key}")
        for name in ("sim_inner_candidates.csv", "sim_feature_clusters.csv"):
            compare_csv(old_hand / folder / name, hand / folder / name)
    for name in ("sim_cluster_plots.pdf", "sim_test_raw_pairs.pdf"):
        pages[name] = check_pdf(old_hand / "report" / name, hand / "report" / name)
    reports = [strict / "comparison.md", hand / "report/sim_summary_report.md",
               *(hand / f"report/exp0{i}_sim_report.md" for i in (5, 6, 7))]
    if any(not p.is_file() or p.stat().st_size == 0 for p in reports):
        raise ValueError("Missing regenerated report")
    old_lock, lock = (read(d / "sim_model_lock.json") for d in (old_hand, hand))
    if old_lock["test"] != lock["test"] or old_lock["train"] != lock["train"]:
        raise ValueError("Final holdout membership changed")
    for root, name in ((strict, next(strict.glob("*__run.json")).name), (hand, "sim_batch_run.json")):
        record = read(root / name)
        if record["status"] != "completed" or any(digest(root / k) != h for k, h in record["files"].items()):
            raise ValueError(f"Invalid completed run manifest: {name}")
    return dict(passed=True, exp04=strict.relative_to(ROOT).as_posix(),
                exp05_07=hand.relative_to(ROOT).as_posix(), compared_table_rows=comparisons,
                pdf_pages=pages, real_regression=read(strict / "feature_validation.json")["real_regression"],
                holdout=read(hand / "sim_test_metrics.json"), feature_order=lock["choice"]["feature_order"],
                reports=[p.relative_to(ROOT).as_posix() for p in reports])
