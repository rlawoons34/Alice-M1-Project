"""Run the label-blind Sim feature checks before the three-model nested comparison."""
import argparse
from fractions import Fraction
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.features.sim_right_time5 import CONFIG, FEATURES, ROOT, SPEC, URDF
from src.dataset_split.sim_right_time5 import collect, make_splits
from src.comparison.sim_right_time5_validation import independent_raw_check, synthetic_checks
from src.comparison.sim_right_time5_report import read, verify, write_report
from src.training.relative_height_cv import TEAM, digest, metrics, save_json
from src.training.strict5_cv import now, prepare as verify_real_reference, stamp
from src.visualization.sim_right_time5 import scatter


def make_model(model, values):
    estimator = {"LinearDiscriminantAnalysis": LinearDiscriminantAnalysis,
                 "LogisticRegression": LogisticRegression}[model["estimator"]]
    return make_pipeline(StandardScaler(), estimator(**model["parameters"], **values))


def fit_outer(train, inner_ids, model):
    inner = [(train.index.get_indexer(pair["train"]), train.index.get_indexer(pair["valid"])) for pair in inner_ids]
    if any((a < 0).any() or (b < 0).any() for a, b in inner):
        raise ValueError("Inner ID absent from eligible outer training set")
    param, grid = next(iter(model["grid"].items()))
    candidates = []
    for value in grid:
        settings = {param: value}
        scores = cross_val_score(make_model(model, settings), train[FEATURES], train.label,
                                 cv=inner, scoring="balanced_accuracy", error_score="raise")
        # Recover the small exact class-count fractions to preserve true ties across folds.
        mean = sum(Fraction(float(x)).limit_denominator(10000) for x in scores) / len(scores)
        candidates.append(dict(parameters=settings, fold_balanced_accuracy=scores.tolist(),
                               mean_balanced_accuracy=float(mean), mean_fraction=str(mean)))
    best = max(candidates, key=lambda c: c["mean_balanced_accuracy"])["parameters"]
    pipe = make_model(model, best).fit(train[FEATURES], train.label)
    return pipe, best, candidates


def score(rows):
    valid = rows[rows.status == "판정"]
    m = metrics(valid.label, valid.prediction.astype(int), valid.success_score)
    return dict(**m, total=len(rows), abstained=len(rows) - len(valid), coverage=len(valid) / len(rows),
                all_episode_correct_fraction=(m["fail_as_fail"] + m["success_as_success"]) / len(rows))


def evaluate_model(out, key, model, data, splits):
    folder = out / "sim-right-time5" / key
    folder.mkdir(parents=True)
    predictions, cv, selected = [], [], {}
    for i, ids in splits.items():
        dest = folder / f"fold_{i}"
        dest.mkdir()
        tr, va = data.loc[ids["train"]], data.loc[ids["valid"]].copy()
        tr = tr[tr.status == "판정"]
        active = va.status == "판정"
        pipe, best, candidates = fit_outer(tr, ids["inner"], model)
        scaler, clf = (step for _, step in pipe.steps)
        assert clf.classes_.tolist() == [0, 1]
        proba = pipe.predict_proba(va.loc[active, FEATURES])
        va["fold"] = i
        va["prediction"] = pd.Series(pd.NA, index=va.index, dtype="Int64")
        va["success_score"] = np.nan
        va.loc[active, "prediction"] = clf.classes_[proba.argmax(axis=1)]
        va.loc[active, "success_score"] = proba[:, 1]
        fold_metrics = score(va)
        selected[str(i)] = best
        details = dict(fold=i, train_ids=ids["train"], valid_ids=ids["valid"], fit_ids=tr.index.tolist(),
                       inner_splits=ids["inner"], inner_candidates=candidates, selected=best,
                       classifier=type(clf).__name__, parameters=clf.get_params(), class_order=[0, 1],
                       feature_order=FEATURES, scaler_parameters=scaler.get_params(),
                       scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                       standardized_coef=clf.coef_.tolist(), intercept=clf.intercept_.tolist(),
                       metrics=fold_metrics)
        save_json(dest / "model.json", details)
        va.to_csv(dest / "valid_predictions.csv")
        cv.append(dict(fold=i, selected=str(next(iter(best.values()))), **fold_metrics))
        predictions.append(va)
    oof = pd.concat(predictions, verify_integrity=True).sort_values("episode_index")
    oof.to_csv(folder / "oof_predictions.csv")
    result = dict(model=key, **score(oof))
    pd.DataFrame(cv).to_csv(folder / "cv_metrics.csv", index=False)
    pd.DataFrame([result]).to_csv(folder / "oof_metrics.csv", index=False)
    save_json(folder / "model_config.json", dict(**model, model=key, selected_by_fold=selected,
              preprocessing="StandardScaler", feature_order=FEATURES, score="P(class=1)", class_order=[0, 1],
              augmentation=False, feature_selection=False, missing=SPEC["analysis"]["missing"]))
    chart = scatter(folder, key, stamp())
    return result, selected, chart.relative_to(out).as_posix()


def run(config_path):
    if config_path.stem != SPEC["experiment_name"] or read(config_path) != SPEC:
        raise ValueError("Input is not the frozen Sim experiment")
    out = ROOT / SPEC["output_root"] / stamp()
    out.mkdir(parents=True)
    command = (r".\.venv-strict5\Scripts\python.exe -E -B -X utf8 -m src.training.sim_right_time5_cv "
               + CONFIG.relative_to(ROOT).as_posix())
    log = out / (config_path.stem + "__run.json")
    record = dict(run_id=out.name, started_at=now().isoformat(), status="running", experiment=SPEC,
                  working_directory="GPT", command=command, completed_models=[], metrics={}, selected={}, scatter={},
                  versions={"python": platform.python_version(), **{pkg: version(pkg) for pkg in
                  ["numpy","pandas","scipy","scikit-learn","matplotlib","pypdf","threadpoolctl","joblib"]}})
    save_json(log, record)
    try:
        shutil.copyfile(config_path, out / config_path.name)
        save_json(out / "batch_config.json", SPEC)
        synth = synthetic_checks()
        data, paths, raw_hashes = collect(out)
        raw_checks = [independent_raw_check(p) for p in paths[::10]]
        splits, split_hashes = make_splits(data, raw_hashes)
        # Verify that the original 40x5 check still passes with the new Sim subtree present.
        real_spec = read(next((ROOT / "experiments").glob("exp02__*.json")))
        with TemporaryDirectory(dir=out) as scratch:
            real_record = {}
            verify_real_reference(real_spec, Path(scratch), real_record)
        audit = dict(real_original=read(ROOT / SPEC["source"]["real_validation"]),
                     real_regression=real_record["feature_validation"], synthetic=synth, independent_raw=raw_checks,
                     sim_reference=SPEC["source"]["sim_reference"], valid_per_feature=data[FEATURES].count().to_dict(),
                     complete=int((data.status == "판정").sum()), total=len(data), checked_before_fit=now().isoformat())
        assert audit["real_regression"] == audit["real_original"]
        save_json(out / "feature_validation.json", audit)
        print("Sim before fit:", audit["valid_per_feature"], "complete:", audit["complete"], flush=True)
        roots = (ROOT / "src", TEAM / "src", ROOT.parent / "김세민/viz")
        code_paths = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
        sources = [p for p in code_paths if p.suffix == ".py" and any(p.is_relative_to(r) for r in roots)]
        sources += [config_path.resolve(), URDF, ROOT / real_spec["feature_source"]["reference_dev_csv"],
                    *(ROOT / SPEC["source"][k] for k in ("real_validation", "exp03"))]
        record.update(code_and_reference_sha256_relative_to_GPT={
            Path(os.path.relpath(p, ROOT)).as_posix(): digest(p) for p in sorted(set(sources))},
            dataset_sha256_by_episode_id=raw_hashes, urdf_sha256=digest(URDF), split_sha256=split_hashes,
            split_paths_relative_to=SPEC["split_dir"], feature_validation=audit, exclusion_count=0,
            abstained=data.loc[data.status == "미판정", "missing_reason"].to_dict(),
            detected_labels={str(k):int(v) for k,v in data.loc[data.status == "판정","label"].value_counts().items()})
        save_json(log, record)
        with threadpool_limits(limits=1):
            for key, model in SPEC["models"].items():
                row, choices, plot = evaluate_model(out, key, model, data, splits)
                record["metrics"][key], record["selected"][key], record["scatter"][key] = row, choices, plot
                record["completed_models"].append(key)
                save_json(log, record)
        pd.DataFrame(record["metrics"].values()).to_csv(out / "summary.csv", index=False)
        validation = verify(out, record)
        save_json(out / "validation.json", validation)
        write_report(out, record, validation)
        record["files"] = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*"))
                           if p.is_file() and p != log}
        record.update(status="completed", validation=validation)
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        record["finished_at"] = now().isoformat()
        save_json(log, record)
    verify_manifest(out, log)
    print(out, flush=True)


def verify_manifest(out, log):
    record = read(log)
    roots = {"files":out, "code_and_reference_sha256_relative_to_GPT":ROOT,
             "split_sha256":ROOT / record["split_paths_relative_to"]}
    for section, base in roots.items():
        for path, reference in record[section].items():
            if digest(base / path) != reference:
                raise ValueError(f"Digest mismatch: {section} / {path}")
    for row in pd.read_csv(out / "episode_features.csv").itertuples():
        assert digest(ROOT / SPEC["dataset_root"] / row.path) == record["dataset_sha256_by_episode_id"][row.episode_id]
    assert digest(out / CONFIG.name) == digest(CONFIG)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    run(parser.parse_args().config)
