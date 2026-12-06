"""Audit Sim episode identity and timestamps, then persist a dedicated nested partition."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.features.sim_right_time5 import (
    ACTION_ARM, ARM, FEATURES, ROOT, SPEC, STATE_ARM, STATE_HAND, extract, right_chain,
)
from src.training.relative_height_cv import digest, save_json


def collect(out):
    root = (ROOT / SPEC["dataset_root"]).resolve()
    labels = SPEC["analysis"]["label_mapping"]
    paths = sorted(root.rglob("*.csv"), key=lambda p: p.name)
    if len(paths) != 43 or len({p.stem for p in paths}) != 43:
        raise ValueError("Expected 43 distinct CSV stems.")
    header, diagnostics, audits, rows, deltas = None, [], [], [], []
    arm_values, action_values = [], []
    for p in paths:
        with p.open(encoding="utf-8-sig", newline="") as stream:
            names = next(csv.reader(stream))
        if header is None:
            header = names
        if (names != header or len(set(names)) != len(names) or
                not set([*STATE_ARM, *ACTION_ARM, *STATE_HAND, "timestamp", "frame_index",
                         "episode_index", "index", "task_index"]).issubset(names)):
            raise ValueError(f"Mismatch in Sim CSV header: {p.name}")
        f = pd.read_csv(p, float_precision="round_trip")
        ts = f.timestamp.to_numpy()
        dt = np.diff(ts)
        ep = int(p.stem.removeprefix("episode_"))
        if not f.episode_index.eq(ep).all() or not np.isfinite(f.to_numpy()).all():
            raise ValueError(f"CSV episode identity or finite-value check failed: {p.name}")
        frames = f.frame_index.to_numpy()
        missing = int(len(set(range(int(frames.max()) + 1)) - set(frames)))
        audit = dict(episode_id=p.stem, frames=len(f), timestamp_min_s=float(ts.min()),
                     timestamp_max_s=float(ts.max()), dt_min_s=float(dt.min()),
                     dt_median_s=float(np.median(dt)), dt_max_s=float(dt.max()),
                     monotonic_timestamp=bool((dt > 0).all()), duplicate_timestamps=int(f.timestamp.duplicated().sum()),
                     missing_frame_indices=missing, duplicate_frame_indices=int(f.frame_index.duplicated().sum()),
                     frame_index_ordered=bool(np.all(np.diff(frames) > 0)),
                     global_index_discontinuities=int(np.sum(np.diff(f["index"]) != 1)),
                     sha256=digest(p))
        if not audit["monotonic_timestamp"] or not audit["frame_index_ordered"] or missing:
            raise ValueError(f"Non-contiguous frame sequence or invalid timestamp: {p.name}")
        audits.append(audit)
        deltas.extend(dt)
        arm_values.append(f[STATE_ARM].to_numpy())
        action_values.append(f[ACTION_ARM].to_numpy())
        # Give the extractor only an input stream; even the class-bearing path is unavailable.
        with p.open("rb") as stream:
            features, diag = extract(stream)
        complete = all(np.isfinite(list(features.values())))
        reasons = list(dict.fromkeys(diag[k + "_missing_reason"] for k in FEATURES if diag[k + "_missing_reason"]))
        row = dict(episode_id=p.stem, episode_index=ep, path=p.relative_to(root).as_posix(),
                   label=labels[p.relative_to(root).parts[0]], **features,
                   status="판정" if complete else "미판정", missing_reason=" / ".join(reasons))
        rows.append(row)
        diagnostics.append({**row, **diag})
    data = pd.DataFrame(rows).set_index("episode_id").sort_values("episode_index")
    if data.label.value_counts().to_dict() != {0: 26, 1: 17} or not data.episode_index.is_unique:
        raise ValueError("Unexpected Sim labels or duplicate episode_index.")
    if len({a["sha256"] for a in audits}) != len(paths):
        raise ValueError("Duplicate input files")
    data.to_csv(out / "episode_features.csv")
    pd.DataFrame(diagnostics).to_csv(out / "phase_diagnostics.csv", index=False)
    pd.DataFrame(audits).to_csv(out / "input_audit.csv", index=False)
    chain = right_chain()
    bounds = {}
    for values, key in ((arm_values, "state"), (action_values, "action")):
        q = np.concatenate(values)
        bounds[key] = {name: dict(min=float(q[:, i].min()), max=float(q[:, i].max()),
                       outside_urdf_limits=int(np.sum((q[:, i] < chain[i].lower - 1e-6) |
                                                      (q[:, i] > chain[i].upper + 1e-6))))
                       for i, name in enumerate(ARM)}
    audit = dict(header=header, identical_headers=len(paths), unique_episode_indices=len(data),
                 unique_csv_hashes=len(paths), total_frames=sum(a["frames"] for a in audits),
                 all_finite=True, all_timestamps_strictly_increasing=True,
                 dt_min_median_max_s=np.percentile(deltas, [0, 50, 100]).tolist(),
                 missing_frame_indices=sum(a["missing_frame_indices"] for a in audits),
                 duplicate_frame_indices=sum(a["duplicate_frame_indices"] for a in audits),
                 chain=[asdict(j) for j in chain], units=SPEC["coordinates"]["units"],
                 arm_ranges_rad=bounds, units_check="URDF 해석과 범위 대조, CSV 수집기 단위 표기 없음.")
    save_json(out / "input_audit.json", audit)
    return data, paths, {a["episode_id"]: a["sha256"] for a in audits}


def make_splits(data, raw_hashes):
    target = ROOT / SPEC["split_dir"]
    cfg = SPEC["analysis"]
    cols = ["episode_index", "label", "path", "status"]
    splits = {}
    outer = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=cfg["seed"])
    inner = StratifiedKFold(cfg["inner_folds"], shuffle=True, random_state=cfg["seed"])
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / target.name
        stage.mkdir()
        data[cols].to_csv(stage / "development.csv")
        for i, (a, b) in enumerate(outer.split(data, data.label), 1):
            folder = stage / f"fold_{i}"
            folder.mkdir()
            tr, va = data.iloc[a], data.iloc[b]
            tr[cols].to_csv(folder / "train.csv")
            va[cols].to_csv(folder / "valid.csv")
            valid_train = tr[tr.status == "판정"]
            inner_ids = [dict(train=valid_train.index[x].tolist(), valid=valid_train.index[y].tolist())
                         for x, y in inner.split(valid_train, valid_train.label)]
            splits[i] = dict(train=tr.index.tolist(), valid=va.index.tolist(), inner=inner_ids)
            save_json(folder / "inner_splits.json", inner_ids)
        save_json(stage / "metadata.json", dict(dataset_root_relative_to_GPT=SPEC["dataset_root"],
                  unit="episode", test_holdout=0, labels=cfg["label_mapping"], seed=cfg["seed"],
                  outer_folds=5, inner_folds=3, shuffle=True, repeats=1, sort_by="episode_index",
                  episodes=data[cols].reset_index().to_dict("records"), raw_sha256_by_id=raw_hashes,
                  folds=splits, eligibility="outer=all 43, inner=complete outer-train IDs only"))
        def hashes(directory):
            return {p.relative_to(directory).as_posix(): digest(p) for p in directory.rglob("*") if p.is_file()}
        fingerprints = hashes(stage)
        if target.exists():
            if hashes(target) != fingerprints:
                raise ValueError(f"Existing Sim split differs: {target}")
        else:
            stage.rename(target)
    return splits, fingerprints
