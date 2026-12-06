"""Immutable, episode-level Sim holdout and nested folds for the right-hand experiments."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.training.relative_height_cv import ROOT, digest, save_json

RAW = ROOT.parent / "26_2_machinelearning_2nd_data/data"
SPLIT = ROOT / "data/splits/sim_hand_holdout42"


def cv(rows, n):
    splitter = StratifiedKFold(n, shuffle=True, random_state=42)
    return [dict(train=rows.index[a].tolist(), valid=rows.index[b].tolist())
            for a,b in splitter.split(rows, rows.label)]


def freeze():
    files = sorted(RAW.rglob("*.csv"), key=lambda p: p.name)
    rows = pd.DataFrame([dict(episode_id=p.stem, label={"fail":0,"success":1}[p.parent.name],
                         path=p.relative_to(RAW).as_posix(), sha256=digest(p)) for p in files]
                        ).set_index("episode_id", verify_integrity=True)
    assert len(rows) == rows.sha256.nunique() == 43 and rows.label.value_counts().to_dict() == {0:26,1:17}
    dev, test = train_test_split(rows, test_size=9, random_state=42, stratify=rows.label)
    dev, test = dev.sort_index(), test.sort_index()
    outer = cv(dev, 5)
    for fold in outer:
        fold["inner"] = cv(dev.loc[fold["train"]], 3)
    meta = dict(seed=42, source="../26_2_machinelearning_2nd_data/data", labels={"fail":0,"success":1},
                unit="episode", development=dev.index.tolist(), test=test.index.tolist(), outer=outer,
                final_inner=cv(dev, 3), prior_exposure="exp04에서 43개 전체의 특징·OOF 결과를 이미 관찰함")
    with TemporaryDirectory(dir=SPLIT.parent) as tmp:
        stage = Path(tmp) / SPLIT.name
        stage.mkdir()
        dev.to_csv(stage / "sim_development.csv")
        test.to_csv(stage / "sim_test.csv")
        save_json(stage / "sim_metadata.json", meta)
        for i, fold in enumerate(outer, 1):
            folder = stage / f"fold_{i}"
            folder.mkdir()
            for part in ("train", "valid"):
                dev.loc[fold[part]].to_csv(folder / f"sim_{part}.csv")
        if SPLIT.exists():
            for f in stage.rglob("*"):
                if f.is_file() and digest(f) != digest(SPLIT / f.relative_to(stage)):
                    raise ValueError(f"Existing split differs: {f.name}")
        else:
            stage.rename(SPLIT)
    return rows, meta


if __name__ == "__main__":
    _, meta = freeze()
    print("fixed", len(meta["development"]), len(meta["test"]), SPLIT)
