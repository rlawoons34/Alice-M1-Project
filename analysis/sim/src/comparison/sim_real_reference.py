"""Repeat the frozen Real 40 × 5 extraction as a regression check before Sim training."""
import json

import numpy as np
import pandas as pd

from src.experiment.sim_common import ROOT, digest
from src.features.strict5 import FEATURES, extract, palm_chain


def check(urdf):
    reference_dir = ROOT / "references/real_strict5"
    split = reference_dir / "splits"
    hashes = json.loads((reference_dir / "split_sha256.json").read_text(encoding="utf-8"))
    for name, expected in hashes.items():
        if digest(split / name) != expected:
            raise ValueError(f"Real split changed: {name}")
    ids = pd.read_csv(split / "development.csv").set_index("episode_id", verify_integrity=True)
    test = pd.read_csv(split / "test.csv")
    if len(ids) != 40 or len(test) != 8 or set(ids.index) & set(test.episode_id):
        raise ValueError("Invalid Real regression cohort")
    sources = json.loads((split / "metadata.json").read_text(encoding="utf-8-sig"))["source_files"]
    raw_hashes = {s["episode_id"]: s["sha256"] for s in sources}
    chain = palm_chain(urdf)
    rows = []
    for eid in ids.index:
        path = ROOT.parents[1] / "dataset/26_2_machinelearning_1st_data_real" / eid
        if digest(path) != raw_hashes[eid]:
            raise ValueError(f"Real source changed: {eid}")
        rows.append(extract(path, chain))
    data = pd.DataFrame(rows, index=ids.index)[list(FEATURES)]
    reference = pd.read_csv(reference_dir / "reference.csv").set_index("episode_id", verify_integrity=True)
    pd.testing.assert_index_equal(data.sort_index().index, reference.sort_index().index)
    expected = reference.loc[data.index, list(FEATURES)]
    if not np.isfinite(data).all().all() or not np.isfinite(expected).all().all():
        raise ValueError("Missing Real regression values")
    np.testing.assert_allclose(data, expected, rtol=0, atol=1e-9)
    return dict(extracted_rows=len(data), reference_rows=len(reference), values_compared=int(data.size),
                missing_from_extraction=[], missing_from_reference=[], extracted_duplicate_rows=0,
                reference_duplicate_rows=0, atol=1e-9, rtol=0, passed=True,
                max_absolute_difference=(data - expected).abs().max().to_dict())
