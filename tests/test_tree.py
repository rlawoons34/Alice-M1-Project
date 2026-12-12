"""exp09: 결정 트리 등록(registry)과 분기 기준값 기록(nested.tree_splits·tree_stability) 점검."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.registry import build_model                          # noqa: E402
from training.nested import linear_coefs, tree_splits, tree_stability   # noqa: E402

SPEC = {"name": "decision_tree", "parameters": {"max_depth": 2, "min_samples_leaf": 5, "class_weight": "balanced"}}


def toy(n=60, seed=0):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(20, 40, n)                 # 원래 단위(예: 기울기 도)
    x1 = rng.uniform(0.5, 1.0, n)
    y = (x0 < 32).astype(int)                   # 32 이상이면 실패
    return np.c_[x0, x1], y


class TreeSplits(unittest.TestCase):
    def test_threshold_in_original_units(self):
        X, y = toy()
        m = build_model(SPEC).fit(X, y)
        rows = tree_splits(m, ["tilt", "closure"])
        root = next(r for r in rows if r["depth"] == 0)
        self.assertEqual(root["feature"], "tilt")
        self.assertTrue(30 < root["threshold"] < 34)        # 표준화 단위가 아니라 도 단위
        leaves = [r for r in rows if r["is_leaf"]]
        self.assertTrue(all(r["n_samples"] >= 5 for r in leaves))
        self.assertEqual(sum(r["n_samples"] for r in leaves), len(y))

    def test_not_tree_returns_none(self):
        X, y = toy()
        lr = build_model({"name": "logistic_regression", "parameters": {}}).fit(X, y)
        self.assertIsNone(tree_splits(lr, ["tilt", "closure"]))
        self.assertIsNone(linear_coefs(build_model(SPEC).fit(X, y), ["tilt", "closure"]))

    def test_stability_summary(self):
        rows = []
        for k, seed in enumerate(range(4)):
            X, y = toy(seed=seed)
            rows += [dict(repeat=1, outer_fold=k + 1, **r) for r in tree_splits(build_model(SPEC).fit(X, y), ["tilt", "closure"])]
        st = tree_stability(pd.DataFrame(rows))
        first = st[(st.depth == 0) & (st.feature == "tilt")].iloc[0]
        self.assertEqual(first.n_used, 4)
        self.assertEqual(first.n_outer, 4)
        self.assertEqual(int(st[st.feature.str.startswith("(분기 없음")].n_used.iloc[0]), 0)


if __name__ == "__main__":
    unittest.main()
