"""러너 확장 점검(모델별 특징, 축소 LDA, 짝별 산점도, 실행 기록 JSON): python -m unittest discover -s tests -v"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiment.paths import EXPERIMENT_DIR  # noqa: E402
from experiment.settings import load_experiment  # noqa: E402
from models.registry import build_model  # noqa: E402
from training.runner import make_entries, read_run_record, write_run_record  # noqa: E402

EXP03 = next(EXPERIMENT_DIR.rglob("exp03__5feat_strict5__*.json"))


def _write_cfg(d, cfg, name="exp99__test"):
    cfg = {**cfg, "experiment_name": name}
    p = Path(d) / f"{name}.json"
    p.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return p


class TestModelFeatureNames(unittest.TestCase):
    def setUp(self):
        self.base = json.loads(EXP03.read_text(encoding="utf-8"))

    def test_subset_ok_and_used(self):
        cfg = dict(self.base)
        no_list = {k: v for k, v in self.base["models"][1].items() if k != "feature_names"}
        cfg["models"] = [dict(self.base["models"][0], feature_names=["carry_right_vy_mean"]), no_list]
        with tempfile.TemporaryDirectory() as d:
            c, _ = load_experiment(_write_cfg(d, cfg))
        ents = {e["key"]: e["features"] for e in make_entries(c)}
        self.assertEqual(ents["logistic_regression_l2__strict5"], ["carry_right_vy_mean"])
        self.assertEqual(ents["logistic_regression_l2__strict4_pre"], self.base["feature_names"])     # 없으면 최상위

    def test_not_subset_rejected(self):
        cfg = dict(self.base)
        cfg["models"] = [dict(self.base["models"][0], feature_names=["release_palm_height_rel_m"])]
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "부분집합"):
                load_experiment(_write_cfg(d, cfg))

    def test_exp03_entries_use_model_lists(self):
        c, _ = load_experiment(EXP03)
        lists = {m["key"]: m["feature_names"] for m in c["models"]}
        for e in make_entries(c):
            if e["kind"] == "model":
                self.assertEqual(e["features"], lists[e["key"]])


class TestShrinkageLDA(unittest.TestCase):
    def test_fit_score_threshold(self):
        rng = np.random.default_rng(0)
        X = np.r_[rng.normal(0, 1, (20, 3)), rng.normal(1, 1, (28, 3))]
        y = np.r_[np.zeros(20, int), np.ones(28, int)]
        m = build_model({"name": "shrinkage_lda", "parameters": {}}).fit(X, y)
        lda = m.named_steps["model"]
        self.assertEqual((lda.solver, lda.shrinkage, list(lda.priors)), ("lsqr", "auto", [0.5, 0.5]))
        s = m.decision_function(X)
        self.assertTrue(np.array_equal(m.predict(X), (s > 0).astype(int)))   # 임계값 = decision 0


class TestRunRecordAndPairwise(unittest.TestCase):
    def test_run_json_written_and_read(self):
        with tempfile.TemporaryDirectory() as d:
            write_run_record(Path(d), {"experiment_name": "exp99__x"}, {"run_id": "r1"})
            self.assertTrue((Path(d) / "exp99__x__run.json").exists())
            self.assertTrue((Path(d) / "experiment_config.json").exists())
            self.assertEqual(read_run_record(d)["run_id"], "r1")

    def test_pairwise_counts_match_source(self):
        from visualization.pairwise import make_pairwise
        rng = np.random.default_rng(1)
        n = 12
        feats = ["a", "b", "c"]
        alln = pd.DataFrame(dict(episode_id=[f"e{i}" for i in range(n)], ep_no=range(1, n + 1),
                                 label=[0] * 5 + [1] * 7, failure_type=["x"] * 5 + ["success"] * 7,
                                 **{f: rng.normal(size=n) for f in feats}))
        wrong = np.array([10, 0, 5, 6, 0, 0, 1, 0, 9, 0, 4, 0])          # 10번 중 틀린 횟수
        err = pd.DataFrame(dict(episode_id=alln.episode_id, ep_no=alln.ep_no, label=alln.label,
                                failure_type=alln.failure_type, n_times_in_test=10, n_wrong=wrong, error_rate=wrong / 10))
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "figures").mkdir()
            make_pairwise(out, "m", feats, {f: "u" for f in feats}, alln, err, {}, 10)
            pts = pd.read_csv(out / "m" / "scatter" / "scatter_points.csv", encoding="utf-8-sig")
            src = json.loads((out / "m" / "scatter" / "source.json").read_text(encoding="utf-8"))
            idx = pd.read_csv(out / "m" / "scatter" / "pair_index.csv", encoding="utf-8-sig")
            for f in ("08_pairwise_labels__m.pdf", "08_pairwise_oof_errors__m.pdf", "08_pairwise_oof_errors__m.png"):
                self.assertTrue((out / "figures" / f).exists(), f)
        self.assertEqual(src["point_count"], n)
        self.assertEqual(src["oof_error_count"], int((wrong >= 5).sum()))
        self.assertEqual(int(pts.misclassified.sum()), int((wrong >= 5).sum()))
        self.assertEqual(len(idx), 3)                                       # 3C2
        mis = pts[pts.misclassified]
        self.assertTrue((mis.pred_majority != mis.label).all())


if __name__ == "__main__":
    unittest.main()
