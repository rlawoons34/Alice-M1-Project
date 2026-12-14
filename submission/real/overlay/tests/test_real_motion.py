"""Run with python -m unittest discover -s tests -p test_real_motion.py from the demo copy."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inference.config import load_config
from inference.pipeline import process
from inference.result import Result
from real_motion.integration import evaluate_real
from real_motion.scoring import Basis, Reference, assign, load_basis, load_reference, score
from real_motion.signals import ARM, FINGERS, cluster_features, quality_features, read_motion


def sample(right=False):
    t = np.arange(121, dtype=float) / 30
    data = {"timestamp": t}
    for side in ("l", "r"):
        working = (side == "r") == right
        for joint in FINGERS:
            data[f"state.{side}_{joint}"] = np.where((t >= .5) & (t < 3.) & working, 1., 0.)
        for n, joint in enumerate(ARM):
            val = .15 * np.sin((1.2 + n / 10) * t) if working else np.zeros_like(t)
            sign = -1 if side == "r" and joint in ("sh_r", "sh_y", "wr_y", "wr_r") else 1
            data[f"state.{side}_{joint}"] = val * sign
    return pd.DataFrame(data)


class RealMotionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()

    def test_formula_clipping_direction_and_missing_prediction(self):
        ref = Reference(np.zeros(4), np.ones(4), np.repeat(.25, 4), 50)
        for x, expected in [([2, -1, 0, 0], 100), ([-1, 1, 1, 2], 0), ([.5]*4, 50)]:
            for pred in (0, 1, None):
                parts, motion, total = score(np.asarray(x), ref, pred)
                np.testing.assert_allclose(parts, expected)
                self.assertEqual(motion, expected)
                self.assertEqual(total, None if pred is None else 50*pred + .5*expected)
        with self.assertRaises(ValueError):
            score(np.array([0, 0, np.nan, 0]), ref, 1)

    def test_standardized_distance(self):
        model = Basis(np.arange(4, dtype=float), np.array([1, 2, 1, 2]),
                      np.array([[0, 0, 0, 0], [1, 1, 1, 1], [-1, -1, -1, -1]]))
        self.assertEqual(assign(np.array([1, 3, 3, 5]), model), ("B", 0.0))

    def test_events_one_frame_and_analytic_fk(self):
        frame = sample()
        frame.loc[frame.index >= 81, [f"state.l_{j}" for j in ARM]] = 0.
        frame.loc[15, [f"state.l_{j}" for j in ARM]] = 0.
        m = read_motion(frame, "left")
        self.assertEqual((m.grasp, m.opening, m.end), (15, 90, 90))
        np.testing.assert_allclose(cluster_features(m)[2:], [0, 30])
        np.testing.assert_allclose(quality_features(m)[1:], [0, 0, 0], atol=1e-8)

    def test_event_errors(self):
        for start, stop in [(0, 120), (100, 110)]:
            frame = sample()
            frame.loc[start:stop, [f"state.l_{j}" for j in FINGERS]] = 1.
            with self.assertRaises(ValueError):
                read_motion(frame, "left")
        frame = sample()
        frame.loc[4, "state.l_wr_r"] = np.inf
        with self.assertRaises(ValueError):
            read_motion(frame, "left")

    def test_pipeline_hands_no_fitting_relative_file_and_unrelated_sim(self):
        with tempfile.TemporaryDirectory(dir=".") as td, \
             patch("sklearn.cluster.KMeans.fit", side_effect=AssertionError), \
             patch("sklearn.preprocessing.StandardScaler.fit", side_effect=AssertionError), \
             patch("inference.pipeline.classify") as classifier:
            def fake(path, hand, artifact, config, result):
                self.assertTrue(path.is_absolute())
                result.prediction, result.classification_status = 1, "ok"
            classifier.side_effect = fake
            with patch("inference.pipeline.ModelLoader.get", return_value=object()):
                for right in (False, True):
                    for domain, hz in (("Real", 30), ("Sim", 9.3)):
                        path = Path(td) / f"{domain}_{right}.csv"
                        frame = sample(right)
                        frame.timestamp *= 30/hz
                        frame.rename(columns=self.cfg.column_mapping).to_csv(path, index=False)
                        r = process(path.resolve().relative_to(Path.cwd()), self.cfg)[0]
                        self.assertEqual(r.working_hand, "right" if right else "left")
                        self.assertEqual(r.domain, domain)
                        self.assertEqual(r.classification_status, "ok")
                        status = "ok" if domain == "Real" else "not_run"
                        self.assertEqual((r.cluster_status, r.quality_status), (status, status))
                        if domain == "Real":
                            assert r.quality_score is not None and r.motion_score is not None
                            self.assertAlmostEqual(r.quality_score, 50 + .5*r.motion_score)
                        else:
                            self.assertIsNone(r.quality_score)

    def test_partial_failure_preserves_prediction_and_other_task(self):
        for key in ("real_quality_path", "real_cluster_path"):
            cfg = replace(self.cfg, **{key: ROOT / "missing74"})
            r = Result("x", domain="Real", classification_status="ok", prediction=0, success_probability=.4)
            evaluate_real(sample(), "left", cfg, r)
            self.assertEqual((r.prediction, r.success_probability), (0, .4))
            expected = ("ok", "error") if key == "real_quality_path" else ("error", "ok")
            self.assertEqual((r.cluster_status, r.quality_status), expected)
        r = Result("x", domain="Real", classification_status="error")
        evaluate_real(sample(), "left", self.cfg, r)
        self.assertEqual(r.quality_status, "motion_only")
        self.assertIsNone(r.quality_score)
        self.assertIsNotNone(r.motion_score)
        self.assertEqual(r.cluster_status, "ok")

    def test_stale_references_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "invalid.json"
            assert self.cfg.real_quality_path is not None
            raw = json.loads(self.cfg.real_quality_path.read_text(encoding="utf-8"))
            raw["p90"] = raw["p10"]
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_reference(path)
            with patch("real_motion.scoring.joblib.load", return_value={"version": "invalid"}):
                with self.assertRaises(ValueError):
                    load_basis(path)


if __name__ == "__main__":
    unittest.main()
