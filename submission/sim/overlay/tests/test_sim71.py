"""실제 분류기와 제출용 로더가 동일한 규약을 쓰는지 검사한다."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inference.config import load_config
from inference.model_loader import load_artifact
from features.sim71 import GROUPS, motion
from features.extractor import extract_episode_features


class SimTransferTests(unittest.TestCase):
    def test_artifact_contract(self):
        cfg = load_config()
        obj = load_artifact(cfg.artifact_paths["Sim"], "Sim")
        self.assertIn(obj.feature_names, GROUPS)
        self.assertEqual(obj.feature_config.column_mapping, cfg.column_mapping)
        self.assertEqual(tuple(obj.pipeline.classes_), (0, 1))
        with self.assertRaises(ValueError):
            load_artifact(cfg.artifact_paths["Sim"], "Real")
        with self.assertRaises(ValueError):
            obj.pipeline.steps[-1][1].predict([[np.nan]*len(obj.feature_names)])

    def test_command_is_required_for_motion(self):
        with self.assertRaises(ValueError):
            motion(np.arange(50)/9.31, np.zeros((50, 13)), np.zeros((50, 4)), "left", True)

    def test_synthetic_boundary(self):
        t = np.arange(60)/9.31
        q = np.zeros((60, 13))
        cmd = np.zeros((60, 4))
        cmd[8:38] = 1.
        q[42, 7] = .3
        for hand in ("left", "right"):
            for seconds in (True, False):
                v = motion(t, q, cmd, hand, seconds)
                self.assertAlmostEqual(v[2], np.std([-.3, 0., 0.]), places=10)
                self.assertLess(v[0], 1.e-4)


if __name__ == "__main__":
    unittest.main()
