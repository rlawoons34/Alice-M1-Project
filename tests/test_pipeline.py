"""빠른 점검: python -m unittest discover -s tests -v  (저장소 루트에서)"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from experiment.paths import EXPERIMENT_DIR  # noqa: E402
from experiment.settings import load_experiment  # noqa: E402
from features.extractor import extract  # noqa: E402
from training.runner import load_splits  # noqa: E402


class TestSplits(unittest.TestCase):
    def test_counts_and_no_overlap(self):
        dev, test, folds = load_splits({"dir": "data/splits", "n_folds": 5})
        self.assertEqual((len(dev), len(test)), (40, 8))
        self.assertEqual(int((test.label == 0).sum()), 4)
        self.assertEqual(len(folds), 5)


class TestExperimentConfigs(unittest.TestCase):
    def test_all_configs_load(self):
        for p in sorted(EXPERIMENT_DIR.rglob("exp*.json")):
            with self.subTest(p.name):
                load_experiment(p)


class TestFeatures(unittest.TestCase):
    def test_missing_folder_does_not_crash(self):
        man = pd.DataFrame([{"episode_id": "fail/없는파일.csv", "label": 0}])
        f = extract(man, ["release_palm_height_rel_m"], {"source": "state"})
        self.assertEqual(f.status.iloc[0], "skipped")


if __name__ == "__main__":
    unittest.main()
