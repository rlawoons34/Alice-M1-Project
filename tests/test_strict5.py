"""Strict5 특징 점검: python -m unittest discover -s tests -v  (저장소 루트에서)"""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiment.paths import DATA_ROOT  # noqa: E402
from features import strict5  # noqa: E402
from features.episode import LEFT  # noqa: E402
from features.extractor import extract  # noqa: E402
from training.runner import load_splits  # noqa: E402

REF = ROOT / "data" / "reference" / "strict5_semin_cfde247.csv"
NAMES = list(strict5.FEATURES)


class TestStrict5(unittest.TestCase):
    def test_48_match_reference(self):
        if not REF.exists() or not DATA_ROOT.exists():
            self.skipTest("원본 데이터 또는 기준값 파일 없음")
        dev, test, _ = load_splits({"dir": "data/splits", "n_folds": 5})
        f = extract(pd.concat([dev, test]), NAMES, {"source": "state"})
        self.assertTrue((f.status == "ok").all(), f.loc[f.status != "ok", "status_reason"].tolist())
        m = f.merge(pd.read_csv(REF), left_on="ep_no", right_on="episode", suffixes=("", "_ref"))
        self.assertEqual(len(m), 48)
        self.assertTrue((m.label.astype(int) == m.label_ref.astype(int)).all())
        for n in NAMES:
            with self.subTest(n):
                self.assertLess((m[n] - m[f"{n}_ref"]).abs().max(), 1e-6)

    def test_state_only_does_not_crash(self):
        n = 120
        t = np.arange(n) / 30.0
        df = pd.DataFrame({"timestamp": t})
        grip = np.clip(np.sin(np.linspace(0, np.pi, n)) * 1.5, 0, None)   # 쥐었다 놓는 모양
        for j in LEFT:
            df[f"state.{j}"] = grip if "hand" in j else 0.1 * np.sin(t + len(j))
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "fail").mkdir()
            df.to_csv(Path(d) / "fail" / "episode_000999.csv", index=False)
            man = pd.DataFrame([{"episode_id": "fail/episode_000999.csv", "label": 0}])
            f = extract(man, NAMES, {"source": "state"}, data_root=Path(d))
        self.assertEqual(f.status.iloc[0], "skipped")
        self.assertIn("action", f.status_reason.iloc[0])
        self.assertTrue(np.isnan(f.approach_track_err_std.iloc[0]))


if __name__ == "__main__":
    unittest.main()
