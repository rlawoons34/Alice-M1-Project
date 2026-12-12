"""sim 분기(src/pipeline) 점검: 좌우 반전 불변, real 입력 미판정, 깨진 CSV에서 죽지 않음, 점수 범위."""
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset_split.build_mirrored_data import mirror_frame   # noqa: E402
from pipeline import sim_novelty as S                         # noqa: E402

SIM = ROOT / "dataset" / "26_2_machinelearning_2nd_data_sim"
REAL = ROOT / "dataset" / "26_2_machinelearning_1st_data_real"
ART = ROOT / "artifacts" / "sim_novelty_release5.joblib"


@unittest.skipUnless(SIM.exists() and ART.exists(), "sim 데이터 또는 저장 모델 없음")
class SimPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.art = joblib.load(ART)
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_mirror_invariant(self):
        for f in [SIM / "fail" / "episode_000025.csv", SIM / "success" / "episode_000004.csv"]:
            m = Path(self.tmp.name) / f"mir_{f.name}"
            mirror_frame(pd.read_csv(f))[0].to_csv(m, index=False)
            a, b = S.predict_file(f, self.art), S.predict_file(m, self.art)
            self.assertEqual((a["hand"], b["hand"]), ("right", "left"))
            self.assertAlmostEqual(a["score"], b["score"], places=9)
            self.assertEqual(a["judgment"], b["judgment"])

    def test_score_range_and_reason(self):
        r = S.predict_file(SIM / "fail" / "episode_000025.csv", self.art)
        self.assertEqual(r["domain"], "sim")
        self.assertTrue(0 <= r["score"] <= 100)
        self.assertIn(r["judgment"], ("성공", "실패"))
        self.assertTrue(len(r["reasons"]) >= 1)

    @unittest.skipUnless(REAL.exists(), "real 데이터 없음")
    def test_real_not_judged(self):
        r = S.predict_file(REAL / "success" / "episode_000002.csv", self.art)
        self.assertEqual(r["domain"], "real")
        self.assertEqual(r["judgment"], "판정 불가")

    def test_broken_csv_does_not_crash(self):
        p = Path(self.tmp.name) / "broken.csv"
        p.write_text("a,b\n1,2\n", encoding="utf-8")
        r = S.predict_file(p, self.art)
        self.assertEqual(r["judgment"], "판정 불가")
        self.assertTrue(np.isnan(r["score"]))


if __name__ == "__main__":
    unittest.main()
