"""exp08: 원인 특징(cause.py)과 관찰표 → 라벨 목록 규칙(build_obs_label_manifests.py) 점검."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset_split.build_obs_label_manifests import build   # noqa: E402
from features import cause                                   # noqa: E402

SIM = ROOT / "dataset" / "26_2_machinelearning_2nd_data_sim"


class LabelRule(unittest.TestCase):
    def test_agree_and_relabel(self):
        base = pd.DataFrame(dict(episode_id=list("abcdef"), path=list("abcdef"), label=[1, 0, 1, 0, 1, 0], ep_no=range(6)))
        obs = pd.DataFrame(dict(ep_no=range(6), label=["success", "fail"] * 3,
                                outcome_state=["평평-안돎", "뒤집힘", "뒤집힘", "평평-안돎", "평평-돎", "모름"]))
        agree, rel, _ = build(obs, base)
        self.assertEqual(agree.ep_no.tolist(), [0, 1])
        self.assertEqual(agree.label.tolist(), [1, 0])
        self.assertEqual(rel.ep_no.tolist(), [0, 1, 2, 3])
        self.assertEqual(rel.label.tolist(), [1, 0, 0, 1])      # 관찰 결과가 라벨이 됨
        self.assertEqual(list(agree.columns), list(base.columns))

    def test_label_mismatch_raises(self):
        base = pd.DataFrame(dict(episode_id=["a"], path=["a"], label=[1], ep_no=[0]))
        obs = pd.DataFrame(dict(ep_no=[0], label=["fail"], outcome_state=["평평-안돎"]))
        with self.assertRaises(ValueError):
            build(obs, base)


@unittest.skipUnless(SIM.exists(), "sim 데이터 없음")
class CauseOnFile(unittest.TestCase):
    def test_finite_and_plausible(self):
        vals, why = cause.compute_file(SIM / "success" / "episode_000004.csv")
        self.assertEqual(why, "")
        self.assertTrue(all(np.isfinite(v) for v in vals.values()))
        self.assertTrue(0 < vals["grasp_hand_closure_max_rad"] < 2)
        self.assertTrue(0 <= vals["release_palm_speed_mean_m_s"] < 1)

    def test_broken_file(self):
        vals, why = cause.compute_file(ROOT / "nonexistent.csv")
        self.assertTrue(why.startswith("읽기 실패"))
        self.assertTrue(all(np.isnan(v) for v in vals.values()))


if __name__ == "__main__":
    unittest.main()
