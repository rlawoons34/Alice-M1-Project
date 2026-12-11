"""거울 변환(robot/mirror.py) 점검: py -3.13 -m unittest discover -s tests -v  (저장소 루트에서)
URDF 축에서 정한 부호표가 기존 고정 목록과 같은지, FK 위치·자세가 정확히 거울인지, 거울 짝이 아닌 체인을 거부하는지 본다."""
import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from dataset_split.build_mirrored_data import FLIP  # noqa: E402
from robot.kinematics import forward_kinematics, load_chain  # noqa: E402
from robot.mirror import mirror_pose, mirror_q, mirror_signs  # noqa: E402

JOINTS = ["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"]


class TestMirror(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.L, cls.R = load_chain(arm="left"), load_chain(arm="right")

    def test_signs_match_fixed_flip_list(self):
        lam, _ = mirror_signs(self.L, self.R)
        expected = np.array([-1.0 if j in FLIP else 1.0 for j in JOINTS])
        np.testing.assert_array_equal(lam, expected)
        lam_back, _ = mirror_signs(self.R, self.L)
        np.testing.assert_array_equal(lam_back, expected)

    def test_fk_position_and_orientation_are_mirrored(self):
        lam, _ = mirror_signs(self.L, self.R)
        q = np.random.default_rng(1).uniform(-np.pi, np.pi, size=(500, 7))
        pl, Rl = forward_kinematics(self.L, q)
        pr, Rr = forward_kinematics(self.R, mirror_q(q, lam))
        pm, Rm = mirror_pose(pl, Rl)
        self.assertLess(np.abs(pr - pm).max(), 1e-12)
        self.assertLess(np.abs(Rr - Rm).max(), 1e-12)

    def test_wrong_signs_are_detected(self):
        q = np.random.default_rng(2).uniform(-1.0, 1.0, size=(200, 7))
        pl, _ = forward_kinematics(self.L, q)
        pr, _ = forward_kinematics(self.R, q)                  # 부호를 안 바꾸면 거울이 아니다
        self.assertGreater(np.abs(pr - mirror_pose(pl, np.tile(np.eye(3), (200, 1, 1)))[0]).max(), 0.05)

    def test_mirror_twice_is_identity(self):
        lam, _ = mirror_signs(self.L, self.R)
        q = np.random.default_rng(3).normal(size=(10, 7))
        np.testing.assert_array_equal(mirror_q(mirror_q(q, lam), lam), q)
        p, R = forward_kinematics(self.L, q)
        p2, R2 = mirror_pose(*mirror_pose(p, R))
        self.assertLess(np.abs(p2 - p).max(), 1e-15)
        self.assertLess(np.abs(R2 - R).max(), 1e-15)

    def test_non_mirror_chain_raises(self):
        bad = copy.deepcopy(self.R)
        bad[2]["axis"] = [1.0, 0.0, 0.0]                       # sh_y 축을 x로 바꾸면 ±S·v가 아님
        with self.assertRaises(ValueError):
            mirror_signs(self.L, bad)
        bad = copy.deepcopy(self.R)
        bad[0]["xyz"] = np.array([0.0, 0.24, 0.0])             # 어깨 위치가 반사되지 않음
        with self.assertRaises(ValueError):
            mirror_signs(self.L, bad)


if __name__ == "__main__":
    unittest.main()
