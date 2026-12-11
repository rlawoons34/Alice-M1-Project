"""features/physics.py 무차원 물리 특징 점검.
합성 궤적(값을 손으로 알 수 있는 것)으로 정의를 확인하고, 실제 파일로 손 교체 불변을 확인한다."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import physics  # noqa: E402

REAL = ROOT / "dataset" / "26_2_machinelearning_1st_data_real" / "success" / "episode_000002.csv"
REAL_MIR = ROOT / "data" / "mirrored" / "real_1st_mirrored_right" / "success" / "episode_000002.csv"


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def synthetic(tilt_rad=0.0, yaw_rad=0.0, lift_m=0.05, open_starts=(6.0, 6.0, 6.0, 6.0), omega_x=0.0):
    """10 Hz, 10 s. 2 s에 잡기, 손가락 j는 open_starts[j]부터 0.5 s 동안 1→0으로 선형 개방.
    잡은 뒤 손바닥이 x축으로 tilt_rad, z축으로 yaw_rad 돌고 lift_m만큼 올라간 채로 놓는다."""
    t = np.round(np.arange(0, 10, 0.1), 10)
    n = len(t)
    H = np.zeros((n, 6))
    for j, s in enumerate(open_starts):
        H[:, j] = np.clip(1 - (t - s) / 0.5, 0, 1) * (t >= 2.0)
    closure = np.abs(H).mean(1)
    g = int(np.nonzero(t >= 2.0)[0][0])
    r = int(np.nonzero((t > max(open_starts)) & (closure <= 0.25 * closure.max()))[0][0])
    R = np.stack([np.eye(3) if ti < 3.0 else rot_z(yaw_rad) @ rot_x(tilt_rad) for ti in t])
    palm = np.zeros((n, 3))
    palm[:, 2] = np.where(t < 3.0, 0.0, lift_m)
    w = np.zeros((n, 3))
    w[:, 0] = omega_x
    return dict(ok=True, t=t, hand_q=H, closure=closure, g=g, r=r, t_release=float(t[r]), R=R, palm=palm,
                v=np.zeros((n, 3)), w=w)


class PhysicsTest(unittest.TestCase):
    def test_object_constants(self):
        cube = physics.object_constants(0.05, 0.05)
        self.assertAlmostEqual(cube["alpha_deg"], 45.0)
        self.assertAlmostEqual(cube["R_m"], np.hypot(0.025, 0.025))
        self.assertAlmostEqual(cube["p_rad_s"], np.sqrt(3 * 9.81 / (4 * cube["R_m"])))
        self.assertAlmostEqual(cube["theta_dot_max_rad_s"], 2 * cube["p_rad_s"] * np.sin(np.pi / 8))
        tall = physics.object_constants(0.07, 0.20)
        self.assertLess(tall["alpha_rad"], cube["alpha_rad"])          # 높고 좁을수록 α가 작다
        self.assertLess(tall["theta_dot_max_rad_s"], cube["theta_dot_max_rad_s"])

    def test_topple_margin(self):
        obj = physics.object_constants(0.05, 0.05)
        self.assertEqual(physics.topple_margin(0.0, 0.0, obj), 1.0)
        self.assertAlmostEqual(physics.topple_margin(0.0, obj["theta_dot_max_rad_s"], obj), 0.0)
        self.assertEqual(physics.topple_margin(obj["alpha_rad"], 0.0, obj), physics.S_FLOOR)
        self.assertEqual(physics.topple_margin(0.1, 100.0, obj), physics.S_FLOOR)   # 하한에서 자른다
        self.assertGreater(physics.topple_margin(0.1, 0.5, obj), physics.topple_margin(0.3, 0.5, obj))

    def test_tilt_ignores_yaw(self):
        obj = physics.object_constants(0.05, 0.05)
        v, _, why = physics.compute(synthetic(tilt_rad=np.radians(12), yaw_rad=np.radians(70)), obj)
        self.assertEqual(why, "")
        self.assertAlmostEqual(v["release_object_tilt_deg"], 12.0, places=6)
        v0, _, _ = physics.compute(synthetic(tilt_rad=0.0, yaw_rad=np.radians(70)), obj)
        self.assertAlmostEqual(v0["release_object_tilt_deg"], 0.0, places=6)
        self.assertAlmostEqual(v["release_object_tilt_ratio"], np.radians(12) / obj["alpha_rad"], places=6)

    def test_height_speed_omega(self):
        obj = physics.object_constants(0.05, 0.05)
        v, meta, _ = physics.compute(synthetic(lift_m=0.08, omega_x=0.4), obj)
        self.assertAlmostEqual(v["release_drop_height_m"], 0.08)
        self.assertAlmostEqual(v["release_impact_speed_m_s"], np.sqrt(2 * 9.81 * 0.08))
        self.assertAlmostEqual(v["release_palm_omegaxy_mean_rad_s"], 0.4)
        self.assertAlmostEqual(v["release_impact_speed_ratio"], v["release_impact_speed_m_s"] / (obj["p_rad_s"] * obj["R_m"]))
        self.assertLess(meta["t_open"], 6.1)                         # 개방 시작은 첫 손가락이 열리기 시작할 때 근처
        self.assertGreaterEqual(meta["t_open"], meta["t_grasp"])

    def test_finger_async(self):
        obj = physics.object_constants(0.05, 0.05)
        same, _, _ = physics.compute(synthetic(open_starts=(6.0, 6.0, 6.0, 6.0)), obj)
        self.assertAlmostEqual(same["release_finger_async_s"], 0.0, places=9)
        spread, meta, _ = physics.compute(synthetic(open_starts=(6.0, 6.2, 6.4, 6.6)), obj)
        self.assertEqual(meta["n_async_joints"], 4)
        self.assertGreater(spread["release_finger_async_s"], 0.1)
        self.assertAlmostEqual(spread["release_finger_async_ratio"], obj["p_rad_s"] * spread["release_finger_async_s"])

    def test_failed_preprocess_gives_nan(self):
        v, _, why = physics.compute(dict(ok=False, reason="테스트"), physics.object_constants(0.05, 0.05))
        self.assertEqual(why, "테스트")
        self.assertTrue(all(np.isnan(x) for x in v.values()))

    def test_registry_tags(self):
        for n, f in physics.FEATURES.items():
            self.assertIn(f[1], ("pre", "during", "post"), n)
            self.assertIn(f[5], ("high", "low"), n)

    @unittest.skipUnless(REAL.exists() and REAL_MIR.exists(), "데이터 없음")
    def test_hand_swap_invariance(self):
        a, ma, _ = physics.compute_file(REAL)
        b, mb, _ = physics.compute_file(REAL_MIR)
        self.assertEqual((ma["hand"], mb["hand"]), ("left", "right"))
        self.assertEqual(ma["object"], "tumbler")
        for n in physics.NAMES:
            self.assertAlmostEqual(a[n], b[n], places=9, msg=n)


if __name__ == "__main__":
    unittest.main()
