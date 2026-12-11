"""공통 전처리(features/preprocess.py)·매끄러움 지표(features/smoothness.py) 점검: py -3.13 -m unittest discover -s tests -v
합성 신호로 미분·격자·거울·주기 불변성을, 실제 파일 하나로 끝까지 돌아가는지를 본다."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dataset_split.build_mirrored_data import mirror_frame  # noqa: E402
from features.episode import column_names  # noqa: E402
from features.preprocess import COMMON, NATIVE, Settings, derivative, lowpass, preprocess_frame, to_grid  # noqa: E402
from features.smoothness import ldlj_v, sparc  # noqa: E402

REAL_FILE = ROOT / "dataset" / "26_2_machinelearning_1st_data_real" / "success" / "episode_000002.csv"


def synthetic_2nd(fs, dur=12.0, arm="right"):
    """2차 형식 가짜 에피소드: 작업 팔이 부드럽게 움직이고 4~8 s 사이 손을 쥐었다 놓는다."""
    t = np.arange(0, dur, 1.0 / fs)
    df = {"timestamp": t}
    s = arm[0]
    other = "left" if arm == "right" else "right"
    for a, side in ((arm, s), (other, other[0])):
        moving = a == arm
        q = [0.3 * np.sin(0.5 * t) if moving else 0 * t, -0.2 + 0.1 * np.sin(0.3 * t) * moving, 0.1 * moving + 0 * t,
             -0.8 + 0.3 * np.sin(0.4 * t) * moving, 0 * t, 0.2 * np.cos(0.5 * t) * moving, 0 * t]
        for j, v in zip(["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"], q):
            df[f"observation.state.{side}_{j}"] = v
            df[f"action.{side}_{j}"] = v
        grip = np.clip((t - 4) * 2, 0, 1) * np.clip((8 - t) * 2, 0, 1) if moving else 0 * t
        for h in ["thumb", "thumb_aux", "index", "middle", "ring", "pinky"]:
            df[f"observation.state.{a}_{h}"] = grip
            df[f"action.{a}_{h}"] = grip
    return pd.DataFrame(df)


class TestPieces(unittest.TestCase):
    def test_sg_derivative_of_polynomial(self):
        t = np.arange(0, 5, 0.1)
        x = (0.5 * t ** 3 - t)[:, None]
        for n, want in ((1, 1.5 * t ** 2 - 1), (2, 3.0 * t), (3, 3.0 + 0 * t)):
            np.testing.assert_allclose(derivative(x, t, n, COMMON)[:, 0], want, atol=1e-8)

    def test_grid_is_10hz_from_zero(self):
        t = 5.0 + np.arange(0, 3.0, 1 / 9.31)
        tg, y = to_grid(t, np.c_[t], 10.0)
        self.assertAlmostEqual(tg[0], 0.0)
        np.testing.assert_allclose(np.diff(tg), 0.1)
        np.testing.assert_allclose(y[:, 0], tg + 5.0, atol=1e-12)

    def test_lowpass_rejects_cutoff_above_nyquist(self):
        with self.assertRaises(ValueError):
            lowpass(np.zeros((50, 1)), fs=5.0, fc=3.0)

    def test_lowpass_keeps_slow_and_removes_fast(self):
        t = np.arange(0, 10, 1 / 30)
        slow, fast = np.sin(2 * np.pi * 0.5 * t), 0.5 * np.sin(2 * np.pi * 8 * t)
        y = lowpass((slow + fast)[:, None], 30.0, 3.0)[:, 0]
        self.assertLess(np.abs(y - slow)[30:-30].max(), 0.05)

    def test_smoothness_metrics(self):
        fs = 10.0
        t = np.arange(0, 2.0 + 1e-9, 1 / fs)
        bell = np.sin(np.pi * t / 2.0) ** 2                     # 매끄러운 종 모양 속력
        bumpy = bell + 0.15 * np.sin(2 * np.pi * 2.5 * t) ** 2
        self.assertGreater(sparc(bell, fs), sparc(bumpy, fs))   # 매끄러울수록 덜 음수
        self.assertGreater(ldlj_v(bell, fs), ldlj_v(bumpy, fs))
        self.assertAlmostEqual(ldlj_v(3.0 * bell, fs), ldlj_v(bell, fs))   # 진폭 불변


class TestPreprocessFrame(unittest.TestCase):
    def test_synthetic_runs_and_finds_cycle(self):
        k = preprocess_frame(synthetic_2nd(9.31))
        self.assertTrue(k["ok"], k["reason"])
        self.assertEqual((k["domain"], k["hand"]), ("sim", "right"))
        np.testing.assert_allclose(np.diff(k["t"]), 0.1)
        self.assertTrue(4.0 <= k["t_grasp"] <= 5.0 and 7.0 <= k["t_release"] <= 8.5, (k["t_grasp"], k["t_release"]))

    def test_rate_invariance_common_vs_native(self):
        """같은 연속 동작을 30 Hz·9.31 Hz로 기록하면 공통 전처리의 가속도 RMS가 5% 안에서 같다."""
        def acc_rms(k):
            m = (k["t"] >= 2) & (k["t"] <= 10)
            return np.sqrt(np.mean(np.sum(k["a"][m] ** 2, axis=1)))
        c30, c9 = preprocess_frame(synthetic_2nd(30.0)), preprocess_frame(synthetic_2nd(9.31))
        self.assertEqual((c30["domain"], c9["domain"]), ("real", "sim"))
        self.assertLess(abs(acc_rms(c30) / acc_rms(c9) - 1), 0.05)

    def test_hand_swap_gives_same_series(self):
        df = synthetic_2nd(9.31, arm="right")
        a, b = preprocess_frame(df), preprocess_frame(mirror_frame(df)[0])
        self.assertEqual((a["hand"], b["hand"]), ("right", "left"))
        for key in ("palm", "v", "a", "w", "closure"):
            np.testing.assert_allclose(a[key], b[key], atol=1e-12, err_msg=key)

    def test_missing_columns_do_not_crash(self):
        df = synthetic_2nd(9.31)
        k = preprocess_frame(df.drop(columns=column_names("2nd", "right", "state")[:3]))
        self.assertFalse(k["ok"])
        self.assertIn("누락", k["reason"])
        k = preprocess_frame(df.drop(columns="timestamp"))
        self.assertFalse(k["ok"])

    def test_native_settings_keep_original_samples(self):
        df = synthetic_2nd(9.31)
        self.assertEqual(len(preprocess_frame(df, NATIVE)["t"]), len(df))
        self.assertIsInstance(Settings(fc_hz=2.0).fc_hz, float)

    @unittest.skipUnless(REAL_FILE.exists(), "real CSV 없음")
    def test_real_file_end_to_end(self):
        k = preprocess_frame(pd.read_csv(REAL_FILE))
        self.assertTrue(k["ok"], k["reason"])
        self.assertEqual((k["domain"], k["hand"], k["format"]), ("real", "left", "1st"))


if __name__ == "__main__":
    unittest.main()
