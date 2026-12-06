"""Checks before fitting: analytic signals, independent scalar FK, and raw-row arithmetic."""
from statistics import fmean, pstdev

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import linregress

from src.features.sim_right_time5 import (
    ACTION_ARM, FEATURES, STATE_ARM, STATE_HAND, extract, measure, palm_pose, peak_after_release,
)
from src.robot.alice_arm_fk import RIGHT_ARM, joint_transform


def synthetic_checks():
    slopes = []
    for hz in (10, 30):
        t = np.arange(12 * hz + 1) / hz
        c = np.interp(t, [0, 2, 3, 8, 9, 12], [0, 0, .7, .85, 0, 0])
        hand = np.tile(c[:, None], (1, 6))
        xyz = np.zeros((len(t), 3))
        xyz[:, 2] = np.interp(t, [0, 3.5, 6, 8, 9, 12], [0, 0, .20, .20, 0, 0])
        xyz[:, 1] = np.interp(t, [0, 5, 8, 9, 12], [0, 0, .15, .15, 0])
        arm = np.zeros((len(t), 7))
        rot = Rotation.from_euler("z", .5 * t).as_matrix()
        f, d = measure(t, arm, arm, hand, xyz, rot)
        np.testing.assert_allclose([f[FEATURES[0]], f[FEATURES[1]], f[FEATURES[2]]], [0, 0, .03], atol=1e-12)
        assert f[FEATURES[3]] > 0 and 5 < d["carry_start_s"] < 6.1
        slopes.append(f[FEATURES[2]])
        xyz[:, 1] *= -1
        reverse, _ = measure(t, arm, arm, hand, xyz, rot)
        np.testing.assert_allclose(reverse[FEATURES[3]], -f[FEATURES[3]])
        flat, diag = measure(t, arm, arm, np.zeros_like(hand), xyz, rot)
        assert all(np.isnan(v) for v in flat.values()) and diag["release_s"] is None
        hand[t >= 8] = .85
        missing_open, diag = measure(t, arm, arm, hand, xyz, rot)
        assert np.isnan(missing_open[FEATURES[4]]) and diag["release_window_n"] == 0
    t = np.array([0., 1., 1.1, 1.25, 1.39, 1.4, 1.51])
    rot = Rotation.from_euler("z", [0., 0., .01, .02, .03, 1.5, 1.6]).as_matrix()
    peak, indices = peak_after_release(t, rot, 1)
    np.testing.assert_array_equal(indices, [1, 2, 3, 4])
    np.testing.assert_allclose(peak, np.sin(.01) / .1)
    return dict(passed=True, equal_fingers_expected_rad=0, sampled_hz=[10, 30],
                closure_slope_rad_s=slopes, signed_transport_reversal=True,
                flat_and_never_reopened_abstained=True, half_open_window_indices=indices.tolist())


def independent_raw_check(path):
    # Separate FK implementation (hard-coded right-hand URDF reference), differentiation
    # and reduction. Windows come from diagnostics. The raw release is also located independently.
    frame = pd.read_csv(path, float_precision="round_trip")
    t = frame.timestamp.to_numpy()
    arm, action = frame[STATE_ARM].to_numpy(), frame[ACTION_ARM].to_numpy()
    hand = np.abs(frame[STATE_HAND].to_numpy())
    closure = np.array([fmean(row) for row in hand])
    poses = []
    for row in arm:
        pose = np.eye(4)
        for joint, angle in zip(RIGHT_ARM, [*row, 0]):
            pose = pose @ joint_transform(joint, angle)
        poses.append(pose)
    poses = np.array(poses)
    xyz, rotations = palm_pose(arm)
    np.testing.assert_allclose(xyz, poses[:, :3, 3], atol=1e-12, rtol=0)
    np.testing.assert_allclose(rotations, poses[:, :3, :3], atol=1e-12, rtol=0)
    y = poses[:, 1, 3]
    values, d = extract(path)
    def rows(name):
        if not d[name + "_n"]:
            return []
        return list(range(d[name + "_start_index"], d[name + "_last_index"] + 1))
    def vy(i):
        left, right = t[i] - t[i - 1], t[i + 1] - t[i]
        return ((y[i] - y[i-1]) / left * right + (y[i+1] - y[i]) / right * left) / (left + right)
    a, g, l, c = map(rows, ("approach", "grasp", "lift", "carry"))
    amin, amax = min(closure), max(closure)
    shut = next(i for i, x in enumerate(closure) if x >= amin + .55 * (amax - amin))
    release = next((i for i in range(shut + 1, len(t)) if closure[i] <= amin + .25 * (amax - amin)), None)
    assert release == d["release_index"]
    speeds = []
    if release is not None:
        for i in range(release, len(t)):
            if t[i] >= t[release] + .4 - 1e-12:
                break
            delta = poses[i, :3, :3] @ poses[i-1, :3, :3].T
            # Frobenius norm / sqrt(2) equals the norm of the axial vector.
            speeds.append(np.linalg.norm(delta - delta.T, "fro") /
                          (2 * np.sqrt(2) * (t[i] - t[i - 1])))
    assert len(speeds) == d["release_window_n"]
    expected = [pstdev([np.linalg.norm(action[i]-arm[i]) for i in a]) if len(a) >= 2 else np.nan,
                fmean(pstdev(hand[i, :4]) for i in g + l) if g and l else np.nan,
                linregress(t[l], closure[l]).slope if len(l) >= 3 else np.nan,
                fmean(vy(i) for i in c) if c else np.nan, max(speeds, default=np.nan)]
    actual = np.array(list(values.values()))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, equal_nan=True)
    return dict(episode_id=path.stem, compared=int(np.isfinite(actual).sum()),
                max_abs_diff=float(np.nanmax(np.abs(actual - expected))), all_poses_checked=len(t))
