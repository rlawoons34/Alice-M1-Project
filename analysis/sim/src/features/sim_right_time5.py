"""Frozen right-hand Sim features. extract(csv_path) needs no episode ID or label."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from src.features.strict5 import load_joint_info

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/exp04__5feat_sim-right-time5__lda_vs_logreg-l1_vs_logreg-l2__nested-cv5.json"
SPEC = json.loads(CONFIG.read_text(encoding="utf-8"))
RULE = SPEC["phase_rules"]
FEATURES = list(SPEC["feature_definitions"])
ARM = SPEC["coordinates"]["arm"]
HAND = SPEC["coordinates"]["hand"]
STATE_ARM = ["observation.state." + name for name in ARM]
ACTION_ARM = ["action." + name for name in ARM]
STATE_HAND = ["observation.state." + name for name in HAND]
URDF = (ROOT / SPEC["urdf"]).resolve()


@lru_cache(maxsize=1)
def right_chain():
    joints = load_joint_info(URDF)
    chain = [joints[name] for name in [*ARM, "r_hand"]]
    links = ["torso_link", *(f"right_arm_link_{i}" for i in range(1, 8)), "right_base_link"]
    axes = np.eye(3)[[1, 0, 2, 1, 2, 1, 0]]
    for i, joint in enumerate(chain):
        if (joint.parent_link, joint.child_link) != tuple(links[i:i + 2]):
            raise ValueError(f"Disconnected right palm chain at {joint.name}")
        if i < 7 and (joint.joint_type != "revolute" or not np.array_equal(joint.axis, axes[i])):
            raise ValueError(f"Unexpected revolute axis at {joint.name}")
    if chain[-1].joint_type != "fixed":
        raise ValueError("r_hand must attach the palm rigidly")
    return chain


def palm_pose(q):
    rot = np.tile(np.eye(3), (len(q), 1, 1))
    pos = np.zeros((len(q), 3))
    for j, joint in enumerate(right_chain()):
        pos += rot @ np.asarray(joint.origin_xyz)
        rot = rot @ Rotation.from_euler("xyz", joint.origin_rpy).as_matrix()
        if joint.joint_type != "fixed":
            rot = rot @ Rotation.from_rotvec(q[:, j, None] * joint.axis).as_matrix()
    return pos, rot


def smooth(t, x):
    half = RULE["smooth_width_s"] / 2
    starts, ends = t.searchsorted(t - half), t.searchsorted(t + half, side="right")
    return np.array([x[a:b].mean(axis=0) for a, b in zip(starts, ends)])


def first_stable_edge(t, above, duration, start=1):
    """The first sample of an observed entry into a sustained True run."""
    for i in np.flatnonzero(above[1:] & ~above[:-1]) + 1:
        if i < start:
            continue
        end = t.searchsorted(t[i] + duration)
        if end < len(t) and above[i:end + 1].all():
            return int(i)
    return None


def levels(x):
    span = np.ptp(x)
    return x.min() + RULE["open_fraction"] * span, x.min() + RULE["closed_fraction"] * span


def raw_release(closure):
    if np.ptp(closure) < RULE["closure_span_min_rad"]:
        return None
    low, high = levels(closure)
    closed = np.flatnonzero(closure >= high)
    opened = np.flatnonzero((np.arange(len(closure)) > closed[0]) & (closure <= low))
    return int(opened[0]) if opened.size else None


def phase_windows(t, xyz, closure):
    windows = dict.fromkeys(("approach", "grasp", "lift", "carry", "place", "retreat"))
    evidence = {}
    c, p = smooth(t, closure), smooth(t, xyz)
    duration = t[-1] - t[0]
    if duration < RULE["min_episode_s"] or np.ptp(c) < RULE["closure_span_min_rad"]:
        return windows, evidence, "궤적 시간이 짧거나 닫힘 신호 범위 부족"
    lo, hi = levels(c)
    persist = max(RULE["persist_floor_s"], duration * RULE["persist_duration_fraction"])
    g = first_stable_edge(t, c >= hi, persist)
    if g is None:
        return windows, evidence, "지속 닫힘 교차 미검출"
    windows["approach"] = (0, g)
    r = first_stable_edge(t, c < lo, persist, g + 1)
    if r is None or t[r] - t[g] < max(RULE["min_closed_s"], duration * RULE["min_closed_duration_fraction"]):
        return windows, evidence, "지속 재개방 미검출 또는 닫힘 지속 부족"
    evidence["phase_release_s"] = float(t[r])
    hold = max(RULE["grasp_hold_s"], duration * RULE["grasp_hold_fraction"])
    lift = int(t.searchsorted(t[g] + hold))
    windows["grasp"] = (g, min(lift, r))
    z = p[:, 2]
    peak = g + int(z[g:r].argmax())
    rise = z[peak] - z[g]
    evidence.update(peak_time_s=float(t[peak]), lift_height_m=float(rise))
    if rise < RULE["min_lift_m"] or peak <= lift:
        return windows, evidence, "잡은 뒤 2 cm 상승 또는 잡기 보류 후 높이 정점 미검출"
    carry = lift + int(np.flatnonzero(z[lift:peak + 1] >= z[g] + RULE["carry_height_fraction"] * rise)[0])
    windows["lift"] = (lift, carry)
    drop = max(RULE["drop_floor_m"], RULE["drop_fraction"] * rise)
    descent = (z[peak:r] <= z[peak] - drop) & (np.gradient(z, t)[peak:r] < 0)
    place = peak + int(np.flatnonzero(descent)[0]) if descent.any() else r
    displacement = p[carry:place, :2] - p[carry, :2]
    distance = np.linalg.norm(displacement, axis=1)
    travel = float(distance.max()) if len(distance) else 0.
    evidence["carry_xy_excursion_m"] = travel
    if len(distance) < RULE["min_carry_obs"] or travel < RULE["min_carry_xy_m"]:
        return windows, evidence, "운반 중 수평 2 cm 이동 또는 관측 2개 부족"
    windows["carry"] = (carry, place)
    direction = displacement[distance.argmax()] / travel
    retreat_velocity = -np.gradient(p[:, :2], t, axis=0) @ direction
    retreat = np.flatnonzero((c[r:] <= hi) & (retreat_velocity[r:] > RULE["retreat_speed_m_s"]))
    if retreat.size:
        k = r + int(retreat[0])
        windows["place"], windows["retreat"] = (place, k), (k, len(t))
    else:
        # Only the observed pre-release placing interval has a known end.
        windows["place"] = (place, r)
    return windows, evidence, ""


def peak_after_release(t, rotations, release):
    if release is None:
        return np.nan, np.array([], dtype=int)
    samples = np.flatnonzero((np.arange(len(t)) >= max(release, 1)) &
                             (t < t[release] + RULE["release_window_s"] - 1e-12))
    if not samples.size:
        return np.nan, samples
    d = rotations[samples] @ rotations[samples - 1].transpose(0, 2, 1)
    skew = (d - d.transpose(0, 2, 1)) / 2
    speed = np.linalg.norm(skew[:, [2, 0, 1], [1, 2, 0]], axis=1) / (t[samples] - t[samples - 1])
    return float(speed.max()), samples


def measure(t, arm, action, hand, xyz, rot):
    hand = np.abs(hand)
    closure = hand.mean(axis=1)
    windows, diag, reason = phase_windows(t, xyz, closure)
    slices = {}
    for name, bounds in windows.items():
        a, b = bounds if bounds else (0, 0)
        slices[name] = slice(a, b)
        diag.update({name + "_n": b - a, name + "_start_index": a if b > a else None,
                     name + "_last_index": b - 1 if b > a else None,
                     name + "_start_s": float(t[a]) if b > a else None,
                     name + "_last_s": float(t[b - 1]) if b > a else None})
    values = [np.nan] * 5
    if diag["approach_n"] >= RULE["min_approach_obs"]:
        s = slices["approach"]
        values[0] = np.linalg.norm(action[s] - arm[s], axis=1).std(ddof=0)
    if diag["grasp_n"] and diag["lift_n"]:
        s = slice(slices["grasp"].start, slices["lift"].stop)
        values[1] = hand[s, :4].std(axis=1, ddof=0).mean()
    if diag["lift_n"] >= RULE["min_lift_regression_obs"]:
        s = slices["lift"]
        values[2] = np.polyfit(t[s] - t[s][0], closure[s], 1)[0]
    if diag["carry_n"]:
        values[3] = np.gradient(xyz[:, 1], t)[slices["carry"]].mean()
    release = raw_release(closure)
    values[4], samples = peak_after_release(t, rot, release)
    diag.update(release_s=float(t[release]) if release is not None else None,
                release_index=release, release_window_n=len(samples),
                release_window_last_s=float(t[samples[-1]]) if len(samples) else None,
                phase_issue=reason)
    reasons = [reason or "접근 2관측 미만", reason or "잡기·들기 관측 부족",
               reason if not diag["lift_n"] and reason else "들기 회귀 3관측 미만",
               reason or "운반 미검출", "원시 닫힘 후 재개방 또는 유효 각속도 미검출"]
    for name, value, issue in zip(FEATURES, values, reasons):
        diag[name + "_missing_reason"] = "" if np.isfinite(value) else issue
    return dict(zip(FEATURES, values)), diag


def extract(csv_path):
    df = pd.read_csv(csv_path, usecols=["timestamp", *STATE_ARM, *ACTION_ARM, *STATE_HAND],
                     float_precision="round_trip")
    t = df.timestamp.to_numpy()
    if len(t) < 2 or not np.isfinite(df.to_numpy()).all() or not (np.diff(t) > 0).all():
        raise ValueError("시간 미증가, 미분 관측 부족 또는 비유한 입력")
    arm = df[STATE_ARM].to_numpy()
    xyz, rot = palm_pose(arm)
    return measure(t, arm, df[ACTION_ARM].to_numpy(), df[STATE_HAND].to_numpy(), xyz, rot)
