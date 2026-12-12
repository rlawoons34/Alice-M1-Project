"""Sim 한 에피소드에서 명령 유지, 손끝 가상 좌표계, 비대칭 개방 신호를 추출한다."""
from functools import lru_cache
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

TEAM = Path(__file__).resolve().parents[4]
URDF = TEAM / "analysis/sim/assets/alice_m1.urdf"
sys.path.insert(0, str(TEAM / "src"))
from features.episode import column_names
from features.physics import opening_start, POST_S, MIN_SPAN_RAD
from features.preprocess import preprocess_frame

DIGITS = ("index", "middle", "pinky", "ring")  # Claude 내부 열 순서


@lru_cache(maxsize=1)
def tip_chains():
    """왼손 표준 기하를 양손에 공통 적용한다. 오른손 URDF의 미세한 치수 차이를 무시한다."""
    joints = {j.get("name"): j for j in ET.parse(URDF).getroot().findall("joint")}
    chains = []
    for finger in DIGITS:
        parent, chain = "left_base_link", []
        for part in ("proximal", "distal", "tip"):
            key = f"left_{finger}_{part}_joint"
            j = joints[key]
            if j.find("parent").get("link") != parent:
                raise ValueError(key)
            parent = j.find("child").get("link")
            origin = j.find("origin")
            xyz = np.fromstring(origin.get("xyz"), sep=" ")
            R = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
            if part == "tip":
                assert j.get("type") == "fixed"
                chain.append((xyz, R, None, 0., 0.))
                continue
            assert j.get("type") == "revolute"
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            mul, offset = 1., 0.
            if part == "distal":
                mimic = j.find("mimic")
                assert mimic.get("joint") == f"left_{finger}_proximal_joint"
                mul, offset = float(mimic.get("multiplier")), float(mimic.get("offset", "0"))
            chain.append((xyz, R, axis / np.linalg.norm(axis), mul, offset))
        chains.append(chain)
    return chains


def fingertips(q):
    """실측 네 관절의 시계열 (T,4) → 손바닥 기준 tip 원점 (T,4,3), m."""
    tips = []
    for j, chain in enumerate(tip_chains()):
        p, R = np.zeros((len(q), 3)), np.tile(np.eye(3), (len(q), 1, 1))
        for xyz, R0, axis, mul, offset in chain:
            p += R @ xyz
            R = R @ R0
            if axis is not None:
                R = R @ Rotation.from_rotvec((mul*q[:, j]+offset)[:, None]*axis).as_matrix()
        tips.append(p)
    return np.stack(tips, axis=1)


def unit(v):
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    if (norm < 1e-8).any():
        raise ValueError("손끝 가상 좌표계의 두 축이 퇴화함")
    return v / norm


def virtual_frame(tips):
    center = tips.mean(axis=1)
    x = unit(tips[:, 0] - tips[:, 2])
    z = unit(np.cross(x, center))
    return center, np.stack([x, np.cross(z, x), z], axis=-1)


def angles(R0, R1):
    return np.degrees(Rotation.from_matrix(R1 @ R0.swapaxes(-1, -2)).magnitude())


def windows(t, q, action, tg, to, cfg):
    """시작·종료 행은 0부터 센다. 명령이 일정한 손가락만 추가 닫힘 계산에 참여."""
    center, axes = virtual_frame(fingertips(q))
    step, guard = cfg["steps"], cfg["guard_steps"]
    max_gap = cfg["max_gap_ratio"] * np.median(np.diff(t))
    rows = []
    for i in range(max(guard, np.searchsorted(t, tg + cfg["settle_s"])), len(t)-step):
        e = i + step
        if t[e] > to + 1e-9:
            break
        if np.diff(t[i-guard:e+1]).max() > max_gap:
            continue
        a = action[i-guard:e+1]
        steady = np.ptp(a, axis=0) <= cfg["max_range_rad"]
        keep = steady & (a.min(axis=0) >= cfg["min_cmd_rad"])
        if keep.sum() < 2:
            continue
        delta = q[e] - q[i]
        second = max(0., np.sort(delta[keep])[-2])
        fk = steady.all()
        rows.append(dict(start_idx=i, end_idx=e, start_s=t[i], end_s=t[e],
                         digits="|".join(np.array(DIGITS)[keep]), n_digits=keep.sum(),
                         held_second_close_rad=second,
                         held_tip_shift_mm=1000*np.linalg.norm(center[e]-center[i]) if fk else np.nan,
                         held_frame_rotation_deg=angles(axes[i], axes[e]) if fk else np.nan,
                         **{f"delta_{d}": delta[j] for j,d in enumerate(DIGITS)},
                         **{f"cmd_range_{d}": np.ptp(a[:, j]) for j,d in enumerate(DIGITS)}))
    return pd.DataFrame(rows)


def opening(k, o):
    t, q, r = k["t"], k["hand_q"][:, :4], k["r"]
    span = q[o] - q[(t >= t[r]) & (t <= t[r]+POST_S)].min(axis=0)
    used = span >= MIN_SPAN_RAD
    p = np.clip((q[o]-q[o:r+1, :])[:, used]/span[used], 0., 1.)
    da = np.atleast_1d(angles(k["R"][o:r], k["R"][o+1:r+1])) if r > o else np.array([])
    if used.sum() < 2 or r <= o:
        return np.nan, int(used.sum()), float(da.sum()), np.nan
    sd = p.std(axis=1)
    return float(da @ ((sd[1:]+sd[:-1])/2)), int(used.sum()), float(da.sum()), float(sd.max())


def extract(df, cfg):
    """입력은 CSV 내용뿐이다. 특징과 진단 정보, 적격 창 전체를 분리해 반환한다."""
    t = df["timestamp"].to_numpy(float)
    if not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
        raise ValueError("timestamp가 유효하지 않음")
    t = t - t[0]
    k = preprocess_frame(df)
    if not k["ok"] or k["domain"] != "sim" or k["format"] != "2nd":
        raise ValueError(k["reason"] or "2차 형식의 Sim 로그 필요")
    q, a = (df[column_names(k["format"], k["hand"], b)[7:11]].to_numpy(float)
            for b in ("state", "action"))
    if not np.isfinite(a).all():
        raise ValueError("손가락 명령이 유효하지 않음")
    g, r = k["g"], k["r"]
    o, top, _ = opening_start(k)
    tg, to, tr = k["t"][[g, o, r]]
    tilt = np.degrees(np.arccos(np.clip((k["R"][o] @ k["R"][g].T)[2, 2], -1, 1)))
    asym, n, turn, sd = opening(k, o)
    w = windows(t, q, a, tg, to, cfg["held_window"])
    vals = dict(release_object_tilt_deg=tilt, grasp_hand_closure_max_rad=top,
                opening_asym_rotation_deg=asym)
    meta = dict(hand=k["hand"], g_s=tg, o_s=to, r_s=tr, cycles=k["n_cycles"],
                n_open=n, open_turn_deg=turn, open_max_sd=sd, n_held=len(w),
                n_fk=0 if w.empty else w.held_tip_shift_mm.count())
    for name in ("held_second_close_rad", "held_tip_shift_mm", "held_frame_rotation_deg"):
        valid = w[name].dropna() if len(w) else pd.Series(dtype=float)
        vals[name] = valid.max()
        for col in ("start_idx","end_idx","start_s","end_s"):
            meta[name+"_"+col] = w.loc[valid.idxmax(), col] if len(valid) else np.nan
    assert set(vals) == set(cfg["features"])
    return vals, meta, w
