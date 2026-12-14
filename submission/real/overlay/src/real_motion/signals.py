"""Real 30 Hz. Both hands use measured joint angles, never task labels or filenames."""
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from robot.joints import ARM_SUFFIXES, WRIST_SUFFIXES, load_joint_info
from robot.kinematics import forward_transforms

Vector = NDArray[np.float64]
Hand = Literal["left", "right"]
ARM = ARM_SUFFIXES + WRIST_SUFFIXES
FINGERS = ("hand_index", "hand_middle", "hand_pinky", "hand_ring")
WINDOW_S = 0.30
CLUSTER_KEYS = ("path_length_rad", "pre_speed_rad_s", "open_duration_s", "open_peak_speed_rad_s")
QUALITY_KEYS = ("smoothness_sparc", "relative_height_cm", "horizontal_speed_cm_s", "angular_speed_deg_s")


@dataclass(frozen=True)
class Motion:
    side: str
    time: Vector
    arm: Vector
    closure: Vector
    grasp: int
    opening: int
    end: int


def _events(closure: Vector) -> tuple[int, int, int]:
    """Same 5/95% levels, 20/80% thresholds and three-frame dwell as Real state v1."""
    low, high = np.quantile(closure, (0.05, 0.95))
    if high - low < 0.05:
        raise ValueError("손가락 각도 변화가 0.05 rad 미만입니다.")
    z = (closure - low) / (high - low)

    def first(mask: NDArray[np.bool_], start: int, phase: str) -> int:
        valid = mask[:-2] & mask[1:-1] & mask[2:]
        hits = np.flatnonzero(valid[start:])
        if not hits.size:
            raise ValueError(f"{phase} 구간을 3프레임 이상 확인할 수 없습니다.")
        return start + int(hits[0])

    initial = first(z <= .2, 0, "초기 개방")
    if initial > 3:
        raise ValueError("처음 열린 손을 확인할 수 없습니다.")
    closing = first(z >= .2, initial + 3, "닫기 시작")
    grasp = first(z >= .8, closing, "파지 완료")
    opening = first(z < .8, grasp + 3, "개방 시작")
    end = first(z <= .2, opening, "개방 완료")
    if np.any(np.convolve((z[opening:] >= .8).astype(int), np.ones(3), mode="valid") == 3):
        raise ValueError("재파지가 관측되어 개방 시각을 확정할 수 없습니다.")
    return grasp, opening, end


def read_motion(frame: pd.DataFrame, hand: Hand, timestamp: str = "timestamp",
                scale: float = 1.0) -> Motion:
    """Input is the full canonical frame from inference.input.load_frame."""
    if hand not in ("left", "right"):
        raise ValueError("작업 손이 필요합니다.")
    side = hand[0]
    keys = [timestamp] + [f"state.{side}_{j}" for j in ARM + FINGERS]
    missing = [key for key in keys if key not in frame]
    if missing:
        raise ValueError("실측 열 누락 " + ", ".join(missing))
    if "episode_index" in frame and (frame.episode_index.isna().any() or frame.episode_index.nunique() != 1):
        raise ValueError("단일 에피소드만 처리할 수 있습니다.")
    a = frame[keys].to_numpy(dtype=np.float64, copy=True)
    if len(a) < 9 or not np.isfinite(a).all():
        raise ValueError("실측 기록이 너무 짧거나 유한하지 않습니다.")
    time = (a[:, 0] - a[0, 0]) * scale
    if not np.isfinite(time).all() or not np.all(np.diff(time) > 0):
        raise ValueError("시간은 유한하고 단조 증가해야 합니다.")
    closure = a[:, 8:].mean(axis=1)
    return Motion(side, time, a[:, 1:8], closure, *_events(closure))


def _smooth(arm: Vector) -> Vector:
    return np.asarray(savgol_filter(arm, 7, 2, axis=0, mode="interp")) if len(arm) >= 7 else arm


def _speed(arm: Vector, time: Vector) -> Vector:
    if len(time) < 3:
        raise ValueError("관절 속력을 계산할 구간이 부족합니다.")
    return np.linalg.norm(np.gradient(_smooth(arm), time, axis=0, edge_order=2), axis=1)


def cluster_features(m: Motion) -> Vector:
    t, start = m.time, m.opening
    if t[start] < WINDOW_S - 1e-9:
        raise ValueError("개방 전 0.3초가 부족합니다.")
    before = slice(int(np.searchsorted(t, t[start] - WINDOW_S - 1e-9)), start)
    # Include the preceding sample even when the thresholds cross in a single frame.
    during = slice(start - 1, m.end + 1)
    return np.array([
        np.linalg.norm(np.diff(_smooth(m.arm), axis=0), axis=1).sum(),
        _speed(m.arm[before], t[before]).mean(),
        t[m.end] - t[start],
        np.max(-np.diff(m.closure[during]) / np.diff(t[during])),
    ], dtype=float)


def _sparc(m: Motion) -> float:
    """Spectral arc length on the moving envelope of the seven-joint speed."""
    hold = slice(m.grasp, m.opening)
    t = m.time[hold]
    v = _speed(m.arm[hold], t)
    active = np.flatnonzero(v > max(1e-6, .1 * np.quantile(v, .95)))
    if len(active) < 15:
        raise ValueError("운반 중 움직인 표본이 15개 미만입니다.")
    span = slice(active[0], active[-1] + 1)
    v, t = v[span], t[span]
    if t[-1] - t[0] < .4:
        raise ValueError("운반 구간이 0.4초 미만입니다.")
    size = 2 ** (int(np.ceil(np.log2(len(v)))) + 4)
    mag = np.abs(np.fft.rfft(v, n=size))
    mag /= mag.max()
    freq = np.fft.rfftfreq(size, d=float(np.median(np.diff(t))))
    band = np.flatnonzero((freq <= 10) & (mag >= .05))
    if len(band) < 2:
        raise ValueError("운반 속도의 주파수 대역이 불충분합니다.")
    end = int(band[-1])
    return -float(np.hypot(np.diff(freq[:end + 1]) / freq[end], np.diff(mag[:end + 1])).sum())


def quality_features(m: Motion) -> Vector:
    smoothness = _sparc(m)
    start = float(m.time[m.opening] - WINDOW_S)
    if start < -1e-9:
        raise ValueError("개방 전 0.3초가 부족합니다.")
    # Interpolate only the left boundary. At 30 Hz this gives nine intervals.
    inner = (m.time > start + 1e-9) & (m.time <= m.time[m.opening])
    left = np.array([np.interp(start, m.time, q) for q in m.arm.T])
    q = np.vstack([m.arm[m.grasp], left, m.arm[inner]])
    palm = load_joint_info()[f"{m.side}_hand"].child_link
    poses = forward_transforms({f"{m.side}_{j}": q[:, n] for n, j in enumerate(ARM)}, palm)
    height = 100 * (poses[-1, 2, 3] - poses[0, 2, 3])
    travel = np.linalg.norm(np.diff(poses[1:, :2, 3], axis=0), axis=1).sum()
    rotations = Rotation.from_matrix(poses[1:, :3, :3])
    angle = (rotations[:-1].inv() * rotations[1:]).magnitude().sum()
    return np.array([smoothness, height, 100 * travel / WINDOW_S,
                     np.degrees(angle) / WINDOW_S], dtype=float)
