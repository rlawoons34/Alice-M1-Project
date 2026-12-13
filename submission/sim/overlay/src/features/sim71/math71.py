"""원 연구와 계산이 일치하도록 시계열 처리와 FK 수식을 보존한다."""
from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter

@dataclass(frozen=True)
class Settings:
    fc_hz: float | None = 3.0          # None = 필터 없음
    butter_order: int = 2
    grid_hz: float | None = 10.0       # None = 원래 timestamp 그대로
    sg_window_s: float | None = 0.7    # None = np.gradient 반복(원래 방식)
    sg_order: int = 3


COMMON = Settings()


def lowpass(x, fs, fc, order=2):
    """0위상 Butterworth. x (T, k), fs = 기록 주기 [Hz]."""
    if fc >= fs / 2:
        raise ValueError(f"차단주파수 {fc} Hz ≥ 나이퀴스트 {fs / 2:.2f} Hz")
    b, a = butter(order, fc / (fs / 2))
    return filtfilt(b, a, x, axis=0)


def to_grid(t, x, hz):
    """t (T,) 초, x (T, k) → 0초부터 1/hz 간격 격자로 선형 보간. 반환 (격자 시각, 값)."""
    t = np.asarray(t, float) - t[0]
    tg = np.arange(0.0, t[-1] + 1e-9, 1.0 / hz)
    return tg, np.column_stack([np.interp(tg, t, x[:, j]) for j in range(x.shape[1])])


def derivative(x, t, n, s):
    """n차 시간 미분. SG면 격자 간격 delta로, 아니면 np.gradient를 n번."""
    if s.sg_window_s is None:
        d = np.asarray(x, float)
        for _ in range(n):
            d = np.gradient(d, t, axis=0)
        return d
    dt = float(np.median(np.diff(t)))
    w = max(int(round(s.sg_window_s / dt)), s.sg_order + 2)
    w = w + 1 if w % 2 == 0 else w                   # 홀수 창(0.7 s × 10 Hz = 7점)
    if len(x) < w:
        raise ValueError(f"샘플 {len(x)}개 < SG 창 {w}")
    return savgol_filter(x, w, s.sg_order, deriv=n, delta=dt, axis=0, mode="interp")


def angular_velocity(R, t, s):
    """ω (T,3) [rad/s]: Ṙ·Rᵀ의 반대칭 부분(공간 각속도). Ṙ은 행렬 원소별로 derivative."""
    Rd = derivative(R.reshape(len(R), 9), t, 1, s).reshape(-1, 3, 3)
    W = Rd @ np.transpose(R, (0, 2, 1))
    W = 0.5 * (W - np.transpose(W, (0, 2, 1)))
    return np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], axis=1)


def closure_thresholds(cl):
    lo, hi = float(np.min(cl)), float(np.max(cl))
    span = hi - lo
    if span < 1e-6:
        return lo, hi
    return lo + 0.25 * span, lo + 0.55 * span


def release_index(closure):
    """닫힘이 hi 이상을 한 번 본 뒤 처음 lo 이하가 되는 프레임. 없으면 마지막 프레임."""
    thr_lo, thr_hi = closure_thresholds(closure)
    closed_seen = False
    for i in range(len(closure)):
        if closure[i] >= thr_hi:
            closed_seen = True
        if closed_seen and closure[i] <= thr_lo:
            return i
    return len(closure) - 1


def cycles(closure):
    """(잡기 프레임, 놓기 프레임) 목록. c ≥ hi 진입 → 그 뒤 처음 c ≤ lo."""
    lo, hi = closure_thresholds(closure)
    out, g = [], None
    for i, c in enumerate(closure):
        if g is None and c >= hi:
            g = i
        elif g is not None and c <= lo:
            out.append((g, i))
            g = None
    return out


def _smooth(x: np.ndarray, win: int = 7) -> np.ndarray:
    if len(x) < win:
        return np.asarray(x, dtype=float).copy()
    kern = np.ones(win) / win
    return np.convolve(np.asarray(x, dtype=float), kern, mode="same")


def _rising_edge(x: np.ndarray, thr: float, persist: int = 5) -> int:
    for i in range(0, len(x) - persist):
        if x[i] < thr and np.all(x[i + 1 : i + 1 + persist] >= thr):
            return i + 1
    # fallback: first above threshold
    idx = np.where(x >= thr)[0]
    return int(idx[0]) if len(idx) else len(x) // 3


def _falling_edge(x: np.ndarray, thr: float, start: int, persist: int = 5) -> int:
    for i in range(start, len(x) - persist):
        if x[i] >= thr and np.all(x[i + 1 : i + 1 + persist] < thr):
            return i + 1
    idx = np.where(x[start:] < thr)[0]
    return int(start + idx[0]) if len(idx) else len(x) - 1


def estimate_phases_right(
    palm: np.ndarray,
    closure: np.ndarray,
    timestamps: np.ndarray,
) -> list[str]:
    """Segment right-arm sim pick-and-place in torso frame.

    Axes: +X forward, +Y left, +Z up.
    Sequence (2nd dataset): move right (−Y) → lower (−Z) → grasp → lift
    → move left (+Y) → place/release. Frames after release are ``other``
    (not a retreat phase — sim place is open-hand drop only).
    """
    t = len(palm)
    if t < 12:
        return ["other"] * t

    # Slightly shorter smooth window for ~9 Hz sim streams.
    win = 5 if t < 220 else 7
    py = _smooth(palm[:, 1], win=win)
    pz = _smooth(palm[:, 2], win=win)
    cl = _smooth(closure, win=win)

    ts = np.asarray(timestamps, dtype=float)
    if len(ts) != t or np.any(np.diff(ts) <= 0):
        ts = np.arange(t, dtype=float) / 9.31

    px = _smooth(palm[:, 0], win=win)
    vx = np.gradient(px, ts)
    vy = np.gradient(py, ts)
    vz = np.gradient(pz, ts)
    speed = np.sqrt(vx**2 + vy**2 + vz**2)

    cl_min, cl_max = float(np.min(cl)), float(np.max(cl))
    span = cl_max - cl_min
    names = ["approach", "descend", "grasp", "lift", "carry_left", "place"]
    if span < 1e-3:
        z_peak = int(np.argmax(pz))
        cuts_raw = [t // 8, t // 5, t // 3, z_peak, (z_peak + t) // 2, int(t * 0.90)]
        cuts = [int(np.clip(c, 1, t - 1)) for c in cuts_raw]
        for i in range(1, len(cuts)):
            cuts[i] = max(cuts[i], cuts[i - 1] + 1)
        phases: list[str] = []
        bounds = [0, *cuts, t]
        for i in range(t):
            assigned = False
            for k in range(len(names)):
                if bounds[k] <= i < bounds[k + 1]:
                    phases.append(names[k])
                    assigned = True
                    break
            if not assigned:
                phases.append("other")
        return phases

    hi = cl_min + 0.55 * span
    lo = cl_min + 0.25 * span
    persist = max(2, t // 80)

    # Prefer last secure closure onset (sim often has an early partial spike).
    grasp_i = _rising_edge(cl, hi, persist=persist)
    for i in range(grasp_i + persist, int(t * 0.85) - persist):
        if cl[i] < hi and np.all(cl[i + 1 : i + 1 + persist] >= hi):
            grasp_i = i + 1

    release_i = _falling_edge(
        cl, lo, start=min(t - 2, grasp_i + max(6, t // 25)), persist=persist
    )
    if release_i <= grasp_i + 4:
        release_i = min(t - 1, int(grasp_i + 0.55 * (t - grasp_i)))

    grasp_window = slice(grasp_i, max(grasp_i + 1, release_i))
    z_peak_i = grasp_i + int(np.argmax(pz[grasp_window]))
    z_peak_i = int(np.clip(z_peak_i, grasp_i + 1, release_i))

    lift_h = float(pz[z_peak_i] - pz[grasp_i])
    drop_thr = pz[z_peak_i] - max(0.015, 0.20 * abs(lift_h))

    # Place = short release window only (open hand), not a long descend+retreat.
    place_start = release_i
    for i in range(z_peak_i, release_i + 1):
        if pz[i] <= drop_thr and vz[i] < 0:
            place_start = i
            break
    place_start = int(np.clip(min(place_start, release_i), z_peak_i, release_i))
    # End place shortly after opening; remainder is non-task ``other``.
    dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0 / 9.31
    place_end = min(t, release_i + max(2, int(round(0.35 / max(dt, 1e-6)))))

    grasp_end = int(np.clip(grasp_i + max(3, int(0.03 * t)), grasp_i + 1, z_peak_i))

    spd_thr = max(0.01, 0.15 * float(np.nanpercentile(speed, 75)))
    motion_i = 0
    for i in range(0, max(1, grasp_i - 2)):
        if speed[i] >= spd_thr:
            motion_i = i
            break

    pre = slice(motion_i, max(motion_i + 1, grasp_i))
    if grasp_i - motion_i >= 4:
        y_min_rel = int(np.argmin(py[pre]))
        y_min_i = motion_i + y_min_rel
    else:
        y_min_i = max(motion_i, grasp_i - 1)

    z_start = float(pz[motion_i])
    z_grasp = float(pz[grasp_i])
    z_drop = z_start - z_grasp
    if y_min_i + 3 < grasp_i:
        descend_i = y_min_i
    elif z_drop > 0.02:
        late_z = z_start - 0.65 * z_drop
        descend_i = grasp_i
        for i in range(motion_i, grasp_i):
            if pz[i] <= late_z:
                descend_i = i
                break
    else:
        descend_i = int(motion_i + 0.70 * (grasp_i - motion_i))

    descend_i = int(np.clip(descend_i, motion_i + 1 if motion_i + 1 < grasp_i else motion_i, grasp_i))
    if descend_i <= motion_i and grasp_i > motion_i + 1:
        descend_i = motion_i + max(1, int(0.70 * (grasp_i - motion_i)))

    grasp_i = int(np.clip(grasp_i, 2, t - 6))
    descend_i = int(np.clip(descend_i, 1, grasp_i))
    if descend_i >= grasp_i:
        descend_i = max(1, grasp_i - 1)
    grasp_end = int(np.clip(grasp_end, grasp_i + 1, t - 4))
    z_peak_i = int(np.clip(z_peak_i, grasp_end + 1, t - 3))
    place_start = int(np.clip(place_start, z_peak_i, t - 2))
    place_end = int(np.clip(max(place_end, place_start + 1), place_start + 1, t))
    if place_start == z_peak_i and place_start < t - 2:
        place_start = min(place_start + 1, place_end - 1)

    phases = []
    for i in range(t):
        if i < descend_i:
            phases.append("approach")
        elif i < grasp_i:
            phases.append("descend")
        elif i < grasp_end:
            phases.append("grasp")
        elif i < z_peak_i:
            phases.append("lift")
        elif i < place_start:
            phases.append("carry_left")
        elif i < place_end:
            phases.append("place")
        else:
            phases.append("other")
    return phases


def _rot(axis, angle):
    """Right-handed rotation of column vectors. Axis 0, 1, 2 = x, y, z."""
    i, j = (axis + 1) % 3, (axis + 2) % 3
    c, s = np.cos(angle), np.sin(angle)
    r = np.zeros(np.shape(angle) + (3, 3))
    r[..., axis, axis] = 1
    r[..., i, i] = r[..., j, j] = c
    r[..., i, j] = -s
    r[..., j, i] = s
    return r


def fk(q, hand):
    """Return (p[N,3] metres, R[N,3,3]) in the shoulder midpoint frame.

    q[N,7] uses raw radian angles in ARM_ORDER for the selected hand.
    R columns describe the palm base axes. +x approximates the grasp normal
    and +z points towards the finger roots. No left-right mirroring here.
    """
    if hand not in ("left", "right"):
        raise ValueError("hand must be 'left' or 'right'")
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[1] != 7 or not np.isfinite(q).all():
        raise ValueError("q must be a finite (N,7) array in radians")

    side = 1 if hand == "left" else -1
    a, b, c, d, e, f, g = q.T
    upper = _rot(1, a) @ _rot(0, b) @ _rot(2, c)
    fore = upper @ _rot(1, d)
    wrist = fore @ _rot(2, e) @ _rot(1, f) @ _rot(0, g)
    p = (np.array([0.0, side * 0.240, 0.0]) - 0.260 * upper[..., 2]
         - 0.255 * fore[..., 2] - 0.077 * wrist[..., 2])
    mount = _rot(2, side * 1.5708) @ _rot(1, 3.1416)
    return p, wrist @ mount
