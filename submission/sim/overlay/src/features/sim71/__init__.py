"""Sim 전용 특징. 작업 손은 상위 데모가 결정한다. 원본 열 이름과 시간축을 보존한다."""
import numpy as np
import pandas as pd
from .kinematics import forward_kinematics, load_chain
from .mirror import mirror_q, mirror_signs
from .math71 import (lowpass, to_grid, derivative, angular_velocity, COMMON,
                     cycles, release_index, estimate_phases_right, fk)

BASE = ("release_object_tilt_deg", "grasp_hand_closure_max_rad")
GATE = BASE + ("approach_speed_maxabs", "cube_speed_tail_max", "cube_upright_angle_release",
               "pre_tilt_speed", "release_residual_w", "hold_elbow_wrist")
AXIAL = BASE + ("axial_roll_transfer",)
MOTION = ("tilt_change", "lift_turn", "unwind")
SECONDS = tuple(n + "_sec" for n in MOTION)
GROUPS = (BASE, GATE, AXIAL, MOTION, SECONDS)
ARM = ("sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r")
HAND = ("index", "middle", "pinky", "ring", "thumb_aux", "thumb")
LIMIT = np.deg2rad([360, 195, 160, 120, 160, 80, 110])


def magnitude(x):
    return np.linalg.norm(x, axis=-1)


def angle(dot):
    return np.degrees(np.arccos(np.clip(dot, -1., 1.)))


def motion(t, state, action, hand, seconds):
    ix = np.flatnonzero(action.mean(axis=1) >= 1.)
    hz = 9.31
    if seconds:
        segments = np.split(ix, np.where(np.diff(t[ix]) > 6.00001/hz)[0] + 1)
        bouts = [j for j in segments if len(j) > 1 and t[j[-1]]-t[j[0]] >= 6.99999/hz]
    else:
        bouts = [j for j in np.split(ix, np.where(np.diff(ix) > 6)[0]+1) if len(j) >= 8]
    if not bouts or bouts[-1][-1]+1 >= len(t):
        raise ValueError("마지막 지속 닫힘 명령 또는 개방 표본 없음")
    g, e = int(bouts[-1][0]), int(bouts[-1][-1])+1
    if seconds:
        times = np.r_[t[g]+np.arange(3, 13)/hz, t[e], t[e]+np.arange(-6, 0)/hz, t[e]+4/hz]
        if times.max() > t[-1] or t[e]-t[g] < 12/hz or times.min() < t[0]:
            raise ValueError("시간 정렬 관측창 부족")
        x = np.column_stack([np.interp(times, t, col) for col in state.T])
    else:
        if e-g < 18 or e+12 >= len(t):
            raise ValueError("원표본 관측창 부족")
        x = state[np.r_[g+3:g+13, e, e-6:e, e+4]]
    _, r = fk(x[:, :7], hand)
    w = r[:10]
    turns = angle(((w[1:]*w[:-1]).sum((1, 2))-1)/2)
    return [angle(r[4, 2] @ r[10, 2]), turns.sum(),
            np.std(np.median(x[11:17, [7, 8, 10]], axis=0) - x[-1, [7, 8, 10]])]


def state_features(t, state, hand, group):
    left, right = load_chain(arm="left"), load_chain(arm="right")
    q = state[:, :7]
    if hand == "right":
        q = mirror_q(q, mirror_signs(right, left)[0])
    filtered = lowpass(np.hstack([q, state[:, 7:]]), 1/np.median(np.diff(t)), 3., 2)
    time, grid = to_grid(t, filtered, 10.)
    palm, r = forward_kinematics(left, grid[:, :7])
    c = abs(grid[:, 7:]).mean(axis=1)
    spans = cycles(c)
    if not spans:
        raise ValueError("완료된 닫힘-열림 주기 없음")
    g, end = max(spans, key=lambda a: magnitude(np.diff(palm[a[0]:a[1]+1], axis=0)).sum())
    peak = c[g:end+1].max()
    low = c[(time >= time[end]) & (time <= time[end]+1.5)].min()
    o = g + np.flatnonzero(c[g:end+1] >= low + .9*(peak-low))[-1]
    if o < g+8:
        raise ValueError("잡기-개방 구간 부족")
    result = [angle(r[o, 2] @ r[g, 2]), peak]
    if group == BASE:
        return result
    omega = angular_velocity(r, time, COMMON)
    axis = (r @ r[g].T)[:, :, 2]
    if group == AXIAL:
        spin = np.sum(omega[g:o+1]*axis[g:o+1], axis=1)
        return result + [np.median(np.diff(time))*np.abs(spin).sum()]
    p, raw = forward_kinematics(right if hand == "right" else left, state[:, :7])
    if hand == "left":
        p[:, 1] *= -1
    closure = np.abs(state[:, 7:]).mean(axis=1)
    approach = np.array(estimate_phases_right(p, closure, t)) == "approach"
    e = release_index(closure)
    speed = magnitude(np.gradient(p, t, axis=0))
    tail = max(3, round(.5/np.median(np.diff(t))))
    v = derivative(grid[:, :7], time, 1, COMMON)[g+5:o-1]/LIMIT
    if not approach.any() or len(v) < 2:
        raise ValueError("접근 또는 협응 관측창 부족")
    a, b = np.abs(v[:, 3]), magnitude(v[:, 4:])
    a, b = a-a.mean(), b-b.mean()
    rate = magnitude(np.cross(omega[o-5:o+1], axis[o-5:o+1]))
    return result+[speed[approach].max(), speed[e:e+tail].max(),
                   np.arccos(np.clip(abs(raw[e, 2, 2]), 0, 1)), np.sqrt(np.mean(rate**2)),
                   magnitude(omega[o]), a@b/max(1e-12, magnitude(a)*magnitude(b))]


def extract(path, config, names):
    hand = config.hand
    if hand not in ("left", "right") or tuple(names) not in GROUPS:
        raise ValueError("지원하지 않는 손 또는 특징 순서")
    df = pd.read_csv(path)
    t = df[config.timestamp_column].to_numpy(float)*config.timestamp_scale_to_seconds
    if len(t) < 12 or not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
        raise ValueError("유효한 순증가 시간축 필요")
    t = t-t[0]
    inputs = [hand[0]+"_"+k for k in ARM]+[hand+"_"+k for k in HAND]
    state = df[["observation.state."+key for key in inputs]].to_numpy(float)
    if not np.isfinite(state).all():
        raise ValueError("작업 손 상태 결측")
    if names in (MOTION, SECONDS):
        cmd = df[["action."+n for n in inputs[7:11]]].to_numpy(float)
        if not np.isfinite(cmd).all():
            raise ValueError("동작 명령 결측")
        values = motion(t, state, cmd, hand, names == SECONDS)
    else:
        values = state_features(t, state, hand, names)
    if not np.isfinite(values).all():
        raise ValueError("특징 계산 결과가 유한하지 않습니다")
    return dict(zip(names, map(float, values), strict=True))
