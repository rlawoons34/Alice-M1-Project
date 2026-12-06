"""Semin's phase summaries and Seungmin-inspired hand/opening measurements in Sim time."""
import hashlib

import numpy as np
import pandas as pd

from src.features.sim_right_time5 import (ACTION_ARM, ARM, FEATURES, HAND, SPEC, STATE_ARM,
    STATE_HAND, measure, palm_pose)

ACTION_HAND = ["action." + j for j in HAND]
PHASES = ("global", "approach", "grasp", "lift", "carry", "place", "retreat")
PHASE_KO = ("전체", "접근", "잡기", "들기", "운반", "놓기", "후퇴")
SIGNALS = (
    ("palm_speed","손바닥 병진속력","m/s","norm(d xyz/dt)"),
    ("palm_acc","손바닥 가속도 크기","m/s²","norm(d² xyz/dt²)"),
    ("palm_jerk","손바닥 저크 크기","m/s³","norm(d³ xyz/dt³)"),
    ("arm_speed","팔 관절속력 크기","rad/s","norm(d q/dt)"),
    ("arm_acc","팔 관절가속도 크기","rad/s²","norm(d² q/dt²)"),
    ("arm_jerk","팔 관절저크 크기","rad/s³","norm(d³ q/dt³)"),
    ("arm_tracking","팔 추종오차 크기","rad","norm(action_arm-state_arm)"),
    ("hand_closure","손 닫힘","rad","mean_f(abs(state_hand))"))
PRE, POST = .40, .40


def compute(t, arm, action, hand, command):
    xyz, rot = palm_pose(arm)
    strict, diag = measure(t, arm, action, hand, xyz, rot)
    values, definitions = {}, {}
    def add(name, value, group, title, unit, formula, source, window):
        if name in values:
            raise KeyError(name)
        values[name] = float(value)
        definitions[name] = dict(group=group, definition_ko=title, unit=unit, formula=formula,
                                 source=source, window=window)
    for name, value in strict.items():
        d = SPEC["feature_definitions"][name]
        add(name, value,"strict5",d["definition_ko"],d["unit"],d["formula"],d["source"]+" "+",".join(d["joints"]),d["window"])
    def grad(x):
        return np.gradient(x, t, axis=0)
    def norm(x):
        return np.linalg.norm(x, axis=1)
    v, dq = grad(xyz), grad(arm)
    acc, ddq = grad(v), grad(dq)
    signals = [norm(v),norm(acc),norm(grad(acc)),norm(dq),norm(ddq),norm(grad(ddq)),
               norm(action-arm), np.abs(hand).mean(axis=1)]
    for phase, ko in zip(PHASES, PHASE_KO):
        n = len(t) if phase=="global" else diag[phase+"_n"]
        a = 0 if phase=="global" or not n else diag[phase+"_start_index"]
        s = slice(a,a+n)
        if phase != "global":
            stop = min(a+n,len(t)-1)
            add(phase+"_duration_s", t[stop]-t[a] if n else np.nan,"phase",ko+" 지속시간","s",
                "t[first excluded sample, or last observed at recording end]-t[start]", "state hand + arm FK",phase)
        for (key,title,unit,formula), series in zip(SIGNALS, signals):
            for stat in ("mean","std"):
                if phase=="approach" and key=="arm_tracking" and stat=="std":
                    continue  # Already in Strict5.
                source = ("state six right fingers" if key=="hand_closure" else
                          "action and state right arm" if key=="arm_tracking" else "state right arm / torso FK")
                x = series[s]
                value = getattr(x, stat)() if len(x)>=(2 if stat=="std" else 1) else np.nan
                family = "hand" if key=="hand_closure" else "palm" if key.startswith("palm") else "arm"
                add(f"{phase}_{key}_{stat}",value,family,ko+" "+title+(" 평균" if stat=="mean" else " 표준편차"),
                    unit, f"{stat}_t({formula}); gradient on raw timestamps; std ddof=0", source,phase)
    for k,value,title,formula in [
        ("palm_path_m",norm(np.diff(xyz,axis=0)).sum(),"손바닥 경로 길이","sum(norm(delta xyz))"),
        ("palm_dy_m",xyz[-1,1]-xyz[0,1],"손바닥 Y변위","Y_end-Y_start"),
        ("palm_dz_m",xyz[-1,2]-xyz[0,2],"손바닥 Z변위","Z_end-Z_start")]:
        add(k,value,"palm",title,"m",formula,"state right arm / torso FK","global")
    r = diag["release_index"]
    # An interval's measured rate belongs to its two endpoints. Clip its duration
    # at window boundaries, without interpolating an unobserved speed peak.
    def window(offset, width):
        if r is None:
            return None
        a, b = t[r]+offset, t[r]+offset+width
        if a < t[0] or b > t[-1]:
            return None
        inside = (t>a) & (t<b)
        knots = np.r_[a,t[inside],b]
        return knots
    before, after = window(-PRE, PRE), window(0,POST)
    def samples(x, knots):
        return np.interp(knots,t,x)
    def avg(x, knots):
        return np.trapezoid(x,knots)/(knots[-1]-knots[0])
    for j,joint in enumerate(HAND):
        q = hand[:,j]
        pre = samples(q,before) if before is not None else None
        post = samples(q,after) if after is not None else None
        vel = np.diff(post)/np.diff(after) if post is not None else None
        mean = avg(pre,before) if pre is not None else np.nan
        # Trapezoidal means of derived per-knot values.
        err = samples(np.abs(command[:,j]-q),before) if before is not None else None
        desc=[
            ("pre_mean",mean,"개방 전 평균각","rad","trapz(q)/window","pre"),
            ("pre_sd",np.sqrt(avg((pre-mean)**2,before)) if pre is not None else np.nan,
             "개방 전 각도 변동","rad","sqrt(trapz((q-mean)^2)/window)","pre"),
            ("pre_track",avg(err,before) if err is not None else np.nan,"개방 전 추종오차","rad","trapz(abs(action-state))/window","pre"),
            ("at_release",q[r] if r is not None else np.nan,"개방 시 각도","rad","q[r]","at"),
            ("post_rate",np.sum(np.abs(np.diff(post)))/POST if post is not None else np.nan,"개방 후 평균 절대각속력","rad/s",
             "sum(abs(delta q))/window","post"),
            ("post_peak_rate",np.max(np.abs(vel)) if vel is not None else np.nan,"개방 후 최대 절대각속력","rad/s",
             "max(abs(delta q/dt))","post"),
            ("post_net",post[-1]-post[0] if post is not None else np.nan,"개방 후 순 각변위","rad","q[end]-q[start]","post"),
            ("post_retrace",np.sum(np.abs(np.diff(post)))-abs(post[-1]-post[0]) if post is not None else np.nan,
             "개방 후 왕복 각이동량","rad","sum(abs(delta q))-abs(net q)","post")]
        for suffix,value,title,unit,formula,w in desc:
            add(joint+"_"+suffix,value,"fingers",joint+" "+title,unit,formula,
                ("state/action " if suffix=="pre_track" else "state ")+joint,
                {"pre":"[raw release-0.40s, release]","at":"raw release","post":"[raw release, release+0.40s]"}[w])
    at = r is not None and r > 0
    velocity = (xyz[r]-xyz[r-1])/(t[r]-t[r-1]) if at else np.full(3,np.nan)
    for k,value in zip(("x","y","z","norm"),[*velocity,np.linalg.norm(velocity)]):
        add("release_palm_v"+k,value,"release","개방 시 손바닥 병진속도 "+k,"m/s",
            "(xyz[r]-xyz[r-1])/dt; named component or L2 norm","state right arm / torso FK","raw release, backward difference")
    for name,knots in (("pre",before),("post",after)):
        for key,vec,title,unit,formula,source in [
            ("finger_spread",np.abs(hand[:,:4]).std(axis=1),"네 손가락 굽힘 차이","rad","std(abs(four fingers))","state four fingers"),
            ("thumb_gap",np.abs(hand[:,4:]).mean(axis=1)-np.abs(hand[:,:4]).mean(axis=1),
             "엄지 두 채널과 네 손가락 굽힘 차이","rad","mean(abs(thumb))-mean(abs(four))","state six right fingers"),
            ("wrist_speed",norm(dq[:,4:]),"손목 회전관절 속력","rad/s","norm(gradient(3 wrist joints,t))","state right wrist"),
            ("palm_speed",norm(v),"손바닥 병진속력","m/s","norm(gradient(xyz,t))","state right arm / torso FK")]:
            value = avg(samples(vec,knots),knots) if knots is not None else np.nan
            add(name+"_"+key+"_avg",value,"release",("개방 전 " if name=="pre" else "개방 후 ")+title,
                unit,"time-mean of "+formula,source,name+" raw release 0.40s")
    return values, definitions, diag


def catalog():
    t = np.arange(100)/10
    return compute(t,np.zeros((100,7)),np.zeros((100,7)),np.zeros((100,6)),np.zeros((100,6)))[1]


def extract(stream):
    f = pd.read_csv(stream, float_precision="round_trip")
    t = f.timestamp.to_numpy()
    cols = [*STATE_ARM,*ACTION_ARM,*STATE_HAND,*ACTION_HAND]
    if (not np.isfinite(f[cols+["timestamp"]]).all().all() or len(t)<4 or np.any(np.diff(t)<=0)
            or not np.array_equal(f.frame_index,np.arange(len(t))) or f.episode_index.nunique()!=1):
        raise ValueError("Invalid timestamps, right-hand signals, frame sequence or episode identity")
    args = [f[names].to_numpy() for names in (STATE_ARM,ACTION_ARM,STATE_HAND,ACTION_HAND)]
    vals, defs, diag = compute(t,*args)
    signature = hashlib.sha256(np.column_stack([t,*args]).astype("<f8").tobytes()).hexdigest()
    return vals, dict(**diag, frames=len(t), csv_episode_index=int(f.episode_index.iloc[0]),
                      trajectory_sha256=signature,dt_min=float(np.diff(t).min()),dt_max=float(np.diff(t).max()))
