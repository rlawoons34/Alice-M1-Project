"""원인 특징: 영상에서 본 실패 원인을 궤적 값으로 옮긴 것 (exp08, 2026-12-12).

영상 관찰(사람, data/annotations/sim_video_observation_filled_jaehun.csv)에서 실패 쪽에 몰린 원인과 그에 대응하는 궤적 값:
  제대로 못 잡음(틈 작음, 운반 중 미끄러짐) → 잡는 동안 손 닫힘 최대값      grasp_hand_closure_max_rad
  손이 멈추지 않고 놓음(하강 중·옆 이동 중)  → 놓기 직전 손바닥 속력          release_palm_speed_mean_m_s
  손가락이 어긋나게 펴짐                    → physics.release_finger_async_s (이미 등록됨, 여기서 다시 만들지 않음)
  엄지가 올라가며 큐브를 돌림(메모)          → 펴는 동안 엄지 굽힘 관절 최대 속도 release_thumb_speed_max_rad_s
공통 전처리(preprocess.py)와 개방 시작 t_o(physics.opening_start)를 그대로 쓴다. 정의는 실험 결과를 보고 바꾸지 않는다.
"""
import numpy as np
import pandas as pd

from features import physics
from features.preprocess import COMMON, preprocess_frame

SPEED_WIN_S = 0.3        # 놓기 직전 속력 평균 구간 [t_o − 0.3 s, t_o] (physics 각속도 창과 같음)
THUMB_POST_S = 0.3       # 엄지 속도 구간 [t_o, t_r + 0.3 s]
THUMB = 5                # hand_q 열: index, middle, pinky, ring, thumb_aux, thumb (episode._HAND_2ND)

FEATURES = {
    "grasp_hand_closure_max_rad": (None, "pre", "rad", "max closure(t), t ∈ [t_g, t_r]; closure = 손가락 6개 |각| 평균",
                                    "잡는 동안 손이 가장 많이 닫힌 정도. 큐브를 손가락 사이에 못 끼우면 더 닫힌다는 가설"),
    "release_palm_speed_mean_m_s": (None, "pre", "m/s", "mean ‖v_palm(t)‖, t ∈ [t_o − 0.3 s, t_o]",
                             "손을 펴기 직전 0.3초 동안 손바닥 속력 평균. 멈추지 않고(내려가며·옆으로 가며) 놓았는지"),
    "release_thumb_speed_max_rad_s": (None, "during", "rad/s", "max |d thumb/dt|, t ∈ [t_o, t_r + 0.3 s]",
                                     "손을 펴는 동안 엄지 굽힘 관절이 가장 빨리 움직인 속도"),
}
NAMES = list(FEATURES)


def compute(k):
    vals = {n: np.nan for n in NAMES}
    if not k.get("ok"):
        return vals, k.get("reason", "전처리 실패")
    t, g, r = k["t"], k["g"], k["r"]
    o, top, _ = physics.opening_start(k)
    win = (t >= t[o] - SPEED_WIN_S) & (t <= t[o])
    speed = float(np.linalg.norm(k["v"][win], axis=1).mean())
    th = (t >= t[o]) & (t <= t[r] + THUMB_POST_S)
    thumb = k["hand_q"][:, THUMB]
    dthumb = np.gradient(thumb, t)
    vals.update(grasp_hand_closure_max_rad=top, release_palm_speed_mean_m_s=speed,
                release_thumb_speed_max_rad_s=float(np.max(np.abs(dthumb[th]))) if th.sum() >= 2 else np.nan)
    return vals, ""


def compute_frame(df, settings=COMMON):
    return compute(preprocess_frame(df, settings))


def compute_file(path, settings=COMMON):
    try:
        df = pd.read_csv(path)
    except Exception as e:  # 깨진 CSV
        return {n: np.nan for n in NAMES}, f"읽기 실패: {type(e).__name__}: {e}"[:200]
    return compute_frame(df, settings)
