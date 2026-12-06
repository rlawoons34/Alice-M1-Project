"""에피소드 CSV 로더. state만/action만/깨진 CSV에서도 죽지 않고 사유를 남긴다.
에피소드 번호(ep_no)는 파일명에서 읽어 진단에만 쓴다(모델 입력 금지).
(12월02일 이전/load.py를 옮겨 온 것. 1차 형식·왼팔 경로의 동작은 그대로)

두 형식을 읽는다(열 이름으로 자동 판별):
  1차(real, 30 Hz)  : state.l_sh_p … state.l_hand_index … state.l_hand_thumb_p, action.* 같은 이름
  2차(sim, 약 9.3 Hz): observation.state.r_sh_p … observation.state.right_index …, action.*, 식별자 열은 맨 뒤
블록(13열)의 내부 순서는 형식·팔과 무관하게 같다: 팔 7관절, index, middle, pinky, ring, thumb_y, thumb_p.
2차 형식의 엄지 대응은 **가정**이다(값 범위만 보고 정함): thumb_aux → thumb_y, thumb → thumb_p.
  real thumb_y는 0~1.571에서 포화, sim thumb_aux는 0.34~1.30에서 포화(2026-12-03 확인).
  Strict5에서 엄지는 손 닫힘(6관절 |각도| 평균)에만 들어가고 평균은 순서와 무관하므로, 두 엄지를 서로 바꿔 대응해도
  특징값은 같다. 다만 두 엄지가 닫힘 평균에 들어간다는 사실 자체는 값에 영향을 준다.
작업 팔(arm): "left" | "right" | "auto". auto = 손 6관절 action의 총 변화량(Σ|차분|)이 큰 쪽
  (action이 없으면 state로 판단). 판단 근거는 ep["arm_evidence"]에 남긴다."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ARM = ["l_sh_p", "l_sh_r", "l_sh_y", "l_el_p", "l_wr_y", "l_wr_p", "l_wr_r"]
FINGERS = ["l_hand_index", "l_hand_middle", "l_hand_pinky", "l_hand_ring"]
THUMB = ["l_hand_thumb_y", "l_hand_thumb_p"]
LEFT = ARM + FINGERS + THUMB          # 블록 열 순서: 0~6 팔, 7~10 손가락 4개, 11~12 엄지
ARM_SL, FINGER_SL = slice(0, 7), slice(7, 11)
MIN_LEN = 30
DEFAULT_FPS = 30.0

_ARM_J = ["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"]
_HAND_1ST = ["hand_index", "hand_middle", "hand_pinky", "hand_ring", "hand_thumb_y", "hand_thumb_p"]
_HAND_2ND = ["index", "middle", "pinky", "ring", "thumb_aux", "thumb"]   # 마지막 두 개: 가정(thumb_aux→thumb_y, thumb→thumb_p)
THUMB_ASSUMPTION = ("2차(sim) 형식의 엄지 대응은 가정: thumb_aux → thumb_y, thumb → thumb_p (값 범위만 보고 정함). "
                    "Strict5 값은 두 엄지의 대응 순서와 무관(손 닫힘 = 6관절 |각도| 평균)")
ARMS = ("left", "right")


def detect_format(columns):
    """'2nd' = observation.state.* 또는 action.left_*/action.right_* 열이 있음, 아니면 '1st'."""
    cols = list(columns)
    if any(c.startswith("observation.state.") or c.startswith(("action.left_", "action.right_")) for c in cols):
        return "2nd"
    return "1st"


def column_names(fmt, arm, prefix):
    """형식·팔·state/action별 13개 열 이름(내부 블록 순서)."""
    s = "l" if arm == "left" else "r"
    if fmt == "1st":
        return [f"{prefix}.{s}_{j}" for j in _ARM_J + _HAND_1ST]
    p = "observation.state." if prefix == "state" else "action."
    return [f"{p}{s}_{j}" for j in _ARM_J] + [f"{p}{arm}_{h}" for h in _HAND_2ND]


def _block(df, cols, prefix):
    if not all(c in df.columns for c in cols):
        return None, f"{prefix} 열 누락"
    b = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(b).all():
        return None, f"{prefix} 비수치/NaN 포함"
    return b, ""


def _hand_variation(df, fmt, arm, prefix):
    cols = column_names(fmt, arm, prefix)[7:]
    if not all(c in df.columns for c in cols):
        return np.nan
    h = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    d = np.abs(np.diff(h, axis=0))
    return float(np.nansum(d)) if np.isfinite(d).any() else np.nan


def choose_arm(df, fmt):
    """auto 판정: 손 6관절 action 총 변화량이 큰 쪽. action으로 판단할 수 없으면 state. 반환 (arm, 근거 dict)."""
    for prefix in ("action", "state"):
        v = {a: _hand_variation(df, fmt, a, prefix) for a in ARMS}
        ok = {a: x for a, x in v.items() if np.isfinite(x)}
        if len(ok) == 2:
            arm = "right" if ok["right"] > ok["left"] else "left"
            return arm, dict(source=prefix, left=ok["left"], right=ok["right"],
                             rule="손 6관절 Σ|차분| 큰 쪽" + (" (같음 → left)" if ok["right"] == ok["left"] else ""))
        if len(ok) == 1:
            a = next(iter(ok))
            return a, dict(source=prefix, **{a: ok[a]}, rule="한쪽 손 열만 있음")
    return "left", dict(source=None, rule="판단 불가 → left")


def timestamps(df):
    """시간 배열[s]. 김세민 build_phase_features와 같은 규칙: timestamp 그대로 쓰고,
    증가하지 않는 곳이 있으면 arange/30. (추가) 열이 없거나 비수치면 arange/30.
    timestamp가 없으면 기록 간격을 알 수 없으므로 30 Hz로 둔다(sim도 같음)."""
    n = len(df)
    fallback = np.arange(n, dtype=float) / DEFAULT_FPS
    if "timestamp" not in df.columns:
        return fallback
    t = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(float)
    if not np.isfinite(t).all() or (n > 1 and np.any(np.diff(t) <= 0)):
        return fallback
    return t


def load_episode(path, label=None, arm="left"):
    """arm = left | right | auto. 기본 left(기존 실험 JSON의 의미 그대로)."""
    path = Path(path)
    m = re.search(r"(\d+)", path.stem)
    ep = dict(file=path.name, ep_no=int(m.group(1)) if m else None, label=label,
              ok=False, reason="", state=None, action=None, fps=DEFAULT_FPS, n=0, t=None,
              format=None, arm=None, arm_setting=arm, arm_evidence=None)
    try:
        df = pd.read_csv(path)
        ep["n"] = len(df)
        fmt = detect_format(df.columns)
        ep["format"] = fmt
        if arm == "auto":
            ep["arm"], ep["arm_evidence"] = choose_arm(df, fmt)
        elif arm in ARMS:
            ep["arm"], ep["arm_evidence"] = arm, dict(rule="설정값")
        else:
            raise ValueError(f"arm은 left|right|auto: {arm}")
        if len(df) < MIN_LEN:
            ep["reason"] = f"행 수 부족({len(df)}<{MIN_LEN})"
            return ep
        notes = []
        for prefix in ("state", "action"):
            b, why = _block(df, column_names(fmt, ep["arm"], prefix), prefix)
            ep[prefix] = b
            if why:
                notes.append(why)
        if ep["state"] is None and ep["action"] is None:
            ep["reason"] = "사용 가능한 state/action 없음: " + "; ".join(notes)
            return ep
        if "timestamp" in df.columns:
            t = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(float)
            dt = np.diff(t)
            if len(dt) and np.isfinite(dt).all() and (dt > 0).all():
                ep["fps"] = float(1.0 / np.median(dt))
        ep["t"] = timestamps(df)
        ep["ok"] = True
        ep["reason"] = "; ".join(notes)
    except Exception as e:  # 깨진 CSV 등
        ep["reason"] = f"읽기 실패: {type(e).__name__}: {e}"[:200]
    return ep


def get_block(ep, prefer="state"):
    """prefer를 우선 쓰고, 없으면 다른 쪽을 쓴다. (블록, 실제 사용한 이름)."""
    order = ("state", "action") if prefer == "state" else ("action", "state")
    for k in order:
        if ep.get(k) is not None:
            return ep[k], k
    return None, None
