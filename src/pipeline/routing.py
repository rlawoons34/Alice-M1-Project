"""입력 CSV 하나의 환경(real/sim)과 작업 손 판별. 라벨·파일 위치를 보지 않고 CSV 내용만 쓴다.
환경: timestamp 간격 중앙값 < 0.07 s → real(약 30 Hz), 아니면 sim(약 9.3 Hz). 12/11 교수 답변: 주기는 테스트에서도 유지.
작업 손: 손가락 4개(index·middle·ring·pinky) 실측 각도의 시간축 표준편차(ddof=0) 평균이 큰 손.
  제공 데이터 91개 + 좌우 반전 91개에서 182/182 (output_v2/mirror_hand_swap_check)."""
import numpy as np
import pandas as pd

from features.episode import detect_format

DOMAIN_DT_S = 0.07
FINGERS = ("index", "middle", "ring", "pinky")


def finger_cols(fmt, hand):
    if fmt == "1st":
        s = "l" if hand == "left" else "r"
        return [f"state.{s}_hand_{f}" for f in FINGERS]
    return [f"observation.state.{hand}_{f}" for f in FINGERS]


def detect(df):
    """반환 dict: format, dt_median, domain(real|sim|None), hand(left|right|None), finger_std_left/right, reason."""
    fmt = detect_format(df.columns)
    out = dict(format=fmt, dt_median=np.nan, domain=None, hand=None, finger_std_left=np.nan,
               finger_std_right=np.nan, reason="")
    if "timestamp" in df.columns:
        t = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(float)
        dt = np.diff(t)
        dt = dt[np.isfinite(dt) & (dt > 0)]
        if len(dt):
            out["dt_median"] = float(np.median(dt))
            out["domain"] = "real" if out["dt_median"] < DOMAIN_DT_S else "sim"
    if out["domain"] is None:
        out["reason"] = "timestamp로 기록 간격을 알 수 없음"
    for h in ("left", "right"):
        cols = finger_cols(fmt, h)
        if all(c in df.columns for c in cols):
            x = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            out[f"finger_std_{h}"] = float(np.nanmean(np.nanstd(x, axis=0, ddof=0)))
    l, r = out["finger_std_left"], out["finger_std_right"]
    if np.isfinite(l) or np.isfinite(r):
        out["hand"] = "right" if (np.nan_to_num(r, nan=-1) > np.nan_to_num(l, nan=-1)) else "left"
    else:
        out["reason"] = (out["reason"] + "; " if out["reason"] else "") + "손가락 열 없음"
    return out
