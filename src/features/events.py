"""이벤트 검출(12월02일 이전/segment.py와 같은 규칙).
왼손 손가락 4개 평균각을 median5로 평활하고 최댓값 대비 비율로 나눈다.
  grasp_done = 처음 hi(90%) 이상이 되는 프레임
  t_r        = hi 이상인 마지막 프레임(손 열림 시작)
쥔 구간이 정확히 1개가 아니거나 잡기가 없으면 found=False와 사유를 돌려준다."""
import numpy as np
import pandas as pd

from features.episode import FINGER_SL


def finger_mean(block):
    g = block[:, FINGER_SL].mean(axis=1)
    return pd.Series(g).rolling(5, center=True, min_periods=1).median().to_numpy()


def find_events(block, hi=0.9, min_peak=0.5):
    res = dict(grasp_done=np.nan, t_r=np.nan, found=False, reason="")
    g = finger_mean(block)
    peak = float(g.max())
    if peak < min_peak:
        res["reason"] = f"손가락 최댓값 {peak:.3f} < {min_peak} (잡기 없음)"
        return res
    high = g >= hi * peak
    d = np.diff(np.r_[0, high.astype(int), 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    if len(starts) != 1:
        res["reason"] = f"쥔 구간 {len(starts)}개 (1개 필요)"
        return res
    gd, tr = int(starts[0]), int(ends[0])
    if gd >= tr:
        res["reason"] = "grasp_done >= t_r"
        return res
    res.update(grasp_done=gd, t_r=tr, found=True)
    return res
