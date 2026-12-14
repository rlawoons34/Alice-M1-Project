"""Attach independent Real measurements without changing any classification field."""
from typing import TYPE_CHECKING

import pandas as pd

from .scoring import LABELS, assign, load_basis, load_reference, score
from .signals import Hand, cluster_features, quality_features, read_motion

if TYPE_CHECKING:
    from inference.config import DemoConfig
    from inference.result import Result


def evaluate_real(frame: pd.DataFrame, hand: Hand, config: "DemoConfig", result: "Result") -> None:
    if result.domain != "Real":
        return
    try:
        m = read_motion(frame, hand, config.timestamp_column, config.timestamp_scale_to_seconds)
        result.grasp_s = float(m.time[m.grasp])
        result.opening_s = float(m.time[m.opening])
    except Exception as exc:
        result.cluster_status = result.quality_status = "error"
        result.cluster_error = result.quality_error = str(exc)
        return
    try:
        x = cluster_features(m)
        if config.real_cluster_path is None:
            raise ValueError("Real 군집 파일 경로 누락")
        group, distance = assign(x, load_basis(config.real_cluster_path))
        result.cluster_id, result.cluster_label = group, LABELS[group]
        result.cluster_distance = distance
        (result.path_length_rad, result.pre_speed_rad_s, result.open_duration_s,
         result.open_peak_speed_rad_s) = map(float, x)
        result.cluster_status = "ok"
    except Exception as exc:
        result.cluster_status, result.cluster_error = "error", str(exc)
    try:
        if config.real_quality_path is None:
            raise ValueError("Real 품질 기준 파일 경로 누락")
        ref = load_reference(config.real_quality_path)
        raw = quality_features(m)
        pred = result.prediction if result.classification_status == "ok" else None
        parts, motion, total = score(raw, ref, pred)
        (result.smoothness_sparc, result.relative_height_cm, result.horizontal_speed_cm_s,
         result.angular_speed_deg_s) = map(float, raw)
        (result.smoothness_score, result.height_score, result.horizontal_score,
         result.rotation_score) = map(float, parts)
        result.motion_score, result.quality_score = motion, total
        result.quality_status = "ok" if total is not None else "motion_only"
        if total is None:
            result.quality_error = "분류 결과가 없어 과정 점수만 계산했습니다."
    except Exception as exc:
        result.quality_status, result.quality_error = "error", str(exc)
