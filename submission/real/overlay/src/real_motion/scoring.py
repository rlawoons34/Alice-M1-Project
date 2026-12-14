"""Read frozen development references and apply the Real scoring rules."""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import joblib
import numpy as np

from .signals import CLUSTER_KEYS, QUALITY_KEYS, Vector

VERSION = "real-state-74-v1"
LABELS = {"A": "고속 이동·급개방형", "B": "지연 개방형", "C": "저속 이동·완만한 개방형"}


@dataclass(frozen=True)
class Basis:
    mean: Vector
    scale: Vector
    centers: Vector


@dataclass(frozen=True)
class Reference:
    p10: Vector
    p90: Vector
    weights: Vector
    outcome_points: float


def _array(x: object, shape: tuple[int, ...]) -> Vector:
    values = np.asarray(x, dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"특징 또는 기준값의 형태와 유한성을 확인하세요. 기대 형태 {shape}")
    return values


@lru_cache(maxsize=4)
def load_basis(path: Path) -> Basis:
    # Use only the team's trusted local deployment artifact.
    data = joblib.load(path)
    if (data["version"] != VERSION or data["domain"] != "real"
            or tuple(data["features"]) != CLUSTER_KEYS or tuple(data["groups"]) != tuple(LABELS)):
        raise ValueError("Real 군집 데이터의 버전 또는 특징 순서가 다릅니다.")
    scale = _array(data["scale"], (4,))
    centers = _array(data["centers"], (3, 4))
    if np.any(scale <= 0) or len(np.unique(centers, axis=0)) != 3:
        raise ValueError("군집 표준편차 또는 중심값 오류")
    return Basis(_array(data["mean"], (4,)), scale, centers)


@lru_cache(maxsize=4)
def load_reference(path: Path) -> Reference:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["version"] != VERSION or data["domain"] != "real"
            or tuple(data["features"]) != QUALITY_KEYS
            or data["higher_is_better"] != [True, False, False, False]):
        raise ValueError("Real 품질 기준의 버전, 방향 또는 특징 순서가 다릅니다.")
    lo, hi = _array(data["p10"], (4,)), _array(data["p90"], (4,))
    weights = _array(data["weights"], (4,))
    outcome = float(data["outcome_points"])
    if (np.any(hi <= lo) or np.any(weights < 0) or abs(weights.sum() - 1) > 1e-9
            or not 0 < outcome < 100):
        raise ValueError("품질 점수 기준 또는 배점 오류")
    return Reference(lo, hi, weights, outcome)


def assign(x: Vector, basis: Basis) -> tuple[str, float]:
    z = (_array(x, (4,)) - basis.mean) / basis.scale
    distance = np.linalg.norm(basis.centers - z, axis=1)
    if not np.isfinite(distance).all():
        raise ValueError("유효한 군집 거리가 없습니다.")
    k = int(np.argmin(distance))
    return tuple(LABELS)[k], float(distance[k])


def score(x: Vector, ref: Reference, prediction: int | None) -> tuple[Vector, float, float | None]:
    u = np.clip((_array(x, (4,)) - ref.p10) / (ref.p90 - ref.p10), 0., 1.)
    u[1:] = 1. - u[1:]
    motion = float(np.clip(100 * (ref.weights @ u), 0., 100.))
    if prediction is None:
        return 100 * u, motion, None
    if prediction not in (0, 1):
        raise ValueError("성공·실패 예측값이 올바르지 않습니다.")
    final = ref.outcome_points * prediction + (100 - ref.outcome_points) * motion / 100
    return 100 * u, motion, float(final)
