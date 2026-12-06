"""실험 설정 JSON 읽기·검증. 알 수 없는 키나 빠진 항목은 실행 전에 오류로 멈춘다."""
import json
from pathlib import Path

from experiment.paths import PROJECT_ROOT

REQUIRED = ("experiment_name", "description", "preregistration", "feature_names",
            "feature_config", "split", "models", "baselines")
OPTIONAL = ("created", "author", "notes", "visualization", "reference_checks", "annotations", "cv", "dataset")
# dataset(선택): 데이터 위치·에피소드 목록·작업 팔. 없으면 1차 real + data/splits 목록 + 왼팔(experiment/dataset.py)
# split.scheme: fixed_holdout(기본, exp01 방식: 팀 고정 Test 8 + Development 반복CV는 cv 항목 필요)
#               repeated_nested_cv(바깥 층화 k-fold×R로 Test 자리를 돌림, 안쪽 k-fold는 하이퍼파라미터 탐색용)
SCHEMES = {"fixed_holdout": ("dir",), "repeated_nested_cv": ("outer_n_splits", "outer_n_repeats", "inner_n_splits", "seed")}


def load_experiment(path):
    p = Path(path)
    if not p.is_absolute():
        p = (PROJECT_ROOT / p) if (PROJECT_ROOT / p).exists() else p.resolve()
    if not p.exists():
        raise FileNotFoundError(f"실험 설정 파일이 없습니다: {p}")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in cfg]
    unknown = [k for k in cfg if k not in REQUIRED + OPTIONAL]
    if missing or unknown:
        raise ValueError(f"설정 오류 - 빠진 키: {missing}, 알 수 없는 키: {unknown}")
    if cfg["experiment_name"] != p.stem:
        raise ValueError(f"experiment_name({cfg['experiment_name']})은 파일 이름({p.stem})과 같아야 합니다.")
    scheme = cfg["split"].get("scheme", "fixed_holdout")
    if scheme not in SCHEMES:
        raise ValueError(f"split.scheme은 {list(SCHEMES)} 중 하나여야 합니다: {scheme}")
    miss = [k for k in SCHEMES[scheme] if k not in cfg["split"]]
    if miss:
        raise ValueError(f"split.scheme={scheme}에 필요한 항목이 없습니다: {miss}")
    if scheme == "fixed_holdout" and "cv" not in cfg:
        raise ValueError("fixed_holdout 방식에는 cv 항목(n_splits, n_repeats, seed)이 필요합니다.")
    ann = cfg.get("annotations", {}).get("failure_types")
    if ann and not (PROJECT_ROOT / ann).exists():
        raise FileNotFoundError(f"실패 유형 라벨 파일이 없습니다: {ann}")
    scene = cfg.get("annotations", {}).get("scene")
    if scene and not (PROJECT_ROOT / scene).exists():
        raise FileNotFoundError(f"장면 라벨 파일이 없습니다: {scene}")
    if "dataset" in cfg:
        from experiment.dataset import validate
        validate(cfg["dataset"])
    if not cfg["feature_names"]:
        raise ValueError("feature_names가 비어 있습니다.")
    if len(cfg["feature_names"]) > 5:
        raise ValueError("규칙: 최종 모델 특징은 5개 이하입니다.")
    keys = [m["key"] for m in cfg["models"]]
    if len(keys) != len(set(keys)):
        raise ValueError(f"models.key가 중복됩니다: {keys}")
    for m in cfg["models"]:                 # 선택: 모델별 특징 목록(없으면 최상위 feature_names)
        if "feature_names" not in m:
            continue
        fn = m["feature_names"]
        if not isinstance(fn, list) or not fn:
            raise ValueError(f"models[{m['key']}].feature_names는 비어 있지 않은 목록이어야 합니다.")
        if len(fn) > 5:
            raise ValueError(f"models[{m['key']}].feature_names: 규칙상 특징은 5개 이하입니다.")
        if len(fn) != len(set(fn)):
            raise ValueError(f"models[{m['key']}].feature_names에 중복이 있습니다: {fn}")
        extra = [f for f in fn if f not in cfg["feature_names"]]
        if extra:   # 추출·제외 판정을 최상위 목록 하나로 해서 모든 모델이 같은 에피소드·분할을 쓰게 한다
            raise ValueError(f"models[{m['key']}].feature_names는 최상위 feature_names의 부분집합이어야 합니다: {extra}")
    return cfg, p
