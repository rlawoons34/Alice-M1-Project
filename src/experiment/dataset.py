"""실험 JSON의 dataset 항목 → 데이터 위치·에피소드 목록·작업 팔.
dataset 항목이 없으면 기존 동작: 1차 real 데이터(DATA_ROOT), data/splits(development+test) 목록, 왼팔.
  "dataset": {"domain": "sim", "data_root": "../26_2_machinelearning_2nd_data/data",
              "manifest": "data/manifests/sim_2nd.csv", "arm": "auto"}
경로는 저장소 루트 기준 상대 경로. manifest 열: episode_id(data_root 기준 상대 경로), path, label(0=실패, 1=성공), ep_no."""
from pathlib import Path

import pandas as pd

from experiment.paths import DATA_ROOT, PROJECT_ROOT

DOMAINS = ("real", "sim")
ARM_SETTINGS = ("auto", "left", "right")
MANIFEST_COLUMNS = ("episode_id", "label")


def resolve(cfg):
    ds = cfg.get("dataset")
    if not ds:
        return dict(domain="real", data_root=DATA_ROOT, manifest=None, arm="left", configured=False)
    return dict(domain=ds["domain"], data_root=(PROJECT_ROOT / ds["data_root"]).resolve(),
                manifest=PROJECT_ROOT / ds["manifest"], arm=ds.get("arm", "auto"), configured=True)


def validate(ds):
    """settings.load_experiment에서 부른다. 문제가 있으면 실행 전에 멈춘다."""
    if not isinstance(ds, dict):
        raise ValueError("dataset은 객체여야 합니다.")
    unknown = [k for k in ds if k not in ("domain", "data_root", "manifest", "arm", "note")]
    missing = [k for k in ("domain", "data_root", "manifest") if k not in ds]
    if unknown or missing:
        raise ValueError(f"dataset 설정 오류 - 빠진 키: {missing}, 알 수 없는 키: {unknown}")
    if ds["domain"] not in DOMAINS:
        raise ValueError(f"dataset.domain은 {DOMAINS} 중 하나: {ds['domain']}")
    if ds.get("arm", "auto") not in ARM_SETTINGS:
        raise ValueError(f"dataset.arm은 {ARM_SETTINGS} 중 하나: {ds.get('arm')}")
    root = (PROJECT_ROOT / ds["data_root"]).resolve()
    if not root.exists():
        raise FileNotFoundError(f"dataset.data_root가 없습니다: {root}")
    man = PROJECT_ROOT / ds["manifest"]
    if not man.exists():
        raise FileNotFoundError(f"dataset.manifest가 없습니다: {man}")
    cols = pd.read_csv(man, nrows=0).columns
    miss = [c for c in MANIFEST_COLUMNS if c not in cols]
    if miss:
        raise ValueError(f"manifest에 필요한 열이 없습니다: {miss}")


def load_manifest(cfg, split_dir="data/splits"):
    """평가할 에피소드 목록. dataset이 있으면 그 manifest, 없으면 data/splits의 development+test(기존 동작)."""
    d = resolve(cfg)
    if d["manifest"] is not None:
        return pd.read_csv(d["manifest"])
    from training.runner import load_splits
    dev_m, test_m, _ = load_splits({"dir": split_dir, "n_folds": 5})
    return pd.concat([dev_m, test_m], ignore_index=True)


def describe(cfg):
    """실행 기록용 요약(경로는 저장소 루트 기준 상대)."""
    d = resolve(cfg)
    rel = lambda p: None if p is None else str(Path(p).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
    return dict(domain=d["domain"], data_root=rel(d["data_root"]),
                manifest=None if d["manifest"] is None else str(Path(d["manifest"]).relative_to(PROJECT_ROOT)).replace("\\", "/"),
                arm_setting=d["arm"], configured_in_json=d["configured"])
