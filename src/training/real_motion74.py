"""Fit the Real motion references offline. No classifier is fitted or loaded."""
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
SPEC = next((ROOT / "experiments").glob("exp74__*.json"))
CFG = json.loads(SPEC.read_text(encoding="utf-8"))
DEMO = (ROOT / CFG["demo"]).resolve()
OVERLAY = ROOT / "submission/real/overlay"
sys.path[:0] = [str(OVERLAY / "src"), str(DEMO / "src")]
from inference.config import load_config
from inference.input import load_frame
from inference.validation import validate_frame
from real_motion.scoring import LABELS, VERSION, assign, load_basis, load_reference, score
from real_motion.signals import CLUSTER_KEYS, QUALITY_KEYS, cluster_features, quality_features, read_motion
from working_hand import select_working_hand


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def development() -> pd.DataFrame:
    d = CFG["data"]
    files = [pd.read_csv(ROOT / d[name]) for name in ("dev", "excluded")]
    dev, holdout = files
    ids = pd.concat(files).episode_id
    if list(map(len, files)) != d["expected"] or ids.duplicated().any() or ids.map(lambda x: Path(x).name).duplicated().any():
        raise ValueError("개발·보류 분할 크기 또는 중복 오류")
    config = load_config()
    if sha(config.artifact_paths["Real"]) != CFG["classifier_sha256"]:
        raise ValueError("제출용 분류기 버전이 달라졌습니다.")
    records = []
    for row in dev.itertuples():
        path = ROOT / d["root"] / row.episode_id
        frame = load_frame(path, config)
        raw, duration = validate_frame(frame, config)
        if not 25 <= (len(frame) - 1) / duration <= 35:
            raise ValueError(f"Real 기록 주파수 오류 {row.episode_id}")
        hand = select_working_hand(raw).hand
        m = read_motion(frame, hand, config.timestamp_column, config.timestamp_scale_to_seconds)
        records.append(dict(episode_id=row.episode_id, label=int(row.label), hand=hand, sha256=sha(path),
                            grasp_s=m.time[m.grasp], opening_s=m.time[m.opening],
                            **dict(zip(CLUSTER_KEYS, cluster_features(m))),
                            **dict(zip(QUALITY_KEYS, quality_features(m)))))
    return pd.DataFrame(records)


def fit_groups(x: np.ndarray, out: Path) -> None:
    c = CFG["cluster"]
    s = c["stability"]
    rng = np.random.default_rng(s["seed"])
    subsets = [rng.choice(len(x), s["subsample_count"], replace=False) for _ in range(s["repeats"])]
    summary, resamples = [], []
    for k in c["compare"]:
        def fit(rows: np.ndarray):
            return make_pipeline(StandardScaler(), KMeans(n_clusters=k, n_init=c["n_init"],
                                 random_state=c["seed"], algorithm="lloyd")).fit(rows)
        model = fit(x)
        scaler, km = model.steps[0][1], model.steps[1][1]
        ari = [float(adjusted_rand_score(km.labels_, fit(x[i]).predict(x))) for i in subsets]
        resamples.extend(dict(k=k, repeat=n, ari=a) for n, a in enumerate(ari, 1))
        summary.append(dict(k=k, silhouette=silhouette_score(scaler.transform(x), km.labels_),
                            min_size=int(np.bincount(km.labels_).min()), ari_median=np.median(ari),
                            ari_p10=np.quantile(ari, .1)))
        if k == c["k"]:
            # Freeze semantics, not arbitrary numeric labels from KMeans.
            centers = km.cluster_centers_
            b = int(centers[:, 2].argmax())
            a, slow = sorted(set(range(3)) - {b}, key=lambda i: -centers[i, 1])
            order = [a, b, slow]
            payload = dict(version=VERSION, domain="real", count=len(x), features=list(CLUSTER_KEYS),
                           groups=list(LABELS), mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                           centers=centers[order].tolist())
            dest = out / "artifacts/real/clustering.joblib"
            dest.parent.mkdir(parents=True)
            joblib.dump(payload, dest)
            basis = load_basis(dest)
            assert [assign(r, basis)[0] for r in x] == [list(LABELS)[order.index(i)] for i in km.labels_]
    pd.DataFrame(summary).to_csv(out / "k_comparison.csv", index=False)
    pd.DataFrame(resamples).to_csv(out / "resamples.csv", index=False)


def analyze(out: Path) -> None:
    table = development()
    if tuple(CFG["cluster"]["features"]) != CLUSTER_KEYS or tuple(CFG["quality"]["features"]) != QUALITY_KEYS:
        raise ValueError("실험 설정과 런타임 특징 순서가 다릅니다.")
    x, y = (table[list(keys)].to_numpy(float) for keys in (CLUSTER_KEYS, QUALITY_KEYS))
    with threadpool_limits(limits=1):
        fit_groups(x, out)
    lo, hi = np.quantile(y, [.1, .9], axis=0)
    reference = dict(CFG["quality"], version=VERSION, domain="real", count=len(x),
                     p10=lo.tolist(), p90=hi.tolist())
    save(out / "config/quality.json", reference)
    ref = load_reference(out / "config/quality.json")
    basis = load_basis(out / "artifacts/real/clustering.joblib")
    table["cluster_id"], table["distance"] = zip(*(assign(r, basis) for r in x))
    table["cluster_label"] = table.cluster_id.map(LABELS)
    table["motion_score"] = [score(r, ref, None)[1] for r in y]
    table.to_csv(out / "assignments.csv", index=False, encoding="utf-8-sig")
    profiles = []
    for name, g in table.groupby("cluster_id"):
        profiles.append(dict(group=name, description=LABELS[name], n=len(g), success=int(g.label.sum()),
                             fail=int((g.label == 0).sum()), representative=g.loc[g.distance.idxmin(), "episode_id"],
                             **g[list(CLUSTER_KEYS)].median().to_dict()))
    pd.DataFrame(profiles).to_csv(out / "profiles.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(profiles).to_string(index=False))
    print(pd.read_csv(out / "k_comparison.csv").to_string(index=False))


def main() -> None:
    assert CFG["name"] == SPEC.stem
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT / "output_v2/baseline/custom/4_features/kmeans" / ("dev_" + stamp)
    out.mkdir(parents=True)
    print(out, flush=True)
    path = out / (SPEC.stem + "__run.json")
    sources = [SPEC, Path(__file__), *sorted((OVERLAY / "src/real_motion").glob("*.py")),
               ROOT / CFG["data"]["dev"], ROOT / CFG["data"]["excluded"]]
    info = dict(experiment=CFG, run_id=stamp, status="running", command="python src/training/real_motion74.py",
                source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in sources},
                dependencies={**{m.__name__: m.__version__ for m in (np, pd, scipy, sklearn, joblib)},
                              "python": platform.python_version()})
    save(path, info)
    try:
        analyze(out)
        info["status"] = "completed"
        info["comparison"] = pd.read_csv(out / "k_comparison.csv").to_dict("records")
        info["profiles"] = pd.read_csv(out / "profiles.csv").to_dict("records")
    except Exception as error:
        info.update(status="failed", error=repr(error))
        raise
    finally:
        info["files"] = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p != path)
        save(path, info)


if __name__ == "__main__":
    main()
