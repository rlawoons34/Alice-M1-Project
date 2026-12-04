"""Strict5 특징 48개를 김세민 저장소 기준값과 대조한다.
사용(저장소 루트에서):
  python src/check_strict5_reference.py
  python src/check_strict5_reference.py --rebuild-reference tmp_reference/cfde247   # 기준값 파일 다시 만들기
결과: output_v2/strict5_reference_check/run_<시각>/
  strict5_values.csv(우리 값), reference_comparison.csv(에피소드×특징 우리 값·기준값·절대차),
  summary.csv(특징별 최대 절대차·Spearman·통과), fk_comparison.csv(에피소드별 FK 차이), source.json"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from experiment.paths import DATA_ROOT, PROJECT_ROOT, create_run_dir  # noqa: E402
from features import strict5  # noqa: E402
from features.episode import ARM_SL, load_episode  # noqa: E402
from features.extractor import extract  # noqa: E402
from robot.kinematics import forward_kinematics, load_chain  # noqa: E402
from training.runner import load_splits  # noqa: E402

COMMIT = "cfde2472cf6ed25186b88eff22c2540b08371680"
REPO = "https://github.com/diagolden-k/Alice-M1-pick-place-analysis"
REF_PATH = PROJECT_ROOT / "data" / "reference" / "strict5_semin_cfde247.csv"
SOURCES = {  # 기준 CSV(저장소 경로) → 가져오는 열
    "viz/outputs/episode_phase_features.csv": ["approach_track_err_std", "carry_right_vy_mean"],
    "ml/outputs/novel_physics_features/novel_physics_features.csv": [
        "novel_finger_sync_at_grasplift_mean", "novel_lift_closure_slope", "novel_post_release_omega_max"],
}
TOL = 1e-6


def rebuild_reference(src_dir):
    src_dir = Path(src_dir)
    parts = []
    for rel, cols in SOURCES.items():
        d = pd.read_csv(src_dir / rel)
        d["episode"] = d.episode.astype(int)
        d["label"] = d.label.astype(int)
        parts.append(d[["episode", "label", *cols]].set_index(["episode", "label"]))
    ref = pd.concat(parts, axis=1).reset_index().sort_values("episode")
    ref = ref[["episode", "label", *strict5.FEATURES]]
    REF_PATH.parent.mkdir(parents=True, exist_ok=True)
    ref.to_csv(REF_PATH, index=False, float_format="%.17g")
    print(f"기준값 저장: {REF_PATH.relative_to(PROJECT_ROOT)} ({len(ref)}행)")


# 세민님 viz/alice_arm_fk.py의 LEFT_ARM 상수를 옮겨 적은 독립 FK(우리 left_arm_chain.json과 비교용)
_SEMIN_LEFT = [((0, .24, 0), (0, 0, 0), (0, 1, 0), False), ((0, 0, 0), (0, 0, 0), (1, 0, 0), False),
               ((0, 0, 0), (0, 0, 0), (0, 0, 1), False), ((0, 0, -.26), (0, 0, 0), (0, 1, 0), False),
               ((0, 0, -.255), (0, 0, 0), (0, 0, 1), False), ((0, 0, 0), (0, 0, 0), (0, 1, 0), False),
               ((0, 0, 0), (0, 0, 0), (1, 0, 0), False), ((0, 0, -.077), (0, 3.1416, 1.5708), (1, 0, 0), True)]


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def _axis_angle(ax, a):
    x, y, z = np.asarray(ax, float) / np.linalg.norm(ax)
    c, s = np.cos(a), np.sin(a)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def semin_fk(q):
    T, it = np.eye(4), iter(q)
    for xyz, rpy, ax, fixed in _SEMIN_LEFT:
        o = np.eye(4)
        o[:3, :3], o[:3, 3] = _rpy(*rpy), xyz
        j = np.eye(4)
        j[:3, :3] = _axis_angle(ax, 0.0 if fixed else next(it))
        T = T @ o @ j
    return T[:3, 3], T[:3, :3]


def fk_comparison(manifest, chain):
    rows = []
    for _, m in manifest.iterrows():
        ep = load_episode(DATA_ROOT / m["episode_id"], m["label"])
        if not ep["ok"] or ep["state"] is None:
            rows.append(dict(ep_no=ep["ep_no"], pos_max_abs_diff=np.nan, rot_max_abs_diff=np.nan))
            continue
        q = ep["state"][:, ARM_SL]
        pos, R = forward_kinematics(chain, q)
        sp = [semin_fk(x) for x in q]
        rows.append(dict(ep_no=ep["ep_no"], pos_max_abs_diff=float(np.abs(pos - np.array([a for a, _ in sp])).max()),
                         rot_max_abs_diff=float(np.abs(R - np.array([b for _, b in sp])).max())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Strict5 특징을 김세민 기준값과 대조")
    ap.add_argument("--rebuild-reference", metavar="DIR", help="세민님 파일을 받아 둔 폴더(예: tmp_reference/cfde247)")
    a = ap.parse_args()
    if a.rebuild_reference:
        rebuild_reference(PROJECT_ROOT / a.rebuild_reference)
    if not REF_PATH.exists():
        raise FileNotFoundError(f"기준값 파일이 없습니다: {REF_PATH}. --rebuild-reference로 만드세요.")

    started = datetime.now().astimezone()
    out = create_run_dir("strict5_reference_check", started)
    names = list(strict5.FEATURES)
    dev, test, _ = load_splits({"dir": "data/splits", "n_folds": 5})
    manifest = pd.concat([dev, test], ignore_index=True)
    chain = load_chain()
    ours = extract(manifest, names, {"source": "state"}).sort_values("ep_no")
    ours.to_csv(out / "strict5_values.csv", index=False, encoding="utf-8-sig")
    ref = pd.read_csv(REF_PATH)
    m = ours.merge(ref, left_on="ep_no", right_on="episode", suffixes=("", "_ref"), how="outer")

    comp, summ = [], []
    for n in names:
        d = m[["ep_no", "label", "label_ref", "status", n, f"{n}_ref"]].rename(columns={n: "ours", f"{n}_ref": "reference"})
        d.insert(0, "feature", n)
        d["abs_diff"] = (d.ours - d.reference).abs()
        comp.append(d)
        ok = d.dropna(subset=["ours", "reference"])
        rho = spearmanr(ok.ours, ok.reference).statistic if len(ok) > 2 else np.nan
        mx = float(ok.abs_diff.max()) if len(ok) else np.nan
        summ.append(dict(feature=n, tag=strict5.FEATURES[n][1], unit=strict5.FEATURES[n][2], n_compared=len(ok),
                         n_skipped=int((d.status != "ok").sum()), max_abs_diff=mx, spearman=float(rho),
                         pass_tol_1e_6=bool(len(ok) == len(ref) and mx <= TOL)))
    comp = pd.concat(comp, ignore_index=True)
    comp.to_csv(out / "reference_comparison.csv", index=False, encoding="utf-8-sig")
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    fk = fk_comparison(manifest, chain)
    fk.to_csv(out / "fk_comparison.csv", index=False, encoding="utf-8-sig")
    label_mismatch = int((m.label.astype(float) != m.label_ref.astype(float)).sum())
    src = dict(reference_repo=REPO, reference_commit=COMMIT,
               reference_files=list(SOURCES), reference_extract=str(REF_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
               data_root=str(DATA_ROOT.relative_to(PROJECT_ROOT)).replace("\\", "/"), tolerance=TOL,
               n_episodes=int(len(ours)), n_skipped=int((ours.status != "ok").sum()),
               skipped=ours.loc[ours.status != "ok", ["ep_no", "status_reason"]].to_dict("records"),
               label_mismatch_with_reference=label_mismatch,
               fk_max_abs_diff=dict(position_m=float(fk.pos_max_abs_diff.max()), rotation=float(fk.rot_max_abs_diff.max())),
               started=started.isoformat())
    (out / "source.json").write_text(json.dumps(src, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(summ.to_string(index=False))
    print(f"FK 최대 차이: 위치 {src['fk_max_abs_diff']['position_m']:.2e} m, 회전 {src['fk_max_abs_diff']['rotation']:.2e}")
    print(f"skipped {src['n_skipped']}개, 라벨 불일치 {label_mismatch}개\n결과 폴더: {out}")
    return 0 if summ.pass_tol_1e_6.all() and label_mismatch == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
