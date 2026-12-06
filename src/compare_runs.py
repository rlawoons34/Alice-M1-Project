"""두 run 폴더의 결과 CSV가 같은지 대조한다(러너를 고친 뒤 이전 실험이 그대로 재현되는지 확인용).
사용(저장소 루트에서):  python src/compare_runs.py <이전 run 폴더> <새 run 폴더> [--tol 1e-9]
두 폴더에 모두 있는 CSV마다: 행·열 일치 여부, 수치 열 최대 절대차, 값이 다른 문자열 열을 출력한다.
종료 코드 0 = 모두 허용 오차 안, 1 = 차이 있음."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_FILES = ["summary.csv", "repeated_cv_auc_differences.csv", "failure_type_results.csv", "outer_splits.csv",
                 "features/all_features.csv", "features/feature_diagnostics.csv", "features/reference_checks.csv"]
PER_MODEL = ["outer_test_assignments.csv", "outer_metrics.csv", "repeat_pooled_metrics.csv",
             "episode_test_error_rate.csv", "failure_type_results.csv", "half_split_metrics.csv",
             "chosen_hyperparameters_by_outer_fold.csv"]


def compare_csv(a, b, tol):
    x, y = pd.read_csv(a, encoding="utf-8-sig"), pd.read_csv(b, encoding="utf-8-sig")
    row = dict(file=None, rows=f"{len(x)}/{len(y)}", same_columns=list(x.columns) == list(y.columns),
               max_abs_diff=np.nan, differing_text_columns="", ok=False)
    if x.shape != y.shape or not row["same_columns"]:
        row["differing_text_columns"] = f"열 차이: {sorted(set(x.columns) ^ set(y.columns))}"
        return row
    diffs, texts = [], []
    for c in x.columns:
        xc = x[c].astype(float) if x[c].dtype == bool else x[c]
        yc = y[c].astype(float) if y[c].dtype == bool else y[c]
        xn, yn = pd.to_numeric(xc, errors="coerce").astype(float), pd.to_numeric(yc, errors="coerce").astype(float)
        if xn.notna().equals(x[c].notna()) and yn.notna().equals(y[c].notna()) and x[c].notna().any():
            both_nan = xn.isna() & yn.isna()
            d = (xn - yn).abs()[~both_nan]
            diffs.append(float(d.max()) if len(d) and d.notna().all() else np.inf if len(d) else 0.0)
        elif not x[c].fillna("<NA>").astype(str).equals(y[c].fillna("<NA>").astype(str)):
            texts.append(c)
    row["max_abs_diff"] = max(diffs) if diffs else 0.0
    row["differing_text_columns"] = ", ".join(texts)
    row["ok"] = row["max_abs_diff"] <= tol and not texts
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--tol", type=float, default=1e-9)
    a = ap.parse_args()
    old, new = Path(a.old), Path(a.new)
    files = list(DEFAULT_FILES)
    for d in sorted(p for p in old.iterdir() if p.is_dir() and p.name not in ("features", "figures")):
        files += [f"{d.name}/{f}" for f in PER_MODEL]
    rows, missing = [], []
    for f in files:
        pa, pb = old / f, new / f
        if not pa.exists() and not pb.exists():
            continue
        if not (pa.exists() and pb.exists()):
            missing.append(f"{f}: {'새 폴더' if pa.exists() else '이전 폴더'}에 없음")
            continue
        r = compare_csv(pa, pb, a.tol)
        r["file"] = f
        rows.append(r)
    df = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(df.to_string(index=False))
    for m in missing:
        print("[없음]", m)
    ok = bool(len(df)) and df.ok.all() and not missing
    print(f"\n대조 {len(df)}개 파일, 허용 오차 {a.tol:g}: {'모두 같음' if ok else '차이 있음'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
