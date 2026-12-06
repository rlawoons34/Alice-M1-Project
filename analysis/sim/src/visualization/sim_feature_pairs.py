"""Plot the exp04 Sim features in the Real Strict5 pair order, using physical units."""
import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


AXES = ["접근 중 팔 추종오차 표준편차", "잡기·들기 중 네 손가락 굽힘 차이",
        "들기 중 손 닫힘 기울기", "운반 중 손바닥 평균 Y속도", "열림 직후 손바닥 최대 각속도"]
# Colors and markers follow the team's Real Strict5 pairwise report.
STYLES = [(0, "실패", "#c44938", "X"), (1, "성공", "#1976b8", "o")]
VIEWS = [("blind", "라벨 가림", "다섯 특징을 모두 측정한 38개"),
         ("labels", "실제 성공·실패", "다섯 특징을 모두 측정한 38개"),
         ("available", "실제 성공·실패", "두 축을 모두 측정한 에피소드 전체")]


def draw(ax, points, x, y, blind):
    groups = [(points, "#4f6372", "o", None)] if blind else [
        (points[points.label == k], color, marker, f"{name} {int(points.label.eq(k).sum())}")
        for k, name, color, marker in STYLES]
    for g, color, marker, label in groups:
        artist = ax.scatter(g[x], g[y], marker=marker, color=color, s=35, alpha=.8, zorder=3, label=label)
        np.testing.assert_array_equal(artist.get_offsets(), g[[x, y]].to_numpy())
    if not blind:
        ax.legend(loc="best", fontsize=9, framealpha=.9)
    ax.set_axisbelow(True)
    ax.grid(alpha=.20)


def run(batch):
    record = json.loads(next(batch.glob("*__run.json")).read_text(encoding="utf-8"))
    cfg = record["experiment"]
    features = cfg["feature_groups"]["sim-right-time5"]
    inp = batch / "episode_features.csv"
    digest = sha256(inp.read_bytes()).hexdigest()
    if record["status"] != "completed" or digest != record["files"][inp.name]:
        raise ValueError("The Sim feature table differs from the completed exp04 record.")
    df = pd.read_csv(inp, float_precision="round_trip")
    labels = [f"{s} ({cfg['feature_definitions'][k]['unit']})" for s,k in zip(AXES, features, strict=True)]
    pairs = list(combinations(range(len(features)), 2))
    complete = df[features].notna().all(axis=1)
    if not (len(df) == df.episode_id.nunique() == 43 and complete.sum() == 38
            and complete.equals(df.status.eq("판정")) and df.label.value_counts().to_dict() == {0:26, 1:17}):
        raise ValueError("Unexpected Sim cohort.")
    # Identical physical tick scales across views, even when a pair recovers extra episodes.
    bounds = {}
    for k in features:
        lo, hi = df[k].min(), df[k].max()
        margin = (hi - lo) * .10 or .01
        bounds[k] = (lo - margin, hi + margin)
    stamp = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S_%f")
    dest = batch / "scatter" / stamp
    dest.mkdir(parents=True, exist_ok=False)
    df[["episode_id","episode_index","label","status",*features]].to_csv(
        dest / "scatter_points.csv", index=False, encoding="utf-8-sig")
    plt.rcParams.update({"font.family":"Malgun Gothic", "axes.unicode_minus":False, "pdf.fonttype":42})
    catalog = []
    with PdfPages(dest / "sim_feature_pairs.pdf", metadata={"Title":"Sim 오른팔·오른손 특징 분포"}) as pdf:
        for section, (view, title, sample) in enumerate(VIEWS):
            cohort = df if view == "available" else df[complete]
            for page, chunk in enumerate([pairs[:6], pairs[6:]], 1):
                fig, axes = plt.subplots(len(chunk)//2, 2, figsize=(12.4, 4.5 * (len(chunk)//2)),
                                         layout="constrained")
                fig.suptitle(f"Sim 오른팔·오른손 특징 분포  |  {title}\n{sample}  ·  {page}/2",
                             fontsize=16)
                for panel, ((i, j), ax) in enumerate(zip(chunk, axes.flat), 1):
                    x, y = features[i], features[j]
                    points = cohort.dropna(subset=[x, y])
                    number = (page - 1)*6 + panel
                    draw(ax, points, x, y, view == "blind")
                    ax.set(xlim=bounds[x], ylim=bounds[y], xlabel=labels[i], ylabel=labels[j],
                           title=f"특징 쌍 {number}   ·   {len(points)}개")
                    catalog.append(dict(view=view, pdf_page=section*2+page, panel=panel, pair=number,
                        x_feature=x, y_feature=y, n=len(points), fail=int(points.label.eq(0).sum()),
                        success=int(points.label.eq(1).sum()), episode_ids=" ".join(points.episode_id)))
                fig.supxlabel("점 하나는 에피소드 하나를 나타냅니다. 축은 Sim에서 측정한 물리량의 원단위입니다.",
                              fontsize=10)
                pdf.savefig(fig)
                if view == "labels":
                    fig.savefig(dest / f"sim_labels_page_{page}.png", dpi=135)
                plt.close(fig)
    pd.DataFrame(catalog).to_csv(dest / "pair_index.csv", index=False, encoding="utf-8-sig")
    source = dict(input_csv="../../episode_features.csv", input_sha256=digest,
                  source_run=record["run_id"], feature_order=features, axes=dict(zip(features,labels)),
                  split="exp04 Sim 43 episodes", model=None, complete=38, labels={"fail":0,"success":1},
                  page_views={v:[2*i+1,2*i+2] for i,(v,_,_) in enumerate(VIEWS)},
                  display="raw units, no imputation, resampling, projection or jitter; same axes in all views",
                  pdf="sim_feature_pairs.pdf", pair_index="pair_index.csv", points="scatter_points.csv")
    (dest / "source.json").write_text(json.dumps(source, indent=2, ensure_ascii=False), encoding="utf-8")
    print(dest.resolve())
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    run(parser.parse_args().batch)
