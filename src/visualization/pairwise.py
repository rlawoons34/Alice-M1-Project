"""특징 짝별 산점도(특징 3개 이상인 모델). 염승민 저장소 src/visualization/pairwise.py의 형식을 따른다:
원래 특징값 그대로(투영·지터·재학습·결정경계 없음), 한 페이지 6칸, 라벨 그림과 오분류 강조 그림 두 PDF.
오분류 = 반복 중첩 CV에서 그 에피소드가 바깥 Test일 때 반복 10번 중 절반 이상 틀림(episode_test_error_rate.csv의
error_rate >= 0.5, 그림 01과 같은 기준). 예측 라벨 = 10번 예측의 다수결(동률이면 실제와 다른 쪽 = 틀림 쪽).
출력:
  figures/08_pairwise_labels__<모델>.pdf, figures/08_pairwise_oof_errors__<모델>.pdf,
  figures/08_pairwise_oof_errors__<모델>.png(보고서용, 모든 짝 한 장)
  <모델>/scatter/pair_index.csv, scatter_points.csv, source.json"""
import json
import math
from itertools import combinations, islice

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

FAIL_C, SUCC_C, INK = "#c44938", "#1976b8", "#202020"
PAIRS_PER_PAGE = 6


def scatter_points(alln, err, feats):
    """에피소드별 점 표: 특징값 + 실제 라벨 + 다수결 예측 + 틀린 비율."""
    pts = alln[["episode_id", "ep_no", "label", "failure_type", *feats]].merge(
        err[["episode_id", "n_times_in_test", "n_wrong", "error_rate"]], on="episode_id")
    pts["misclassified"] = pts.error_rate >= 0.5
    # 다수결 예측: 실제 라벨이 아닌 쪽 예측이 절반 이상이면 그쪽(= misclassified와 일치)
    pts["pred_majority"] = np.where(pts.misclassified, 1 - pts.label, pts.label).astype(int)
    pts["point_id"] = pts.ep_no.map(lambda x: f"{int(x):02d}")
    return pts.sort_values("ep_no").reset_index(drop=True)


def _lab(v):
    return "S" if int(v) == 1 else "F"


def draw_pair(ax, df, x, y, units, highlight, compact=True):
    size = 28 if compact else 60
    for label, color, marker, name in ((0, FAIL_C, "X", "Failure (0)"), (1, SUCC_C, "o", "Success (1)")):
        p = df[df.label == label]
        ax.scatter(p[x], p[y], c=color, marker=marker, s=size, alpha=.8, label=f"{name}: {len(p)}", zorder=3)
    wrong = df[df.misclassified]
    if highlight and len(wrong):
        ax.scatter(wrong[x], wrong[y], facecolors="none", edgecolors=INK, linewidths=1.1, s=size * 2.7,
                   label=f"wrong in >=50% of repeats: {len(wrong)}", zorder=4)
    for i, r in df.iterrows():
        if highlight and r.misclassified:
            txt, fs, w = f"{r.point_id} {_lab(r.label)}→{_lab(r.pred_majority)}", 5.5, "bold"
        else:
            txt, fs, w = r.point_id, 4.5, "normal"
        ax.annotate(txt, (r[x], r[y]), xytext=(3, 4 if i % 2 else -8), textcoords="offset points",
                    fontsize=fs, fontweight=w, alpha=.85)
    ax.set_xlabel(f"{x} [{units.get(x, '')}]", fontsize=7)
    ax.set_ylabel(f"{y} [{units.get(y, '')}]", fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.grid(alpha=.2)
    ax.margins(.14)
    ax.legend(loc="best", fontsize=5.5)


def _page(df, batch, start_id, units, highlight, title, ncols):
    rows = math.ceil(len(batch) / ncols)
    fig, axes = plt.subplots(rows, ncols, figsize=(ncols * 5.2, rows * 4.0), layout="constrained", squeeze=False)
    for j, ((x, y), ax) in enumerate(zip(batch, axes.flat)):
        draw_pair(ax, df, x, y, units, highlight)
        ax.set_title(f"Pair {start_id + j}", fontsize=8.5)
    for ax in list(axes.flat)[len(batch):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=10)
    fig.supxlabel("Original feature values; no projection, jitter, refitting, or decision boundaries. "
                  "Labels: episode number; on highlighted points 'actual→majority prediction' (S=success, F=failure).",
                  fontsize=7)
    return fig


def make_pairwise(out, key, feats, units, alln, err, split_info, n_rep):
    fig_dir, data_dir = out / "figures", out / key / "scatter"
    data_dir.mkdir(parents=True, exist_ok=True)
    df = scatter_points(alln, err, feats)
    pairs = list(combinations(feats, 2))
    pages = math.ceil(len(pairs) / PAIRS_PER_PAGE)
    ncols = 1 if len(pairs) == 1 else 2 if len(pairs) <= 4 else 3
    index = []
    for highlight, stem in ((False, "08_pairwise_labels"), (True, "08_pairwise_oof_errors")):
        kind = f"misclassified (wrong in >=50% of {n_rep} repeats) highlighted" if highlight else "actual labels"
        it = iter(pairs)
        with PdfPages(fig_dir / f"{stem}__{key}.pdf") as pdf:
            pdf.infodict()["Title"] = f"{key} {kind}"
            for page in range(1, pages + 1):
                batch = list(islice(it, PAIRS_PER_PAGE))
                start = (page - 1) * PAIRS_PER_PAGE + 1
                fig = _page(df, batch, start, units, highlight,
                            f"{key} | {kind} | {len(feats)} features, {len(pairs)} pairs | page {page}/{pages}",
                            min(ncols, len(batch)))
                pdf.savefig(fig, dpi=150)
                plt.close(fig)
                if not highlight:
                    index += [dict(pair=start + j, x_feature=x, y_feature=y, pdf_page=page, panel=j + 1)
                              for j, (x, y) in enumerate(batch)]
    # 보고서용: 오분류 강조, 모든 짝 한 장
    nc = 2 if len(pairs) <= 4 else 3 if len(pairs) <= 9 else 4
    fig = _page(df, pairs, 1, units, True, f"{key} | misclassified (wrong in >=50% of {n_rep} repeats) highlighted | "
                f"{len(feats)} features, {len(pairs)} pairs", nc)
    fig.savefig(fig_dir / f"08_pairwise_oof_errors__{key}.png", dpi=150)
    plt.close(fig)

    pd.DataFrame(index).to_csv(data_dir / "pair_index.csv", index=False, encoding="utf-8-sig")
    cols = ["episode_id", "point_id", "ep_no", "label", "pred_majority", "misclassified", "n_times_in_test", "n_wrong",
            "error_rate", "failure_type", *feats]
    df[cols].to_csv(data_dir / "scatter_points.csv", index=False, encoding="utf-8-sig")
    src = dict(
        input_csv=dict(features="../../features/all_features.csv", errors="../episode_test_error_rate.csv",
                       predictions="../outer_test_assignments.csv"),
        figures=[f"../../figures/08_pairwise_labels__{key}.pdf", f"../../figures/08_pairwise_oof_errors__{key}.pdf",
                 f"../../figures/08_pairwise_oof_errors__{key}.png"],
        model=key, selected_features=list(feats), split=split_info,
        misclassified_rule=f"error_rate >= 0.5 (바깥 Test로 {n_rep}번 들어가 절반 이상 틀림)",
        pred_majority_rule="10번 예측의 다수결. 동률(5/10)이면 틀림 쪽",
        pair_count=len(pairs), page_count_per_pdf=pages, pairs_per_page=PAIRS_PER_PAGE,
        point_count=int(len(df)), oof_error_count=int(df.misclassified.sum()))
    (data_dir / "source.json").write_text(json.dumps(src, ensure_ascii=False, indent=2), encoding="utf-8")
    return df
