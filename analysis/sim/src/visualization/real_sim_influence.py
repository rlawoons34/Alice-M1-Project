"""Real and Sim active-hand features on matched axes, with a compact review figure."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

METRICS = {
    "beta": ("표준화 회귀계수 β", "오른쪽  →  모델의 성공 점수 증가"),
    "d": ("평균 차이 d", "오른쪽  →  실제 성공 평균이 큼"),
    "pfi_pp": ("순열 중요도 (%p)", "오른쪽  →  섞으면 검증 성능 하락"),
}
COLORS = {"Real": "#00766c", "Sim": "#a44221"}
INK = "#1a3037"
MARKERS = {"Real": "o", "Sim": "D"}


def setup_font():
    available = {entry.name for entry in font_manager.fontManager.ttflist}
    font = next(
        (
            f
            for f in (
                "Malgun Gothic",
                "Noto Sans CJK KR",
                "Noto Sans KR",
                "AppleGothic",
                "NanumGothic",
            )
            if f in available
        ),
        None,
    )
    if not font:
        raise RuntimeError("한국어 그림에 맑은 고딕 또는 Noto Sans CJK KR 등이 필요합니다.")
    plt.rcParams.update(
        {"font.family": font, "axes.unicode_minus": False, "savefig.facecolor": "white"}
    )
    return font


def overview_ids(wide):
    # Equal representation in the short view; break ties at displayed precision by frozen bank order.
    order = []
    for dom in COLORS:
        selected = (
            wide[dom + "_pfi_pp"].round(9).sort_values(ascending=False, kind="stable").index[:4]
        )
        order.extend(k for k in selected if k not in order)
    return order


def plot(wide, domains, path, title, subtitle, subset=None):
    data = wide if subset is None else wide.loc[subset]
    compact = subset is not None
    n = len(data)
    height = 3.35 + 0.41 * n if compact else 25
    fig, axes = plt.subplots(1, 3, figsize=(14.9, height), sharey=True)
    fig.subplots_adjust(
        left=0.28, right=0.975, bottom=0.63 / height, top=1 - 1.73 / height, wspace=0.20
    )
    fig.text(0.033, 1 - 0.18 / height, title, size=21, weight="bold", color=INK, va="top")
    fig.text(0.034, 1 - 0.66 / height, subtitle, size=11, color="#455a60", va="top")
    handles = [
        Line2D(
            [],
            [],
            marker=MARKERS[d],
            color=COLORS[d],
            linestyle="none",
            markersize=7,
            label={"Real": "Real · 왼손 · 개발 40개", "Sim": "Sim · 오른손 · 개발 34개"}[d],
        )
        for d in domains
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.03, 1 - 0.91 / height),
        ncol=2,
        frameon=False,
        borderaxespad=0,
    )
    yy = np.arange(n)
    for ax, (metric, (name, explanation)) in zip(axes, METRICS.items(), strict=True):
        global_values = wide[[d + "_" + metric for d in COLORS]].to_numpy()
        extent = 1.12 * np.nanmax(np.abs(global_values)) or 1
        ax.set_xlim(-extent, extent)
        for r in range(n):
            if r % 2 == 0:
                ax.axhspan(r - 0.5, r + 0.5, color="#f1f5f4", zorder=0)
        ax.grid(axis="x", linewidth=0.55, color="#d5dfdd")
        ax.axvline(0, color="#61726e", linewidth=0.9)
        for j, domain in enumerate(domains):
            values = data[domain + "_" + metric].to_numpy()
            off = (j - 0.5) * 0.31 if len(domains) == 2 else 0.0
            ax.barh(
                yy + off,
                values,
                height=0.19 if len(domains) == 2 else 0.32,
                color=COLORS[domain],
                alpha=0.65,
                zorder=2,
            )
            ax.scatter(
                values,
                yy + off,
                s=20,
                marker=MARKERS[domain],
                color=COLORS[domain],
                zorder=3,
                linewidths=0,
            )
            for k in np.flatnonzero(~np.isfinite(values)):
                ax.text(0, k + off, "미산출", fontsize=8, va="center")
        ax.set_title(name, size=13, color=INK, weight="bold", pad=7)
        ax.set_xlabel(explanation, size=9, color="#455a60")
        ax.set_ylim(n - 0.5, -0.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9)
    axes[0].set_yticks(yy, data["name_ko"], size=10 if compact else 9)
    axes[0].tick_params(axis="y", pad=8)
    fig.text(
        0.034,
        0.08 / height,
        "† 엄지·엄지 보조 채널의 환경 간 대응은 추정입니다.  |  0은 해당 지표에서 차이가 없음을 뜻합니다.",
        size=9,
        color="#455a60",
    )
    fig.savefig(path, dpi=145)
    plt.close(fig)
