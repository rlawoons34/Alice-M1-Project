"""실험 결과 그림. 파일 이름 앞 번호 = 읽는 순서. 그림 안 글자는 한글 글꼴 문제를 피하려고 영어로 쓴다.
색: 성공 파랑(#257de0, 원), 실패 주황(#f47230, X) — 색과 모양을 함께 써서 색각 이상에도 구분된다."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

SUCC, FAIL, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def _pts(ax, df, x, y, hollow=False, label_prefix=""):
    for lab, c, mk, nm in ((1, SUCC, "o", "Success"), (0, FAIL, "X", "Failure")):
        d = df[df.label == lab]
        if hollow:
            ax.scatter(d[x], d[y], s=70, marker="s", facecolors="white", edgecolors=c, linewidths=1.8, zorder=4,
                       label=f"{label_prefix}{nm} (n={len(d)})")
        else:
            ax.scatter(d[x], d[y], s=42, marker=mk, c=c, edgecolors="white", linewidths=0.8, zorder=3,
                       label=f"{label_prefix}{nm} (n={len(d)})")


def scatter_with_boundary(out, cfg, dev, test, res, key, err_label="OOF error, fixed 5-fold",
                          fit_note="final model trained on all 40 dev"):
    vz = cfg.get("visualization", {})
    fx = vz.get("scatter_x", cfg["feature_names"][0])
    fy = vz.get("scatter_y", cfg["feature_names"][1])
    feats = res["entry"]["features"]
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    allx = np.r_[dev[fx], test[fx]]
    ally = np.r_[dev[fy], test[fy]]
    px, py = (allx.max() - allx.min()) * 0.08, (ally.max() - ally.min()) * 0.08
    gx, gy = np.meshgrid(np.linspace(allx.min() - px, allx.max() + px, 300), np.linspace(ally.min() - py, ally.max() + py, 300))
    grid = {fx: gx.ravel(), fy: gy.ravel()}
    Xg = np.column_stack([grid[f] for f in feats])
    if hasattr(res["final"], "decision_function"):
        Z = res["final"].decision_function(Xg).reshape(gx.shape)
    else:                                    # 트리·숲·나이브 베이즈: P(성공) − 0.5 (경계 = predict의 0.5)
        Z = (res["final"].predict_proba(Xg)[:, 1] - 0.5).reshape(gx.shape)
    ax.contourf(gx, gy, Z, levels=[-1e9, 0, 1e9], colors=[FAIL, SUCC], alpha=0.07, zorder=0)
    ax.contour(gx, gy, Z, levels=[0], colors=[INK], linewidths=1.2, linestyles="--", zorder=1)
    if Z.max() < 0 or Z.min() > 0:
        side = "Failure" if Z.max() < 0 else "Success"
        ax.text(0.02, 0.02, f"No boundary in view: final model predicts {side} everywhere",
                transform=ax.transAxes, fontsize=8.5, color=INK,
                bbox=dict(facecolor="white", edgecolor="#bbbbbb", boxstyle="round,pad=0.3"))
    _pts(ax, dev, fx, fy, label_prefix="Dev ")
    _pts(ax, test, fx, fy, hollow=True, label_prefix="Test ")
    oof = res["oof"].set_index("episode_id")
    wrong = dev[dev.episode_id.map(lambda i: not oof.loc[i, "correct"])]
    ax.scatter(wrong[fx], wrong[fy], s=170, facecolors="none", edgecolors=INK, linewidths=1.3, zorder=5,
               label=f"{err_label} (n={len(wrong)})")
    for _, r in wrong.iterrows():
        ax.annotate(f"{'S' if r.label else 'F'}{int(r.ep_no):02d}", (r[fx], r[fy]), xytext=(6, 5),
                    textcoords="offset points", fontsize=7.5, color=INK)
    tp = res["test_pred"].set_index("episode_id")
    for _, r in test.iterrows():
        mark = "" if tp.loc[r.episode_id, "correct"] else " (wrong)"
        ax.annotate(f"T{'S' if r.label else 'F'}{int(r.ep_no):02d}{mark}", (r[fx], r[fy]), xytext=(6, -10),
                    textcoords="offset points", fontsize=7.5, color=MUTED)
    ax.set_xlabel(f"{fx}")
    ax.set_ylabel(f"{fy}")
    ax.set_title(f"{key}\nDashed line = decision boundary ({fit_note})", fontsize=9.5, color=INK)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.tight_layout()
    return fig


def feature_by_label(cfg, dev, test):
    names = cfg["feature_names"]
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.2))
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, f in zip(axes, names):
        for i, (lab, c, mk, nm) in enumerate(((0, FAIL, "X", "Failure"), (1, SUCC, "o", "Success"))):
            d = dev[dev.label == lab][f]
            ax.boxplot(d, positions=[i], widths=0.45, showfliers=False, medianprops=dict(color=INK, linewidth=1.5),
                       boxprops=dict(color="#999999"), whiskerprops=dict(color="#999999"), capprops=dict(color="#999999"))
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=26, marker=mk, c=c, edgecolors="white", linewidths=0.6, zorder=3)
            t = test[test.label == lab][f]
            ax.scatter(np.full(len(t), i + 0.32), t, s=40, marker="s", facecolors="white", edgecolors=c, linewidths=1.6, zorder=4)
        ax.set_xticks([0, 1], ["Failure", "Success"])
        ax.set_title(f, fontsize=9.5)
    fig.suptitle("Feature by label (dev = filled + box, test = hollow square at right)", fontsize=10)
    fig.tight_layout()
    return fig


def feature_vs_episode(cfg, alln):
    names = cfg["feature_names"]
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 3.8))
    axes = np.atleast_1d(axes)
    for ax, f in zip(axes, names):
        for lab, c, mk, nm in ((0, FAIL, "X", "Failure"), (1, SUCC, "o", "Success")):
            d = alln[alln.label == lab]
            ax.scatter(d.ep_no, d[f], s=30, marker=mk, c=c, edgecolors="white", linewidths=0.6, label=nm)
        ax.axvline(24.5, color="#bbbbbb", linewidth=1, linestyle=":")
        ax.set_xlabel("episode number (diagnostic only, never a model input)")
        ax.set_title(f, fontsize=9.5)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Order-bias check: does the feature drift with collection order? (all {len(alln)})", fontsize=10)
    fig.tight_layout()
    return fig


def roc_oof(results, keys, title="ROC of OOF scores, fixed 5-fold (team split)"):
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for c, k in zip(SERIES, keys):
        o = results[k]["oof"]
        fpr, tpr, _ = roc_curve(o.label, o.score)
        from sklearn.metrics import roc_auc_score
        ax.plot(fpr, tpr, color=c, linewidth=2, label=f"{k}  AUC {roc_auc_score(o.label, o.score):.3f}")
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=1, linestyle=":")
    ax.set_xlabel("False positive rate (failures predicted as success)")
    ax.set_ylabel("True positive rate (successes found)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    return fig


def repeated_auc(rep_auc, summary, xlabel="OOF AUC per repeat (20 repeats); bar = median, line = 5-95%",
                 title="Repeated stratified 5-fold x20 on development 40 (blue=models, green=single feature, gray=baseline)"):
    order = summary.sort_values("rep_auc_median")["entry"].tolist()
    fig, ax = plt.subplots(figsize=(7.4, 0.55 * len(order) + 1.4))
    rng = np.random.default_rng(0)
    for i, k in enumerate(order):
        v = rep_auc[k]
        kind = summary.set_index("entry").loc[k, "kind"]
        c = SUCC if kind == "model" else ("#999999" if kind == "baseline" else "#00b894")
        ax.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=14, c=c, alpha=0.75, edgecolors="none")
        m, lo, hi = np.median(v), np.percentile(v, 5), np.percentile(v, 95)
        ax.plot([lo, hi], [i, i], color=INK, linewidth=1.2)
        ax.scatter([m], [i], s=46, marker="|", c=INK, linewidths=2.2, zorder=4)
        ax.annotate(f"{m:.3f}", (hi, i), xytext=(5, -3), textcoords="offset points", fontsize=8, color=INK)
    ax.axvline(0.5, color="#bbbbbb", linewidth=1, linestyle=":")
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig


def make_all(out, cfg, dev, test, alln, results, rep_auc, summary):
    d = out / "figures"
    d.mkdir(exist_ok=True)
    saved = []

    def save(fig, name):
        fig.savefig(d / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    from visualization.explainer import episode_timeline
    try:
        save(episode_timeline(dev, cfg, plt), "00_feature_explainer_episode_timeline.png")
    except Exception as e:  # 설명 그림 실패가 실험 전체를 멈추지 않게
        print(f"  [경고] 설명 그림 생략: {e}")
    models = [k for k, r in results.items() if r["entry"]["kind"] == "model"]
    if len(cfg["feature_names"]) == 2:
        for k in models:
            save(scatter_with_boundary(out, cfg, dev, test, results[k], k), f"01_scatter_decision_boundary__{k}.png")
    save(feature_by_label(cfg, dev, test), "02_feature_by_label.png")
    save(feature_vs_episode(cfg, alln), "03_feature_vs_episode_order_bias.png")
    roc_keys = models + [k for k in results if results[k]["entry"]["kind"] == "single_feature"] + \
        [k for k in results if "episode_number" in k]
    save(roc_oof(results, roc_keys), "04_roc_oof_fixed_5fold.png")
    save(repeated_auc(rep_auc, summary), "05_repeated_cv_auc.png")
    return saved
