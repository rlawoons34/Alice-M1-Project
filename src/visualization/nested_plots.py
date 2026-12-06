"""반복 중첩 교차검증용 그림. 00~05는 exp01과 같은 형식, 06·07이 추가된다. 11 = 장면별(annotations.scene 있을 때)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from visualization.plots import (INK, MUTED, SERIES, feature_by_label, feature_vs_episode, repeated_auc, roc_oof,  # noqa: E402
                                 scatter_with_boundary)

TYPE_LABEL = {"high_release": "High release", "box_moved": "Box moved", "low_release_landing": "Low release,\nlanding fail",
              "unclear": "Unclear", "unlabeled_failure": "Unlabeled fail", "success": "Success\n(correct = success)"}


def outer_spread(results, summary, test_size="~8"):
    order = summary.sort_values("outer_acc_median")["entry"].tolist()
    kinds = summary.set_index("entry").kind
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.6 * len(order) + 1.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, col, xl in ((axes[0], "accuracy", f"accuracy on one outer test set ({test_size} episodes)"),
                        (axes[1], "auc", f"AUC on one outer test set ({test_size} episodes)")):
        for i, k in enumerate(order):
            v = results[k]["folds"][col].to_numpy(float)
            c = "#257de0" if kinds[k] == "model" else ("#999999" if kinds[k] == "baseline" else "#00b894")
            ax.scatter(v + rng.uniform(-0.008, 0.008, len(v)), i + rng.uniform(-0.2, 0.2, len(v)), s=12, c=c, alpha=0.55, edgecolors="none")
            med = np.nanmedian(v)
            ax.plot([np.nanmin(v), np.nanmax(v)], [i, i], color=INK, lw=1)
            ax.scatter([med], [i], s=60, marker="|", c=INK, linewidths=2.4, zorder=4)
            ax.annotate(f"{med:.2f} [{np.nanmin(v):.2f}-{np.nanmax(v):.2f}]", (1.0, i), xytext=(4, -3),
                        textcoords="offset points", fontsize=7.5, color=INK)
        ax.axvline(0.5, color="#bbbbbb", lw=1, ls=":")
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel(xl)
    axes[0].set_yticks(range(len(order)), order, fontsize=8)
    n_sets = len(next(iter(results.values()))["folds"])
    fig.suptitle(f"How much the score depends on WHICH episodes are in the test set ({n_sets} outer test sets; bar = median, line = min-max)",
                 fontsize=10)
    fig.tight_layout()
    return fig


def failure_type_bars(types_tbl, keys, group_col="failure_type", labels=None,
                      title="Which kinds of failure does each model catch? (failure types from video notes; never a model input)"):
    labels = TYPE_LABEL if labels is None else labels
    t = types_tbl.set_index(group_col)
    cats = list(t.index)
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    w = 0.8 / len(keys)
    x = np.arange(len(cats))
    for j, (k, c) in enumerate(zip(keys, SERIES)):
        v = t[k].to_numpy(float)
        b = ax.bar(x - 0.4 + w * (j + 0.5), v, width=w * 0.92, color=c, label=k)
        for xi, vi in zip(x - 0.4 + w * (j + 0.5), v):
            ax.text(xi, vi + 0.015, f"{vi:.2f}", ha="center", fontsize=6.8, color=INK)
    ax.set_xticks(x, [f"{labels.get(c, c)}\n(n={int(t.loc[c, 'n_episodes'])})" for c in cats], fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.axhline(0.5, color="#bbbbbb", lw=1, ls=":")
    ax.set_ylabel("share of outer-test predictions that were correct")
    ax.set_title(title, fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return fig


def coefficient_stability(coef_long, n_outer):
    """주 모델마다 칸 하나: 특징별 표준화 계수(바깥 평가 n_outer번)를 점으로, 중앙값 막대, 같은 부호 횟수 표시."""
    keys = list(coef_long)
    ncol = 2 if len(keys) > 1 else 1
    nrow = int(np.ceil(len(keys) / ncol))
    feats_all = list(dict.fromkeys(f for k in keys for f in coef_long[k].feature))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.4 * ncol, 0.55 * len(feats_all) * nrow + 1.4 * nrow), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, k in zip(axes.flat, keys):
        c = coef_long[k]
        feats = list(dict.fromkeys(c.feature))
        for i, f in enumerate(feats):
            v = c[c.feature == f].coef.to_numpy(float)
            pos, neg = int((v > 0).sum()), int((v < 0).sum())
            col = "#257de0" if np.median(v) > 0 else "#f47230"
            ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=10, c=col, alpha=0.5, edgecolors="none")
            ax.scatter([np.median(v)], [i], s=90, marker="|", c=INK, linewidths=2.4, zorder=4)
            ax.annotate(f"same sign {max(pos, neg)}/{n_outer}", (1.0, i), xycoords=("axes fraction", "data"),
                        xytext=(4, -3), textcoords="offset points", fontsize=7.5, color=INK)
        ax.axvline(0, color="#999999", lw=1)
        ax.set_yticks(range(len(feats)), feats, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_title(k, fontsize=9)
        ax.set_xlabel("standardized coefficient (+ = higher value -> success side)", fontsize=8)
    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)
    fig.suptitle(f"Coefficient stability over {n_outer} outer fits (blue = median > 0, orange = median < 0; bar = median)",
                 fontsize=10)
    fig.tight_layout()
    return fig


def permutation_importance_plot(perm_long, n_outer, n_shuffles):
    """모델마다 칸 하나: 특징별 AUC 감소(바깥 평가 n_outer번)를 점으로, 평균 막대, 5~95% 선, 감소>0 횟수 표시."""
    keys = list(perm_long)
    ncol = 2 if len(keys) > 1 else 1
    nrow = int(np.ceil(len(keys) / ncol))
    feats_all = list(dict.fromkeys(f for k in keys for f in perm_long[k].feature))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.4 * ncol, 0.55 * len(feats_all) * nrow + 1.4 * nrow), squeeze=False)
    rng = np.random.default_rng(0)
    lo = min(float(perm_long[k].auc_drop.min()) for k in keys)
    hi = max(float(perm_long[k].auc_drop.max()) for k in keys)
    pad = 0.05 * (hi - lo or 1.0)
    for ax, k in zip(axes.flat, keys):
        p = perm_long[k]
        feats = list(dict.fromkeys(p.feature))
        for i, f in enumerate(feats):
            v = p[p.feature == f].auc_drop.to_numpy(float)
            ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=10, c=SERIES[0], alpha=0.45, edgecolors="none")
            ax.hlines(i, np.percentile(v, 5), np.percentile(v, 95), color=INK, lw=1.2, zorder=3)
            ax.scatter([v.mean()], [i], s=90, marker="|", c=INK, linewidths=2.4, zorder=4)
            ax.annotate(f"drop>0 {int((v > 0).sum())}/{n_outer}", (1.0, i), xycoords=("axes fraction", "data"),
                        xytext=(4, -3), textcoords="offset points", fontsize=7.5, color=INK)
        ax.axvline(0, color="#999999", lw=1)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_yticks(range(len(feats)), feats, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_title(k, fontsize=9)
        ax.set_xlabel(f"AUC drop on outer test when the feature is shuffled (mean of {n_shuffles} shuffles)", fontsize=8)
    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)
    fig.suptitle(f"Permutation importance over {n_outer} outer tests (dot = one outer test; bar = mean; line = 5-95%)",
                 fontsize=10)
    fig.tight_layout()
    return fig


def make_all_nested(out, cfg, alln, results, rep_auc, summary, types_tbl, scene_tbl=None):
    d = out / "figures"
    d.mkdir(exist_ok=True)

    def save(fig, name):
        fig.savefig(d / name, dpi=150, bbox_inches="tight")
        plt.close(fig)

    from visualization.explainer import episode_timeline, is_strict5, strict5_timeline
    try:
        if is_strict5(cfg["feature_names"]):
            save(strict5_timeline(alln, cfg, plt), "00_feature_explainer_strict5_phase_timeline.png")
        else:
            save(episode_timeline(alln, cfg, plt), "00_feature_explainer_episode_timeline.png")
    except Exception as e:
        print(f"  [경고] 설명 그림 생략: {e}")
    empty = alln.iloc[0:0]
    models = [k for k, r in results.items() if r["entry"]["kind"] == "model"]
    n_rep = cfg["split"]["outer_n_repeats"]
    for k in models:                              # 01: 그 모델의 특징이 2개일 때만
        feats = results[k]["entry"]["features"]
        if len(feats) != 2:
            continue
        vis = cfg.get("visualization", {})
        if {vis.get("scatter_x"), vis.get("scatter_y")} != set(feats):
            vis = {}
        cfg_k = {**cfg, "feature_names": list(feats), "visualization": vis}
        err = results[k]["err"]
        res = dict(results[k])
        res["oof"] = pd.DataFrame(dict(episode_id=err.episode_id, correct=err.error_rate < 0.5))
        res["test_pred"] = pd.DataFrame(columns=["episode_id", "correct"])
        save(scatter_with_boundary(out, cfg_k, alln, empty, res, k,
                                   err_label=f"wrong in >=50% of {n_rep} repeats", fit_note=f"final model trained on all {len(alln)}"),
             f"01_scatter_decision_boundary__{k}.png")
    save(feature_by_label(cfg, alln, empty), "02_feature_by_label.png")
    save(feature_vs_episode(cfg, alln), "03_feature_vs_episode_order_bias.png")
    roc_keys = models + [k for k in results if results[k]["entry"]["kind"] == "single_feature"] + \
        [k for k in results if "episode_number" in k]
    n_all = len(alln)
    save(roc_oof(results, roc_keys, title=f"ROC of outer-test scores, repeat 1 (all {n_all} episodes)"), "04_roc_outer_test_repeat1.png")
    save(repeated_auc(rep_auc, summary, xlabel=f"AUC per repeat ({n_all} outer-test predictions pooled, {n_rep} repeats); bar = median, line = 5-95%",
                      title="Repeated nested CV (blue=models, green=single feature, gray=baseline)"), "05_repeated_nested_cv_auc.png")
    from training.nested import size_text
    save(outer_spread(results, summary, test_size=size_text(n_all, cfg["split"]["outer_n_splits"])), "06_outer_test_accuracy_spread.png")
    # 막대 색이 len(SERIES)개뿐이라 넘치면 잘린다: 모델 → 에피소드 번호 기준선 → 단일 특징 순으로 채운다
    keys = (models + [k for k in results if "episode_number" in k] +
            [k for k in results if results[k]["entry"]["kind"] == "single_feature"])[:len(SERIES)]
    save(failure_type_bars(types_tbl, keys), "07_failure_type_results.png")
    if scene_tbl is not None and len(scene_tbl):          # 11: 장면×라벨별 정답률(annotations.scene, 해석 전용)
        lab = {g: "scene " + g.replace("_fail", " failure\n(correct = fail)").replace("_success", " success\n(correct = success)")
               for g in scene_tbl.scene_group}
        save(failure_type_bars(scene_tbl, keys, group_col="scene_group", labels=lab,
                               title="Accuracy by scene and label (scene labels for interpretation only; never a model input)"),
             "11_scene_results.png")

    # 08: 특징 3개 이상인 모델의 짝별 산점도(AGENTS.md 5절)
    from features.extractor import feature_definitions
    from visualization.pairwise import make_pairwise
    sp = cfg["split"]
    split_info = dict(scheme="repeated_nested_cv", outer_n_splits=sp["outer_n_splits"], outer_n_repeats=sp["outer_n_repeats"],
                      inner_n_splits=sp["inner_n_splits"], seed=sp["seed"], episodes=int(len(alln)))
    for k in models:
        feats = results[k]["entry"]["features"]
        if len(feats) < 3:
            continue
        units = {n: d["unit"].replace("프레임", "frame") for n, d in feature_definitions(feats).items()}  # 그림 글꼴에 한글 없음
        make_pairwise(out, k, feats, units, alln, results[k]["err"], split_info, n_rep)
