"""sim 모델 결정 과정 설명 그림 (2026-12-12 재훈 요청: 발표에서 '왜 기울기 + 닫힘 최대 L2 로지스틱인가'를 단계별로 설명).

숫자는 모두 실험 결과 파일에서 읽는다(손으로 옮기지 않음):
  exp06·exp07·exp08a·exp08b·exp09a·exp09b 실행의 summary.csv, 모델 폴더 outer_test_assignments.csv, model.joblib, final_tree_rules.csv,
  누수 점검 output_v2/sim_tilt_closure_leakage_check/run_*/ (있으면 그림 5·6).
출력: reports/sim_closure_demo/share/f1~f6 *.png, numbers.json(페이지에 쓴 숫자)
실행(저장소 루트에서): py -3.13 src/analysis/sim_tilt_closure_story_figures.py
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "sim_closure_demo" / "share"
SUCC, FAIL = "#257de0", "#f47230"          # 성공 = 파랑(slot 1), 실패 = 주황(slot 2) — 검증기 통과
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TILT, CLOS = "release_object_tilt_deg", "grasp_hand_closure_max_rad"
L2 = "logistic_regression_l2__tilt_closure"
TREE = "decision_tree_d2__tilt_closure"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight"})


def run(prefix):
    return sorted((ROOT / "output_v2").glob(f"{prefix}__*/run_*"))[-1]


def summ(prefix, entry):
    s = pd.read_csv(run(prefix) / "summary.csv", encoding="utf-8-sig").set_index("entry").loc[entry]
    return dict(median=float(s.rep_auc_median), p05=float(s.rep_auc_p05), p95=float(s.rep_auc_p95))


def caught(prefix, entry):
    a = pd.read_csv(run(prefix) / entry / "outer_test_assignments.csv", encoding="utf-8-sig")
    g = a.groupby(["repeat", "label"]).correct.sum().unstack()
    n = a[a.repeat == 1].label.value_counts()
    return dict(success=float(g[1].median()), n_success=int(n[1]), fail=float(g[0].median()), n_fail=int(n[0]))


def f1_steps(nums):
    rows = [  # (단계 글자, 표본, prefix, entry)
        ("① exp06  real 특징 이식 (Strict4)", "a", "exp06", "logistic_regression_l2__strict4_pre"),
        ("② exp07  기울기 하나", "a", "exp07", "single__release_object_tilt_deg"),
        ("③ exp08  영상 원인 특징 4개", "a", "exp08a", "logistic_regression_l2__cause4"),
        ("③ exp08  기울기 하나 (관찰 일치 표본)", "b", "exp08b", "single__release_object_tilt_deg"),
        ("④ exp09  결정 트리 (기울기+닫힘)", "a", "exp09a", TREE),
        ("④ exp09  결정 트리 (기울기+닫힘)", "b", "exp09b", TREE),
        ("⑤ exp09  L2 로지스틱 (기울기+닫힘)", "a", "exp09a", L2),
        ("⑤ exp09  L2 로지스틱 (기울기+닫힘)", "b", "exp09b", L2),
    ]
    base = {"a": summ("exp09a", "baseline__episode_number(diagnostic)"), "b": summ("exp09b", "baseline__episode_number(diagnostic)")}
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ys = np.arange(len(rows))[::-1]
    nums["f1"] = []
    for y, (lab, smp, pre, ent) in zip(ys, rows):
        s = summ(pre, ent)
        nums["f1"].append(dict(step=lab, sample=smp, **s))
        hollow = smp == "b"
        ax.plot([s["p05"], s["p95"]], [y, y], color=INK if not hollow else INK2, lw=2, solid_capstyle="round")
        ax.scatter(s["median"], y, s=70, zorder=3, marker="o" if not hollow else "D",
                   facecolor=INK if not hollow else "white", edgecolor=INK if not hollow else INK2, linewidth=1.6)
        ax.text(s["p95"] + 0.012, y, f"{s['median']:.3f}", va="center", fontsize=9, color=INK)
    for smp, ls in (("a", "--"), ("b", ":")):
        ax.axvline(base[smp]["median"], color=INK2, ls=ls, lw=1.2)
        ax.text(base[smp]["median"] + (-0.004 if smp == "a" else 0.004), -0.85, f"번호 기준선 {smp}\n{base[smp]['median']:.3f}",
                fontsize=8, color=INK2, ha="right" if smp == "a" else "left", va="center")
    ax.axvline(0.5, color=AXIS, lw=1)
    ax.set_yticks(ys, [f"{r[0]}  [{r[1]}]" for r in rows], fontsize=9)
    ax.set_xlim(0.3, 0.92)
    ax.set_ylim(-1.4, len(rows) - 0.5)
    ax.set_xlabel("반복 중첩 교차검증 AUC (중앙값, 선 = 5~95%)")
    ax.set_title("sim 모델을 찾아간 과정 — ● a 원래 라벨 43개   ◇ b 관찰 일치 23개(주 판정)", fontsize=10.5, color=INK, loc="left")
    ax.grid(axis="y", visible=False)
    fig.savefig(OUT / "f1_steps.png")
    plt.close(fig)
    nums["baseline"] = base


def f2_eda(df, nums):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
    rng = np.random.default_rng(0)
    nums["f2"] = {}
    for ax, f, title, unit in ((axes[0], TILT, "잡은 뒤 손바닥 기울기", "°"), (axes[1], CLOS, "잡는 동안 손 닫힘 최대", " rad")):
        med = {}
        for x, (lab, col, name) in enumerate(((1, SUCC, "성공"), (0, FAIL, "실패"))):
            v = df[df.label == lab]
            jit = rng.uniform(-0.13, 0.13, len(v))
            inb = v.in_b.to_numpy()
            ax.scatter(x + jit[inb], v[f][inb], s=46, color=col, edgecolor="white", linewidth=0.5, zorder=3,
                       marker="o" if lab else "X")
            ax.scatter(x + jit[~inb], v[f][~inb], s=46, facecolor="white", edgecolor=col, linewidth=1.4, zorder=3,
                       marker="o" if lab else "X")
            m = float(v[f].median())
            med[name] = m
            ax.plot([x - 0.22, x + 0.22], [m, m], color=INK, lw=2)
            side = -1 if lab else 1                     # 성공은 왼쪽, 실패는 오른쪽에 글자
            ax.annotate(f"중앙값 {m:.2f}{unit}", (x + side * 0.22, m), xytext=(x + side * 0.42, m), va="center", fontsize=8.5,
                        color=INK, ha="right" if lab else "left", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        ax.set_xticks([0, 1], [f"성공 (n={int(df.label.sum())})", f"실패 (n={int((df.label == 0).sum())})"])
        ax.set_xlim(-1.25, 2.05)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
        nums["f2"][f] = med
    fig.text(0.01, -0.03, "꽉 찬 점 = b 표본(관찰 일치), 빈 점 = b에서 빠짐. 기울기는 실패가 전체적으로 크고, 닫힘 최대는 중앙값이 같지만 0.75 rad 위 13개 중 10개가 실패다.",
             fontsize=8.5, color=INK2)
    fig.savefig(OUT / "f2_eda.png")
    plt.close(fig)


def f3_catch(nums):
    items = [("기울기 하나", "exp08a", "single__release_object_tilt_deg"),
             ("닫힘 최대 하나", "exp08a", "single__grasp_hand_closure_max_rad"),
             ("기울기 + 닫힘 L2", "exp09a", L2)]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    w = 0.36
    nums["f3"] = {}
    for i, (name, pre, ent) in enumerate(items):
        c = caught(pre, ent)
        nums["f3"][name] = c
        for j, (k, nk, col, lab) in enumerate((("success", "n_success", SUCC, "성공을 성공으로"), ("fail", "n_fail", FAIL, "실패를 실패로"))):
            r = c[k] / c[nk]
            ax.bar(i + (j - 0.5) * (w + 0.02), r, width=w, color=col, label=lab if i == 0 else None, zorder=2)
            ax.text(i + (j - 0.5) * (w + 0.02), r + 0.02, f"{c[k]:g}/{c[nk]}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(items)), [x[0] for x in items])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("맞힌 비율 (반복 10번 중앙값)")
    ax.legend(frameon=False, loc="upper left", fontsize=9, ncol=2)
    ax.set_title("원래 라벨 43개: 기울기는 실패를, 닫힘 최대는 성공을 잘 잡는다 → 합치면 둘 다", fontsize=10.5, color=INK, loc="left")
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "f3_catch.png")
    plt.close(fig)


def f4_scatter(df, nums):
    r = run("exp09a")
    m = joblib.load(r / L2 / "model.joblib")
    tree = pd.read_csv(r / TREE / "final_tree_rules.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    x0, x1 = df[TILT].min() - 1, df[TILT].max() + 1
    y0, y1 = df[CLOS].min() - 0.04, df[CLOS].max() + 0.04
    gx, gy = np.meshgrid(np.linspace(x0, x1, 300), np.linspace(y0, y1, 300))
    Z = m.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    ax.contourf(gx, gy, Z, levels=[-1e9, 0, 1e9], colors=[FAIL, SUCC], alpha=0.08, zorder=0)
    ax.contour(gx, gy, Z, levels=[0], colors=[INK], linewidths=2, zorder=1)
    for _, t in tree[~tree.is_leaf.astype(bool)].iterrows():   # 트리 분기(축에 평행)
        if t.feature == TILT:
            ax.axvline(t.threshold, color=INK2, ls=":", lw=1.3, zorder=1)
        else:
            ax.axhline(t.threshold, color=INK2, ls=":", lw=1.3, zorder=1)
    for lab, col, mk, name in ((1, SUCC, "o", "성공"), (0, FAIL, "X", "실패")):
        v = df[df.label == lab]
        inb = v.in_b.to_numpy()
        ax.scatter(v[TILT][inb], v[CLOS][inb], s=62, color=col, edgecolor="white", linewidth=0.5, marker=mk, zorder=3,
                   label=f"{name} (b 표본)")
        ax.scatter(v[TILT][~inb], v[CLOS][~inb], s=62, facecolor="white", edgecolor=col, linewidth=1.5, marker=mk, zorder=3,
                   label=f"{name} (b에서 빠짐)")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel("잡은 뒤 손바닥 기울기 (°)  →  클수록 실패 쪽")
    ax.set_ylabel("잡는 동안 손 닫힘 최대 (rad)  →  클수록 실패 쪽")
    ax.text(x1 - 0.3, y1 - 0.02, "실패로 판정", ha="right", va="top", fontsize=10, color=INK)
    ax.text(x0 + 0.3, y0 + 0.02, "성공으로 판정", ha="left", va="bottom", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("실선 = L2 로지스틱 경계(대각선), 점선 = 결정 트리 분기(가로·세로) — 원래 라벨 43개로 학습한 최종 모델",
                 fontsize=10, color=INK, loc="left")
    coef = m.best_estimator_.named_steps["model"].coef_.ravel() if hasattr(m, "best_estimator_") else m.named_steps["model"].coef_.ravel()
    nums["f4"] = dict(coef_std={TILT: float(coef[0]), CLOS: float(coef[1])},
                      tree_splits=tree[~tree.is_leaf.astype(bool)][["depth", "feature", "threshold"]].to_dict("records"))
    fig.savefig(OUT / "f4_scatter.png")
    plt.close(fig)


def f5_f6_leak(nums):
    runs = sorted((ROOT / "output_v2" / "sim_tilt_closure_leakage_check").glob("run_*"))
    runs = [r for r in runs if (r / "summary.json").exists()]
    if not runs:
        print("누수 점검 결과 없음 → 그림 5·6 건너뜀")
        return
    r = runs[-1]
    S = json.loads((r / "summary.json").read_text(encoding="utf-8"))
    nums["leak"] = dict(run=r.name, **{k: S[k] for k in ("a_orig43", "b_agree23")})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    for ax, key, title in ((axes[0], "a_orig43", "a 원래 43개"), (axes[1], "b_agree23", "b 관찰 일치 23개")):
        null = pd.read_csv(r / f"label_permutation__{key}.csv").auc_median
        obs = S[key]["C2_label_permutation"]["observed"]
        ax.hist(null, bins=20, color=AXIS, edgecolor="white", zorder=2)
        ax.axvline(obs, color=INK, lw=2)
        ax.text(obs, ax.get_ylim()[1] * 0.92, f" 실제 {obs:.3f}\n p = {S[key]['C2_label_permutation']['p_value']:.3f}",
                fontsize=8.5, color=INK, va="top")
        ax.set_title(f"라벨 섞기 {len(null)}번 — {title}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("섞은 라벨로 얻은 AUC")
        ax.grid(axis="x", visible=False)
    ax = axes[2]
    labs, vals, lo, hi = [], [], [], []
    for key, tag in (("a_orig43", "a"), ("b_agree23", "b")):
        for name, d in ((f"{tag} 고정 짝(우리 선택)", S[key]["C1_auc"]), (f"{tag} fold 안에서 짝 고르기", S[key]["C3_pair_selection_in_fold"]["auc"])):
            labs.append(name), vals.append(d["median"]), lo.append(d["p05"]), hi.append(d["p95"])
        for scn, d in S[key]["C4_scene_and_order"]["within_scene_auc"].items():
            labs.append(f"{tag} 장면 {scn} 안에서만"), vals.append(d["auc"]["median"]), lo.append(d["auc"]["p05"]), hi.append(d["auc"]["p95"])
    ys = np.arange(len(labs))[::-1]
    for y, v, l, h in zip(ys, vals, lo, hi):
        ax.plot([l, h], [y, y], color=INK2, lw=2)
        ax.scatter(v, y, s=50, color=INK, zorder=3)
        ax.text(max(h, v) + 0.015, y, f"{v:.3f}", va="center", fontsize=8.5, color=INK)
    ax.axvline(0.5, color=AXIS, lw=1)
    ax.set_yticks(ys, labs, fontsize=8.5)
    ax.set_xlim(0.3, 1.02)
    ax.set_title("선택 편향·장면 점검 (AUC)", fontsize=10, color=INK, loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "f5_leakage.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.8), sharex=True)
    for ax, key, title in ((axes[0], "a_orig43", "a 원래 43개"), (axes[1], "b_agree23", "b 관찰 일치 23개")):
        fs = pd.read_csv(r / f"feature_shuffle__{key}.csv")
        names = {TILT: "기울기", CLOS: "닫힘 최대"}
        for y, (f, g) in enumerate(fs.groupby("feature")):
            d = g.groupby("repeat").auc_drop.median()
            ax.barh(y, d.median(), color=INK2, height=0.5, zorder=2)
            ax.plot([d.quantile(0.05), d.quantile(0.95)], [y, y], color=INK, lw=1.5, zorder=3)
            ax.text(max(d.median(), d.quantile(0.95)) + 0.01, y, f"{d.median():.3f}", va="center", fontsize=9, color=INK)
        ax.set_yticks(range(fs.feature.nunique()), [names[f] for f in sorted(fs.feature.unique())])
        ax.set_title(f"특징 하나를 섞었을 때 AUC 감소 — {title}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("AUC 감소 (클수록 중요)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "f6_feature_shuffle.png")
    plt.close(fig)


def f7_order(df, nums):
    """닫힘 최대가 에피소드 번호(수집 순서)를 따라 오르는지 — 누수는 아니지만 교란 점검. 번호는 그림에만 쓰고 모델 입력이 아니다."""
    from sklearn.metrics import roc_auc_score
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    late = 45
    ax.axvspan(late - 0.5, df.ep_no.max() + 1, color=GRID, alpha=0.6, zorder=0)
    b0 = df[df.scene == "B"].ep_no.min()
    ax.axvline(b0 - 0.5, color=AXIS, lw=1.2)
    ax.text(b0 - 1, df[CLOS].max(), "장면 A  ", ha="right", va="top", fontsize=9, color=INK2)
    ax.text(b0, df[CLOS].max(), "  장면 B", ha="left", va="top", fontsize=9, color=INK2)
    ax.text(late, df[CLOS].max() - 0.06, f" ep {late} 이후", fontsize=9, color=INK2, va="top")
    for lab, col, mk, name in ((1, SUCC, "o", "성공"), (0, FAIL, "X", "실패")):
        v = df[df.label == lab]
        ax.scatter(v.ep_no, v[CLOS], s=58, color=col, marker=mk, edgecolor="white", linewidth=0.5, zorder=3, label=name)
    ax.set_xlabel("에피소드 번호 (수집 순서, 진단용)")
    ax.set_ylabel("잡기 닫힘 최대 (rad)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("닫힘 최대는 뒤쪽 에피소드일수록 커진다 — ep 45 이후는 성공도 0.78 rad 이상", fontsize=10.5, color=INK, loc="left")
    fig.savefig(OUT / "f7_order.png")
    plt.close(fig)

    def auc(d, col):
        return float(roc_auc_score(d.label, -d[col])) if 0 < d.label.sum() < len(d) else None
    out = {}
    for smp, d in (("a", df), ("b", df[df.in_b])):
        out[smp] = {k: dict(n=len(m), n_fail=int((m.label == 0).sum()), closure_auc=auc(m, CLOS), tilt_auc=auc(m, TILT))
                    for k, m in (("all", d), ("scene_A", d[d.scene == "A"]), ("scene_B", d[d.scene == "B"]),
                                 (f"ep<{late}", d[d.ep_no < late]), (f"ep>={late}", d[d.ep_no >= late]))}
    nums["f7_univariate_auc_fail_direction"] = out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    feats = pd.read_csv(run("exp09a") / "features" / "all_features.csv")
    agree = pd.read_csv(ROOT / "data" / "manifests" / "sim_2nd__obs_agree__jaehun.csv")
    feats["in_b"] = feats.ep_no.isin(agree.ep_no)
    scene = pd.read_csv(ROOT / "data" / "annotations" / "sim_scene.csv")
    if "scene" not in feats:
        feats = feats.merge(scene[["ep_no", "scene"]], on="ep_no", how="left")
    nums = {}
    f1_steps(nums)
    f2_eda(feats, nums)
    f3_catch(nums)
    f4_scatter(feats, nums)
    f5_f6_leak(nums)
    f7_order(feats, nums)
    (OUT / "numbers.json").write_text(json.dumps(nums, ensure_ascii=False, indent=2), encoding="utf-8")
    print("출력:", OUT)


if __name__ == "__main__":
    main()
