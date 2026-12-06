"""같은 방향 특징으로 성공/실패 분류 검증 (dev 74개만, holdout 17개는 쓰지 않는다).

실행(저장소 루트에서, 먼저 reports/eda_direction의 cohens_d_real_vs_sim.py, strict5_direction_real_vs_sim.py를 돌린다):
  py -3.13 reports/classify_same_direction/classify_same_direction.py [분할 폴더]
분할 폴더 기본값: shared/splits/mixed91_v1
출력: reports/classify_same_direction/out/

모델 3개(같은 파이프라인, 특징 집합만 다름)
  M1 claude_samedir : 외부 훈련셋 안에서 d와 Cliff 부호가 real·sim 모두 같은 특징만 고른다(내부 fold 안에서도 다시 고름).
  M2 claude_all32   : 32개 전부
  M3 claude_strict5 : Strict5 5개
파이프라인: 도메인별 훈련 중앙값 대체 → 도메인별 표준화 → L2 로지스틱 하나(balanced, lbfgs, max_iter 2000).
  훈련에서는 실제 출처로, 검증에서는 라우터(원본 CSV 프레임 간격 중앙값 < 0.07 s → real)가 고른 도메인의 통계를 쓴다.
  C ∈ {0.01, 0.1, 1, 10}: 내부 3 fold 예측을 모아 (real BA + sim BA)/2, 동점이면 작은 C.
기준선: 상수 예측(BA 0.5), 도메인별 에피소드 번호 로지스틱(shared/eval/compare.py와 같은 정의, 참고용 누수 점검).
모델 입력에는 식별자·에피소드 길이·절대 시간을 쓰지 않는다. 번호 기준선만 일부러 쓴다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EDA = ROOT / "reports" / "eda_direction"
SPLITS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "shared" / "splits" / "mixed91_v1"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
SEED = 20261206
rng = np.random.default_rng(SEED)
C_GRID = [0.01, 0.1, 1.0, 10.0]
N_SHUF = 20
ROUTE_DT = 0.07
SRC_DIR = {"real": ROOT / "dataset" / "26_2_machinelearning_1st_data_real2sim_fmt",
           "sim": ROOT / "dataset" / "26_2_machinelearning_2nd_data_sim"}
S5 = ["approach_track_err_std", "novel_finger_sync_at_grasplift_mean", "novel_lift_closure_slope",
      "carry_right_vy_mean", "novel_post_release_omega_max"]
POST = {"post_speed_ratio", "post_disp", "post_reclose_max", "novel_post_release_omega_max"}
METHODS = {"M1": "claude_samedir", "M2": "claude_all32", "M3": "claude_strict5"}

# ---------------- 데이터 ----------------
f27 = pd.read_csv(EDA / "out" / "episode_features.csv", encoding="utf-8-sig")
s5 = pd.read_csv(EDA / "out_strict5" / "A_episode_values.csv", encoding="utf-8-sig")
feat = f27.merge(s5[["domain", "file", *S5]], on=["domain", "file"], how="left")
feat["y"] = (feat.label == "success").astype(int)
ep = pd.read_csv(SPLITS / "episodes.csv")
df = ep.merge(feat.drop(columns=["label"]), left_on=["source", "file_name"], right_on=["domain", "file"],
              how="left", validate="one_to_one")
assert df.domain.notna().all(), "특징표에 없는 에피소드가 있음"
assert (df.label == df.y).all(), "라벨 불일치"
df = df[df.split_role == "dev"].reset_index(drop=True)
assert len(df) == 74
F27 = [c for c in f27.columns if c not in ("domain", "label", "file", "arm")]
FEATS = [c for c in F27 + S5 if df.groupby("source")[c].std().min() > 0]
dropped = [c for c in F27 + S5 if c not in FEATS]
assert len(FEATS) == 32, (len(FEATS), dropped)


# 라우터: 원본 CSV의 프레임 간격 중앙값만 본다(출처 폴더 이름은 파일을 찾는 데만 쓴다).
def median_dt(src, name, lab):
    p = SRC_DIR[src] / ("success" if lab == 1 else "fail") / name
    t = pd.read_csv(p, usecols=["timestamp"])["timestamp"].astype(float).to_numpy()
    return float(np.median(np.diff(t)))


df["median_dt"] = [median_dt(s, n, l) for s, n, l in zip(df.source, df.file_name, df.label)]
df["route_pred"] = np.where(df.median_dt < ROUTE_DT, "real", "sim")
route_ok = int((df.route_pred == df.source).sum())

X_all = df[FEATS].to_numpy(float)
y_all = df.label.to_numpy(int)
dom_true = df.source.to_numpy()
dom_route = df.route_pred.to_numpy()
key = (df.source + "/" + df.file_name).to_numpy()
pos = {k: i for i, k in enumerate(key)}
FI = {f: i for i, f in enumerate(FEATS)}

of = pd.read_csv(SPLITS / "outer_folds.csv")
inf = pd.read_csv(SPLITS / "inner_folds.csv")
of_idx = {(r, f): np.array([pos[s + "/" + n] for s, n in zip(g.source, g.file_name)])
          for (r, f), g in of.groupby(["repeat", "fold"])}
in_idx = {(r, f, j): np.array([pos[s + "/" + n] for s, n in zip(g.source, g.file_name)])
          for (r, f, j), g in inf.groupby(["repeat", "outer_fold", "inner_fold"])}


# ---------------- 통계·선택 ----------------
def cohens_d(s, f):
    s, f = s[~np.isnan(s)], f[~np.isnan(f)]
    if len(s) < 2 or len(f) < 2:
        return np.nan
    sp = np.sqrt(((len(s) - 1) * s.var(ddof=1) + (len(f) - 1) * f.var(ddof=1)) / (len(s) + len(f) - 2))
    return (s.mean() - f.mean()) / sp if sp > 0 else np.nan


def cliffs(s, f):
    s, f = s[~np.isnan(s)], f[~np.isnan(f)]
    return np.sign(s[:, None] - f[None, :]).mean() if len(s) and len(f) else np.nan


def select_same(idx):
    """idx(훈련셋) 안에서 d와 Cliff 부호가 real·sim 모두 같은 특징. (특징 목록, 대체 규칙 사용 여부)"""
    keep, cand = [], []
    for f in FEATS:
        x = X_all[idx, FI[f]]
        st = {}
        for dm in ("real", "sim"):
            m = dom_true[idx] == dm
            s, fl = x[m & (y_all[idx] == 1)], x[m & (y_all[idx] == 0)]
            st[dm] = (cohens_d(s, fl), cliffs(s, fl))
        sd = np.sign(st["real"][0]) == np.sign(st["sim"][0]) and np.sign(st["real"][0]) != 0
        sc = np.sign(st["real"][1]) == np.sign(st["sim"][1]) and np.sign(st["real"][1]) != 0
        if sd and sc:
            keep.append(f)
        elif sd:
            cand.append((min(abs(st["real"][0]), abs(st["sim"][0])), f))
    if keep:
        return keep, "none"
    if cand:
        return [max(cand)[1]], "largest_min_d"
    return list(FEATS), "all"


# ---------------- 파이프라인 ----------------
class DomainPipe:
    def fit(self, idx, feats, C):
        self.cols = [FI[f] for f in feats]
        X = X_all[np.ix_(idx, self.cols)]
        self.stats = {}
        for dm in ("real", "sim"):
            m = dom_true[idx] == dm
            med = np.nanmedian(X[m], axis=0)
            med = np.where(np.isnan(med), np.nanmedian(X, axis=0), med)
            Xi = np.where(np.isnan(X[m]), med, X[m])
            mu, sd = Xi.mean(0), Xi.std(0)
            self.stats[dm] = (med, mu, np.where(sd > 0, sd, 1.0))
        self.clf = LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", max_iter=2000)
        self.clf.fit(self.transform(idx, dom_true[idx]), y_all[idx])
        return self

    def transform(self, idx, doms):
        X = X_all[np.ix_(idx, self.cols)].copy()
        for dm in ("real", "sim"):
            m = doms == dm
            med, mu, sd = self.stats[dm]
            X[m] = (np.where(np.isnan(X[m]), med, X[m]) - mu) / sd
        return X

    def proba(self, Z):
        return self.clf.predict_proba(Z)[:, 1]


def ba(y, p, doms, dm):
    m = doms == dm
    yy, pp = y[m], p[m]
    rec = [(pp[yy == c] == c).mean() for c in (0, 1) if (yy == c).any()]
    return float(np.mean(rec)) if rec else np.nan


def macro(y, pred, doms):
    return (ba(y, pred, doms, "real") + ba(y, pred, doms, "sim")) / 2


def feats_for(model, idx):
    if model == "M1":
        return select_same(idx)
    return (list(FEATS), "none") if model == "M2" else ([f for f in S5 if f in FI], "none")


def choose_C(model, rep, fold, tr):
    preds = {C: np.empty(0) for C in C_GRID}
    ys = []
    for j in range(3):
        va = in_idx[(rep, fold, j)]
        itr = np.setdiff1d(tr, va)
        fs, _ = feats_for(model, itr)
        for C in C_GRID:
            pipe = DomainPipe().fit(itr, fs, C)
            preds[C] = np.r_[preds[C], (pipe.proba(pipe.transform(va, dom_route[va])) >= 0.5).astype(int)]
        ys.append(va)
    va_all = np.concatenate(ys)
    scores = {C: macro(y_all[va_all], preds[C], dom_true[va_all]) for C in C_GRID}
    best = max(scores.values())
    return next(C for C in C_GRID if scores[C] >= best - 1e-12), scores


# ---------------- 외부 CV ----------------
oof_rows, fold_rows, sel_rows, imp_rows, fits = [], [], [], [], {}
for (rep, fold), va in sorted(of_idx.items()):
    tr = np.setdiff1d(np.arange(len(df)), va)
    for model in ("M1", "M2", "M3"):
        C, _ = choose_C(model, rep, fold, tr)
        fs, fb = feats_for(model, tr)
        pipe = DomainPipe().fit(tr, fs, C)
        Z = pipe.transform(va, dom_route[va])
        p = pipe.proba(Z)
        pred = (p >= 0.5).astype(int)
        fits[f"{model}_r{rep:02d}_f{fold:02d}"] = {"C": C, "n_feat": len(fs), "selection_fallback": fb}
        for i, pi, yi in zip(va, p, pred):
            oof_rows.append(dict(run_id=f"claude_samedir_dev74", method=METHODS[model], split_version="mixed91_v1",
                                 repeat=rep, fold=fold, source=dom_true[i], file_name=df.file_name[i],
                                 y_true=y_all[i], p_success=pi, y_pred=yi, route_pred=dom_route[i],
                                 fallback_used="false"))
        r_ba, s_ba = ba(y_all[va], pred, dom_true[va], "real"), ba(y_all[va], pred, dom_true[va], "sim")
        fold_rows.append(dict(model=model, method=METHODS[model], repeat=rep, fold=fold, C=C, n_feat=len(fs),
                              n_train=len(tr), p_over_n=len(fs) / len(tr), selection_fallback=fb,
                              real_ba=r_ba, sim_ba=s_ba, primary=(r_ba + s_ba) / 2))
        if model == "M1":
            sel_rows.append({"repeat": rep, "fold": fold, **{f: int(f in fs) for f in FEATS}})
        if model in ("M1", "M2"):
            base = {"real": r_ba, "sim": s_ba}
            for f in FEATS:
                if f not in fs:
                    imp_rows.append(dict(model=model, repeat=rep, fold=fold, feature=f, selected=0,
                                         drop_primary=0.0, drop_real=0.0, drop_sim=0.0))
                    continue
                k = fs.index(f)
                drops = []
                for _ in range(N_SHUF):
                    Zp = Z.copy()
                    for dm in ("real", "sim"):
                        m = np.flatnonzero(dom_true[va] == dm)
                        Zp[m, k] = Zp[rng.permutation(m), k]
                    pp = (pipe.proba(Zp) >= 0.5).astype(int)
                    drops.append([base[dm] - ba(y_all[va], pp, dom_true[va], dm) for dm in ("real", "sim")])
                dr, dsim = np.mean(drops, axis=0)
                imp_rows.append(dict(model=model, repeat=rep, fold=fold, feature=f, selected=1,
                                     drop_primary=(dr + dsim) / 2, drop_real=dr, drop_sim=dsim))
    # 기준선: 도메인별 에피소드 번호(compare.py와 같은 정의), 상수
    num = np.array([int(Path(n).stem.rsplit("_", 1)[1]) for n in df.file_name])
    pred_num = np.empty(len(va), int)
    for dm in ("real", "sim"):
        mt, mv = tr[dom_true[tr] == dm], dom_true[va] == dm
        nm = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        nm.fit(num[mt].reshape(-1, 1), y_all[mt])
        pn = nm.predict_proba(num[va[mv]].reshape(-1, 1))[:, 1]
        pred_num[mv] = (pn >= 0.5).astype(int)
        for i, pi in zip(va[mv], pn):
            oof_rows.append(dict(run_id="claude_samedir_dev74", method="baseline_episode_number",
                                 split_version="mixed91_v1", repeat=rep, fold=fold, source=dm,
                                 file_name=df.file_name[i], y_true=y_all[i], p_success=pi, y_pred=int(pi >= 0.5),
                                 route_pred="", fallback_used=""))
    r_ba, s_ba = ba(y_all[va], pred_num, dom_true[va], "real"), ba(y_all[va], pred_num, dom_true[va], "sim")
    fold_rows.append(dict(model="B_num", method="baseline_episode_number", repeat=rep, fold=fold, n_train=len(tr),
                          real_ba=r_ba, sim_ba=s_ba, primary=(r_ba + s_ba) / 2))
    fold_rows.append(dict(model="B_const", method="baseline_constant", repeat=rep, fold=fold, n_train=len(tr),
                          real_ba=0.5, sim_ba=0.5, primary=0.5))
    if fold == 4:
        print(f"repeat {rep:02d} done", flush=True)

oof = pd.DataFrame(oof_rows)
fm = pd.DataFrame(fold_rows)
sel = pd.DataFrame(sel_rows)
imp = pd.DataFrame(imp_rows)
COLS = ["run_id", "method", "split_version", "repeat", "fold", "source", "file_name", "y_true", "p_success",
        "y_pred", "route_pred", "fallback_used"]
oof[oof.method == METHODS["M1"]][COLS].to_csv(OUT / "oof_predictions.csv", index=False, encoding="utf-8")
oof[COLS].to_csv(OUT / "oof_all_methods.csv", index=False, encoding="utf-8")
fm.to_csv(OUT / "metrics_by_fold.csv", index=False, encoding="utf-8-sig")

# ---------------- 요약 ----------------
LABEL = {"M1": "M1 같은 방향(주)", "M2": "M2 전체 32", "M3": "M3 Strict5", "B_const": "상수 기준선",
         "B_num": "에피소드 번호 기준선(참고)"}
ratio = np.mean([len(v) / (74 - len(v)) for v in of_idx.values()])


def nb_test(d):
    d = np.asarray(d) * 100
    n, mean = len(d), d.mean()
    se = np.sqrt((1 / n + ratio) * d.var(ddof=1))
    tv = mean / se if se > 1e-12 else np.nan
    return dict(mean_pp=mean, sd_pp=d.std(ddof=1), se_nb_pp=se, t=tv, p=2 * student_t.sf(abs(tv), n - 1),
                wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()))


summ = []
for m, g in fm.groupby("model", sort=False):
    r = dict(model=m, label=LABEL[m], method=g.method.iloc[0])
    for k in ("real_ba", "sim_ba", "primary"):
        r[f"{k}_mean"], r[f"{k}_sd"] = g[k].mean(), g[k].std(ddof=1)
    if m in METHODS or m == "B_num":
        meth = METHODS.get(m, "baseline_episode_number")
        o = oof[oof.method == meth]
        per_rep = []
        for rep, go in o.groupby("repeat"):
            yy, pp, dd = go.y_true.to_numpy(), go.y_pred.to_numpy(), go.source.to_numpy()
            per_rep.append((ba(yy, pp, dd, "real"), ba(yy, pp, dd, "sim")))
        per_rep = np.array(per_rep)
        r["pooled_primary_mean"], r["pooled_primary_sd"] = per_rep.mean(1).mean(), per_rep.mean(1).std(ddof=1)
        r["pooled_real_ba"], r["pooled_sim_ba"] = per_rep[:, 0].mean(), per_rep[:, 1].mean()
        for dm in ("real", "sim"):
            od = o[o.source == dm]
            r[f"{dm}_acc"] = (od.y_true == od.y_pred).mean()
            for a in (0, 1):
                for b in (0, 1):
                    r[f"{dm}_cm_{a}{b}"] = int(((od.y_true == a) & (od.y_pred == b)).sum())
    if m in METHODS:
        r["n_feat_mean"], r["p_over_n_mean"] = g.n_feat.mean(), g.p_over_n.mean()
        r["C_mode"] = g.C.mode().iloc[0]
    summ.append(r)
summ = pd.DataFrame(summ)
summ.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")

piv = fm.pivot_table(index=["repeat", "fold"], columns="model", values="primary")
tests = {f"{a}-{b}": nb_test(piv[a] - piv[b]) for a, b in (("M1", "M2"), ("M1", "M3"), ("M2", "M3"),
                                                           ("M1", "B_const"), ("M1", "B_num"))}
pd.DataFrame(tests).T.to_csv(OUT / "paired_tests.csv", encoding="utf-8-sig")

freq = sel[FEATS].mean().sort_values(ascending=False)
selfreq = pd.DataFrame({"feature": freq.index, "select_rate": freq.values,
                        "timing": ["놓은 뒤(결과)" if f in POST else "놓기 전/운반(원인)" for f in freq.index]})
selfreq.to_csv(OUT / "selection_frequency.csv", index=False, encoding="utf-8-sig")
# 선택 일치도: fold 쌍 사이 Jaccard 평균
S = sel[FEATS].to_numpy(bool)
jac = [(S[i] & S[j]).sum() / max((S[i] | S[j]).sum(), 1) for i in range(len(S)) for j in range(i + 1, len(S))]

impm = imp.groupby(["model", "feature"])[["drop_primary", "drop_real", "drop_sim", "selected"]].mean().reset_index()
impm = impm.rename(columns={"selected": "select_rate"}).sort_values(["model", "drop_primary"], ascending=[True, False])
impm.to_csv(OUT / "permutation_importance.csv", index=False, encoding="utf-8-sig")

m1f = fm[fm.model == "M1"]
meta = dict(seed=SEED, c_grid=C_GRID, route_rule=f"median(diff(timestamp)) < {ROUTE_DT}s → real, else sim",
            route_correct=f"{route_ok}/74", median_dt_by_source=df.groupby("source").median_dt.agg(["min", "max"]).to_dict(),
            features=FEATS, dropped_zero_var=dropped, n_outer_folds=len(of_idx), test_train_ratio=ratio,
            m1_n_feat=dict(mean=m1f.n_feat.mean(), min=int(m1f.n_feat.min()), max=int(m1f.n_feat.max())),
            m1_selection_fallback=m1f.selection_fallback.value_counts().to_dict(),
            m1_selection_jaccard_mean=float(np.mean(jac)),
            m1_p_over_n=dict(mean=m1f.p_over_n.mean(), max=m1f.p_over_n.max()),
            C_counts={m: fm[fm.model == m].C.value_counts().sort_index().to_dict() for m in METHODS},
            paired_tests=tests, imputation="per-domain train median (해당 도메인 값이 모두 결측이면 훈련 전체 중앙값)",
            scaler="per-domain mean/sd on outer train (true source); validation uses route_pred",
            holdout_used=False)
with open(OUT / "run_meta.json", "w", encoding="utf-8") as fh:
    json.dump(meta, fh, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

with open(OUT / "summary.txt", "w", encoding="utf-8") as fh:
    fh.write(f"route_correct: {route_ok}/74\n")
    fh.write(summ[["label", "real_ba_mean", "real_ba_sd", "sim_ba_mean", "sim_ba_sd", "primary_mean", "primary_sd",
                   "pooled_primary_mean", "pooled_primary_sd"]].round(3).to_string() + "\n\n")
    fh.write(pd.DataFrame(tests).T.round(3).to_string() + "\n\n")
    fh.write("M1 selection freq:\n" + selfreq.round(2).to_string() + "\n\n")
    fh.write("permutation importance:\n" + impm.round(4).to_string() + "\n\n")
    for k in ("m1_n_feat", "m1_selection_fallback", "m1_selection_jaccard_mean", "m1_p_over_n", "C_counts"):
        fh.write(f"{k}: {meta[k]}\n")
print(open(OUT / "summary.txt", encoding="utf-8").read())

# ---------------- 그림 ----------------
for fp in font_manager.findSystemFonts():
    if any(k in fp.lower() for k in ("malgun", "notosanscjk", "nanumgothic")):
        font_manager.fontManager.addfont(fp)
plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, RED, GREEN, GRAY, INK, INK2, GRID = ("#257de0", "#f47230", "#ec4647", "#00b894", "#9a9a9a",
                                                   "#191919", "#666666", "#e6e6e6")


def style(ax):
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(colors=INK2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# fig1
order = ["M1", "M2", "M3", "B_num", "B_const"]
fig, ax = plt.subplots(figsize=(9, 4.8))
data = [fm[fm.model == m].primary.to_numpy() for m in order]
bp = ax.boxplot(data, widths=0.5, patch_artist=True, medianprops=dict(color=INK, lw=2), showmeans=True,
                meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor=INK, ms=6))
for patch, c in zip(bp["boxes"], [BLUE, "#b6d5f8", "#b6d5f8", "#f5c6a8", "#dddddd"]):
    patch.set_facecolor(c)
for i, d in enumerate(data, 1):
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=6, color=INK2, alpha=0.4, zorder=3)
ax.axhline(0.5, color=RED, lw=1, ls="--")
ax.set_xticks(range(1, len(order) + 1))
ax.set_xticklabels([LABEL[m] for m in order], fontsize=9)
ax.set_ylabel("주 지표 = (real BA + sim BA) / 2", color=INK)
ax.set_title("외부 검증 fold 100개(20반복 × 5)의 주 지표 · dev 74개만 · ◇ = 평균 · 점선 = 0.5",
             color=INK, fontsize=10, loc="left")
style(ax)
fig.tight_layout()
fig.savefig(OUT / "fig1_primary_metric_box.png", dpi=150)
plt.close(fig)

# fig2
top = impm[impm.model == "M2"].sort_values("drop_primary", ascending=False).feature.tolist()
fig, axes = plt.subplots(1, 2, figsize=(14, 0.3 * len(top) + 2), sharey=True)
y = np.arange(len(top))
for ax, dm in zip(axes, ("real", "sim")):
    for off, m, c in ((-0.2, "M1", BLUE), (0.2, "M2", GRAY)):
        v = impm[impm.model == m].set_index("feature").reindex(top)[f"drop_{dm}"]
        ax.barh(y + off, v, height=0.38, color=c, label=LABEL[m])
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel(f"{dm} BA 감소량 (특징을 도메인 안에서 섞었을 때, 20회 × fold 100개 평균; 미선택 = 0)",
                  color=INK, fontsize=8.5)
    ax.set_title(dm, color=INK, loc="left")
    style(ax)
axes[0].set_yticks(y)
axes[0].set_yticklabels([f"{f}{' (결과)' if f in POST else ''}" for f in top], fontsize=8)
axes[0].invert_yaxis()
axes[1].legend(frameon=False, fontsize=9, loc="lower right")
fig.suptitle("순열 중요도: M1(같은 방향) vs M2(전체 32)", color=INK, fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "fig2_permutation_importance.png", dpi=150)
plt.close(fig)

# fig3: 가장 자주 선택된 4개 (동률이면 M1 중요도 순)
imp1 = impm[impm.model == "M1"].set_index("feature").drop_primary
top4 = sorted(FEATS, key=lambda f: (-freq[f], -imp1[f]))[:4]
Zd = df[top4].groupby(df.source).transform(lambda c: (c - c.mean()) / c.std())
m1o = oof[oof.method == METHODS["M1"]]
maj = m1o.groupby(["source", "file_name"]).y_pred.mean().rename("vote").reset_index()
dfv = df.merge(maj, on=["source", "file_name"], how="left")
err = ((dfv.vote >= 0.5).astype(int) != dfv.label).to_numpy()
pairs = [(a, b) for i, a in enumerate(top4) for b in top4[i + 1:]]
fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
for ax, (a, b) in zip(axes.ravel(), pairs):
    for dm, mk in (("real", "o"), ("sim", "^")):
        for lab, c in ((1, BLUE), (0, RED)):
            m = (df.source == dm).to_numpy() & (df.label == lab).to_numpy()
            ax.scatter(Zd[a][m], Zd[b][m], marker=mk, s=40, color=c, alpha=0.8, edgecolor="white", lw=0.6,
                       label=f"{dm} {'성공' if lab else '실패'}")
    ax.scatter(Zd[a][err], Zd[b][err], s=150, facecolor="none", edgecolor=INK, lw=1.2, label="M1 다수결 오분류")
    ax.axhline(0, color=GRID, lw=1)
    ax.axvline(0, color=GRID, lw=1)
    ax.set_xlabel(f"{a} (도메인별 z)", color=INK, fontsize=8.5)
    ax.set_ylabel(f"{b} (도메인별 z)", color=INK, fontsize=8.5)
    style(ax)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=5)
fig.suptitle(f"M1에서 가장 자주 선택된 특징 4개의 산점도 (dev 74개, 도메인별 z-점수 · ○ = 20반복 OOF 다수결 오분류 {err.sum()}개)",
             color=INK, fontsize=11, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "fig3_scatter_top_features.png", dpi=150)
plt.close(fig)

# fig4
fig, ax = plt.subplots(figsize=(9, 0.28 * len(FEATS) + 1.6))
y = np.arange(len(selfreq))
ax.barh(y, selfreq.select_rate, color=[ORANGE if f in POST else BLUE for f in selfreq.feature], height=0.7)
ax.set_yticks(y)
ax.set_yticklabels([f"{f}{' (결과)' if f in POST else ''}" for f in selfreq.feature], fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("외부 훈련 fold 100개 중 M1 규칙으로 선택된 비율 (주황 = 놓은 뒤 특징)", color=INK, fontsize=9)
ax.set_title(f"M1 특징 선택 빈도 · 선택 수 평균 {m1f.n_feat.mean():.1f}개 · fold 쌍 Jaccard 평균 {np.mean(jac):.2f}",
             color=INK, fontsize=10, loc="left")
style(ax)
fig.tight_layout()
fig.savefig(OUT / "fig4_selection_frequency.png", dpi=150)
plt.close(fig)
print("saved to", OUT)
