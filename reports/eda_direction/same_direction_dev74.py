"""real과 sim에서 성공-실패 방향이 같은 특징 추출 (dev 74개만, 모델 학습 없음).

실행(저장소 루트에서, 먼저 cohens_d_real_vs_sim.py와 strict5_direction_real_vs_sim.py를 돌린다):
  python reports/eda_direction/same_direction_dev74.py [분할 폴더]
분할 폴더 기본값: shared/splits/mixed91_v1 (episodes.csv, outer_folds.csv)
출력: reports/eda_direction/out_same_direction/

- 계산은 split_role=dev(74개)만. holdout 17개는 쓰지 않는다. 91개 값은 참고 열로만 붙인다.
- 등급(dev 74 기준, d와 Cliff 둘 다의 부트스트랩 95% CI):
    A = 부호 같음 + 두 도메인 모두 CI가 0을 안 넘음
    B = 부호 같음 + 한 도메인만 CI가 0을 안 넘음
    C = 부호 같음 + 두 도메인 모두 미정
    X = 부호 반대
- 우연 기대치: 도메인 안에서 라벨을 섞어(1000회) 같은 부호 수와 '양쪽 유의 + 같은 부호' 수의 분포를 본다.
  순열에서는 부트스트랩 대신 d의 근사 표준오차 기준(|d| > 1.96·SE)을 쓴다.
- fold 안정성: 100개 외부 훈련셋(같은 repeat에서 해당 fold를 뺀 dev) 각각에서 d_real, d_sim 부호가 같은 비율.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLITS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "shared" / "splits" / "mixed91_v1"
OUT = HERE / "out_same_direction"
OUT.mkdir(exist_ok=True)
N_BOOT, N_PERM = 2000, 1000
rng = np.random.default_rng(0)

S5 = ["approach_track_err_std", "novel_finger_sync_at_grasplift_mean", "novel_lift_closure_slope",
      "carry_right_vy_mean", "novel_post_release_omega_max"]
POST = {"post_speed_ratio", "post_disp", "post_reclose_max", "novel_post_release_omega_max"}

f27 = pd.read_csv(HERE / "out" / "episode_features.csv", encoding="utf-8-sig")
s5 = pd.read_csv(HERE / "out_strict5" / "A_episode_values.csv", encoding="utf-8-sig")
feat = f27.merge(s5[["domain", "file", *S5]], on=["domain", "file"], how="left")
feat["y"] = (feat.label == "success").astype(int)
ep = pd.read_csv(SPLITS / "episodes.csv").rename(columns={"source": "domain", "file_name": "file"})
feat = feat.merge(ep[["domain", "file", "label", "split_role"]].rename(columns={"label": "y_split"}),
                  on=["domain", "file"], how="left")
assert feat.split_role.notna().all(), "분할 파일에 없는 에피소드가 있음"
assert (feat.y == feat.y_split).all(), "라벨 불일치"
F27 = [c for c in f27.columns if c not in ("domain", "label", "file", "arm", "y")]
FEATS = [c for c in F27 + S5 if feat.groupby("domain")[c].std().min() > 0]
dev = feat[feat.split_role == "dev"].reset_index(drop=True)


def cohens_d(s, f):
    s, f = s[~np.isnan(s)], f[~np.isnan(f)]
    if len(s) < 2 or len(f) < 2:
        return np.nan
    sp = np.sqrt(((len(s) - 1) * s.var(ddof=1) + (len(f) - 1) * f.var(ddof=1)) / (len(s) + len(f) - 2))
    return (s.mean() - f.mean()) / sp if sp > 0 else np.nan


def cliffs(s, f):
    s, f = s[~np.isnan(s)], f[~np.isnan(f)]
    return np.sign(s[:, None] - f[None, :]).mean()


def boot(s, f):
    s, f = s[~np.isnan(s)], f[~np.isnan(f)]
    ds, cs = [], []
    for _ in range(N_BOOT):
        bs, bf = rng.choice(s, len(s)), rng.choice(f, len(f))
        ds.append(cohens_d(bs, bf))
        cs.append(cliffs(bs, bf))
    return np.nanpercentile(ds, [2.5, 97.5]), np.nanpercentile(cs, [2.5, 97.5])


def auc(pos, neg):
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    d = pos[:, None] - neg[None, :]
    return (d > 0).mean() + 0.5 * (d == 0).mean()


def split(df, dom, n):
    sub = df[df.domain == dom]
    return sub.loc[sub.y == 1, n].to_numpy(float), sub.loc[sub.y == 0, n].to_numpy(float)


rows = []
for n in FEATS:
    r = {"feature": n, "timing": "놓은 뒤(결과)" if n in POST else "놓기 전/운반(원인)",
         "group": "Strict5" if n in S5 else "공통27"}
    for dom in ("real", "sim"):
        s, f = split(dev, dom, n)
        (dl, dh), (cl, ch) = boot(s, f)
        r.update({f"d_{dom}": cohens_d(s, f), f"d_lo_{dom}": dl, f"d_hi_{dom}": dh,
                  f"cliff_{dom}": cliffs(s, f), f"c_lo_{dom}": cl, f"c_hi_{dom}": ch,
                  f"sig_{dom}": bool(((dl > 0) or (dh < 0)) and ((cl > 0) or (ch < 0)))})
        s91, f91 = split(feat, dom, n)
        r[f"d91_{dom}"] = cohens_d(s91, f91)
    a = auc(dev.loc[dev.domain == "real", n].to_numpy(float), dev.loc[dev.domain == "sim", n].to_numpy(float))
    r["domain_auc"] = max(a, 1 - a)
    rows.append(r)
t = pd.DataFrame(rows)
t["same_sign"] = (np.sign(t.d_real) == np.sign(t.d_sim)) & (np.sign(t.cliff_real) == np.sign(t.cliff_sim))
t["same_sign_91"] = np.sign(t.d91_real) == np.sign(t.d91_sim)
t["tier"] = np.where(~t.same_sign, "X 부호 반대",
             np.where(t.sig_real & t.sig_sim, "A 양쪽 확정",
             np.where(t.sig_real | t.sig_sim, "B 한쪽 확정", "C 양쪽 미정")))

# ---------- fold 안정성 (100개 외부 훈련셋) ----------
of = pd.read_csv(SPLITS / "outer_folds.csv").rename(columns={"source": "domain", "file_name": "file"})
key = dev.domain + "/" + dev.file
stab = {n: [] for n in FEATS}
for (rep, fold), g in of.groupby(["repeat", "fold"]):
    valid = set(g.domain + "/" + g.file)
    tr = dev[~key.isin(valid)]
    for n in FEATS:
        dr, ds = cohens_d(*split(tr, "real", n)), cohens_d(*split(tr, "sim", n))
        stab[n].append((np.sign(dr) == np.sign(ds), np.sign(dr), np.sign(ds)))
n_folds = len(of.groupby(["repeat", "fold"]))
t["fold_same_sign_rate"] = [np.mean([x[0] for x in stab[n]]) for n in t.feature]
t["fold_real_sign_keep"] = [np.mean([x[1] == np.sign(r) for x in stab[n]]) for n, r in zip(t.feature, t.d_real)]
t["fold_sim_sign_keep"] = [np.mean([x[2] == np.sign(s) for x in stab[n]]) for n, s in zip(t.feature, t.d_sim)]


# ---------- 우연 기대치 (라벨 순열) ----------
def se_d(d, n1, n2):
    return np.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2)))


def counts(df):
    same, both = 0, 0
    for n in FEATS:
        sig, sg = [], []
        for dom in ("real", "sim"):
            s, f = split(df, dom, n)
            d = cohens_d(s, f)
            s, f = s[~np.isnan(s)], f[~np.isnan(f)]
            sig.append(abs(d) > 1.96 * se_d(d, len(s), len(f)))
            sg.append(np.sign(d))
        same += sg[0] == sg[1]
        both += (sg[0] == sg[1]) and all(sig)
    return same, both


obs_same, obs_both_approx = counts(dev)
null = []
for _ in range(N_PERM):
    p = dev.copy()
    for dom in ("real", "sim"):
        m = p.domain == dom
        p.loc[m, "y"] = rng.permutation(p.loc[m, "y"].to_numpy())
    null.append(counts(p))
null = np.array(null)

order = {"A 양쪽 확정": 0, "B 한쪽 확정": 1, "C 양쪽 미정": 2, "X 부호 반대": 3}
t = t.assign(o=t.tier.map(order), m=np.minimum(t.d_real.abs(), t.d_sim.abs())).sort_values(
    ["o", "fold_same_sign_rate", "m"], ascending=[True, False, False]).drop(columns=["o", "m"])
cols = ["tier", "feature", "group", "timing", "d_real", "d_lo_real", "d_hi_real", "d_sim", "d_lo_sim", "d_hi_sim",
        "cliff_real", "c_lo_real", "c_hi_real", "cliff_sim", "c_lo_sim", "c_hi_sim", "sig_real", "sig_sim",
        "fold_same_sign_rate", "fold_real_sign_keep", "fold_sim_sign_keep", "domain_auc", "d91_real", "d91_sim",
        "same_sign_91"]
t[cols].to_csv(OUT / "same_direction_dev74.csv", index=False, encoding="utf-8-sig")

summ = {
    "dev_n": dev.groupby(["domain", "y"]).size().to_dict(),
    "n_features": len(FEATS),
    "tier_counts": t.tier.value_counts().to_dict(),
    "same_sign_obs(d와 Cliff 모두)": int(t.same_sign.sum()),
    "same_sign_obs(d만, 순열 비교용)": int(obs_same),
    "null_same_sign_mean_95": (null[:, 0].mean(), tuple(np.percentile(null[:, 0], [2.5, 97.5]))),
    "p_same_sign_ge_obs": float((null[:, 0] >= obs_same).mean()),
    "both_sig_same_obs(근사SE)": int(obs_both_approx),
    "null_both_sig_same_mean_95": (null[:, 1].mean(), tuple(np.percentile(null[:, 1], [2.5, 97.5]))),
    "p_both_sig_same_ge_obs": float((null[:, 1] >= obs_both_approx).mean()),
    "n_outer_folds": n_folds,
}
with open(OUT / "summary.txt", "w", encoding="utf-8") as fh:
    for k, v in summ.items():
        fh.write(f"{k}: {v}\n")
    fh.write("\n" + t[["tier", "feature", "timing", "d_real", "d_sim", "cliff_real", "cliff_sim", "sig_real", "sig_sim",
                       "fold_same_sign_rate", "domain_auc", "d91_real", "d91_sim"]].round(2).to_string() + "\n")
print(open(OUT / "summary.txt", encoding="utf-8").read())

# ---------- 그림 ----------
for fp in font_manager.findSystemFonts():
    if any(k in fp for k in ("malgun", "NotoSansCJK", "NanumGothic", "AppleGothic")):
        font_manager.fontManager.addfont(fp)
plt.rcParams["font.family"] = ["Malgun Gothic", "Noto Sans CJK JP", "NanumGothic", "AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

y = np.arange(len(t))
fig, axes = plt.subplots(1, 2, figsize=(14, 0.3 * len(t) + 2.4), sharey=True, gridspec_kw={"width_ratios": [2, 1]})
ax = axes[0]
for off, dom, colr in ((-0.17, "real", BLUE), (0.17, "sim", ORANGE)):
    ax.hlines(y + off, t[f"d_lo_{dom}"], t[f"d_hi_{dom}"], color=colr, lw=2, alpha=0.55)
    sig = t[f"sig_{dom}"].to_numpy()
    v = t[f"d_{dom}"].to_numpy()
    ax.scatter(v[sig], (y + off)[sig], color=colr, s=38, edgecolor="white", lw=1.2, zorder=3, label=f"{dom} (확정)")
    ax.scatter(v[~sig], (y + off)[~sig], facecolor="white", edgecolor=colr, s=38, lw=1.5, zorder=3,
               label=f"{dom} (미정)")
ax.axvline(0, color=INK2, lw=1)
ax.set_xlabel("Cohen's d, dev 74개 (+ = 성공 쪽이 큼) · 선 = 부트스트랩 95% CI · 확정 = d와 Cliff 둘 다 CI가 0을 안 넘음",
              color=INK, fontsize=8.5)
ax.set_yticks(y)
ax.set_yticklabels([f"〈{r.tier[0]}〉 {r.feature}{' (결과)' if r.feature in POST else ''}" for _, r in t.iterrows()],
                   fontsize=8, color=INK)
ax.invert_yaxis()
for b in np.flatnonzero(t.tier.to_numpy()[1:] != t.tier.to_numpy()[:-1]):
    for a2 in axes:
        a2.axhline(b + 0.5, color=INK2, lw=0.8, ls=":")
ax2 = axes[1]
ax2.barh(y, t.fold_same_sign_rate, color="#b6d5f8", height=0.65)
ax2.axvline(0.5, color=INK2, lw=1, ls="--")
ax2.set_xlim(0, 1)
ax2.set_xlabel(f"외부 훈련 fold {n_folds}개에서 real·sim 부호가 같은 비율", color=INK, fontsize=8.5)
for a2 in axes:
    for s_ in ("top", "right"):
        a2.spines[s_].set_visible(False)
    a2.grid(color=GRID, lw=0.8)
    a2.set_axisbelow(True)
    a2.tick_params(colors=INK2)
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower center", ncol=4)
fig.suptitle("real·sim 같은 방향 특징 (dev 74개: real 23/17, sim 13/21 성공/실패). "
             "A 양쪽 확정 · B 한쪽 확정 · C 양쪽 미정 · X 부호 반대", color=INK, fontsize=11, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "fig_same_direction_dev74.png", dpi=150)
plt.close(fig)
print("saved to", OUT)
