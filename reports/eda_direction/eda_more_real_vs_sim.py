"""추가 EDA 4종 (모델 학습 없음): real vs sim, 성공 vs 실패.
 1) 놓기 시각 정렬 평균 궤적 + 95% CI
 2) 특징별 도메인 판별 AUC (real vs sim) 와 도메인 안 라벨 AUC 비교
 3) Strict5 5개의 ECDF + KS 통계량(순열 p)
 4) 도메인×라벨로 색칠한 PCA (전체 표준화 / 도메인별 표준화)

실행(저장소 루트에서): python reports/eda_direction/eda_more_real_vs_sim.py
먼저 cohens_d_real_vs_sim.py(out/episode_features.csv)와 strict5_direction_real_vs_sim.py(out_strict5/A_episode_values.csv)를 돌려야 한다.
전처리(활성 팔, 거울 변환, 10Hz, 닫힘 정규화, 놓기 검출)는 cohens_d_real_vs_sim.py와 같다.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "out_more"
OUT.mkdir(exist_ok=True)
DS = ROOT / "dataset"


def find_real_dir(ds):
    """real2sim 열 형식 폴더가 있으면 그것을, 없으면 원본 real 폴더를 쓴다(read_csv_simfmt가 열 이름을 맞춘다)."""
    p = ds / "26_2_machinelearning_1st_data_real2sim_fmt"
    return p if p.exists() else ds / "26_2_machinelearning_1st_data_real"


def read_csv_simfmt(path):
    """real 원본 열 이름(state.*, l_hand_*)이면 sim 열 형식(observation.state.*, left_*)으로 바꿔 읽는다.
    엄지 대응(thumb_p→thumb, thumb_y→thumb_aux)은 가정이지만 이 분석은 엄지를 쓰지 않는다."""
    df = pd.read_csv(path)
    if any(c.startswith("observation.state.") for c in df.columns):
        return df
    ren = {}
    for c in df.columns:
        for pre_old, pre_new in (("state.", "observation.state."), ("action.", "action.")):
            if c.startswith(pre_old):
                name = c[len(pre_old):]
                m = re.match(r"([lr])_hand_(.+)$", name)
                if m:
                    side = "left" if m.group(1) == "l" else "right"
                    f = {"thumb_p": "thumb", "thumb_y": "thumb_aux"}.get(m.group(2), m.group(2))
                    name = f"{side}_{f}"
                ren[c] = pre_new + name
    return df.rename(columns=ren)


DOMAINS = {"real": find_real_dir(DS), "sim": DS / "26_2_machinelearning_2nd_data_sim"}
JOINTS = ["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"]
MIRROR = {"sh_r", "sh_y", "wr_y", "wr_r"}
FINGERS = ["index", "middle", "ring", "pinky"]
DT, SUST = 0.1, 3
rng = np.random.default_rng(0)

for fp in font_manager.findSystemFonts():
    if any(k in fp for k in ("malgun", "NotoSansCJK", "NanumGothic", "AppleGothic")):
        font_manager.fontManager.addfont(fp)
plt.rcParams["font.family"] = ["Malgun Gothic", "Noto Sans CJK JP", "NanumGothic", "AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, RED, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#ec4647", "#00b894", "#191919", "#666666", "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------------- 1) 놓기 정렬 궤적 ----------------
def col(df, kind, side, name):
    pre = "observation.state." if kind == "state" else "action."
    c = pre + (f"{side[0]}_{name}" if name in JOINTS else f"{side}_{name}")
    return df[c].astype(float).to_numpy() if c in df.columns else None


def runs(mask):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


REL = np.round(np.arange(-4.0, 2.0 + 1e-9, DT), 1)   # 놓기 기준 상대 시각(초)
SIGNALS = {"closure": "손 닫힘 (에피소드 내 0~1 정규화)", "speed": "팔 관절 속력 ‖dq/dt‖ (rad/s)",
           "el_p": "팔꿈치 el_p (rad)", "sh_p": "어깨 sh_p (rad)", "wr_p": "손목 wr_p (rad)",
           "track": "추종오차 ‖action − state‖ (rad)"}


def aligned(path):
    df = read_csv_simfmt(path)
    t = df["timestamp"].astype(float).to_numpy()
    t = t - t[0]
    grid = np.arange(0, t[-1] + 1e-9, DT)
    fin = {s: np.mean([col(df, "state", s, f) for f in FINGERS], axis=0) for s in ("left", "right")}
    side = max(fin, key=lambda s: np.ptp(fin[s]))
    sg = {j: (-1.0 if side == "right" and j in MIRROR else 1.0) for j in JOINTS}
    q = np.stack([np.interp(grid, t, sg[j] * col(df, "state", side, j)) for j in JOINTS], 1)
    a = np.stack([np.interp(grid, t, sg[j] * col(df, "action", side, j)) for j in JOINTS], 1)
    c = np.interp(grid, t, fin[side])
    c = (c - c.min()) / max(np.ptp(c), 1e-9)
    closed = [r for r in runs(c >= 0.55) if r[1] - r[0] >= SUST]
    if not closed:
        return None
    opens = [r for r in runs(c <= 0.25) if r[1] - r[0] >= SUST and r[0] >= closed[-1][1]]
    if not opens:
        return None
    tr = grid[opens[0][0]]
    sig = {"closure": c, "speed": np.linalg.norm(np.gradient(q, DT, axis=0), axis=1),
           "el_p": q[:, 3], "sh_p": q[:, 0], "wr_p": q[:, 5], "track": np.linalg.norm(a - q, axis=1)}
    rel = grid - tr
    return {k: np.interp(REL, rel, v, left=np.nan, right=np.nan) for k, v in sig.items()}


traj = {}  # (dom, label) -> {signal: array[n_ep, len(REL)]}
for dom, base in DOMAINS.items():
    for lab in ("success", "fail"):
        eps = [aligned(p) for p in sorted((base / lab).glob("*.csv"))]
        eps = [e for e in eps if e is not None]
        traj[(dom, lab)] = {k: np.array([e[k] for e in eps]) for k in SIGNALS}

fig, axes = plt.subplots(len(SIGNALS), 2, figsize=(12, 2.3 * len(SIGNALS)), sharex=True)
traj_rows = []
for ci, dom in enumerate(DOMAINS):
    for ri, (k, title) in enumerate(SIGNALS.items()):
        ax = axes[ri, ci]
        stats = {}
        for lab, colr in (("success", BLUE), ("fail", RED)):
            X = traj[(dom, lab)][k]
            n = np.sum(~np.isnan(X), axis=0)
            m = np.nanmean(X, axis=0)
            se = np.nanstd(X, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
            ok = n >= 5
            m, se = np.where(ok, m, np.nan), np.where(ok, se, np.nan)
            ax.plot(REL, m, color=colr, lw=2, label=f"{'성공' if lab == 'success' else '실패'} (n={len(X)})")
            ax.fill_between(REL, m - 1.96 * se, m + 1.96 * se, color=colr, alpha=0.15, lw=0)
            stats[lab] = (m, se)
        # 두 평균의 차가 Welch 기준 |z|>2 인 구간 표시 (다중비교 보정 없음, 참고용)
        z = (stats["success"][0] - stats["fail"][0]) / np.sqrt(stats["success"][1] ** 2 + stats["fail"][1] ** 2)
        sig = np.abs(z) > 2
        ymin = ax.get_ylim()[0]
        ax.scatter(REL[sig], np.full(sig.sum(), ymin), marker="|", color=INK, s=40)
        for w0, w1, wname in ((-1.0, 0.0, "놓기 직전 1s"), (0.0, 1.0, "놓은 뒤 1s")):
            msk = (REL >= w0) & (REL < w1)
            traj_rows.append(dict(domain=dom, signal=k, window=wname,
                                  sig_bins=int(sig[msk].sum()), bins=int(msk.sum()),
                                  mean_diff=float(np.nanmean(stats["success"][0][msk] - stats["fail"][0][msk]))))
        ax.axvline(0, color=INK2, lw=1, ls="--")
        ax.axvspan(-1, 0, color="#fff4e0", zorder=0)
        if ri == 0:
            ax.set_title(f"{dom}  ({'왼팔 30Hz' if dom == 'real' else '오른팔→거울, 약 9.3Hz'}; 10Hz로 보간)",
                         color=INK, fontsize=10, loc="left")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        if ci == 0:
            ax.set_ylabel(title, color=INK, fontsize=8)
        style(ax)
for ax in axes[-1]:
    ax.set_xlabel("놓기 시각 기준 시간 (초)  ·  음영 = 놓기 직전 1초  ·  아래 | = 성공-실패 차 |z|>2 (보정 없음)",
                  color=INK, fontsize=8)
fig.suptitle("놓기 시각 정렬 평균 궤적 ± 95% CI (파랑 성공 / 빨강 실패)", color=INK, fontsize=12, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "fig1_release_aligned_trajectories.png", dpi=150)
plt.close(fig)
pd.DataFrame(traj_rows).to_csv(OUT / "traj_window_summary.csv", index=False, encoding="utf-8-sig")

# ---------------- 특징표 합치기 ----------------
f27 = pd.read_csv(HERE / "out" / "episode_features.csv", encoding="utf-8-sig")
s5 = pd.read_csv(HERE / "out_strict5" / "A_episode_values.csv", encoding="utf-8-sig")
S5 = ["approach_track_err_std", "novel_finger_sync_at_grasplift_mean", "novel_lift_closure_slope",
      "carry_right_vy_mean", "novel_post_release_omega_max"]
f27["y"] = (f27.label == "success").astype(int)
feat = f27.merge(s5[["domain", "file", *S5]], on=["domain", "file"], how="left")
F27 = [c for c in f27.columns if c not in ("domain", "label", "file", "arm", "y")]
FEATS = [c for c in F27 + S5 if feat[c].std() > 0 and feat.groupby("domain")[c].std().min() > 0]


def auc(pos, neg):
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    d = pos[:, None] - neg[None, :]
    return ((d > 0).mean() + 0.5 * (d == 0).mean())


def family(n):
    if n in S5:
        return "Strict5"
    for p, fam in (("pre_posture", "놓기 직전 자세"), ("delta_posture", "잡기→놓기 자세 변화"), ("pre_wrist", "손목 흔들림"),
                   ("pre_", "놓기 직전 속도·정지"), ("transport", "운반"), ("carry", "운반"), ("track", "추종오차"),
                   ("post", "놓은 뒤(결과)")):
        if n.startswith(p):
            return fam
    return "기타"


# ---------------- 2) 도메인 판별 AUC ----------------
rows = []
for n in FEATS:
    a_dom = auc(feat.loc[feat.domain == "real", n].to_numpy(float), feat.loc[feat.domain == "sim", n].to_numpy(float))
    r = dict(feature=n, family=family(n), domain_auc=max(a_dom, 1 - a_dom))
    for dom in DOMAINS:
        sub = feat[feat.domain == dom]
        a = auc(sub.loc[sub.y == 1, n].to_numpy(float), sub.loc[sub.y == 0, n].to_numpy(float))
        r[f"label_auc_{dom}"] = max(a, 1 - a)
        r[f"label_dir_{dom}"] = "+" if a >= 0.5 else "−"
    rows.append(r)
dauc = pd.DataFrame(rows).sort_values("domain_auc", ascending=False)
dauc.to_csv(OUT / "domain_auc.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(9, 0.28 * len(dauc) + 1.8))
y = np.arange(len(dauc))
ax.barh(y, dauc.domain_auc - 0.5, left=0.5, color="#b6d5f8", height=0.7, label="도메인 판별 AUC (real vs sim)")
ax.scatter(dauc.label_auc_real, y, color=BLUE, s=28, zorder=3, label="라벨 AUC, real 안")
ax.scatter(dauc.label_auc_sim, y, color=ORANGE, s=28, zorder=3, marker="D", label="라벨 AUC, sim 안")
ax.axvline(0.8, color=RED, lw=1, ls="--")
ax.text(0.805, -0.9, "0.8 (설계안 경고선)", color=RED, fontsize=8)
ax.set_yticks(y)
ax.set_yticklabels([f"[{r.family}] {r.feature}" for _, r in dauc.iterrows()], fontsize=7.5, color=INK)
ax.invert_yaxis()
ax.set_xlim(0.5, 1.0)
ax.set_xlabel("AUC (0.5 = 구분 못 함, 1 = 완벽 구분; 방향 무관하게 max(AUC, 1−AUC))", color=INK, fontsize=9)
ax.set_title("특징 하나가 도메인을 얼마나 드러내나 vs 성공/실패를 얼마나 가르나", color=INK, fontsize=11, loc="left")
style(ax)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig2_domain_auc.png", dpi=150)
plt.close(fig)


# ---------------- 3) ECDF + KS ----------------
def ks(a, b):
    a, b = np.sort(a[~np.isnan(a)]), np.sort(b[~np.isnan(b)])
    xs = np.concatenate([a, b])
    return np.max(np.abs(np.searchsorted(a, xs, side="right") / len(a) - np.searchsorted(b, xs, side="right") / len(b)))


def ks_perm(a, b, n=2000):
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    obs, pool = ks(a, b), np.concatenate([a, b])
    cnt = 0
    for _ in range(n):
        p = rng.permutation(pool)
        cnt += ks(p[:len(a)], p[len(a):]) >= obs - 1e-12
    return obs, (cnt + 1) / (n + 1)


KO5 = {"approach_track_err_std": "접근 중 추종오차 변동", "novel_finger_sync_at_grasplift_mean": "잡기·들기 손가락 불균일",
       "novel_lift_closure_slope": "들기 중 닫힘 기울기", "carry_right_vy_mean": "운반 중 손바닥 y속도",
       "novel_post_release_omega_max": "놓은 뒤 최대 회전속도(결과)"}
ks_rows = []
fig, axes = plt.subplots(2, 5, figsize=(18, 6.5))
for ci, n in enumerate(S5):
    for ri, dom in enumerate(DOMAINS):
        ax = axes[ri, ci]
        sub = feat[feat.domain == dom]
        s, f = sub.loc[sub.y == 1, n].to_numpy(float), sub.loc[sub.y == 0, n].to_numpy(float)
        for v, colr, lb in ((s, BLUE, "성공"), (f, RED, "실패")):
            v = np.sort(v[~np.isnan(v)])
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=colr, lw=2, label=f"{lb} ({len(v)})")
        D, p = ks_perm(s, f)
        ks_rows.append(dict(feature=n, domain=dom, KS_D=D, perm_p=p))
        ax.set_title(f"{dom} · {KO5[n]}\nKS D={D:.2f}, 순열 p={p:.3f}", fontsize=9, color=INK, loc="left")
        if ci == 0:
            ax.set_ylabel("누적 비율", color=INK)
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
        style(ax)
fig.suptitle("Strict5 ECDF: 성공(파랑)과 실패(빨강) 분포 전체 비교. 두 곡선 최대 세로 간격 = KS D", color=INK,
             fontsize=12, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "fig3_ecdf_ks_strict5.png", dpi=150)
plt.close(fig)
ksdf = pd.DataFrame(ks_rows)
ksdf.to_csv(OUT / "ks_strict5.csv", index=False, encoding="utf-8-sig")


# ---------------- 4) PCA ----------------
X = feat[FEATS].copy()
X = X.fillna(X.median())  # 결측 2개(sim lift slope)만 중앙값 대체


def pca(Z):
    Z = Z - Z.mean(0)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    return U[:, :2] * S[:2], (S ** 2 / (S ** 2).sum())[:2]


def eta2(score, g):
    tot = ((score - score.mean()) ** 2).sum()
    return sum(len(score[g == k]) * (score[g == k].mean() - score.mean()) ** 2 for k in np.unique(g)) / tot


Zg = ((X - X.mean()) / X.std()).to_numpy()
Zd = X.groupby(feat.domain).transform(lambda c: (c - c.mean()) / c.std()).to_numpy()
pca_rows = []
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, Z, ttl in ((axes[0], Zg, "전체 함께 표준화"), (axes[1], Zd, "도메인별로 따로 표준화 (도메인 평균·척도 제거)")):
    P, ev = pca(Z)
    for dom, colr in (("real", BLUE), ("sim", ORANGE)):
        for yv, fc, lb in ((1, colr, "성공"), (0, "white", "실패")):
            m = ((feat.domain == dom) & (feat.y == yv)).to_numpy()
            ax.scatter(P[m, 0], P[m, 1], s=46, facecolor=fc, edgecolor=colr, lw=1.6, label=f"{dom} {lb} ({m.sum()})")
    e = {f"PC{i + 1}": (eta2(P[:, i], feat.domain.to_numpy()), eta2(P[:, i], feat.y.to_numpy())) for i in range(2)}
    pca_rows.append(dict(view=ttl, ev_pc1=ev[0], ev_pc2=ev[1], **{f"{k}_eta2_domain": v[0] for k, v in e.items()},
                         **{f"{k}_eta2_label": v[1] for k, v in e.items()}))
    ax.set_xlabel(f"PC1 ({ev[0] * 100:.0f}%)  · η² 도메인 {e['PC1'][0]:.2f} / 라벨 {e['PC1'][1]:.2f}", color=INK, fontsize=9)
    ax.set_ylabel(f"PC2 ({ev[1] * 100:.0f}%)  · η² 도메인 {e['PC2'][0]:.2f} / 라벨 {e['PC2'][1]:.2f}", color=INK, fontsize=9)
    ax.set_title(ttl, color=INK, fontsize=10, loc="left")
    style(ax)
axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.suptitle(f"PCA ({len(FEATS)}개 특징; 채움 = 성공, 속 빈 점 = 실패). η² = 그 축 분산 중 도메인/라벨로 설명되는 비율",
             color=INK, fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "fig4_pca_domain_label.png", dpi=150)
plt.close(fig)
pcadf = pd.DataFrame(pca_rows)
pcadf.to_csv(OUT / "pca_summary.csv", index=False, encoding="utf-8-sig")

# ---------------- 요약 ----------------
with open(OUT / "summary.txt", "w", encoding="utf-8") as fh:
    fh.write(f"특징 수 {len(FEATS)}\n\n[궤적: 놓기 전후 1초 |z|>2 구간 수]\n")
    fh.write(pd.DataFrame(traj_rows).round(3).to_string() + "\n\n[도메인 AUC]\n")
    fh.write(dauc.round(2).to_string() + "\n")
    fh.write(f"\n도메인 AUC>0.8: {(dauc.domain_auc > 0.8).sum()}/{len(dauc)}, 중앙값 {dauc.domain_auc.median():.2f}; "
             f"라벨 AUC 중앙값 real {dauc.label_auc_real.median():.2f}, sim {dauc.label_auc_sim.median():.2f}\n")
    fh.write("\n[KS]\n" + ksdf.round(3).to_string() + "\n\n[PCA]\n" + pcadf.round(3).to_string() + "\n")
print(open(OUT / "summary.txt", encoding="utf-8").read())
