"""real vs sim: 성공-실패 Cohen's d 방향 일관성 EDA (모델 학습 없음).

실행(저장소 루트에서): python reports/eda_direction/cohens_d_real_vs_sim.py
출력: 이 스크립트와 같은 폴더의 out/

전처리(설계안 2장 요약):
- 활성 팔: 좌/우 손가락 4개 평균 닫힘(state)의 범위가 큰 쪽.
- 오른팔이면 sh_r, sh_y, wr_y, wr_r 부호 반전 (왼팔 기준 거울 변환. wr_y는 미검증).
- 실제 timestamp로 10Hz 격자에 선형 보간 후 미분.
- 닫힘 c = 손가락 4개 평균을 에피소드 내 [min,max]로 0~1 정규화. 엄지는 매핑 미확정이라 제외.
- 잡기: c>=0.55 가 0.3s 지속. 놓기: 마지막 잡기 구간 뒤 c<=0.25 가 0.3s 지속 시작 시각 t_r.
- 구간(초): 잡기직후 [t_g, t_g+0.5], 운반 [t_g+0.5, t_r-1], 놓기직전 [t_r-1, t_r), 놓은뒤 [t_r, t_r+1].
식별자 열, 절대 시간, 에피소드 전체 길이는 쓰지 않는다.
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
OUT = Path(__file__).resolve().parent / "out"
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


DOMAINS = {
    "real": find_real_dir(DS),
    "sim": DS / "26_2_machinelearning_2nd_data_sim",
}
JOINTS = ["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"]
MIRROR = {"sh_r", "sh_y", "wr_y", "wr_r"}
FINGERS = ["index", "middle", "ring", "pinky"]
HZ, DT = 10.0, 0.1
SUST = 3  # 0.3s
N_BOOT, N_PERM = 2000, 1000
rng = np.random.default_rng(0)


def col(df, kind, side, name):
    pre = "observation.state." if kind == "state" else "action."
    arm = f"{side[0]}_{name}" if name in JOINTS else f"{side}_{name}"
    c = pre + arm
    return df[c].astype(float).to_numpy() if c in df.columns else None


def runs(mask):
    """mask 안 True 연속 구간 [(start, end_exclusive)]."""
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


def episode_features(path):
    df = read_csv_simfmt(path)
    t = df["timestamp"].astype(float).to_numpy()
    t = t - t[0]
    grid = np.arange(0, t[-1] + 1e-9, DT)
    fin = {}
    for side in ("left", "right"):
        arrs = [col(df, "state", side, f) for f in FINGERS]
        if any(a is None for a in arrs):
            arrs = [col(df, "action", side, f) for f in FINGERS]
        fin[side] = np.mean(arrs, axis=0)
    side = max(fin, key=lambda s: np.ptp(fin[s]))
    sign = {j: (-1.0 if (side == "right" and j in MIRROR) else 1.0) for j in JOINTS}

    def interp(x):
        return np.interp(grid, t, x)

    q = np.stack([interp(sign[j] * col(df, "state", side, j)) for j in JOINTS], 1)
    a_raw = [col(df, "action", side, j) for j in JOINTS]
    a = None if any(x is None for x in a_raw) else np.stack(
        [interp(sign[j] * x) for j, x in zip(JOINTS, a_raw)], 1)
    c = interp(fin[side])
    c = (c - c.min()) / max(np.ptp(c), 1e-9)

    closed = [r for r in runs(c >= 0.55) if r[1] - r[0] >= SUST]
    f = {"arm": side, "n_cycles": len(closed)}
    if not closed:
        return f
    g0 = closed[-1][0]
    opens = [r for r in runs(c <= 0.25) if r[1] - r[0] >= SUST and r[0] >= closed[-1][1]]
    if not opens:
        return f
    r0 = opens[0][0]
    tg, tr = grid[g0], grid[r0]

    def w(lo, hi):
        return (grid >= lo) & (grid < hi)

    W_g, W_tr, W_pre, W_post = w(tg, tg + 0.5), w(tg + 0.5, tr - 1.0), w(tr - 1.0, tr), w(tr, tr + 1.0)
    if W_tr.sum() < 5 or W_pre.sum() < 5:
        return f
    v = np.gradient(q, DT, axis=0)
    jerk = np.gradient(np.gradient(v, DT, axis=0), DT, axis=0)
    sp = np.linalg.norm(v, axis=1)
    sp_tr = np.median(sp[W_tr])

    for k, j in enumerate(JOINTS):
        f[f"pre_posture_{j}"] = q[W_pre, k].mean()
        f[f"delta_posture_{j}"] = q[W_pre, k].mean() - q[W_g, k].mean()
    for j in ("wr_y", "wr_p", "wr_r"):
        k = JOINTS.index(j)
        f[f"pre_wrist_range_{j}"] = np.ptp(q[W_pre, k])
    f["pre_speed_ratio"] = sp[W_pre].mean() / max(sp_tr, 1e-9)
    f["pre_still_frac"] = (sp[W_pre] < 0.2 * sp_tr).mean()
    f["transport_speed_med"] = sp_tr
    f["transport_jerk_rms"] = np.sqrt((np.linalg.norm(jerk[W_tr], axis=1) ** 2).mean())
    f["carry_duration_s"] = tr - tg
    f["transport_grip_sd"] = c[W_tr].std()
    if a is not None:
        e = np.linalg.norm(a - q, axis=1)
        f["track_err_transport"] = e[W_tr].mean()
        f["track_err_pre"] = e[W_pre].mean()
    if W_post.sum() >= 5:
        f["post_speed_ratio"] = sp[W_post].mean() / max(sp_tr, 1e-9)
        f["post_disp"] = np.linalg.norm(q[W_post][-1] - q[W_post][0])
        f["post_reclose_max"] = c[W_post].max()
    return f


FAMILY = [  # (prefix, 이름, 원인/결과)
    ("pre_posture", "놓기 직전 자세", "원인"),
    ("delta_posture", "잡기→놓기 자세 변화", "원인"),
    ("pre_wrist", "놓기 직전 손목 흔들림", "원인"),
    ("pre_speed", "놓기 직전 속도·정지", "원인"),
    ("pre_still", "놓기 직전 속도·정지", "원인"),
    ("transport", "운반 중 동작", "원인"),
    ("carry", "운반 중 동작", "원인"),
    ("n_cycles", "잡기 그립", "원인"),
    ("track", "추종오차(도메인 위험)", "원인"),
    ("post", "놓은 뒤(결과)", "결과"),
]


def family(name):
    for p, fam, _ in FAMILY:
        if name.startswith(p):
            return fam
    return "기타"


def cohens_d(s, f):
    s, f = s[~np.isnan(s)], f[~np.isnan(f)]
    ns, nf = len(s), len(f)
    if ns < 2 or nf < 2:
        return np.nan
    sp = np.sqrt(((ns - 1) * s.var(ddof=1) + (nf - 1) * f.var(ddof=1)) / (ns + nf - 2))
    return (s.mean() - f.mean()) / sp if sp > 0 else np.nan


def cliffs_delta(s, f):
    s, f = s[~np.isnan(s)], f[~np.isnan(f)]
    if len(s) == 0 or len(f) == 0:
        return np.nan
    diff = s[:, None] - f[None, :]
    return (np.sign(diff)).mean()


def boot_ci(s, f):
    """그룹 안에서 복원추출. (d 2.5/97.5%, Cliff 2.5/97.5%)."""
    s, f = s[~np.isnan(s)], f[~np.isnan(f)]
    ds, cs = [], []
    for _ in range(N_BOOT):
        bs, bf = rng.choice(s, len(s)), rng.choice(f, len(f))
        ds.append(cohens_d(bs, bf))
        cs.append(cliffs_delta(bs, bf))
    return np.nanpercentile(ds, [2.5, 97.5]), np.nanpercentile(cs, [2.5, 97.5])


# ---------- 1. 특징표 ----------
rows = []
for dom, base in DOMAINS.items():
    for lab in ("success", "fail"):
        d = base / lab
        if not d.exists():
            continue
        for p in sorted(d.glob("*.csv")):
            r = episode_features(p)
            r.update(domain=dom, label=lab, file=p.name)
            rows.append(r)
feat = pd.DataFrame(rows)
feat.to_csv(OUT / "episode_features.csv", index=False, encoding="utf-8-sig")
FEATS = [c for c in feat.columns if c not in ("domain", "label", "file", "arm")]

# ---------- 2. d, CI, Cliff's delta ----------
res = []
for name in FEATS:
    r = {"feature": name, "family": family(name)}
    for dom in DOMAINS:
        sub = feat[feat.domain == dom]
        s = sub.loc[sub.label == "success", name].to_numpy(float)
        f = sub.loc[sub.label == "fail", name].to_numpy(float)
        r[f"d_{dom}"] = cohens_d(s, f)
        (lo, hi), (clo, chi) = boot_ci(s, f)
        r[f"lo_{dom}"], r[f"hi_{dom}"] = lo, hi
        r[f"cliff_{dom}"] = cliffs_delta(s, f)
        r[f"clo_{dom}"], r[f"chi_{dom}"] = clo, chi
        r[f"n_{dom}"] = f"{(~np.isnan(s)).sum()}/{(~np.isnan(f)).sum()}"
    res.append(r)
res = pd.DataFrame(res).dropna(subset=["d_real", "d_sim"])
res["same_sign"] = np.sign(res.d_real) == np.sign(res.d_sim)
# 두 도메인 모두 CI가 0을 안 넘는데 부호가 반대 = '확실한 반전'
sig_r = (res.lo_real > 0) | (res.hi_real < 0)
sig_s = (res.lo_sim > 0) | (res.hi_sim < 0)
res["sig_real"], res["sig_sim"] = sig_r, sig_s
csig_r = (res.clo_real > 0) | (res.chi_real < 0)
csig_s = (res.clo_sim > 0) | (res.chi_sim < 0)
res["csig_real"], res["csig_sim"] = csig_r, csig_s
res["cliff_same_sign"] = np.sign(res.cliff_real) == np.sign(res.cliff_sim)
def verdict(r):
    if not (r.sig_real and r.csig_real) or not (r.sig_sim and r.csig_sim):
        if (r.sig_real and r.csig_real) or (r.sig_sim and r.csig_sim):
            return "한쪽만 확정"
        return "방향 미정"
    return "확정 일치" if r.same_sign and r.cliff_same_sign else "확정 반전"
res["verdict"] = res.apply(verdict, axis=1)
res.to_csv(OUT / "cohens_d_table.csv", index=False, encoding="utf-8-sig")

# ---------- 3. 우연 기준: 라벨을 섞었을 때 d_real-d_sim 상관 ----------
def d_vec(lbl_by_dom):
    out = {}
    for dom in DOMAINS:
        sub = feat[feat.domain == dom]
        lb = lbl_by_dom[dom]
        out[dom] = np.array([cohens_d(sub.loc[lb, n].to_numpy(float),
                                      sub.loc[~lb, n].to_numpy(float)) for n in res.feature])
    return out

obs_r = np.corrcoef(res.d_real, res.d_sim)[0, 1]
null_r = []
for _ in range(N_PERM):
    lbl = {}
    for dom in DOMAINS:
        lab = (feat.loc[feat.domain == dom, "label"] == "success").to_numpy()
        lbl[dom] = rng.permutation(lab)
    dv = d_vec(lbl)
    null_r.append(np.corrcoef(dv["real"], dv["sim"])[0, 1])
null_r = np.array(null_r)
p_two = (np.abs(null_r) >= abs(obs_r)).mean()

summary = {
    "n_features": len(res),
    "pearson_r": obs_r,
    "spearman_r": res[["d_real", "d_sim"]].rank().corr().iloc[0, 1],
    "same_sign": int(res.same_sign.sum()),
    "both_sig": int((sig_r & sig_s).sum()),
    "both_sig_flip": int((sig_r & sig_s & ~res.same_sign).sum()),
    "sig_real_only": int((sig_r & ~sig_s).sum()),
    "sig_sim_only": int((sig_s & ~sig_r).sum()),
    "cliff_pearson_r": np.corrcoef(res.cliff_real, res.cliff_sim)[0, 1],
    "cliff_same_sign": int(res.cliff_same_sign.sum()),
    "verdict_counts": res.verdict.value_counts().to_dict(),
    "cliff_sign_agree_with_d_real": int((np.sign(res.cliff_real) == np.sign(res.d_real)).sum()),
    "cliff_sign_agree_with_d_sim": int((np.sign(res.cliff_sim) == np.sign(res.d_sim)).sum()),
    "null_r_95pct": tuple(np.percentile(null_r, [2.5, 97.5]).round(3)),
    "perm_p_two_sided": p_two,
    "events_missing": feat.groupby("domain")["pre_speed_ratio"].apply(lambda x: int(x.isna().sum())).to_dict(),
    "arm_detected": feat.groupby(["domain", "arm"]).size().to_dict(),
}
with open(OUT / "summary.txt", "w", encoding="utf-8") as fh:
    for k, v in summary.items():
        fh.write(f"{k}: {v}\n")
print("\n".join(f"{k}: {v}" for k, v in summary.items()))

# ---------- 4. 그림 ----------
for fp in font_manager.findSystemFonts():
    if any(k in fp for k in ("malgun", "NotoSansCJK", "NanumGothic", "AppleGothic")):
        font_manager.fontManager.addfont(fp)
plt.rcParams["font.family"] = [f for f in ("Malgun Gothic", "Noto Sans CJK KR", "Noto Sans CJK JP",
                                          "NanumGothic", "AppleGothic", "DejaVu Sans")]
plt.rcParams["axes.unicode_minus"] = False
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
fams = list(dict.fromkeys(f for _, f, _ in FAMILY))
FCOL = {f: PAL[i % len(PAL)] for i, f in enumerate(fams)}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# 그림 1: 산점도
fig, ax = plt.subplots(figsize=(8.5, 7.5))
lim = np.nanmax(np.abs(res[["d_real", "d_sim"]].to_numpy())) * 1.15
ax.fill_between([0, lim], 0, lim, color="#eef5fd", zorder=0)
ax.fill_between([-lim, 0], -lim, 0, color="#eef5fd", zorder=0)
ax.fill_between([0, lim], -lim, 0, color="#fdeeee", zorder=0)
ax.fill_between([-lim, 0], 0, lim, color="#fdeeee", zorder=0)
ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=1, ls="--")
ax.axhline(0, color=INK2, lw=0.8)
ax.axvline(0, color=INK2, lw=0.8)
for fam in fams:
    sub = res[res.family == fam]
    if len(sub):
        ax.scatter(sub.d_real, sub.d_sim, s=70, color=FCOL[fam], edgecolor="white", lw=1.5,
                   label=f"{fam} ({len(sub)})", zorder=3)
top = res.assign(m=np.maximum(res.d_real.abs(), res.d_sim.abs())).nlargest(8, "m")
for _, r in top.iterrows():
    ax.annotate(r.feature, (r.d_real, r.d_sim), xytext=(5, 4), textcoords="offset points",
                fontsize=8, color=INK)
ax.text(lim * 0.97, lim * 0.97, "같은 방향", ha="right", va="top", color="#1757ac", fontsize=10)
ax.text(lim * 0.97, -lim * 0.97, "반대 방향", ha="right", va="bottom", color="#b52a2b", fontsize=10)
ax.text(-lim * 0.97, lim * 0.97, "반대 방향", ha="left", va="top", color="#b52a2b", fontsize=10)
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel("real의 Cohen's d  (성공 평균 − 실패 평균) / 합동 SD   [성공 27 / 실패 21]", color=INK)
ax.set_ylabel("sim의 Cohen's d   [성공 17 / 실패 26]", color=INK)
ax.set_title(f"같은 특징, real과 sim에서 성공-실패 방향이 같은가?\n"
             f"Pearson r = {obs_r:.2f} (라벨 섞기 95% 범위 {summary['null_r_95pct'][0]:.2f}~"
             f"{summary['null_r_95pct'][1]:.2f}),  부호 일치 {summary['same_sign']}/{len(res)}",
             color=INK, fontsize=11, loc="left")
style(ax)
ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(1.0, 0.0))
fig.tight_layout()
fig.savefig(OUT / "fig1_scatter_d_real_vs_sim.png", dpi=160)
plt.close(fig)

# 그림 2: 특징별 d와 Cliff's delta + 부트스트랩 95% CI (속 빈 점 = CI가 0을 넘음 = 방향 미정)
res2 = res.assign(fo=res.family.map({f: i for i, f in enumerate(fams)})).sort_values(["fo", "d_real"])
y = np.arange(len(res2))
fig, axes = plt.subplots(1, 2, figsize=(14, 0.32 * len(res2) + 2.2), sharey=True,
                         gridspec_kw={"width_ratios": [1, 1]})
for ax, (key, lo, hi, sg, ttl) in zip(axes, (("d", "lo", "hi", "sig", "Cohen's d (평균 차 / 합동 SD)"),
                                           ("cliff", "clo", "chi", "csig", "Cliff's delta (순위 기반, −1~+1)"))):
    for off, dom, colr in ((-0.17, "real", PAL[0]), (0.17, "sim", PAL[1])):
        ax.hlines(y + off, res2[f"{lo}_{dom}"], res2[f"{hi}_{dom}"], color=colr, lw=2, alpha=0.55)
        sig = res2[f"{sg}_{dom}"].to_numpy()
        val = res2[f"{key}_{dom}"].to_numpy()
        ax.scatter(val[sig], (y + off)[sig], color=colr, s=40, edgecolor="white", lw=1.2, zorder=3,
                   label=f"{dom} (CI가 0 안 넘음)")
        ax.scatter(val[~sig], (y + off)[~sig], facecolor="white", edgecolor=colr, s=40, lw=1.5, zorder=3,
                   label=f"{dom} (CI가 0 넘음 = 방향 미정)")
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel(f"{ttl}  ·  + = 성공 쪽이 큼  ·  선 = 부트스트랩 95% CI", color=INK, fontsize=9)
    style(ax)
axes[1].set_xlim(-1.05, 1.05)
labels = [f"[{r.family}] {r.feature}  〈{r.verdict}〉" for _, r in res2.iterrows()]
axes[0].set_yticks(y)
axes[0].set_yticklabels(labels, fontsize=7.5, color=INK)
axes[0].invert_yaxis()
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=4)
fig.suptitle("특징별 성공-실패 효과 크기: real(파랑) vs sim(주황)   〈판정〉은 d와 Cliff 둘 다 기준\n"
             "확정 일치/반전 = 두 도메인 모두 두 지표의 CI가 0을 안 넘음.  표본: real 27/21, sim 17/26 (성공/실패)",
             color=INK, fontsize=11, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "fig2_d_and_cliff_with_ci.png", dpi=160)
plt.close(fig)

# 그림 3: 원본 분포 (|d_real - d_sim| 큰 특징 6개)
pick = res.assign(gap=(res.d_real - res.d_sim).abs()).nlargest(6, "gap").feature.tolist()
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, name in zip(axes.ravel(), pick):
    pos = 0
    for dom in DOMAINS:
        for lab, colr in (("success", PAL[0]), ("fail", PAL[7])):
            v = feat.loc[(feat.domain == dom) & (feat.label == lab), name].dropna().to_numpy()
            jit = rng.uniform(-0.15, 0.15, len(v))
            ax.scatter(np.full(len(v), pos) + jit, v, s=18, color=colr, alpha=0.75, edgecolor="none")
            if len(v):
                ax.hlines(np.median(v), pos - 0.28, pos + 0.28, color=INK, lw=2)
            pos += 1
        pos += 0.6
    r = res.set_index("feature").loc[name]
    ax.set_xticks([0, 1, 2.6, 3.6])
    ax.set_xticklabels(["real\n성공", "real\n실패", "sim\n성공", "sim\n실패"], fontsize=8)
    ax.set_title(f"{name}\nd_real={r.d_real:+.2f}, d_sim={r.d_sim:+.2f}", fontsize=9, color=INK, loc="left")
    style(ax)
fig.suptitle("원본 값 분포: 방향 차이가 큰 특징 6개 (검은 선 = 중앙값; 도메인 간 값 수준 차이는 d에 영향 없음)",
             fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "fig3_raw_distributions.png", dpi=160)
plt.close(fig)

# 그림 4: 우연 기준 분포
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.hist(null_r, bins=40, color="#b6d5f8", edgecolor="white")
ax.axvline(obs_r, color=PAL[7], lw=2)
ax.text(obs_r, ax.get_ylim()[1] * 0.92, f"  실제 r = {obs_r:.2f}\n  양측 p = {p_two:.3f}", color=INK, fontsize=9)
ax.set_xlabel("두 도메인 라벨을 각각 무작위로 섞었을 때 d_real–d_sim 상관 (1000회)", color=INK)
ax.set_ylabel("횟수", color=INK)
ax.set_title("상관이 우연 수준인가?", color=INK, fontsize=11, loc="left")
style(ax)
fig.tight_layout()
fig.savefig(OUT / "fig4_null_correlation.png", dpi=160)
plt.close(fig)
print("saved to", OUT)
