"""김세민 Strict5 5개 특징의 성공-실패 방향: real(왼팔) vs sim(오른팔). 모델 학습 없음.

실행(저장소 루트에서): python reports/eda_direction/strict5_direction_real_vs_sim.py
출력: 이 스크립트와 같은 폴더의 out_strict5/

두 버전을 함께 본다.
 A (주): src/features/strict5.py 한 구현으로 두 도메인 모두 계산.
    real = 세민님 정의 그대로(기준값과 일치 확인된 구현), sim = 같은 코드의 fps 환산 이식, 오른팔은 손바닥 y 부호 반전(작업 팔 기준).
 B (대조): real = 세민님 저장소 기준값(cfde247), sim = Codex sim_right_time5 저장값(초 단위 규칙, y 부호 보존).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from features import strict5  # noqa: E402
from features.episode import load_episode  # noqa: E402
from robot.kinematics import load_chain  # noqa: E402

OUT = Path(__file__).resolve().parent / "out_strict5"
OUT.mkdir(exist_ok=True)
DS = ROOT / "dataset"
SRC = {"real": (DS / "26_2_machinelearning_1st_data_real", "left"),
       "sim": (DS / "26_2_machinelearning_2nd_data_sim", "right")}
NAMES = list(strict5.FEATURES)
KO = {"approach_track_err_std": "접근 중 추종오차 변동",
      "novel_finger_sync_at_grasplift_mean": "잡기·들기 손가락 불균일",
      "novel_lift_closure_slope": "들기 중 닫힘 기울기",
      "carry_right_vy_mean": "운반 중 손바닥 y속도",
      "novel_post_release_omega_max": "놓은 뒤 손바닥 최대 회전속도(결과)"}
CODEX = {"approach_track_err_std": "approach_right_arm_tracking_norm_std_rad",
         "novel_finger_sync_at_grasplift_mean": "grasplift_right_four_finger_spread_mean_rad",
         "novel_lift_closure_slope": "lift_right_hand_closure_slope_rad_s",
         "carry_right_vy_mean": "carry_right_palm_signed_vy_mean_m_s",
         "novel_post_release_omega_max": "postrelease_right_palm_omega_max_040s_rad_s"}
N_BOOT = 2000
rng = np.random.default_rng(0)


def cohens_d(s, f):
    s, f = s[~np.isnan(s)], f[~np.isnan(f)]
    if len(s) < 2 or len(f) < 2:
        return np.nan
    sp = np.sqrt(((len(s) - 1) * s.var(ddof=1) + (len(f) - 1) * f.var(ddof=1)) / (len(s) + len(f) - 2))
    return (s.mean() - f.mean()) / sp if sp > 0 else np.nan


def cliffs(s, f):
    s, f = s[~np.isnan(s)], f[~np.isnan(f)]
    return np.sign(s[:, None] - f[None, :]).mean() if len(s) and len(f) else np.nan


def stats(s, f):
    s, f = s[~np.isnan(s)], f[~np.isnan(f)]
    ds, cs = [], []
    for _ in range(N_BOOT):
        bs, bf = rng.choice(s, len(s)), rng.choice(f, len(f))
        ds.append(cohens_d(bs, bf))
        cs.append(cliffs(bs, bf))
    dl, dh = np.nanpercentile(ds, [2.5, 97.5])
    cl, ch = np.nanpercentile(cs, [2.5, 97.5])
    return dict(d=cohens_d(s, f), d_lo=dl, d_hi=dh, cliff=cliffs(s, f), c_lo=cl, c_hi=ch,
                n=f"{len(s)}/{len(f)}")


def settled(r, dom):
    return ((r[f"d_lo_{dom}"] > 0) or (r[f"d_hi_{dom}"] < 0)) and ((r[f"c_lo_{dom}"] > 0) or (r[f"c_hi_{dom}"] < 0))


def verdict(r):
    sr, ss = settled(r, "real"), settled(r, "sim")
    same = np.sign(r.d_real) == np.sign(r.d_sim)
    if sr and ss:
        return "확정 일치" if same else "확정 반전"
    if sr or ss:
        return ("한쪽만 확정(부호 같음)" if same else "한쪽만 확정(부호 반대)")
    return "방향 미정" + ("(부호 같음)" if same else "(부호 반대)")


def table(feat, cols):
    rows = []
    for name in cols:
        r = {"feature": name, "설명": KO.get(name, name)}
        for dom in ("real", "sim"):
            sub = feat[feat.domain == dom]
            st = stats(sub.loc[sub.label == 1, name].to_numpy(float), sub.loc[sub.label == 0, name].to_numpy(float))
            r.update({f"{k}_{dom}": v for k, v in st.items()})
        rows.append(r)
    t = pd.DataFrame(rows)
    t["판정"] = t.apply(verdict, axis=1)
    return t


# ---------- A: 한 구현으로 두 도메인 ----------
chains = {"left": load_chain(arm="left"), "right": load_chain(arm="right")}
rows = []
for dom, (base, arm) in SRC.items():
    for lab_dir, lab in (("success", 1), ("fail", 0)):
        for p in sorted((base / lab_dir).glob("*.csv")):
            ep = load_episode(p, label=lab, arm=arm)
            vals, why = strict5.compute(ep, NAMES, chains) if ep["ok"] else ({n: np.nan for n in NAMES}, ep["reason"])
            rows.append(dict(domain=dom, label=lab, file=p.name, arm=arm, **vals, missing_reason=why))
featA = pd.DataFrame(rows)
featA.to_csv(OUT / "A_episode_values.csv", index=False, encoding="utf-8-sig")
tA = table(featA, NAMES)
tA.to_csv(OUT / "A_direction_table.csv", index=False, encoding="utf-8-sig")

# A의 real이 세민님 기준값과 같은지 확인
ref = pd.read_csv(ROOT / "data" / "reference" / "strict5_semin_cfde247.csv")
ra = featA[featA.domain == "real"].copy()
ra["episode"] = ra.file.str.extract(r"(\d+)").astype(int)
mg = ra.merge(ref, on="episode", suffixes=("", "_ref"))
ref_maxdiff = {n: float(np.nanmax(np.abs(mg[n] - mg[n + "_ref"]))) for n in NAMES}

# ---------- B: 세민 기준값(real) + Codex 저장값(sim) ----------
# main의 analysis/sim/runs/*/sim_episode_features.csv (없으면 B는 건너뛴다)
codex_csv = next(iter(sorted((ROOT / "analysis" / "sim" / "runs").glob("*/sim_episode_features.csv"))), None)
tB = None
if codex_csv is not None:
    cx = pd.read_csv(codex_csv, encoding="utf-8-sig")
    simB = pd.DataFrame({n: cx[c] for n, c in CODEX.items()})
    simB["label"], simB["domain"] = cx["label"].astype(int).to_numpy(), "sim"
    realB = ref[["label", *NAMES]].assign(domain="real")
    featB = pd.concat([realB, simB], ignore_index=True)
    tB = table(featB, NAMES)
    tB.to_csv(OUT / "B_direction_table.csv", index=False, encoding="utf-8-sig")

with open(OUT / "summary.txt", "w", encoding="utf-8") as fh:
    fh.write(f"A real vs 세민 기준값 최대 절대차: {ref_maxdiff}\n")
    fh.write(f"A 결측: {featA.groupby('domain')[NAMES].apply(lambda d: d.isna().sum()).to_dict()}\n")
    fh.write(f"B 입력: {codex_csv.relative_to(ROOT) if codex_csv else '없음(건너뜀)'}\n")
    for tag, t in (("A", tA), ("B", tB)):
        if t is None:
            continue
        fh.write(f"\n[{tag}]\n" + t[["feature", "d_real", "d_lo_real", "d_hi_real", "cliff_real", "d_sim",
                                      "d_lo_sim", "d_hi_sim", "cliff_sim", "판정"]].round(2).to_string() + "\n")
print(open(OUT / "summary.txt", encoding="utf-8").read())

# ---------- 그림 ----------
for fp in font_manager.findSystemFonts():
    if any(k in fp for k in ("malgun", "NotoSansCJK", "NanumGothic", "AppleGothic")):
        font_manager.fontManager.addfont(fp)
plt.rcParams["font.family"] = ["Malgun Gothic", "Noto Sans CJK JP", "NanumGothic", "AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, RED, INK, INK2, GRID = "#257de0", "#f47230", "#ec4647", "#191919", "#666666", "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def ci_figure(t, title, path):
    y = np.arange(len(t))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (k, lo, hi, xl) in zip(axes, (("d", "d_lo", "d_hi", "Cohen's d"), ("cliff", "c_lo", "c_hi", "Cliff's delta"))):
        for off, dom, colr in ((-0.15, "real", BLUE), (0.15, "sim", ORANGE)):
            ax.hlines(y + off, t[f"{lo}_{dom}"], t[f"{hi}_{dom}"], color=colr, lw=2.2, alpha=0.55)
            sig = ((t[f"{lo}_{dom}"] > 0) | (t[f"{hi}_{dom}"] < 0)).to_numpy()
            v = t[f"{k}_{dom}"].to_numpy()
            ax.scatter(v[sig], (y + off)[sig], color=colr, s=55, edgecolor="white", lw=1.2, zorder=3,
                       label=f"{dom} (CI가 0 안 넘음)")
            ax.scatter(v[~sig], (y + off)[~sig], facecolor="white", edgecolor=colr, s=55, lw=1.6, zorder=3,
                       label=f"{dom} (CI가 0 넘음 = 방향 미정)")
        ax.axvline(0, color=INK2, lw=1)
        ax.set_xlabel(f"{xl}  (+ = 성공 쪽이 큼)  ·  선 = 부트스트랩 95% CI", color=INK, fontsize=9)
        style(ax)
    axes[1].set_xlim(-1.05, 1.05)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{r.설명}\n{r.feature}  〈{r.판정}〉" for _, r in t.iterrows()], fontsize=8, color=INK)
    axes[0].invert_yaxis()
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower center", ncol=4)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


ci_figure(tA, "Strict5 5개: 성공-실패 방향 real(왼팔, 파랑) vs sim(오른팔, 주황) — 같은 구현(A)\n"
              "표본 real 27/21, sim 17/26 (성공/실패). y속도는 오른팔 거울 변환 후(작업 팔 기준)",
          OUT / "fig1_strict5_A_d_cliff_ci.png")
if tB is not None:
    ci_figure(tB, "대조(B): real = 세민님 기준값, sim = Codex sim_right_time5 저장값 (y 부호 보존, 거울 변환 없음)",
              OUT / "fig2_strict5_B_d_cliff_ci.png")

fig, axes = plt.subplots(1, 5, figsize=(17, 4.2))
for ax, name in zip(axes, NAMES):
    pos = 0
    for dom in ("real", "sim"):
        for lab, colr in ((1, BLUE), (0, RED)):
            v = featA.loc[(featA.domain == dom) & (featA.label == lab), name].dropna().to_numpy()
            ax.scatter(pos + rng.uniform(-0.15, 0.15, len(v)), v, s=16, color=colr, alpha=0.75, edgecolor="none")
            if len(v):
                ax.hlines(np.median(v), pos - 0.28, pos + 0.28, color=INK, lw=2)
            pos += 1
        pos += 0.6
    r = tA.set_index("feature").loc[name]
    ax.set_xticks([0, 1, 2.6, 3.6])
    ax.set_xticklabels(["real\n성공", "real\n실패", "sim\n성공", "sim\n실패"], fontsize=8)
    ax.set_title(f"{KO[name]}\nd_real={r.d_real:+.2f}, d_sim={r.d_sim:+.2f}", fontsize=9, color=INK, loc="left")
    style(ax)
fig.suptitle("Strict5 원본 값 (A, 검은 선 = 중앙값, 파랑 성공 / 빨강 실패)", fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "fig3_strict5_raw.png", dpi=160)
plt.close(fig)
print("saved to", OUT)
