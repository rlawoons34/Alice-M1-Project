"""무차원 물리 특징 점검: 도메인별 단변량 AUC, 두 도메인 공통 척도, 물체 치수 민감도.
(2026-12-11 재훈 요청 · 논문 조사 보고서 D 로드맵 3번 · 실험 JSON 밖의 점검 스크립트. 특징 정의는 features/physics.py)

사전에 정한 것 (실행 전에 적음, 결과를 보고 바꾸지 않는다)
  - 방향 가설: physics.FEATURES 6번째 칸(실패 쪽이 high/low). S만 low(여유가 작을수록 실패), 나머지는 high
  - 방향 AUC = 가설 방향으로 실패를 맞히는 AUC. 0.5 초과 = 가설 쪽, 부트스트랩(층화, 2000회, seed 0) 95% 구간 하한 > 0.5면 '지지'
  - 진단: 에피소드 번호와의 스피어만 상관, sim은 장면(A 빨강 3~24 / B 초록 25~) 구분 AUC — 순서·장면과 겹치는지
  - 공통 척도: 두 도메인 91개를 합친 방향 AUC와 real/sim 분리도(|AUC−0.5|×2)를 차원 있는 값과 무차원 값으로 비교
  - 주기 불변성: real 48개를 sim 주기로 솎아 같은 특징(스피어만 ρ ≥ 0.9, 상대오차 ≤ 0.25면 통과, preprocess 점검과 같은 기준)
  - 손 불변성: data/mirrored 반전 파일과 최대 차이
  - 치수 민감도: object_dimensions.json의 sensitivity 격자(텀블러 폭 3 × 높이 3 × 큐브 3 = 27조합)로 무차원 특징만 다시 계산
이 표로 모델 특징을 고르지 않는다(로드맵 4번 반복 중첩 CV 안에서 정한다). 라벨은 교수 제공 원래 라벨(sim 재판정 전).

실행(저장소 루트에서): py -3.13 src/analysis/physics_feature_check.py
"""
import itertools
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from scipy.stats import spearmanr                                          # noqa: E402
from sklearn.metrics import roc_auc_score                                 # noqa: E402

from analysis.preprocess_domain_leakage_check import subsample            # noqa: E402
from features import physics                                              # noqa: E402
from features.preprocess import preprocess_frame                          # noqa: E402

DATA = {
    "real_orig": ("real", "orig", ROOT / "dataset" / "26_2_machinelearning_1st_data_real"),
    "sim_orig": ("sim", "orig", ROOT / "dataset" / "26_2_machinelearning_2nd_data_sim"),
    "real_mir": ("real", "mir", ROOT / "data" / "mirrored" / "real_1st_mirrored_right"),
    "sim_mir": ("sim", "mir", ROOT / "data" / "mirrored" / "sim_2nd_mirrored_left"),
}
SCENE = ROOT / "data" / "annotations" / "sim_scene.csv"
NAMES = physics.NAMES
RAW = ["release_object_tilt_deg", "release_palm_omegaxy_mean_rad_s", "release_impact_speed_m_s", "release_finger_async_s"]
DIMLESS = ["release_object_tilt_ratio", "release_palm_omegaxy_ratio", "release_impact_speed_ratio", "release_finger_async_ratio"]
N_BOOT, SEED = 2000, 0
RHO_MIN, REL_MAX = 0.9, 0.25


def direction(n):
    return physics.FEATURES[n][5]


def dir_auc(y_success, x, n):
    """가설 방향으로 실패를 맞히는 AUC."""
    y_fail = 1 - np.asarray(y_success)
    s = np.asarray(x, float) if direction(n) == "high" else -np.asarray(x, float)
    return float(roc_auc_score(y_fail, s))


def boot_ci(y, x, n, rng):
    y, x = np.asarray(y), np.asarray(x, float)
    i1, i0 = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    vals = []
    for _ in range(N_BOOT):
        idx = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        vals.append(dir_auc(y[idx], x[idx], n))
    return np.percentile(vals, [2.5, 97.5])


def episodes(root):
    out = []
    for lab_dir, label in (("success", 1), ("fail", 0)):
        out += [dict(episode_id=f"{lab_dir}/{f.name}", label=label, ep_no=int(f.stem.split("_")[-1]), path=f)
                for f in sorted((root / lab_dir).glob("episode_*.csv"))]
    return out


def compute_all(objects, t0):
    rows = []
    for ds, (dom, ver, root) in DATA.items():
        for e in episodes(root):
            vals, meta, why = physics.compute_file(e["path"], objects)
            rows.append(dict(dataset=ds, domain_true=dom, version=ver, rate="original", episode_id=e["episode_id"],
                             label=e["label"], ep_no=e["ep_no"], reason=why, **{f"meta_{k}": v for k, v in meta.items()}, **vals))
        print(ds, f"{time.time() - t0:.0f}s")
    sim_dt = float(np.median([np.median(np.diff(pd.read_csv(e["path"], usecols=["timestamp"]).timestamp))
                              for e in episodes(DATA["sim_orig"][2])]))
    for e in episodes(DATA["real_orig"][2]):
        # 솎으면 간격이 sim과 같아져 환경 판별이 sim이 되므로, 물체 상수는 원래 물체(텀블러)로 고정한다
        k = preprocess_frame(subsample(pd.read_csv(e["path"]), sim_dt))
        vals, meta, why = physics.compute(k, objects["real"])
        meta.update(domain=k.get("domain"), hand=k.get("hand"))
        rows.append(dict(dataset="real_orig", domain_true="real", version="orig", rate="subsampled_to_sim",
                         episode_id=e["episode_id"], label=e["label"], ep_no=e["ep_no"], reason=why,
                         **{f"meta_{k}": v for k, v in meta.items()}, **vals))
    print("솎기", f"{time.time() - t0:.0f}s")
    return pd.DataFrame(rows), sim_dt


def univariate(F):
    rng = np.random.default_rng(SEED)
    scene = pd.read_csv(SCENE).set_index("episode_id").scene
    base = F[(F.version == "orig") & (F.rate == "original")]
    rows = []
    for n in NAMES:
        for dom in ("real", "sim", "pooled"):
            d = base if dom == "pooled" else base[base.domain_true == dom]
            d = d[d[n].notna()]
            a = dir_auc(d.label, d[n], n)
            lo, hi = boot_ci(d.label.to_numpy(), d[n].to_numpy(), n, rng)
            row = dict(feature=n, tag=physics.FEATURES[n][1], fail_side=direction(n), domain=dom, n=len(d),
                       n_fail=int((d.label == 0).sum()), dir_auc=a, ci_lo=lo, ci_hi=hi, supported=bool(lo > 0.5),
                       median_success=float(d[d.label == 1][n].median()), median_fail=float(d[d.label == 0][n].median()))
            if dom == "pooled":
                row["domain_separation"] = abs(roc_auc_score((d.domain_true == "real").astype(int), d[n]) - 0.5) * 2
            else:
                row["epno_spearman"] = float(spearmanr(d.ep_no, d[n]).statistic)
            if dom == "sim":
                sc = scene.reindex(d.episode_id).to_numpy()
                row["scene_B_auc"] = float(roc_auc_score(sc == "B", d[n]))
            rows.append(row)
    # 기준선: 에피소드 번호(작을수록 실패라고 놓은 방향 AUC)
    for dom in ("real", "sim"):
        d = base[base.domain_true == dom]
        rows.append(dict(feature="baseline__episode_number", tag="진단", fail_side="low", domain=dom, n=len(d),
                         n_fail=int((d.label == 0).sum()), dir_auc=float(roc_auc_score(1 - d.label, -d.ep_no))))
    return pd.DataFrame(rows)


def rate_invariance(F):
    a = F[(F.dataset == "real_orig") & (F.rate == "original")].set_index("episode_id")
    b = F[(F.dataset == "real_orig") & (F.rate == "subsampled_to_sim")].set_index("episode_id").loc[a.index]
    out = []
    for n in NAMES:
        m = a[n].notna() & b[n].notna()
        iqr = float(np.subtract(*np.percentile(a[n][m], [75, 25])))
        rho = float(spearmanr(a[n][m], b[n][m]).statistic)
        rel = float(np.median(np.abs(a[n][m] - b[n][m])) / iqr) if iqr > 0 else np.nan
        out.append(dict(feature=n, n=int(m.sum()), spearman_rho=rho, rel_err=rel, passed=bool(rho >= RHO_MIN and rel <= REL_MAX)))
    return pd.DataFrame(out)


def hand_invariance(F):
    out = []
    for dom in ("real", "sim"):
        a = F[(F.dataset == f"{dom}_orig") & (F.rate == "original")].set_index("episode_id")
        b = F[(F.dataset == f"{dom}_mir")].set_index("episode_id").loc[a.index]
        out.append(dict(domain=dom, max_abs_diff=float(np.nanmax(np.abs(a[NAMES].to_numpy() - b[NAMES].to_numpy()))),
                        nan_same=bool((a[NAMES].isna().to_numpy() == b[NAMES].isna().to_numpy()).all()),
                        hand_detected_orig=",".join(sorted(a.meta_hand.unique())),
                        hand_detected_mir=",".join(sorted(b.meta_hand.unique()))))
    return pd.DataFrame(out)


def recompute_dimless(d, obj_by_dom):
    """원시값(θ, ω, v, σ)에서 무차원 특징만 다시 계산(전처리 재실행 없음)."""
    out = d.copy()
    for dom, obj in obj_by_dom.items():
        m = out.domain_true == dom
        th = np.radians(out.loc[m, "release_object_tilt_deg"])
        om = out.loc[m, "release_palm_omegaxy_mean_rad_s"]
        out.loc[m, "release_object_tilt_ratio"] = th / obj["alpha_rad"]
        out.loc[m, "release_palm_omegaxy_ratio"] = om / obj["theta_dot_max_rad_s"]
        out.loc[m, "release_impact_speed_ratio"] = out.loc[m, "release_impact_speed_m_s"] / (obj["p_rad_s"] * obj["R_m"])
        out.loc[m, "release_finger_async_ratio"] = obj["p_rad_s"] * out.loc[m, "release_finger_async_s"]
        out.loc[m, "release_topple_margin_S"] = [physics.topple_margin(t, w, obj) for t, w in zip(th, om)]
    return out


def sensitivity(F):
    cfg = json.loads(physics.DIM_PATH.read_text(encoding="utf-8"))["sensitivity"]
    base = F[(F.version == "orig") & (F.rate == "original")]
    rows = []
    for tw, th, cw in itertools.product(cfg["tumbler_width_m"], cfg["tumbler_height_m"], cfg["cube_width_m"]):
        objs = {"real": physics.object_constants(tw, th), "sim": physics.object_constants(cw, cw)}
        d = recompute_dimless(base, objs)
        row = dict(tumbler_w=tw, tumbler_h=th, cube_w=cw, tumbler_alpha_deg=objs["real"]["alpha_deg"])
        for n in ["release_topple_margin_S"] + DIMLESS:
            dd = d[d[n].notna()]
            row[f"{n}__pooled"] = dir_auc(dd.label, dd[n], n)
            row[f"{n}__domain_sep"] = abs(roc_auc_score((dd.domain_true == "real").astype(int), dd[n]) - 0.5) * 2
        for dom in ("real", "sim"):
            dd = d[(d.domain_true == dom) & d.release_topple_margin_S.notna()]
            row[f"S__{dom}"] = dir_auc(dd.label, dd.release_topple_margin_S, "release_topple_margin_S")
            row[f"S_floored_frac__{dom}"] = float((dd.release_topple_margin_S <= physics.S_FLOOR).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def plot(F, objects, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    (out / "figures").mkdir(exist_ok=True)
    base = F[(F.version == "orig") & (F.rate == "original")]
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    x = np.linspace(0, 1, 200)
    for dom, ls in (("real", "-"), ("sim", "--")):
        o = objects[dom]
        ax.plot(x, np.sin(o["alpha_rad"] * (1 - x) / 2) / np.sin(o["alpha_rad"] / 2), "k" + ls, lw=1.2,
                label=f"넘어짐 경계 S = 0 ({'텀블러' if dom == 'real' else '큐브'}, α = {o['alpha_deg']:.1f}°, 가정 치수)")
        for lab, col in ((1, "#1f77b4"), (0, "#d62728")):
            d = base[(base.domain_true == dom) & (base.label == lab)]
            ax.scatter(d.release_object_tilt_ratio, d.release_palm_omegaxy_ratio, s=36 if dom == "real" else 30,
                       marker="o" if dom == "real" else "s", facecolors=col if dom == "real" else "none", edgecolors=col,
                       alpha=0.8, label=f"{dom} {'성공' if lab else '실패'} ({len(d)})")
    ax.set_xlabel("θ0 / α  (잡은 뒤 기운 각 ÷ 물체가 넘어지는 각)")
    ax.set_ylabel("|ω_xy| / ω_max  (놓기 직전 회전 빠르기 ÷ 견디는 최대치 2p·sin(α/2))")
    ax.set_xlim(0, max(1.3, float(base.release_object_tilt_ratio.max()) * 1.05))
    ax.set_ylim(0, max(1.05, float(base.release_palm_omegaxy_ratio.max()) * 1.1))
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("강체 로킹 안정 평면: 곡선 아래·왼쪽 = 이론상 넘어지지 않음 (치수는 가정값)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "figures" / "01_stability_plane.png", dpi=150)
    plt.close(fig)

    show = ["release_topple_margin_S"] + DIMLESS
    fig, axes = plt.subplots(1, len(show), figsize=(3.3 * len(show), 4.6))
    rng = np.random.default_rng(0)
    for ax, n in zip(axes, show):
        for i, (dom, lab) in enumerate(itertools.product(("real", "sim"), (1, 0))):
            v = base[(base.domain_true == dom) & (base.label == lab)][n].dropna()
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=10, c="#1f77b4" if lab else "#d62728", alpha=0.7)
            ax.plot([i - 0.25, i + 0.25], [v.median()] * 2, "k-", lw=2)
        ax.set_xticks(range(4), ["real\n성공", "real\n실패", "sim\n성공", "sim\n실패"], fontsize=8)
        ax.set_title(n.replace("release_", ""), fontsize=9)
    fig.suptitle("무차원 물리 특징의 분포(검은 선 = 중앙값). 원본 91개, 원래 라벨", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "figures" / "02_dimensionless_by_domain_label.png", dpi=140)
    plt.close(fig)


def write_summary(out, U, RI, HI, SE, objects, sim_dt, F, elapsed):
    def u(n, dom):
        return U[(U.feature == n) & (U.domain == dom)].iloc[0]
    base = F[(F.version == "orig") & (F.rate == "original")]
    n_reason = int((base.reason != "").sum())
    L = ["# 무차원 물리 특징 점검 (자동 생성 요약)", "",
         f"실행: {out.name} · 소요 {elapsed:.0f}초 · 스크립트 `src/analysis/physics_feature_check.py` · 특징 `src/features/physics.py`", "",
         "물체 치수는 **가정값**(data/reference/object_dimensions.json). "
         + "; ".join(f"{d}={o['name']} 폭 {o['width_m'] * 100:.0f} cm·높이 {o['height_m'] * 100:.0f} cm → α {o['alpha_deg']:.1f}°, "
                     f"θ̇_max {o['theta_dot_max_rad_s']:.2f} rad/s, pR {o['p_rad_s'] * o['R_m']:.2f} m/s" for d, o in objects.items()), "",
         "## 한눈에 보기"]
    sup = {dom: [n for n in NAMES if u(n, dom).supported] for dom in ("real", "sim", "pooled")}
    L += [f"- 방향 가설 지지(95% 구간 하한 > 0.5): real {len(sup['real'])}개 {sup['real'] or ''}, sim {len(sup['sim'])}개 {sup['sim'] or ''}, "
          f"합친 91개 {len(sup['pooled'])}개 {sup['pooled'] or ''}.",
          f"- 여유도 S 방향 AUC: real {u('release_topple_margin_S', 'real').dir_auc:.2f} "
          f"[{u('release_topple_margin_S', 'real').ci_lo:.2f}, {u('release_topple_margin_S', 'real').ci_hi:.2f}], "
          f"sim {u('release_topple_margin_S', 'sim').dir_auc:.2f} [{u('release_topple_margin_S', 'sim').ci_lo:.2f}, "
          f"{u('release_topple_margin_S', 'sim').ci_hi:.2f}], 합침 {u('release_topple_margin_S', 'pooled').dir_auc:.2f}. "
          f"치수 27조합에서 합친 AUC 범위 {SE['release_topple_margin_S__pooled'].min():.2f}~{SE['release_topple_margin_S__pooled'].max():.2f}.",
          "- 무차원화가 두 도메인을 한 척도에 올렸는지(합친 91개 real/sim 분리도, 낮을수록 같은 척도): "
          + ", ".join(f"{r.replace('release_', '')} {u(r, 'pooled').domain_separation:.2f}→{u(d, 'pooled').domain_separation:.2f}"
                      for r, d in zip(RAW, DIMLESS)) + ".",
          f"- 주기 불변성 통과 {int(RI.passed.sum())}/{len(RI)}, 손 교체 최대 차이 {HI.max_abs_diff.max():.1e}. 계산 실패·경고 {n_reason}건.",
          f"- 기준선(에피소드 번호, 작을수록 실패) 방향 AUC: real {u('baseline__episode_number', 'real').dir_auc:.2f}, "
          f"sim {u('baseline__episode_number', 'sim').dir_auc:.2f}.", "",
          "## 1. 도메인별 단변량 방향 AUC (가설 방향으로 실패 맞히기, 부트스트랩 95% 구간)", "",
          "| 특징 | 태그 | 실패 쪽 | real AUC [95%] | sim AUC [95%] | 합친 91 AUC [95%] | real/sim 분리도 | 번호 상관 real / sim | sim 장면 B AUC |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n in NAMES:
        r, s, p = u(n, "real"), u(n, "sim"), u(n, "pooled")
        f = lambda x: f"{x.dir_auc:.2f} [{x.ci_lo:.2f}, {x.ci_hi:.2f}]{' ✓' if x.supported else ''}"  # noqa: E731
        L.append(f"| {n} | {r.tag} | {r.fail_side} | {f(r)} | {f(s)} | {f(p)} | {p.domain_separation:.2f} | "
                 f"{r.epno_spearman:+.2f} / {s.epno_spearman:+.2f} | {s.scene_B_auc:.2f} |")
    L += ["", "✓ = 구간 하한 > 0.5. 같은 도메인 안에서 원시값과 무차원값(예: tilt_deg와 tilt_ratio)의 AUC는 같다(상수로 나눔). "
          "장면 B AUC가 0.5에서 멀면 그 특징은 sim 장면(빨강/초록 큐브, 수집 시기)과 겹친다.", "",
          "### 성공·실패 중앙값", "", "| 특징 | real 성공 | real 실패 | sim 성공 | sim 실패 |", "|---|---|---|---|---|"]
    for n in NAMES:
        L.append(f"| {n} | {u(n, 'real').median_success:.3g} | {u(n, 'real').median_fail:.3g} | "
                 f"{u(n, 'sim').median_success:.3g} | {u(n, 'sim').median_fail:.3g} |")
    L += ["", f"## 2. 주기 불변성 (real 48개를 sim 주기 {sim_dt * 1000:.1f} ms로 솎음)", "",
          "| 특징 | ρ | 상대오차 | 통과 |", "|---|---|---|---|"]
    L += [f"| {r.feature} | {r.spearman_rho:.3f} | {r.rel_err:.2f} | {'O' if r.passed else 'X'} |" for r in RI.itertuples()]
    L += ["", "## 3. 손 불변성 (원본 vs 좌우 반전 파일)", ""]
    L += [f"- {r.domain}: 최대 차이 {r.max_abs_diff:.1e}, NaN 위치 같음 {r.nan_same}, 검출 손 원본 {r.hand_detected_orig} → 반전 {r.hand_detected_mir}"
          for r in HI.itertuples()]
    L += ["", "## 4. 물체 치수 민감도 (27조합, 무차원 특징만 재계산)", "",
          "| 지표 | 최소 | 중앙값 | 최대 |", "|---|---|---|---|"]
    for c in ["S__real", "S__sim", "release_topple_margin_S__pooled", "release_object_tilt_ratio__pooled",
              "release_impact_speed_ratio__pooled", "release_object_tilt_ratio__domain_sep", "release_impact_speed_ratio__domain_sep",
              "S_floored_frac__real", "S_floored_frac__sim"]:
        L.append(f"| {c} | {SE[c].min():.2f} | {SE[c].median():.2f} | {SE[c].max():.2f} |")
    L += ["", "S__real·S__sim = 각 도메인 안의 S 방향 AUC(치수가 바뀌면 S의 비선형 때문에 조금 달라진다). "
          "S_floored_frac = θ₀ ≥ α라 S가 하한 −1로 잘린 비율.", "",
          "## 해석할 때 주의",
          "- 물체 기울기를 '잡은 뒤 손바닥이 기운 각'으로 대신했다. 쥐는 동안 물체가 손 안에서 미끄러지거나 돌면 틀린다.",
          "- 치수는 가정이다. 같은 도메인 안의 순위·AUC는 치수와 무관하지만, S와 두 도메인을 합친 비교는 치수에 따라 달라진다(4절).",
          "- 텀블러는 원통, 큐브는 정육면체지만 2D 직사각 블록으로 근사했다. 미끄러짐·튐(큐브 충돌, 카드 2)은 이론에 없다.",
          "- sim 라벨은 재판정 전 원래 라벨이다. 단변량 AUC는 표본이 작아(실패 21·26개) 구간이 넓다. 이 표로 특징을 고르지 않는다.", "",
          "## 파일",
          "- `features.csv`(원본·반전·솎음 전부) / `univariate_auc.csv` / `rate_invariance.csv` / `hand_invariance.csv` / `dimension_sensitivity.csv`",
          "- `figures/01_stability_plane.png`, `figures/02_dimensionless_by_domain_label.png` / `run_config.json`"]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    t0 = time.time()
    out = ROOT / "output_v2" / "physics_feature_check" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    out.mkdir(parents=True)
    objects = physics.load_objects()
    F, sim_dt = compute_all(objects, t0)
    F.to_csv(out / "features.csv", index=False, encoding="utf-8-sig")
    U, RI, HI, SE = univariate(F), rate_invariance(F), hand_invariance(F), sensitivity(F)
    U.to_csv(out / "univariate_auc.csv", index=False, encoding="utf-8-sig")
    RI.to_csv(out / "rate_invariance.csv", index=False, encoding="utf-8-sig")
    HI.to_csv(out / "hand_invariance.csv", index=False, encoding="utf-8-sig")
    SE.to_csv(out / "dimension_sensitivity.csv", index=False, encoding="utf-8-sig")
    plot(F, objects, out)
    elapsed = time.time() - t0
    write_summary(out, U, RI, HI, SE, objects, sim_dt, F, elapsed)
    (out / "run_config.json").write_text(json.dumps(dict(
        script="src/analysis/physics_feature_check.py", created=datetime.now().isoformat(timespec="seconds"),
        objects=objects, object_dimensions_file="data/reference/object_dimensions.json",
        features={n: dict(tag=v[1], unit=v[2], definition=v[3], fail_side=v[5]) for n, v in physics.FEATURES.items()},
        constants=dict(open_start=physics.OPEN_START, post_s=physics.POST_S, omega_win_s=physics.OMEGA_WIN_S,
                       min_span_rad=physics.MIN_SPAN_RAD, S_floor=physics.S_FLOOR),
        bootstrap=dict(n=N_BOOT, seed=SEED, stratified=True), rate_criteria=dict(rho_min=RHO_MIN, rel_err_max=REL_MAX),
        subsample_dt_s=sim_dt, labels="교수 제공 원래 라벨(sim 재판정 전)", elapsed_s=round(elapsed, 1)),
        ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("완료:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
