"""공통 전처리 점검: 기록 주기(30 Hz vs 9.3 Hz)에 따른 특징 왜곡과 도메인 누출을 수치로 본다.
(2026-12-11 재훈 요청 · 논문 조사 보고서 D 로드맵 2번 · 실험 JSON 밖의 점검 스크립트)

비교하는 전처리 2가지 (features/preprocess.py의 Settings)
  common : 관절각 3 Hz 0위상 Butterworth 2차 → 10 Hz 격자 → FK → SG 3차·0.7 s 미분      (제안)
  native : 필터 없음, 원래 기록 주기 그대로 → FK → np.gradient 반복                         (기존 방식에 가까움)
두 방식 모두 작업 손 검출 + 왼팔 기준 거울, 잡기·놓기 검출 규칙은 같다.

후보 특징 10개(모델 입력용으로 고른 것이 아니라 전처리 점검용. 라벨로 고르지 않음, 이 표에서 모델 특징을 고르지 않는다)
  [pre]    pre1s_palm_speed_mean, pre1s_palm_vz_mean, pre1s_palm_acc_rms, pre1s_palm_omega_mean : [t_r−1 s, t_r]
  [pre]    transport_speed_peak, transport_jerk_p95, transport_ldlj_v, transport_sparc_fc3 : [t_g, t_r] (매끄러움은 2 s 이상일 때만)
  [during] release_finger_open_rate_peak : [t_r−0.5, t_r+0.5] 손 닫힘 감소 속도 최댓값,  release_palm_height_rel : z(t_r)−z(t_g)

점검 (판정 기준은 실행 전에 정함)
  A. 주기 불변성: real 48개를 sim 주기(sim 43개 간격 중앙값)로 솎아 같은 전처리를 다시 돌린다. 같은 에피소드라 특징이 같아야 한다.
     지표: 스피어만 ρ(30 Hz 값 vs 솎은 값), 상대 오차 = 중앙값|차이| / IQR(30 Hz 값). 통과 = ρ ≥ 0.9 이고 상대 오차 ≤ 0.25
  B. 도메인 누출: 원본 91개에서 특징 하나로 real/sim을 가르는 AUC. 분리도 = |AUC − 0.5| × 2. 0.6 이상(AUC ≥ 0.8 또는 ≤ 0.2)이면
     '도메인 정보 강함'으로 표시. 공통 모델에 그대로 넣으면 도메인 대리 변수가 될 위험. A를 통과한 특징의 누출은 주기 탓이 아니라
     실제 동작·물체 차이일 가능성이 크다
  C. 손 불변성: data/mirrored 반전 파일로 같은 특징을 계산해 원본과의 최대 차이
  D. 환경 판별: timestamp 간격 중앙값 < 0.07 s → real. 원본·반전 182개 정답률과 경계까지의 여유
  E. 속도: 파일 하나 전처리 시간(공통 방식, CSV 읽기 제외) 중앙값·최대
각 도메인 안의 라벨 AUC는 참고로만 낸다(특징 선택에 쓰지 않음).

실행(저장소 루트에서): py -3.13 src/analysis/preprocess_domain_leakage_check.py
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from scipy.stats import spearmanr                                        # noqa: E402
from sklearn.metrics import roc_auc_score                               # noqa: E402

from features.preprocess import COMMON, NATIVE, preprocess_frame        # noqa: E402
from features.smoothness import ldlj_v, sparc                           # noqa: E402
from pipeline.routing import DOMAIN_DT_S                                # noqa: E402

DATA = {  # 이름: (도메인, 버전, 폴더)
    "real_orig": ("real", "orig", ROOT / "dataset" / "26_2_machinelearning_1st_data_real"),
    "sim_orig": ("sim", "orig", ROOT / "dataset" / "26_2_machinelearning_2nd_data_sim"),
    "real_mir": ("real", "mir", ROOT / "data" / "mirrored" / "real_1st_mirrored_right"),
    "sim_mir": ("sim", "mir", ROOT / "data" / "mirrored" / "sim_2nd_mirrored_left"),
}
SETTINGS = {"common": COMMON, "native": NATIVE}
FEATURES = {  # 이름: (태그, 단위, 설명)
    "pre1s_palm_speed_mean": ("pre", "m/s", "놓기 직전 1 s 손바닥 속력 평균"),
    "pre1s_palm_vz_mean": ("pre", "m/s", "놓기 직전 1 s 손바닥 z속도 평균"),
    "pre1s_palm_acc_rms": ("pre", "m/s²", "놓기 직전 1 s 손바닥 가속도 크기 RMS"),
    "pre1s_palm_omega_mean": ("pre", "rad/s", "놓기 직전 1 s 손바닥 각속도 크기 평균"),
    "transport_speed_peak": ("pre", "m/s", "운반(잡기~놓기) 손바닥 최고 속력"),
    "transport_jerk_p95": ("pre", "m/s³", "운반 jerk 크기 95백분위"),
    "transport_ldlj_v": ("pre", "-", "운반 속력의 LDLJ-V (2 s 이상)"),
    "transport_sparc_fc3": ("pre", "-", "운반 속력의 SPARC, fc 3 Hz (2 s 이상)"),
    "release_finger_open_rate_peak": ("during", "rad/s", "놓기 ±0.5 s 손 닫힘 감소 속도 최댓값"),
    "release_palm_height_rel": ("during", "m", "놓은 높이 − 잡은 높이 (미분 없음, 대조)"),
}
NAMES = list(FEATURES)
RHO_MIN, REL_MAX, SEP_FLAG = 0.9, 0.25, 0.6


def features(k):
    vals = {n: np.nan for n in NAMES}
    if not k.get("ok"):
        return vals
    t, g, r = k["t"], k["g"], k["r"]
    fs = 1.0 / float(np.median(np.diff(t)))
    sp = np.linalg.norm(k["v"], axis=1)
    pre = (t >= t[r] - 1.0) & (t <= t[r])
    if pre.sum() >= 2:
        vals["pre1s_palm_speed_mean"] = float(sp[pre].mean())
        vals["pre1s_palm_vz_mean"] = float(k["v"][pre, 2].mean())
        vals["pre1s_palm_acc_rms"] = float(np.sqrt(np.mean(np.sum(k["a"][pre] ** 2, axis=1))))
        vals["pre1s_palm_omega_mean"] = float(np.linalg.norm(k["w"][pre], axis=1).mean())
    tr = slice(g, r + 1)
    vals["transport_speed_peak"] = float(sp[tr].max())
    vals["transport_jerk_p95"] = float(np.percentile(np.linalg.norm(k["j"][tr], axis=1), 95))
    if t[r] - t[g] >= 2.0:
        vals["transport_ldlj_v"] = ldlj_v(sp[tr], fs)
        vals["transport_sparc_fc3"] = sparc(sp[tr], fs, fc=3.0)
    rel = (t >= t[r] - 0.5) & (t <= t[r] + 0.5)
    vals["release_finger_open_rate_peak"] = float(np.max(-k["closure_rate"][rel]))
    vals["release_palm_height_rel"] = float(k["palm"][r, 2] - k["palm"][g, 2])
    return vals


def episodes(root):
    rows = []
    for lab_dir, label in (("success", 1), ("fail", 0)):
        rows += [dict(episode_id=f"{lab_dir}/{f.name}", label=label, path=f) for f in sorted((root / lab_dir).glob("episode_*.csv"))]
    return rows


def subsample(df, dt_target):
    """원래 timestamp에서 t0 + k·dt_target에 가장 가까운 행만 남긴다(더 느린 기록 주기를 흉내)."""
    t = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(float)
    want = t[0] + np.arange(0.0, t[-1] - t[0] + 1e-9, dt_target)
    idx = np.unique(np.abs(t[None, :] - want[:, None]).argmin(axis=1))
    return df.iloc[idx].reset_index(drop=True)


def run_all(t0):
    rows, timing, sim_dts = [], [], []
    for ds, (dom, ver, root) in DATA.items():
        for e in episodes(root):
            df = pd.read_csv(e["path"])
            for sname, s in SETTINGS.items():
                tic = time.perf_counter()
                k = preprocess_frame(df, s)
                el = time.perf_counter() - tic
                if sname == "common":
                    timing.append(el)
                rows.append(dict(dataset=ds, domain_true=dom, version=ver, rate="original", settings=sname,
                                 episode_id=e["episode_id"], label=e["label"], ok=k.get("ok", False), reason=k.get("reason", ""),
                                 domain_detected=k.get("domain"), hand_detected=k.get("hand"), dt_median=k.get("dt_median"),
                                 t_grasp=k.get("t_grasp", np.nan), t_release=k.get("t_release", np.nan),
                                 n_cycles=k.get("n_cycles", 0), **features(k)))
            if ds == "sim_orig":
                sim_dts.append(rows[-1]["dt_median"])
        print(ds, f"{time.time() - t0:.0f}s")
    dt_sim = float(np.median(sim_dts))
    for e in episodes(DATA["real_orig"][2]):
        df = subsample(pd.read_csv(e["path"]), dt_sim)
        for sname, s in SETTINGS.items():
            k = preprocess_frame(df, s)
            rows.append(dict(dataset="real_orig", domain_true="real", version="orig", rate="subsampled_to_sim", settings=sname,
                             episode_id=e["episode_id"], label=e["label"], ok=k.get("ok", False), reason=k.get("reason", ""),
                             domain_detected=k.get("domain"), hand_detected=k.get("hand"), dt_median=k.get("dt_median"),
                             t_grasp=k.get("t_grasp", np.nan), t_release=k.get("t_release", np.nan),
                             n_cycles=k.get("n_cycles", 0), **features(k)))
    print("솎기 완료", f"{time.time() - t0:.0f}s")
    return pd.DataFrame(rows), np.array(timing), dt_sim


def rate_invariance(F):
    out = []
    for sname in SETTINGS:
        a = F[(F.dataset == "real_orig") & (F.settings == sname) & (F.rate == "original")].set_index("episode_id")
        b = F[(F.dataset == "real_orig") & (F.settings == sname) & (F.rate == "subsampled_to_sim")].set_index("episode_id")
        b = b.loc[a.index]
        dtr = (a.t_release - b.t_release).abs()
        for n in NAMES:
            x, y = a[n], b[n]
            m = x.notna() & y.notna()
            iqr = float(np.subtract(*np.percentile(x[m], [75, 25]))) if m.sum() else np.nan
            rho = float(spearmanr(x[m], y[m]).statistic) if m.sum() > 2 else np.nan
            rel = float(np.median(np.abs(x[m] - y[m])) / iqr) if m.sum() and iqr > 0 else np.nan
            out.append(dict(settings=sname, feature=n, tag=FEATURES[n][0], n=int(m.sum()), spearman_rho=rho,
                            rel_err_median_over_iqr=rel, ratio_median_sub_over_orig=float(np.median(y[m] / x[m])) if m.sum() else np.nan,
                            passed=bool(rho >= RHO_MIN and rel <= REL_MAX) if np.isfinite(rho) and np.isfinite(rel) else False,
                            release_time_shift_max_s=float(dtr.max())))
    return pd.DataFrame(out)


def leakage(F):
    out = []
    for sname in SETTINGS:
        d = F[(F.version == "orig") & (F.settings == sname) & (F.rate == "original")]
        for n in NAMES:
            m = d[n].notna()
            yd = (d.domain_true[m] == "real").astype(int)
            auc = float(roc_auc_score(yd, d[n][m])) if yd.nunique() == 2 else np.nan
            row = dict(settings=sname, feature=n, tag=FEATURES[n][0], n=int(m.sum()), domain_auc_real=auc,
                       domain_separation=abs(auc - 0.5) * 2, flag_domain_strong=abs(auc - 0.5) * 2 >= SEP_FLAG,
                       median_real=float(d[n][m & (d.domain_true == "real")].median()),
                       median_sim=float(d[n][m & (d.domain_true == "sim")].median()))
            for dom in ("real", "sim"):
                dd = d[m & (d.domain_true == dom)]
                row[f"label_auc_success_{dom}"] = float(roc_auc_score(dd.label, dd[n])) if dd.label.nunique() == 2 else np.nan
            out.append(row)
    return pd.DataFrame(out)


def hand_invariance(F):
    out = []
    for dom in ("real", "sim"):
        a = F[(F.dataset == f"{dom}_orig") & (F.settings == "common") & (F.rate == "original")].set_index("episode_id")
        b = F[(F.dataset == f"{dom}_mir") & (F.settings == "common") & (F.rate == "original")].set_index("episode_id").loc[a.index]
        for n in NAMES:
            m = a[n].notna() | b[n].notna()
            same_nan = bool((a[n].isna() == b[n].isna()).all())
            out.append(dict(domain=dom, feature=n, n=int(m.sum()), nan_pattern_same=same_nan,
                            max_abs_diff=float(np.nanmax(np.abs(a[n] - b[n]))) if (a[n].notna() & b[n].notna()).any() else np.nan))
    return pd.DataFrame(out)


def plot(F, R, L, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    (out / "figures").mkdir(exist_ok=True)
    show = ["pre1s_palm_acc_rms", "transport_jerk_p95", "pre1s_palm_omega_mean", "transport_ldlj_v"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
    for i, sname in enumerate(("native", "common")):
        a = F[(F.dataset == "real_orig") & (F.settings == sname) & (F.rate == "original")].set_index("episode_id")
        b = F[(F.dataset == "real_orig") & (F.settings == sname) & (F.rate == "subsampled_to_sim")].set_index("episode_id").loc[a.index]
        for jx, n in enumerate(show):
            ax = axes[i, jx]
            ax.scatter(a[n], b[n], s=14, c=np.where(a.label == 1, "#1f77b4", "#d62728"))
            lo, hi = np.nanmin([a[n].min(), b[n].min()]), np.nanmax([a[n].max(), b[n].max()])
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
            r = R[(R.settings == sname) & (R.feature == n)].iloc[0]
            ax.set_title(f"{'필터 없음·원래 주기' if sname == 'native' else '공통(3 Hz→10 Hz→SG)'}\n{n}\nρ={r.spearman_rho:.2f}, "
                         f"상대오차={r.rel_err_median_over_iqr:.2f}", fontsize=9)
            ax.set_xlabel(f"real 30 Hz [{FEATURES[n][1]}]", fontsize=8)
            ax.set_ylabel("같은 에피소드를 9.3 Hz로 솎음", fontsize=8)
    fig.suptitle("주기 불변성: 같은 real 에피소드를 sim 주기로 솎았을 때 특징값이 대각선(같은 값)에 머무는가 (파랑 성공 / 빨강 실패)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "figures" / "01_rate_invariance_native_vs_common.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(NAMES))
    for off, sname, col in ((-0.2, "native", "#bbbbbb"), (0.2, "common", "#1f77b4")):
        d = L[L.settings == sname].set_index("feature").loc[NAMES]
        ax.barh(y + off, d.domain_separation, height=0.38, color=col,
                label="필터 없음·원래 주기" if sname == "native" else "공통 전처리")
    ax.axvline(SEP_FLAG, color="#d62728", ls="--", lw=1, label=f"도메인 정보 강함 기준 {SEP_FLAG}")
    ax.set_yticks(y, NAMES, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("특징 하나로 real/sim을 가르는 분리도 = |AUC - 0.5| × 2 (원본 91개)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.set_title("도메인 누출: 막대가 길수록 그 특징만으로 환경을 알아맞힌다", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "figures" / "02_domain_separation_by_feature.png", dpi=140)
    plt.close(fig)


def write_summary(out, F, R, L, H, timing, dt_sim, elapsed):
    orig = F[(F.settings == "common") & (F.rate == "original")]
    dom_ok = int((orig.domain_detected == orig.domain_true).sum())
    hand_true = {"real_orig": "left", "real_mir": "right", "sim_orig": "right", "sim_mir": "left"}
    hand_ok = int((orig.hand_detected == orig.dataset.map(hand_true)).sum())
    dts = orig.groupby("domain_true").dt_median.agg(["min", "max"])
    ok_n = orig[orig.version == "orig"].groupby("domain_true").ok.sum()
    Rc, Rn = R[R.settings == "common"].set_index("feature"), R[R.settings == "native"].set_index("feature")
    Lc, Ln = L[L.settings == "common"].set_index("feature"), L[L.settings == "native"].set_index("feature")
    passed = [n for n in NAMES if Rc.loc[n, "passed"]]
    flagged = [n for n in NAMES if Lc.loc[n, "flag_domain_strong"]]
    usable = [n for n in passed if n not in flagged]
    Ls = ["# 공통 전처리 점검 — 기록 주기 불변성과 도메인 누출 (자동 생성 요약)", "",
          f"실행: {out.name} · 소요 {elapsed:.0f}초 · 스크립트 `src/analysis/preprocess_domain_leakage_check.py` · 전처리 `src/features/preprocess.py`", "",
          "## 한눈에 보기",
          f"- 주기 불변성(같은 real 에피소드를 sim 주기 {dt_sim * 1000:.1f} ms로 솎음): 공통 전처리 통과 {len(passed)}/{len(NAMES)}개, "
          f"필터 없는 원래 방식 통과 {int(Rn.passed.sum())}/{len(NAMES)}개 (기준 ρ ≥ {RHO_MIN}, 상대 오차 ≤ {REL_MAX}).",
          f"- 도메인 누출(분리도 ≥ {SEP_FLAG}): 공통 전처리 {len(flagged)}개 [{', '.join(flagged) or '없음'}], 원래 방식 "
          f"{int(Ln.flag_domain_strong.sum())}개.",
          f"- 주기에 강하고 도메인 정보도 약한 특징(다음 단계 공통 모델 후보 풀): {', '.join(usable) or '없음'}.",
          f"- 환경 판별 {dom_ok}/{len(orig)}, 작업 손 판별 {hand_ok}/{len(orig)} (원본+반전). 공통 전처리 파일당 시간 중앙값 "
          f"{np.median(timing) * 1000:.1f} ms, 최대 {timing.max() * 1000:.1f} ms(읽기 제외, 판별·필터·FK·미분·이벤트 포함).", "",
          "## A. 주기 불변성 (real 48개, 30 Hz 값 vs sim 주기로 솎은 값)", "",
          "| 특징 | 태그 | 공통 ρ | 공통 상대오차 | 공통 솎음/원래 비 | 공통 통과 | 원래 ρ | 원래 상대오차 | 원래 솎음/원래 비 | 원래 통과 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n in NAMES:
        c, d = Rc.loc[n], Rn.loc[n]
        Ls.append(f"| {n} | {c.tag} | {c.spearman_rho:.3f} | {c.rel_err_median_over_iqr:.2f} | {c.ratio_median_sub_over_orig:.2f} | "
                  f"{'O' if c.passed else 'X'} | {d.spearman_rho:.3f} | {d.rel_err_median_over_iqr:.2f} | "
                  f"{d.ratio_median_sub_over_orig:.2f} | {'O' if d.passed else 'X'} |")
    Ls += ["", f"놓기 시각 차이(솎기 전후) 최대: 공통 {Rc.release_time_shift_max_s.iloc[0]:.2f} s, 원래 {Rn.release_time_shift_max_s.iloc[0]:.2f} s. "
           "상대오차 = 중앙값|차이| / IQR(30 Hz 값). 솎음/원래 비 = 에피소드별 비의 중앙값(1이면 크기도 같음).", "",
           "## B. 도메인 누출 (원본 91개, 특징 하나로 real/sim 가르기)", "",
           "| 특징 | 공통 AUC(real) | 공통 분리도 | 원래 분리도 | real 중앙값 | sim 중앙값 | 참고: 라벨 AUC real | 참고: 라벨 AUC sim |",
           "|---|---|---|---|---|---|---|---|"]
    for n in NAMES:
        c = Lc.loc[n]
        Ls.append(f"| {n} | {c.domain_auc_real:.2f} | {c.domain_separation:.2f}{' ⚠' if c.flag_domain_strong else ''} | "
                  f"{Ln.loc[n, 'domain_separation']:.2f} | {c.median_real:.4g} | {c.median_sim:.4g} | "
                  f"{c.label_auc_success_real:.2f} | {c.label_auc_success_sim:.2f} |")
    Ls += ["", "라벨 AUC는 성공=1 기준(0.5보다 작으면 값이 클수록 실패). 특징 선택에 쓰지 않은 참고값이다.", "",
           "## C. 손 불변성 (공통 전처리, 원본 vs 좌우 반전 파일)", "",
           f"최대 차이: {H.max_abs_diff.max():.2e}, NaN 위치 같음: {bool(H.nan_pattern_same.all())} → 손을 바꿔도 특징값이 같다.", "",
           "## D. 환경 판별 규칙 (timestamp 간격 중앙값 < 0.07 s → real)", "",
           f"- 정답 {dom_ok}/{len(orig)}. real 간격 {dts.loc['real', 'min'] * 1000:.1f}~{dts.loc['real', 'max'] * 1000:.1f} ms, "
           f"sim {dts.loc['sim', 'min'] * 1000:.1f}~{dts.loc['sim', 'max'] * 1000:.1f} ms. 경계 {DOMAIN_DT_S * 1000:.0f} ms까지 여유: "
           f"real {(DOMAIN_DT_S - dts.loc['real', 'max']) * 1000:.1f} ms, sim {(dts.loc['sim', 'min'] - DOMAIN_DT_S) * 1000:.1f} ms.",
           "- 라벨·물체·손과 무관한 기록 장치 속성 하나만 보므로, 교수 답변(주기는 테스트에서도 유지)이 전제인 한 가장 가볍고 누출 없는 분기 근거다.",
           f"- 잡기·놓기 주기 검출 성공(공통, 원본): real {int(ok_n.get('real', 0))}/48, sim {int(ok_n.get('sim', 0))}/43.", "",
           "## 해석과 한계",
           "- 주기 불변성은 real을 솎아서만 확인할 수 있다(sim을 30 Hz로 기록한 자료가 없음). 솎은 real은 sim과 같은 주기지만 sim의 추종 오차·잡음은 없다.",
           "- 분리도가 높게 남은 특징은 주기 때문이 아니라 실제 동작 속도·물체·추종 특성 차이일 수 있다. 공통 모델에 넣으려면 도메인별 성공 기준 정규화(카드 5)나 무차원화(카드 1)가 필요하다.",
           "- jerk는 10 Hz·0.7 s 창(7점)에서 3차 미분이라 잡음이 크다(카드 9). 매끄러움 지표는 운반이 2 s 이상인 에피소드만 계산했다.",
           "- 이 표로 모델 특징을 고르지 않는다. 다음 단계(로드맵 3·4)에서 물리 가설로 특징을 정하고 중첩 CV 안에서 평가한다.", "",
           "## 파일",
           "- `features_long.csv` 모든 에피소드 × 전처리 × 주기의 특징 / `rate_invariance.csv` / `domain_leakage.csv` / `hand_invariance.csv`",
           "- `figures/01_rate_invariance_native_vs_common.png`, `figures/02_domain_separation_by_feature.png` / `run_config.json`"]
    (out / "summary.md").write_text("\n".join(Ls) + "\n", encoding="utf-8")
    return passed, flagged, usable


def main():
    t0 = time.time()
    out = ROOT / "output_v2" / "preprocess_domain_leakage_check" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    out.mkdir(parents=True)
    F, timing, dt_sim = run_all(t0)
    F.to_csv(out / "features_long.csv", index=False, encoding="utf-8-sig")
    R, L, H = rate_invariance(F), leakage(F), hand_invariance(F)
    R.to_csv(out / "rate_invariance.csv", index=False, encoding="utf-8-sig")
    L.to_csv(out / "domain_leakage.csv", index=False, encoding="utf-8-sig")
    H.to_csv(out / "hand_invariance.csv", index=False, encoding="utf-8-sig")
    plot(F, R, L, out)
    elapsed = time.time() - t0
    passed, flagged, usable = write_summary(out, F, R, L, H, timing, dt_sim, elapsed)
    (out / "run_config.json").write_text(json.dumps(dict(
        script="src/analysis/preprocess_domain_leakage_check.py", created=datetime.now().isoformat(timespec="seconds"),
        settings={k: v.__dict__ for k, v in SETTINGS.items()}, features={k: list(v) for k, v in FEATURES.items()},
        data={k: dict(domain=v[0], version=v[1], root=str(v[2].relative_to(ROOT)).replace("\\", "/")) for k, v in DATA.items()},
        subsample_dt_s=dt_sim, criteria=dict(rate_rho_min=RHO_MIN, rate_rel_err_max=REL_MAX, domain_separation_flag=SEP_FLAG),
        domain_rule_dt_s=DOMAIN_DT_S, results=dict(rate_passed=passed, domain_flagged=flagged, candidate_pool=usable),
        timing_ms=dict(median=float(np.median(timing) * 1000), max=float(timing.max() * 1000)),
        elapsed_s=round(elapsed, 1)), ensure_ascii=False, indent=2), encoding="utf-8")
    print("완료:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
