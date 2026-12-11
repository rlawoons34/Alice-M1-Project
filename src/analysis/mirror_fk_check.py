"""거울 변환 검증: URDF 축에서 부호표 Λ를 자동으로 정하고, 관절공간 거울이 작업공간(FK) 거울과 같은지 수치로 확인한다.
(2026-12-11 재훈 요청 · 논문 조사 보고서 D 로드맵 1번 · 실험 JSON 밖의 점검 스크립트, mirror_hand_swap_check.py와 같은 출력 규칙)

확인하는 것
  1. 부호표: robot/mirror.py가 체인 축으로 정한 Λ(왼→오, 오→왼)가 기존 고정 목록(build_mirrored_data.FLIP)과 같은가
  2. 무작위 관절각 N개(각 관절 [-π, π] 균등, seed 0): p_dst(Λq) vs S·p_src(q) 위치 오차[m],
     R_dst(Λq) vs S·R_src(q)·S 자세 오차[deg]. 대조군으로 '부호 안 바꿈'(열 이름만 l_↔r_)과 '전부 반전'도 같은 표에 낸다
  3. 실제 데이터 91개 × state·action × 양팔: 원본 파일의 팔 q와 반전 파일(data/mirrored)의 반대 팔 q
     - 파일 값 차이 max|q_mir − Λ·q_orig|
     - FK 위치·자세 오차(위와 같은 정의)
  4. 그림: 에피소드 하나씩(real·sim) 손바닥 궤적 위에서 본 모습(원본 / 반전 파일의 FK / 원본을 y 반사한 것)
손 교체 전후 판정·점수 차이는 이미 mirror_hand_swap_check(run_20261211_192718_201189, S3 orig→mir)에서 확인했다 → summary.md에서 연결만 한다.

실행(저장소 루트에서): py -3.13 src/analysis/mirror_fk_check.py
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

from dataset_split.build_mirrored_data import FLIP          # noqa: E402
from features.episode import load_episode                   # noqa: E402
from robot.kinematics import forward_kinematics, load_chain  # noqa: E402
from robot.mirror import REFLECT, mirror_pose, mirror_signs  # noqa: E402

JOINTS = ["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"]
PAIRS = {  # 이름: (원본 폴더, 반전 폴더, 원본 작업 손)
    "real": (ROOT / "dataset" / "26_2_machinelearning_1st_data_real", ROOT / "data" / "mirrored" / "real_1st_mirrored_right", "left"),
    "sim": (ROOT / "dataset" / "26_2_machinelearning_2nd_data_sim", ROOT / "data" / "mirrored" / "sim_2nd_mirrored_left", "right"),
}
OTHER = {"left": "right", "right": "left"}
N_RANDOM, SEED = 5000, 0


def pose_errors(chains, src, q_src, q_dst):
    """src 팔 q_src와 반대 팔 q_dst의 FK 거울 오차. 반환 (위치 오차[m] (T,), 자세 오차[deg] (T,))."""
    p_s, R_s = forward_kinematics(chains[src], q_src)
    p_d, R_d = forward_kinematics(chains[OTHER[src]], q_dst)
    p_m, R_m = mirror_pose(p_s, R_s)
    pos = np.linalg.norm(p_d - p_m, axis=1)
    # 두 회전 사이 각 θ: ‖R_d − R_m‖_F = 2√2·sin(θ/2). arccos(trace) 식보다 0 근처에서 부동소수 잡음이 작다
    fro = np.linalg.norm(R_d - R_m, axis=(1, 2))
    return pos, np.degrees(2 * np.arcsin(np.clip(fro / (2 * np.sqrt(2)), 0, 1)))


def stats(x):
    x = np.asarray(x, float)
    return dict(n=int(x.size), mean=float(x.mean()), p95=float(np.percentile(x, 95)), max=float(x.max()))


def sign_tables(chains):
    rows, signs = [], {}
    for src in ("left", "right"):
        lam, info = mirror_signs(chains[src], chains[OTHER[src]])
        signs[src] = lam
        for r in info:
            rows.append(dict(direction=f"{src}→{OTHER[src]}", **{k: (json.dumps(v) if isinstance(v, list) else v)
                                                                  for k, v in r.items()}))
    return pd.DataFrame(rows), signs


def random_check(chains, signs):
    rng = np.random.default_rng(SEED)
    q = rng.uniform(-np.pi, np.pi, size=(N_RANDOM, 7))
    variants = {"URDF 축 자동 Λ": None, "부호 안 바꿈(열 이름만 교환)": np.ones(7), "전부 반전": -np.ones(7)}
    rows = []
    for src in ("left", "right"):
        for name, lam in variants.items():
            lam = signs[src] if lam is None else lam
            pos, ang = pose_errors(chains, src, q, q * lam)
            rows.append(dict(direction=f"{src}→{OTHER[src]}", variant=name, signs=" ".join(f"{int(s):+d}" for s in lam),
                             **{f"pos_m_{k}": v for k, v in stats(pos).items() if k != "n"},
                             **{f"ang_deg_{k}": v for k, v in stats(ang).items() if k != "n"}, n=N_RANDOM))
    return pd.DataFrame(rows)


def episode_files(root):
    out = []
    for lab_dir, label in (("success", 1), ("fail", 0)):
        out += [(f"{lab_dir}/{f.name}", label, f) for f in sorted((root / lab_dir).glob("episode_*.csv"))]
    return out


def episode_check(chains, signs):
    rows = []
    for dom, (orig_root, mir_root, work) in PAIRS.items():
        for eid, label, f in episode_files(orig_root):
            g = mir_root / eid
            for arm in ("left", "right"):
                eo = load_episode(f, label, arm=arm)
                em = load_episode(g, label, arm=OTHER[arm]) if g.exists() else dict(ok=False, reason="반전 파일 없음")
                base = dict(domain=dom, episode_id=eid, label=label, arm_orig=arm, arm_mirrored=OTHER[arm],
                            is_working_arm=arm == work)
                if not (eo["ok"] and em["ok"]):
                    rows.append(dict(base, ok=False, reason=f"{eo.get('reason', '')} / {em.get('reason', '')}"))
                    continue
                for block in ("state", "action"):
                    if eo[block] is None or em[block] is None:
                        continue
                    qo, qm = eo[block][:, :7], em[block][:, :7]
                    pos, ang = pose_errors(chains, arm, qo, qm)
                    rows.append(dict(base, ok=True, block=block, n_frames=len(qo),
                                     q_file_maxdiff_rad=float(np.abs(qm - qo * signs[arm]).max()),
                                     pos_err_max_m=float(pos.max()), ang_err_max_deg=float(ang.max()),
                                     palm_range_m=float(np.ptp(forward_kinematics(chains[arm], qo)[0], axis=0).max())))
    return pd.DataFrame(rows)


def plot(chains, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, (dom, (orig_root, mir_root, work)) in zip(axes, PAIRS.items()):
        eid, label, f = episode_files(orig_root)[0]
        eo = load_episode(f, label, arm=work)
        em = load_episode(mir_root / eid, label, arm=OTHER[work])
        p_o, R_o = forward_kinematics(chains[work], eo["state"][:, :7])
        p_m, _ = forward_kinematics(chains[OTHER[work]], em["state"][:, :7])
        p_r, _ = mirror_pose(p_o, R_o)
        ax.plot(p_o[:, 0], p_o[:, 1], color="#1f77b4", lw=2, label=f"원본 {work} 팔 FK")
        ax.plot(p_m[:, 0], p_m[:, 1], color="#d62728", lw=4, alpha=0.35, label=f"반전 파일 {OTHER[work]} 팔 FK")
        ax.plot(p_r[:, 0], p_r[:, 1], "k--", lw=1, label="원본을 y 반사(S·p)")
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_title(f"{dom} · {eid} (라벨 {'성공' if label else '실패'})", fontsize=10)
        ax.set_xlabel("x [m] (torso_link 기준, 앞)")
        ax.set_ylabel("y [m] (+ = 왼쪽)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=8, loc="best")
    fig.suptitle("손바닥 궤적(위에서 본 모습): 반전 파일의 FK(빨강)가 원본의 y 반사(점선)와 겹치면 거울 변환이 맞다", fontsize=11)
    fig.tight_layout()
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / "01_palm_topview_orig_vs_mirror.png", dpi=150)
    plt.close(fig)


def write_summary(out, sign_df, signs, rnd, ep, elapsed):
    flip_expected = {j: (-1 if j in FLIP else 1) for j in JOINTS}
    auto = {j: int(s) for j, s in zip(JOINTS, signs["left"])}
    match_flip = auto == flip_expected
    same_both = bool(np.array_equal(signs["left"], signs["right"]))
    good = rnd[rnd.variant == "URDF 축 자동 Λ"]
    bad_ctrl = rnd[rnd.variant != "URDF 축 자동 Λ"]
    ok = ep[ep.ok == True]  # noqa: E712
    L = ["# 거울 변환 검증 — URDF 축 기반 부호표와 FK 일치 (자동 생성 요약)", "",
         f"실행: {out.name} · 소요 {elapsed:.0f}초 · 스크립트 `src/analysis/mirror_fk_check.py`", "",
         "## 한눈에 보기",
         f"- URDF 축으로 정한 부호표가 기존 고정 목록(sh_r, sh_y, wr_y, wr_r 반전)과 **{'같다' if match_flip else '다르다'}**. "
         f"왼→오와 오→왼 부호표는 {'같다' if same_both else '다르다'}.",
         f"- 무작위 관절각 {N_RANDOM}개에서 자동 Λ의 FK 오차 최대: 위치 {good.pos_m_max.max():.2e} m, 자세 {good.ang_deg_max.max():.2e}°. "
         "위치뿐 아니라 손바닥 자세도 S·R·S로 정확히 대응한다(손바닥 기울기 특징도 거울 후 같은 값).",
         f"- 실제 에피소드 {ok[['domain', 'episode_id']].drop_duplicates().shape[0]}개 파일 × 양팔 × state·action = {len(ok)}개 조합: 반전 파일 q 차이 최대 "
         f"{ok.q_file_maxdiff_rad.max():.2e} rad, FK 위치 오차 최대 {ok.pos_err_max_m.max():.2e} m, 자세 오차 최대 {ok.ang_err_max_deg.max():.2e}°.",
         f"- 대조군(부호 안 바꿈·전부 반전)은 위치 오차 p95 {bad_ctrl.pos_m_p95.min():.2f}~{bad_ctrl.pos_m_p95.max():.2f} m, "
         f"자세 오차 p95 {bad_ctrl.ang_deg_p95.min():.0f}~{bad_ctrl.ang_deg_p95.max():.0f}°로 커서, 이 검사가 틀린 부호를 잡아낸다.", "",
         "## 1. 부호표 (URDF 축에서 자동 결정)", "",
         "규칙: 반사 S = diag(1, −1, 1). 반대 팔 축 a′ = S·v 이면 λ = −1(부호 반전), a′ = −S·v 이면 λ = +1(그대로).", "",
         "| 관절 | 왼팔 축 v | S·v | 오른팔 축 a′ | 관계 | λ | 기존 FLIP |", "|---|---|---|---|---|---|---|"]
    for r in sign_df[(sign_df.direction == "left→right") & (sign_df.type == "revolute")].itertuples():
        j = r.src[2:]
        L.append(f"| {j} | {r.axis_src} | {r.S_axis_src} | {r.axis_dst} | {r.relation} | {int(r.sign):+d} | "
                 f"{'반전' if j in FLIP else '그대로'} |")
    fixed_ok = sign_df[["xyz_mirror", "R0_mirror"]].all().all()
    L += ["", f"모든 관절(고정 손바닥 관절 포함)의 위치 xyz′ = S·xyz, 고정 회전 R0′ = S·R0·S 조건: {'만족' if fixed_ok else '불만족'}.", "",
          f"## 2. 무작위 관절각 {N_RANDOM}개 (각 관절 [−π, π] 균등, seed {SEED})", "",
          "| 방향 | 부호 | λ | 위치 오차 p95 [m] | 위치 오차 최대 [m] | 자세 오차 p95 [°] | 자세 오차 최대 [°] |",
          "|---|---|---|---|---|---|---|"]
    for r in rnd.itertuples():
        L.append(f"| {r.direction} | {r.variant} | {r.signs} | {r.pos_m_p95:.2e} | {r.pos_m_max:.2e} | "
                 f"{r.ang_deg_p95:.2e} | {r.ang_deg_max:.2e} |")
    L += ["", "## 3. 실제 데이터 (원본 파일 ↔ data/mirrored 반전 파일)", "",
          "| 환경 | 팔(원본→반전) | 작업 팔 | 블록 | 조합 수 | q 차이 최대 [rad] | 위치 오차 최대 [m] | 자세 오차 최대 [°] |",
          "|---|---|---|---|---|---|---|---|"]
    for (dom, arm, block), g in ok.groupby(["domain", "arm_orig", "block"]):
        L.append(f"| {dom} | {arm}→{OTHER[arm]} | {'예' if g.is_working_arm.iloc[0] else '아니오'} | {block} | {len(g)} | "
                 f"{g.q_file_maxdiff_rad.max():.2e} | {g.pos_err_max_m.max():.2e} | {g.ang_err_max_deg.max():.2e} |")
    bad = ep[ep.ok != True]  # noqa: E712
    L += ["", f"읽기 실패·건너뜀: {len(bad)}개" + ("" if bad.empty else " → `fk_episode_check.csv`의 reason 열"), "",
          "## 4. 손 교체 전후 판정 (기존 점검 연결)",
          "- `output_v2/mirror_hand_swap_check/run_20261211_192718_201189/summary.md`: 손 검출 + 거울 파이프라인에서 "
          "원본으로 학습하고 반전본으로 평가(S3)해도 real L2 로지스틱 AUC 0.921로 원본과 같고 예측 일치율 1.000. "
          "거울 없이 넣으면 같은 조건에서 0.748로 떨어진다.",
          "- 이 검사(FK 일치)는 그 결과가 '우연히 맞은 특징'이 아니라 관절공간 변환 자체가 작업공간 거울과 정확히 같기 때문임을 보여 준다.", "",
          "## 한계",
          "- URDF 체인이 정확히 좌우 대칭이라는 것을 확인했을 뿐, 실제 로봇 팔의 제작 비대칭·영점 차이는 양손 데이터가 없어 확인할 수 없다.",
          "- 허리 관절 값이 CSV에 없어 허리 자세는 고정으로 가정했다(kinematics.py와 같은 가정).",
          "- 손가락·엄지는 부호를 바꾸지 않는다(닫힘 크기는 좌우 같은 뜻). 손가락 관절의 좌우 대칭은 URDF로 검사하지 않았다.", "",
          "## 파일", "- `sign_table.csv` 관절별 축·관계·λ / `fk_random_check.csv` 무작위 검사 / `fk_episode_check.csv` 에피소드별 검사",
          "- `figures/01_palm_topview_orig_vs_mirror.png` / `run_config.json`"]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return match_flip


def main():
    t0 = time.time()
    out = ROOT / "output_v2" / "mirror_fk_check" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    out.mkdir(parents=True)
    chains = {"left": load_chain(arm="left"), "right": load_chain(arm="right")}
    sign_df, signs = sign_tables(chains)
    sign_df.to_csv(out / "sign_table.csv", index=False, encoding="utf-8-sig")
    rnd = random_check(chains, signs)
    rnd.to_csv(out / "fk_random_check.csv", index=False, encoding="utf-8-sig")
    print("부호표·무작위 검사 완료", f"{time.time() - t0:.1f}s")
    ep = episode_check(chains, signs)
    ep.to_csv(out / "fk_episode_check.csv", index=False, encoding="utf-8-sig")
    print("에피소드 검사 완료", f"{time.time() - t0:.1f}s")
    plot(chains, out)
    elapsed = time.time() - t0
    match_flip = write_summary(out, sign_df, signs, rnd, ep, elapsed)
    (out / "run_config.json").write_text(json.dumps(dict(
        script="src/analysis/mirror_fk_check.py", created=datetime.now().isoformat(timespec="seconds"),
        reflect=REFLECT.tolist(), sign_rule="a' = S·v → λ=-1, a' = -S·v → λ=+1 (robot/mirror.py)",
        signs={k: v.astype(int).tolist() for k, v in signs.items()}, joints=JOINTS,
        matches_build_mirrored_data_FLIP=match_flip, random=dict(n=N_RANDOM, seed=SEED, range="[-pi, pi] 균등"),
        data={k: dict(orig=str(v[0].relative_to(ROOT)).replace("\\", "/"), mirrored=str(v[1].relative_to(ROOT)).replace("\\", "/"),
                      working_arm_orig=v[2]) for k, v in PAIRS.items()},
        error_defs=dict(position="‖p_dst(Λq) − S·p_src(q)‖ [m]", orientation="2·arcsin(‖R_dst − M‖_F / 2√2), M = S·R_src·S [deg]"),
        elapsed_s=round(elapsed, 1)), ensure_ascii=False, indent=2), encoding="utf-8")
    print("완료:", out.relative_to(ROOT))
    return 0 if match_flip else 1


if __name__ == "__main__":
    sys.exit(main())
