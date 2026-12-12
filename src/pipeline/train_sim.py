"""sim 분기 점수 모델 학습·저장 + 한 개 빼고 학습(LOO) 에피소드별 설명표.
입력: success/·fail/ 폴더가 있는 sim 데이터 폴더(기본 dataset/26_2_machinelearning_2nd_data_sim). 라벨은 폴더 이름.
학습: 성공 에피소드만으로 NoveltyScorer(표준화 → Ledoit-Wolf). 실패는 학습에 쓰지 않는다.
LOO: 에피소드 하나를 빼고(그 에피소드가 성공이면 성공 집합에서도 빠짐) 학습한 모델로 그 에피소드를 점수화
     → 처음 보는 에피소드로서의 점수·판정·이유. 발표의 에피소드별 설명은 이 표를 쓴다(학습 데이터에 대한 점수 아님).
출력: artifacts/sim_novelty_release5.joblib(데모용) + output_v2/sim_novelty_pipeline/run_<시각>/
실행(저장소 루트에서): py -3.13 src/pipeline/train_sim.py [--data <sim 폴더>]
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import sklearn                                                           # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score       # noqa: E402

from pipeline import sim_novelty as S                                    # noqa: E402

DEFAULT_DATA = ROOT / "dataset" / "26_2_machinelearning_2nd_data_sim"
ARTIFACT = ROOT / "artifacts" / "sim_novelty_release5.joblib"


def md_table(df, index=True):
    d = df.reset_index() if index else df
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    return "\n".join([head, "|" + "---|" * len(d.columns)] + ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)])


def load_table(data_root):
    rows = []
    for lab_dir, label in (("success", 1), ("fail", 0)):
        for f in sorted((Path(data_root) / lab_dir).glob("*.csv")):
            r = S.episode_features(f)
            rows.append(dict(episode_id=f"{lab_dir}/{f.name}", ep_no=int(f.stem.split("_")[-1]), label=label,
                             ok=r["ok"], reason=r["reason"], domain=r["domain"], hand=r["hand"], **r["features"],
                             n_cycles=r["meta"].get("n_cycles"), cycle_used=r["meta"].get("cycle_used")))
    return pd.DataFrame(rows).sort_values("ep_no").reset_index(drop=True)


def main():
    data_root = Path(sys.argv[sys.argv.index("--data") + 1]) if "--data" in sys.argv else DEFAULT_DATA
    out = ROOT / "output_v2" / "sim_novelty_pipeline" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    (out / "figures").mkdir(parents=True)
    T = load_table(data_root)
    scene = pd.read_csv(ROOT / "data/annotations/sim_scene.csv").set_index("episode_id")["scene"].to_dict()
    T["scene"] = T.episode_id.map(scene)
    use = T[T.ok & (T.domain == "sim")].reset_index(drop=True)
    X, y = use[S.FEATURES].to_numpy(float), use.label.to_numpy(int)

    # 최종 모델 (성공 전체)
    scorer = S.fit(X[y == 1])
    ARTIFACT.parent.mkdir(exist_ok=True)
    art = dict(scorer=scorer, features=S.FEATURES, feature_ko=S.FEATURE_KO, threshold=S.THRESHOLD,
               n_success=int((y == 1).sum()), success_episodes=list(use.episode_id[y == 1]),
               success_mean=dict(zip(S.FEATURES, scorer.mu)), success_sd=dict(zip(S.FEATURES, scorer.sd)),
               data_root=Path(data_root).resolve().relative_to(ROOT).as_posix(), sklearn_version=sklearn.__version__,
               created=datetime.now().isoformat(timespec="seconds"),
               note="sim 분기 전용. 점수 = 100 × 학습 성공 중 d² ≥ 이 값 비율, 점수 < 20 → 실패")
    joblib.dump(art, ARTIFACT)
    joblib.dump(art, out / ARTIFACT.name)

    # LOO 설명표
    rows = []
    for i in range(len(use)):
        keep = np.ones(len(use), bool)
        keep[i] = False
        sc = S.fit(X[keep & (y == 1)])
        j = S.judge(sc, X[i])
        top = max(j["contrib"], key=j["contrib"].get)
        rows.append(dict(episode_id=use.episode_id[i], ep_no=use.ep_no[i], label=int(y[i]), scene=use.scene[i],
                         score_loo=j["score"], d2_loo=j["d2"], judgment=j["judgment"],
                         correct=(j["judgment"] == "성공") == bool(y[i]), top_feature=top,
                         top_feature_ko=S.FEATURE_KO[top], reasons=" / ".join(j["reasons"]),
                         **{f"z__{n}": j["z"][n] for n in S.FEATURES}, **{f"contrib__{n}": j["contrib"][n] for n in S.FEATURES}))
    L = pd.DataFrame(rows)
    L.to_csv(out / "loo_episode_explanations.csv", index=False, encoding="utf-8-sig")
    T.to_csv(out / "sim_features_all.csv", index=False, encoding="utf-8-sig")
    pred = (L.judgment == "성공").astype(int)
    auc = float(roc_auc_score(L.label, L.score_loo))
    bal = float(balanced_accuracy_score(L.label, pred))

    # 실패에서 점수를 깎은 특징 빈도 (점수 < 20 인 에피소드 기준, 장면별)
    low = L[L.score_loo < S.THRESHOLD]
    cnt = low.groupby(["label", "scene", "top_feature_ko"]).size().rename("n").reset_index()
    cnt.to_csv(out / "low_score_top_feature_counts.csv", index=False, encoding="utf-8-sig")
    zmed = L.groupby(["label", "scene"])[[f"z__{n}" for n in S.FEATURES]].median().round(2)
    zmed.columns = [S.FEATURE_KO[c[3:]] for c in zmed.columns]
    zmed.to_csv(out / "median_z_by_label_scene.csv", encoding="utf-8-sig")

    # 그림: 에피소드별 기여 (LOO, 점수 오름차순)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    Ls = L.sort_values("score_loo").reset_index(drop=True)
    C = Ls[[f"contrib__{n}" for n in S.FEATURES]].clip(lower=0).to_numpy()
    fig, ax = plt.subplots(figsize=(15, 5.5))
    bottom = np.zeros(len(Ls))
    colors = ["#2b6cb0", "#c05621", "#2f855a", "#6b46c1", "#b7791f"]
    for k, n in enumerate(S.FEATURES):
        ax.bar(range(len(Ls)), C[:, k], bottom=bottom, color=colors[k], label=S.FEATURE_KO[n])
        bottom += C[:, k]
    ax.set_xticks(range(len(Ls)), [f"{e}{'S' if l else 'F'}{s}" for e, l, s in zip(Ls.ep_no, Ls.label, Ls.scene)],
                  rotation=90, fontsize=7)
    ax2 = ax.twinx()
    ax2.plot(range(len(Ls)), Ls.score_loo, "k.-", lw=0.8, label="품질 점수(LOO)")
    ax2.axhline(S.THRESHOLD, color="k", ls="--", lw=0.8)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("품질 점수 (LOO)")
    ax.set_ylabel("성공 분포에서 벗어난 정도 d² 의 특징별 기여(양수만)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title(f"sim 에피소드별 점수와 점수를 깎은 특징 (x축: 번호 + S성공·F실패 + 장면) — LOO AUC {auc:.3f}, 균형 정확도 {bal:.3f}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "figures" / "01_loo_score_and_contributions__sim.png", dpi=150)
    plt.close(fig)

    md = ["# sim 분기 점수 모델 (자동 생성)", "",
          f"데이터 `{data_root}` · 사용 {len(use)}개(성공 {int(y.sum())} / 실패 {int((y == 0).sum())}), 제외 {int((~T.ok).sum())}개 · "
          f"sklearn {sklearn.__version__} · 저장 `artifacts/{ARTIFACT.name}`", "",
          f"## LOO (한 개씩 빼고 학습한 모델로 그 에피소드 점수화)", "",
          f"- AUC {auc:.3f}, 균형 정확도 {bal:.3f}, 실패 재현율 {float(np.mean(pred[y == 0] == 0)):.3f}, "
          f"성공 재현율 {float(np.mean(pred[y == 1] == 1)):.3f} (반복 6-fold CV 결과는 quality_score_novelty_check 참고)",
          "- 장면·라벨별 정답률: " + ", ".join(f"{s}_{'성공' if l else '실패'} {g.correct.mean():.2f}({int(g.correct.sum())}/{len(g)})"
                                       for (s, l), g in L.groupby(["scene", "label"])), "",
          "## 라벨·장면별 특징 z 중앙값 (성공 평균 기준, LOO)", "", md_table(zmed), "",
          "## 점수 < 20 에피소드에서 가장 크게 깎은 특징", "", md_table(cnt, index=False), "",
          "## 최종 모델 성공 기준값 (성공 전체)", "", "| 특징 | 성공 평균 | 성공 표준편차 |", "|---|---|---|"]
    md += [f"| {S.FEATURE_KO[n]} (`{n}`) | {scorer.mu[i]:.4g} | {scorer.sd[i]:.4g} |" for i, n in enumerate(S.FEATURES)]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    (out / "run_config.json").write_text(json.dumps(dict(data_root=Path(data_root).resolve().relative_to(ROOT).as_posix(), n_used=len(use), threshold=S.THRESHOLD,
                                                         features=S.FEATURES, loo_auc=auc, loo_balanced_accuracy=bal),
                                                    ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {ARTIFACT.relative_to(ROOT)} · LOO AUC {auc:.3f}, 균형 정확도 {bal:.3f} · {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
