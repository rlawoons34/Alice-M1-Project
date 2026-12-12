"""sim 분기 모델(기울기 + 잡기 닫힘 최대 L2 로지스틱) 학습·저장 + exp09a 저장 모델과 대조.
입력: data/manifests/sim_2nd.csv의 43개(교수님 원래 라벨). 특징은 데모와 같은 경로(sim_logreg.episode_features).
모델: exp09a JSON의 설정 그대로(C ∈ {0.01, 0.1, 1, 10}을 안쪽 5-fold로 선택, class_weight=balanced, seed 0).
대조: exp09a 저장 모델과 표준화 평균·표준편차·계수·절편·특징값 최대 차이, predict 일치 수(같은 모델을 다시 만들었는지 확인. 성능 아님).
순위 점수 점검(LOO): 한 개를 빼고 모델(C 선택 포함)과 점수 눈금을 모두 새로 만들어 그 에피소드를 점수화. 처음 보는 에피소드의 점수 분포 확인용.
      특징 2개는 이미 골라진 상태라 LOO 수치도 낙관적이다.
출력: artifacts/sim_logreg_tilt_closure.joblib + output_v2/sim_logreg_pipeline/run_<시각>/(train_features.csv, exp09a_check.json, loo_rank_scores.csv, score_check.json)
실행(저장소 루트에서): py -3.13 src/pipeline/train_sim_logreg.py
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
from sklearn.metrics import roc_auc_score                                # noqa: E402

from models.registry import build_model, chosen_params                   # noqa: E402
from pipeline import sim_logreg as S                                     # noqa: E402

DATA = ROOT / "dataset" / "26_2_machinelearning_2nd_data_sim"
ARTIFACT = ROOT / "artifacts" / "sim_logreg_tilt_closure.joblib"
EXP09A_DIR = ROOT / "output_v2" / "exp09a__2feat_tilt-closure-sim-orig-labels__decision-tree-d2_vs_logreg-l2_vs_tree-d1"
EXP09A = max(EXP09A_DIR.glob("run_*"), key=lambda p: p.name, default=EXP09A_DIR / "run_none")   # 저장소에서 exp09a를 실행한 최신 결과
KEY = "logistic_regression_l2__tilt_closure"
TOL = 1e-6


def main():
    if not EXP09A.exists():
        raise SystemExit("먼저 실행: py -3.13 src/run_experiment.py experiments/claude/" + EXP09A_DIR.name + ".json")
    ref_feats = pd.read_csv(EXP09A / "features" / "all_features.csv", encoding="utf-8-sig")
    cfg = json.loads((EXP09A / "input_config_copy.json").read_text(encoding="utf-8"))
    spec = next(m for m in cfg["models"] if m["key"] == KEY)
    spec = {**spec, "inner_cv": cfg["split"]["inner_n_splits"]}
    man = pd.read_csv(ROOT / "data" / "manifests" / "sim_2nd.csv", encoding="utf-8-sig")
    label = man.set_index("episode_id").label
    rows = []
    for eid in ref_feats.episode_id:                     # exp09a와 같은 순서(안쪽 fold 구성이 순서에 달려 있다)
        r = S.episode_features(DATA / eid)
        rows.append(dict(episode_id=eid, label=int(label[eid]), ok=r["ok"], reason=r["reason"], hand=r["hand"], **r["features"]))
    T = pd.DataFrame(rows)
    if not T.ok.all():
        raise SystemExit("특징 계산 실패:\n" + T[~T.ok].to_string())
    X, y = T[S.FEATURES].to_numpy(float), T.label.to_numpy(int)
    gs = build_model(spec, seed=cfg["split"]["seed"]).fit(X, y)
    model = gs.best_estimator_

    ref = joblib.load(EXP09A / KEY / "model.joblib")
    rb = ref.best_estimator_
    diff = lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b))))  # noqa: E731
    chk = dict(exp09a_model=str((EXP09A / KEY / "model.joblib").relative_to(ROOT)),
               max_abs_diff_features=diff(X, ref_feats[S.FEATURES]),
               max_abs_diff_scaler_mean=diff(model["scaler"].mean_, rb["scaler"].mean_),
               max_abs_diff_scaler_scale=diff(model["scaler"].scale_, rb["scaler"].scale_),
               max_abs_diff_coef=diff(model["model"].coef_, rb["model"].coef_),
               max_abs_diff_intercept=diff(model["model"].intercept_, rb["model"].intercept_),
               labels_agree=int((y == ref_feats.label.to_numpy()).sum()), n_episodes=len(T),
               predict_agree=int((model.predict(X) == ref.predict(X)).sum()), chosen=chosen_params(gs), tolerance=TOL)
    chk["match"] = bool(max(v for k, v in chk.items() if k.startswith("max_abs")) < TOL
                        and chk["predict_agree"] == chk["labels_agree"] == len(T))
    p = 100 * model.predict_proba(X)[:, 1]
    chk["train_score_range"] = [float(p.min()), float(np.median(p)), float(p.max())]

    out = ROOT / "output_v2" / "sim_logreg_pipeline" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    out.mkdir(parents=True)
    T.to_csv(out / "train_features.csv", index=False, encoding="utf-8-sig")
    (out / "exp09a_check.json").write_text(json.dumps(chk, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(chk, ensure_ascii=False, indent=1))
    if not chk["match"]:
        raise SystemExit("exp09a 모델과 다르다 → artifacts에 저장하지 않음")
    # 순위 점수: 최종 눈금 + LOO 점검
    knots = S.score_knots(model, X)
    T["p_success"] = p / 100
    T["score_train"] = [S.judge(model, x, knots)["score"] for x in X]
    loo = []
    for i in range(len(T)):
        k = np.arange(len(T)) != i
        m = build_model(spec, seed=cfg["split"]["seed"]).fit(X[k], y[k])
        j = S.judge(m.best_estimator_, X[i], S.score_knots(m.best_estimator_, X[k]))
        loo.append(dict(score_loo=j["score"], judgment_loo=j["judgment"], p_loo=j["p_success"], C=chosen_params(m)["C"]))
    T = pd.concat([T, pd.DataFrame(loo)], axis=1)
    T.to_csv(out / "loo_rank_scores.csv", index=False, encoding="utf-8-sig")
    q = lambda v: [round(float(a), 1) for a in np.percentile(v, [0, 25, 50, 75, 100])]  # noqa: E731
    up = [max(abs(S.judge(model, x + dx, knots)["score"] - S.judge(model, x, knots)["score"]) for dx in (np.array(v), -np.array(v)))
          for x in X for v in ([1.0, 0.0],)]
    uc = [max(abs(S.judge(model, x + dx, knots)["score"] - S.judge(model, x, knots)["score"]) for dx in (np.array(v), -np.array(v)))
          for x in X for v in ([0.0, 0.01],)]
    sc = dict(quantiles="min, 25%, 50%, 75%, max",
              train_score_success=q(T.score_train[y == 1]), train_score_fail=q(T.score_train[y == 0]),
              loo_score_success=q(T.score_loo[y == 1]), loo_score_fail=q(T.score_loo[y == 0]),
              loo_auc=float(roc_auc_score(y, T.score_loo)),
              loo_correct_success=int((T.judgment_loo[y == 1] == "성공").sum()), loo_correct_fail=int((T.judgment_loo[y == 0] == "실패").sum()),
              order_same_as_probability=bool((np.diff(T.score_train.to_numpy()[np.argsort(p)]) >= 0).all()),
              score_change_tilt_1deg=q(up), score_change_closure_0p01rad=q(uc))
    (out / "score_check.json").write_text(json.dumps(sc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(sc, ensure_ascii=False, indent=1))
    art = dict(kind=S.KIND, model=model, score_knots=knots, features=S.FEATURES, feature_ko=S.FEATURE_KO, score_kind=S.SCORE_KIND, limits=S.LIMITS,
               n_train=len(T), n_success=int(y.sum()), n_fail=int((y == 0).sum()), train_episodes=list(T.episode_id),
               label_source="교수님 원래 라벨(data/manifests/sim_2nd.csv)", exp09a_check=chk,
               sklearn_version=sklearn.__version__, created=datetime.now().isoformat(timespec="seconds"),
               note="sim 분기 전용. 판정 = model.predict, 점수 = 순위 점수(score_knots, 경계 50), 확률 = p_success")
    joblib.dump(art, ARTIFACT)
    joblib.dump(art, out / ARTIFACT.name)
    print("저장:", ARTIFACT.relative_to(ROOT), "|", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
