"""real 분기 모델 학습·저장 + exp03 저장 모델과 대조.
입력: success/·fail/ 폴더가 있는 real 데이터 폴더(기본 dataset/26_2_machinelearning_1st_data_real). 라벨은 폴더 이름.
특징: real_logreg.episode_features(작업 손 검출 → 오른손이면 거울 → Strict5 pre 4개).
모델: StandardScaler → LogisticRegression(L2, C=1, class_weight=balanced, max_iter=1000). 48개 전체로 학습(데모용).
대조: output_v2의 최신 exp03 실행(없으면 생략) 의 logistic_regression_l2__strict4_pre/model.joblib 과
      표준화 평균·표준편차·계수·절편 최대 차이, 특징값(features/all_features.csv) 최대 차이, 48개 predict 일치 수.
      이 대조는 '같은 모델을 다시 만들었는지' 확인이다. 성능은 exp03 반복 중첩 CV(AUC 0.916)로 보고한다.
출력: artifacts/real_logreg_strict4_pre.joblib + output_v2/real_logreg_pipeline/run_<시각>/(train_features.csv, exp03_check.json)
실행(저장소 루트에서): py -3.13 src/pipeline/train_real.py [--data <real 폴더>]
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
from sklearn.linear_model import LogisticRegression                      # noqa: E402
from sklearn.pipeline import Pipeline                                    # noqa: E402
from sklearn.preprocessing import StandardScaler                         # noqa: E402

from pipeline import real_logreg as R                                    # noqa: E402

DEFAULT_DATA = ROOT / "dataset" / "26_2_machinelearning_1st_data_real"
ARTIFACT = ROOT / "artifacts" / "real_logreg_strict4_pre.joblib"
EXP03_DIR = ROOT / "output_v2" / "exp03__5feat_strict5__shrink-lda_vs_logreg-l2__repeated-nested-cv"
EXP03_RUN = max(EXP03_DIR.glob("run_*"), key=lambda p: p.name, default=EXP03_DIR / "run_none")   # 저장소에서 exp03을 실행한 최신 결과(없으면 대조 생략)
EXP03_MODEL = EXP03_RUN / "logistic_regression_l2__strict4_pre" / "model.joblib"
EXP03_FEATURES = EXP03_RUN / "features" / "all_features.csv"
TOL = 1e-6


def make_model():
    return Pipeline([("scaler", StandardScaler()),
                     ("model", LogisticRegression(penalty="l2", C=1.0, class_weight="balanced", max_iter=1000))])


def load_table(data_root):
    rows = []
    for lab_dir, label in (("success", 1), ("fail", 0)):
        for f in sorted((Path(data_root) / lab_dir).glob("*.csv")):
            r = R.episode_features(f)
            rows.append(dict(episode_id=f"{lab_dir}/{f.name}", ep_no=int(f.stem.split("_")[-1]), label=label,
                             ok=r["ok"], reason=r["reason"], domain=r["domain"], hand=r["hand"], **r["features"]))
    return pd.DataFrame(rows).sort_values("ep_no").reset_index(drop=True)


def exp03_check(model, T):
    """exp03 저장 모델·특징값과 비교. 반환 dict."""
    ref = joblib.load(EXP03_MODEL)
    a_sc, b_sc = model.named_steps["scaler"], ref.named_steps["scaler"]
    a_lr, b_lr = model.named_steps["model"], ref.named_steps["model"]
    feats = pd.read_csv(EXP03_FEATURES, encoding="utf-8-sig").set_index("episode_id")[R.FEATURES]
    mine = T.set_index("episode_id")[R.FEATURES].loc[feats.index]
    X_ref = feats.to_numpy(float)
    chk = dict(
        exp03_model=str(EXP03_MODEL.relative_to(ROOT)),
        max_abs_diff_scaler_mean=float(np.max(np.abs(a_sc.mean_ - b_sc.mean_))),
        max_abs_diff_scaler_scale=float(np.max(np.abs(a_sc.scale_ - b_sc.scale_))),
        max_abs_diff_coef=float(np.max(np.abs(a_lr.coef_ - b_lr.coef_))),
        max_abs_diff_intercept=float(np.max(np.abs(a_lr.intercept_ - b_lr.intercept_))),
        max_abs_diff_features=float(np.nanmax(np.abs(mine.to_numpy(float) - X_ref))),
        n_episodes=int(len(feats)),
        predict_agree=int(np.sum(model.predict(X_ref) == ref.predict(X_ref))),
        coef_new=a_lr.coef_[0].tolist(), coef_exp03=b_lr.coef_[0].tolist(),
        intercept_new=float(a_lr.intercept_[0]), intercept_exp03=float(b_lr.intercept_[0]), tolerance=TOL,
    )
    chk["match"] = bool(max(chk[k] for k in chk if k.startswith("max_abs_diff")) < TOL
                        and chk["predict_agree"] == chk["n_episodes"])
    return chk


def main():
    data_root = Path(sys.argv[sys.argv.index("--data") + 1]) if "--data" in sys.argv else DEFAULT_DATA
    out = ROOT / "output_v2" / "real_logreg_pipeline" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    out.mkdir(parents=True)
    T = load_table(data_root)
    T.to_csv(out / "train_features.csv", index=False, encoding="utf-8-sig")
    use = T[T.ok & (T.domain == "real")].reset_index(drop=True)
    skipped = T[~T.index.isin(T[T.ok & (T.domain == "real")].index)]
    X, y = use[R.FEATURES].to_numpy(float), use.label.to_numpy(int)
    model = make_model().fit(X, y)
    chk = exp03_check(model, T) if EXP03_MODEL.exists() else dict(match=None, note="exp03 모델 파일 없음")
    chk.update(n_train=int(len(use)), n_success=int((y == 1).sum()), n_fail=int((y == 0).sum()),
               skipped=skipped[["episode_id", "reason"]].to_dict("records"))
    (out / "exp03_check.json").write_text(json.dumps(chk, ensure_ascii=False, indent=2), encoding="utf-8")

    art = dict(model=model, features=R.FEATURES, feature_ko=R.FEATURE_KO, score_kind=R.SCORE_KIND,
               n_train=int(len(use)), train_episodes=list(use.episode_id), data_root=Path(data_root).resolve().relative_to(ROOT).as_posix(),
               train_mean=dict(zip(R.FEATURES, model.named_steps["scaler"].mean_)),
               train_sd=dict(zip(R.FEATURES, model.named_steps["scaler"].scale_)),
               exp03_check=chk, sklearn_version=sklearn.__version__,
               created=datetime.now().isoformat(timespec="seconds"),
               note="real 분기 전용. 점수 = 100×P(성공), 판정 = model.predict. 성능은 exp03 반복 중첩 CV AUC 0.916")
    ARTIFACT.parent.mkdir(exist_ok=True)
    joblib.dump(art, ARTIFACT)
    joblib.dump(art, out / ARTIFACT.name)
    print(f"학습 {len(use)}개(성공 {chk['n_success']}, 실패 {chk['n_fail']}), 제외 {len(skipped)}개")
    print("exp03 대조:", {k: v for k, v in chk.items() if k.startswith("max_abs") or k in ("predict_agree", "match")})
    print("저장:", ARTIFACT, "|", out)


if __name__ == "__main__":
    main()
