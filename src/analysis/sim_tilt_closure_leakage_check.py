"""sim 모델(기울기 + 잡기 닫힘 최대, L2 로지스틱; exp09) 데이터 누수·낙관 편향 점검 (2026-12-12 재훈 요청).

exp09와 같은 평가 방식(바깥 층화 6-fold × 10회, 안쪽 5-fold로 C 선택, seed 0)을 그대로 다시 구현해 아래를 본다.
  C1 재현      : 이 스크립트의 AUC가 exp09 결과(a 0.794, b 0.765)와 같은가 → 아래 점검이 같은 평가 위에 있다는 확인
  C2 라벨 섞기  : 라벨을 무작위로 섞어 같은 평가를 N번 → 우연히 이 AUC가 나올 확률(p값). 누수가 있으면 섞어도 높게 나온다
  C3 짝 고르기  : 후보 8개(exp07·exp08 특징)에서 '가장 좋은 2개 짝'을 바깥 학습 데이터 안에서만 고르게 한 AUC
                 → 우리가 전체 결과를 보고 짝을 고른 낙관 편향의 크기
  C4 장면·순서  : 장면 A·B 안에서 따로 잰 AUC, 특징·점수와 에피소드 번호·길이의 상관 → 장면·수집 순서 대리 변수인지
  C5 특징 섞기  : 바깥 Test에서 특징 하나만 섞었을 때 AUC 감소(순열 중요도) → 두 특징이 모두 기여하는지
특징 값은 exp07·exp08a 실행의 features/all_features.csv에서 읽는다(다시 계산하지 않음). 영상 관찰은 b 목록에만 쓰였다.
실행(저장소 루트에서): py -3.13 src/analysis/sim_tilt_closure_leakage_check.py [--perm 100]
출력: output_v2/sim_tilt_closure_leakage_check/run_<시각>/ summary.json, *.csv
"""
import argparse
import json
import sys
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output_v2" / "sim_tilt_closure_leakage_check"
PAIR = ["release_object_tilt_deg", "grasp_hand_closure_max_rad"]
POOL = ["release_object_tilt_deg", "release_palm_omegaxy_mean_rad_s", "release_impact_speed_m_s", "release_drop_height_m",
        "grasp_hand_closure_max_rad", "release_palm_speed_mean_m_s", "release_finger_async_s", "release_thumb_speed_max_rad_s"]
GRID = {"model__C": [0.01, 0.1, 1, 10]}
SEED, N_OUT, N_REP, N_IN = 0, 6, 10, 5


def latest(prefix):
    return sorted((ROOT / "output_v2").glob(f"{prefix}__*/run_*"))[-1]


def load():
    a = pd.read_csv(latest("exp08a") / "features" / "all_features.csv")
    b = pd.read_csv(latest("exp07") / "features" / "all_features.csv")
    meta = pd.read_csv(latest("exp08a") / "features" / "episode_meta.csv")
    keep = ["episode_id", "label", "ep_no"]
    df = a[keep + [c for c in POOL if c in a]].merge(b[["episode_id"] + [c for c in POOL if c in b and c not in a]], on="episode_id")
    df = df.merge(meta[["episode_id", "duration_s"]], on="episode_id")
    sc = pd.read_csv(ROOT / "data" / "annotations" / "sim_scene.csv", encoding="utf-8-sig")
    df["scene"] = df.ep_no.map(dict(zip(sc.ep_no, sc.scene)))
    agree = pd.read_csv(ROOT / "data" / "manifests" / "sim_2nd__obs_agree__jaehun.csv")
    df["in_b"] = df.ep_no.isin(agree.ep_no)
    assert len(df) == 43 and df[POOL].notna().all().all()
    return df.sort_values("ep_no").reset_index(drop=True)


class Fast:
    """GridSearchCV(StandardScaler → L2 로지스틱, C 격자, 안쪽 층화 5-fold shuffle seed 0, roc_auc, refit)와 같은 계산을
    직접 반복문으로 한다(GridSearchCV 호출 비용 때문). 동점이면 격자 앞쪽 C(GridSearchCV와 같음)."""

    def fit(self, X, y):
        Cs = GRID["model__C"]
        tot = np.zeros(len(Cs))
        folds = list(StratifiedKFold(N_IN, shuffle=True, random_state=SEED).split(X, y))
        for itr, ite in folds:
            mu, sd = X[itr].mean(0), X[itr].std(0)
            sd[sd == 0] = 1.0
            Xa, Xb = (X[itr] - mu) / sd, (X[ite] - mu) / sd
            for i, C in enumerate(Cs):
                lr = LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(Xa, y[itr])
                tot[i] += roc_auc_score(y[ite], lr.decision_function(Xb))
        mean = tot / len(folds)
        self.best_index_ = int(np.flatnonzero(mean == mean.max())[0])
        self.best_score_ = float(mean[self.best_index_])
        self.C_ = Cs[self.best_index_]
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0
        self.lr = LogisticRegression(C=self.C_, class_weight="balanced", max_iter=1000).fit((X - self.mu) / self.sd, y)
        return self

    def decision_function(self, X):
        return self.lr.decision_function((X - self.mu) / self.sd)


def model():
    return Fast()


def nested(X, y, return_scores=False):
    """exp09와 같은 반복 중첩 CV. 반환: 반복별 합산 AUC 배열(+ 반복별 점수)."""
    splits = list(RepeatedStratifiedKFold(n_splits=N_OUT, n_repeats=N_REP, random_state=SEED).split(X, y))
    aucs, scores = [], []
    for r in range(N_REP):
        s = np.full(len(y), np.nan)
        for tr, te in splits[r * N_OUT:(r + 1) * N_OUT]:
            m = model().fit(X[tr], y[tr])
            s[te] = m.decision_function(X[te])
        aucs.append(roc_auc_score(y, s))
        scores.append(s)
    return (np.array(aucs), scores, splits) if return_scores else np.array(aucs)


def perm_one(X, y, k):
    rng = np.random.default_rng([SEED, k])
    return float(np.median(nested(X, rng.permutation(y))))


def pair_selection(df, y):
    """바깥 학습 데이터 안에서만 28개 짝 중 안쪽 CV AUC가 가장 높은 짝을 고르고 바깥 Test로 평가."""
    X = df[POOL].to_numpy(float)
    pairs = list(combinations(range(len(POOL)), 2))
    splits = list(RepeatedStratifiedKFold(n_splits=N_OUT, n_repeats=N_REP, random_state=SEED).split(X, y))
    aucs, chosen = [], []
    for r in range(N_REP):
        s = np.full(len(y), np.nan)
        for tr, te in splits[r * N_OUT:(r + 1) * N_OUT]:
            best, best_auc = None, -1
            for p in pairs:
                g = model().fit(X[tr][:, p], y[tr])
                if g.best_score_ > best_auc:
                    best, best_auc = p, g.best_score_
                    best_model = g
            s[te] = best_model.decision_function(X[te][:, best])
            chosen.append(" + ".join(POOL[i] for i in best))
        aucs.append(roc_auc_score(y, s))
    return np.array(aucs), pd.Series(chosen).value_counts()


def feature_shuffle(X, y, scores, splits, n_shuffle=10):
    """바깥 Test fold 안에서 특징 하나를 섞어 다시 점수 → 반복별 합산 AUC 감소."""
    rows = []
    for r in range(N_REP):
        base = roc_auc_score(y, scores[r])
        fits = [(model().fit(X[tr], y[tr]), te) for tr, te in splits[r * N_OUT:(r + 1) * N_OUT]]
        for j, f in enumerate(PAIR):
            for k in range(n_shuffle):
                rng = np.random.default_rng([SEED, r, j, k])
                s = np.full(len(y), np.nan)
                for m, te in fits:
                    Xt = X[te].copy()
                    Xt[:, j] = rng.permutation(Xt[:, j])
                    s[te] = m.decision_function(Xt)
                rows.append(dict(repeat=r + 1, feature=f, shuffle=k, auc_base=base, auc_drop=base - roc_auc_score(y, s)))
    return pd.DataFrame(rows)


def q(a):
    a = np.asarray(a, float)
    return dict(median=float(np.median(a)), p05=float(np.quantile(a, 0.05)), p95=float(np.quantile(a, 0.95)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    out = OUT / f"run_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    df = load()
    df.to_csv(out / "features_used.csv", index=False, encoding="utf-8-sig")
    summary = dict(run=out.name, n_perm=args.perm, pair=PAIR, pool=POOL, cv=f"outer {N_OUT}-fold x {N_REP}, inner {N_IN}-fold, seed {SEED}")
    for name, sub in (("a_orig43", df), ("b_agree23", df[df.in_b].reset_index(drop=True))):
        t0 = time.time()
        X, y = sub[PAIR].to_numpy(float), sub.label.to_numpy(int)
        aucs, scores, splits = nested(X, y, return_scores=True)
        res = dict(n=len(y), n_success=int(y.sum()), n_fail=int((y == 0).sum()), C1_auc=q(aucs))
        # C2 라벨 섞기
        null = np.array(Parallel(n_jobs=args.jobs)(delayed(perm_one)(X, y, k) for k in range(args.perm)))
        pd.DataFrame(dict(perm=range(args.perm), auc_median=null)).to_csv(out / f"label_permutation__{name}.csv", index=False)
        obs = float(np.median(aucs))
        res["C2_label_permutation"] = dict(observed=obs, null=q(null), null_max=float(null.max()),
                                          p_value=float((1 + (null >= obs).sum()) / (1 + len(null))))
        # C3 짝 고르기(fold 안)
        sel, chosen = pair_selection(sub, y)
        chosen.rename("n_outer").to_csv(out / f"pair_selection_chosen__{name}.csv", encoding="utf-8-sig")
        res["C3_pair_selection_in_fold"] = dict(auc=q(sel), fixed_pair_minus_selected=obs - float(np.median(sel)),
                                               top_chosen=chosen.head(3).to_dict())
        # C4 장면 안 AUC, 번호·길이 상관
        within = {}
        for scn in ("A", "B"):
            m = (sub.scene == scn).to_numpy()
            if 0 < y[m].sum() < m.sum():
                within[scn] = dict(n=int(m.sum()), n_fail=int((y[m] == 0).sum()),
                                   auc=q([roc_auc_score(y[m], s[m]) for s in scores]))
        mean_score = np.mean(scores, axis=0)
        corr = {c: dict(rho_ep_no=float(spearmanr(sub[c], sub.ep_no)[0]), rho_duration=float(spearmanr(sub[c], sub.duration_s)[0]))
                for c in PAIR}
        corr["model_score(OOF mean)"] = dict(rho_ep_no=float(spearmanr(mean_score, sub.ep_no)[0]),
                                             rho_duration=float(spearmanr(mean_score, sub.duration_s)[0]))
        res["C4_scene_and_order"] = dict(within_scene_auc=within, spearman=corr)
        pd.DataFrame(dict(ep_no=sub.ep_no, label=y, scene=sub.scene, oof_score_mean=mean_score)).to_csv(
            out / f"oof_scores__{name}.csv", index=False, encoding="utf-8-sig")
        # C5 특징 섞기(순열 중요도)
        fs = feature_shuffle(X, y, scores, splits)
        fs.to_csv(out / f"feature_shuffle__{name}.csv", index=False)
        res["C5_feature_shuffle_auc_drop"] = {f: q(g.auc_drop) for f, g in fs.groupby("feature")}
        res["seconds"] = round(time.time() - t0, 1)
        summary[name] = res
        print(name, json.dumps(res, ensure_ascii=False)[:600])
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("결과 폴더:", out)


if __name__ == "__main__":
    main()
