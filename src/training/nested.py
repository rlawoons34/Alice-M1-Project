"""반복 중첩 교차검증(repeated nested CV).
바깥 루프: 에피소드 전체(real 48개, sim 43개 등)를 층화 outer_n_splits-fold로 나눠 Test 자리를 돌린다(반복마다 모든 에피소드가 Test 1번).
          이것을 seed를 바꿔 outer_n_repeats번 반복한다. 보고하는 성능은 전부 바깥 Test에서 나온다.
안쪽 루프: 바깥 학습 부분 안에서만 inner_n_splits-fold로 하이퍼파라미터를 고른다(grid가 있는 모델만).
         grid가 없는 모델(예: 고정 C의 로지스틱)은 안쪽 루프가 필요 없다.
실패 유형(data/annotations, 사람이 붙인 라벨)은 결과를 유형별로 나눠 볼 때만 쓰고 모델 입력에 넣지 않는다.
장면 라벨(annotations.scene, 예: sim 장면 A/B)도 같다: 장면×라벨 묶음(A_fail, A_success, …)별 정답률만 낸다.
에피소드 수·Test 크기 문구는 실제 n에서 계산한다(하드코딩 없음)."""
import math
import json
import platform
import shutil
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from experiment import dataset as DS
from experiment.paths import PROJECT_ROOT, create_run_dir
from features.episode import THUMB_ASSUMPTION
from features.extractor import extract, feature_definitions
from models.registry import chosen_params, score
from training import metrics as M
from training.runner import (feature_diagnostics, fit_predict, load_splits, make_entries, q, reference_checks,
                             run_halves, run_record_names, write_run_record)

TYPE_ORDER = ["high_release", "box_moved", "low_release_landing", "unclear", "unlabeled_failure", "success"]


def size_text(n, k):
    """n개를 k묶음으로 나눌 때 묶음 크기 문구(예: '8', '7~8')."""
    lo, hi = n // k, math.ceil(n / k)
    return f"{lo}" if lo == hi else f"{lo}~{hi}"


def train_text(n, k):
    lo, hi = n - math.ceil(n / k), n - n // k
    return f"{lo}" if lo == hi else f"{lo}~{hi}"


def load_scene(cfg, df):
    """annotations.scene(ep_no, scene)이 있으면 scene, scene_group(=장면_fail|success) 열을 붙인다. 모델 입력 아님."""
    path = cfg.get("annotations", {}).get("scene")
    if not path:
        return df
    t = pd.read_csv(PROJECT_ROOT / path, encoding="utf-8-sig")[["ep_no", "scene"]]
    df = df.copy()
    df["scene"] = df.ep_no.map(dict(zip(t.ep_no, t.scene))).fillna("unknown")
    df["scene_group"] = df.scene.astype(str) + np.where(df.label == 1, "_success", "_fail")
    return df


def group_results(assign, col):
    """failure_type_results와 같은 형식: 묶음별 에피소드 수·예측 수·정답 비율."""
    g = (assign.groupby(col).agg(n_episodes=("episode_id", "nunique"), n_predictions=("correct", "size"),
                                 correct_rate=("correct", "mean")).reset_index())
    return g.sort_values(col).reset_index(drop=True)


def coefficient_zero_summary(coefs, key):
    """계수가 0이 아닌 횟수(특징별)와 모든 계수가 0인 바깥 평가 수(L1에서 생길 수 있음). 숨기지 않고 기록한다."""
    n_eval = coefs.groupby(["repeat", "outer_fold"]).ngroups
    all_zero = int((coefs.assign(z=coefs.coef == 0).groupby(["repeat", "outer_fold"]).z.all()).sum())
    rows = [dict(model=key, feature=f, n_outer=n_eval, n_nonzero=int((g.coef != 0).sum()), n_zero=int((g.coef == 0).sum()),
                 n_outer_all_coef_zero=all_zero) for f, g in coefs.groupby("feature", sort=False)]
    return pd.DataFrame(rows)


def load_types(cfg, df):
    path = cfg.get("annotations", {}).get("failure_types")
    df = df.copy()
    df["failure_type"] = np.where(df.label == 1, "success", "unlabeled_failure")
    if path:
        t = pd.read_csv(PROJECT_ROOT / path, encoding="utf-8-sig")[["ep_no", "failure_type"]]
        m = df.ep_no.map(dict(zip(t.ep_no, t.failure_type)))
        df.loc[(df.label == 0) & m.notna(), "failure_type"] = m[(df.label == 0) & m.notna()]
    return df


def linear_coefs(model, features):
    """Pipeline(StandardScaler → 모델)의 표준화 계수. coef_가 없는 모델(SVM RBF, 다수 클래스)은 None.
    양수 = 그 특징 값이 클수록 성공(1) 쪽, 음수 = 클수록 실패(0) 쪽."""
    est = getattr(model, "best_estimator_", model)
    last = est.named_steps["model"] if hasattr(est, "named_steps") else est
    coef = getattr(last, "coef_", None)
    if coef is None:
        return None
    return dict(zip(features, np.asarray(coef, float).ravel()))


def tree_splits(model, features):
    """Pipeline(StandardScaler → DecisionTreeClassifier)의 분기 마디 목록(깊이·특징·원래 단위 기준값·왼쪽 = 기준값 이하).
    트리가 아니면 None. 잎에는 표본 수와 P(성공)을 남긴다(규칙 문장용)."""
    est = getattr(model, "best_estimator_", model)
    last = est.named_steps["model"] if hasattr(est, "named_steps") else est
    if last.__class__.__name__ != "DecisionTreeClassifier":
        return None
    sc = est.named_steps.get("scaler") if hasattr(est, "named_steps") else None
    t = last.tree_
    rows, stack = [], [(0, 0, "root")]
    while stack:
        node, depth, path = stack.pop()
        if t.children_left[node] == -1:
            v = t.value[node][0]
            rows.append(dict(node=node, depth=depth, path=path, is_leaf=True, feature="", threshold=np.nan,
                             n_samples=int(t.n_node_samples[node]), p_success=float(v[1] / v.sum()) if v.sum() else np.nan))
            continue
        j = int(t.feature[node])
        thr = float(t.threshold[node])
        if sc is not None:
            thr = thr * float(sc.scale_[j]) + float(sc.mean_[j])
        rows.append(dict(node=node, depth=depth, path=path, is_leaf=False, feature=features[j], threshold=thr,
                         n_samples=int(t.n_node_samples[node]), p_success=np.nan))
        stack += [(int(t.children_right[node]), depth + 1, f"{path} > {features[j]} > {thr:.4g}"),
                  (int(t.children_left[node]), depth + 1, f"{path} > {features[j]} <= {thr:.4g}")]
    return rows


def tree_stability(trees):
    """바깥 평가마다 분기 마디(깊이 0 = 첫 분기, 깊이 1 = 두 번째)의 특징별 횟수와 기준값 중앙값·5%·95%."""
    sp = trees[~trees.is_leaf.astype(bool)]
    n_eval = trees[["repeat", "outer_fold"]].drop_duplicates().shape[0]
    rows = []
    for (depth, f), g in sp.groupby(["depth", "feature"]):
        rows.append(dict(depth=int(depth), feature=f, n_outer=n_eval, n_used=int(len(g)),
                         threshold_median=float(g.threshold.median()), threshold_p05=float(g.threshold.quantile(0.05)),
                         threshold_p95=float(g.threshold.quantile(0.95))))
    no_split = n_eval - sp[sp.depth == 0][["repeat", "outer_fold"]].drop_duplicates().shape[0]
    rows.append(dict(depth=0, feature="(분기 없음: 잎 하나)", n_outer=n_eval, n_used=int(no_split)))
    return pd.DataFrame(rows)


def sign_stability(coefs, final_coefs, key):
    rows = []
    for f, g in coefs.groupby("feature", sort=False):
        c = g.coef.to_numpy(float)
        pos, neg = int((c > 0).sum()), int((c < 0).sum())
        med = float(np.median(c))
        rows.append(dict(model=key, feature=f, n_outer=len(c), n_positive=pos, n_negative=neg, n_same_sign_max=max(pos, neg),
                         coef_median=med, coef_p05=q(c, 5), coef_p95=q(c, 95),
                         final_model_coef=float(final_coefs.get(f, np.nan)) if final_coefs else np.nan,
                         direction="클수록 성공 쪽" if med > 0 else "클수록 실패 쪽" if med < 0 else "0"))
    return pd.DataFrame(rows)


N_PERM_SHUFFLES = 10      # 바깥 Test 하나에서 특징 하나를 섞는 횟수


def wants_permutation(e):
    return e["kind"] == "model" and isinstance(e["spec"], dict) and bool(e["spec"].get("permutation_importance"))


def permutation_drop(model, X_te, y_te, rng, n_shuffles=N_PERM_SHUFFLES):
    """순열 중요도: 바깥 Test에서 특징 하나의 열만 섞었을 때 AUC가 얼마나 떨어지는가(섞기 n_shuffles번 평균).
    모델은 다시 학습하지 않는다. 점수는 registry.score(decision_function, 없으면 P(성공))."""
    X_te, y_te = np.asarray(X_te, float), np.asarray(y_te, int)
    base = roc_auc_score(y_te, score(model, X_te))
    drops = []
    for j in range(X_te.shape[1]):
        d = []
        for _ in range(n_shuffles):
            Xp = X_te.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            d.append(base - roc_auc_score(y_te, score(model, Xp)))
        drops.append(float(np.mean(d)))
    return float(base), drops


def permutation_summary(perm, key):
    rows = []
    for f, g in perm.groupby("feature", sort=False):
        v = g.auc_drop.to_numpy(float)
        rows.append(dict(model=key, feature=f, n_outer=len(v), auc_drop_mean=float(np.mean(v)), auc_drop_median=float(np.median(v)),
                         auc_drop_p05=q(v, 5), auc_drop_p95=q(v, 95), auc_drop_min=float(v.min()), auc_drop_max=float(v.max()),
                         n_drop_positive=int((v > 0).sum()), n_drop_zero=int((v == 0).sum()), n_drop_negative=int((v < 0).sum())))
    return pd.DataFrame(rows)


def evaluate_entry(e, alln, splits, n_outer, seed):
    assign, fold_rows, params, coefs, perm, trees = [], [], [], [], [], []
    do_perm = wants_permutation(e)
    for i, (tr_idx, te_idx) in enumerate(splits):
        rep, fold = i // n_outer + 1, i % n_outer + 1
        tr, te = alln.iloc[tr_idx], alln.iloc[te_idx]
        model, pred, s = fit_predict(e, tr, te, seed)
        cf = linear_coefs(model, e["features"]) if e["spec"] != "majority" else None
        if cf:
            coefs += [dict(repeat=rep, outer_fold=fold, feature=f, coef=v) for f, v in cf.items()]
        ts = tree_splits(model, e["features"]) if e["spec"] != "majority" else None
        if ts:
            trees += [dict(repeat=rep, outer_fold=fold, **r) for r in ts]
        if do_perm:                                      # 난수는 seed와 바깥 평가 번호로 고정
            base, drops = permutation_drop(model, te[e["features"]].to_numpy(float), te.label.to_numpy(int),
                                           np.random.default_rng([seed, i]))
            perm += [dict(repeat=rep, outer_fold=fold, feature=f, auc_base=base, auc_drop=dv, n_shuffles=N_PERM_SHUFFLES)
                     for f, dv in zip(e["features"], drops)]
        m = M.compute(te.label, pred, s)
        fold_rows.append(dict(repeat=rep, outer_fold=fold, n_test_fail=int((te.label == 0).sum()),
                              n_test_success=int((te.label == 1).sum()),
                              test_ep_nos=" ".join(f"{int(x):02d}" for x in sorted(te.ep_no)), **m))
        cp = chosen_params(model)
        if cp:
            params.append(dict(repeat=rep, outer_fold=fold, **cp))
        a = dict(repeat=rep, outer_fold=fold, episode_id=te.episode_id.to_numpy(),
                 ep_no=te.ep_no.to_numpy(), label=te.label.to_numpy(),
                 failure_type=te.failure_type.to_numpy(), pred=pred, score=s,
                 correct=(pred == te.label.to_numpy()))
        if "scene_group" in te:
            a["scene_group"] = te.scene_group.to_numpy()
        assign.append(pd.DataFrame(a))
    assign = pd.concat(assign, ignore_index=True)
    rep_rows = [dict(repeat=r, **M.compute(g.label, g.pred, g.score)) for r, g in assign.groupby("repeat")]
    err = (assign.assign(wrong=~assign.correct).groupby(["episode_id", "ep_no", "label", "failure_type"], as_index=False)
           .agg(n_times_in_test=("wrong", "size"), n_wrong=("wrong", "sum")))
    err["error_rate"] = err.n_wrong / err.n_times_in_test
    by_type = (assign.groupby("failure_type").agg(n_episodes=("episode_id", "nunique"), n_predictions=("correct", "size"),
                                                  correct_rate=("correct", "mean")).reset_index())
    by_type["order"] = by_type.failure_type.map({t: i for i, t in enumerate(TYPE_ORDER)})
    by_type = by_type.sort_values("order").drop(columns="order")
    return (assign, pd.DataFrame(fold_rows), pd.DataFrame(rep_rows), err.sort_values(["label", "ep_no"]), by_type,
            pd.DataFrame(params), pd.DataFrame(coefs), pd.DataFrame(trees), pd.DataFrame(perm))


def write_comparison(out, cfg, summary, diffs, diag, refs, types_tbl, alln, skipped, run_info, coef_tbl=None, perm_tbl=None,
                     scene_tbl=None, zero_tbl=None):
    sp = cfg["split"]
    n, k = len(alln), sp["outer_n_splits"]
    ds = DS.describe(cfg)
    L = [f"# {cfg['experiment_name']}", "", cfg["description"], "",
         f"- 실행: `{run_info['run_id']}` · 설정 파일: `{run_info['config_file']}`",
         f"- 특징({len(cfg['feature_names'])}): " + ", ".join(f"`{f}`" for f in cfg["feature_names"]),
         f"- 데이터: {ds['domain']} · `{ds['data_root']}` · 목록 `{ds['manifest'] or 'data/splits(development+test)'}` · 작업 팔 설정 {ds['arm_setting']}",
         f"- 전체 {n}개(실패 {int((alln.label==0).sum())} / 성공 {int((alln.label==1).sum())}), 제외 {len(skipped)}개",
         f"- 분할: 반복 중첩 교차검증. 바깥 층화 {k}-fold × {sp['outer_n_repeats']}회(Test {size_text(n, k)}개씩, 학습 {train_text(n, k)}개, "
         f"바깥 평가 {k*sp['outer_n_repeats']}번), "
         f"안쪽 {sp['inner_n_splits']}-fold(하이퍼파라미터 탐색 모델만), seed {sp['seed']}",
         f"- 주 지표: 반복마다 바깥 Test 예측 {n}개를 모아 계산한 AUC의 중앙값 [5%, 95%]. "
         f"'Test 정확도 범위'는 바깥 Test {size_text(n, k)}개 하나하나의 정확도가 Test 구성에 따라 흔들린 범위.", ""]
    if any("feature_names" in m for m in cfg["models"]):
        L += ["## 모델별 사용 특징", "", "| 모델 | 특징 수 | 특징(순서대로) |", "|---|---|---|"]
        for m in cfg["models"]:
            fn = m.get("feature_names", cfg["feature_names"])
            L.append(f"| `{m['key']}` | {len(fn)} | " + ", ".join(f"`{f}`" for f in fn) + " |")
        L.append("")
    L += ["## 성능 비교", "",
         f"| 항목 | 종류 | AUC(반복별 {n}개 합산) | 균형정확도 | 실패 재현율 | Test {size_text(n, k)}개 정확도 중앙값 [최저, 최고] | 앞→뒤 AUC | 뒤→앞 AUC |",
         "|---|---|---|---|---|---|---|---|"]
    f = lambda x: "-" if not np.isfinite(x) else f"{x:.3f}"
    for _, r in summary.iterrows():
        L.append(f"| `{r.entry}` | {r.kind} | {f(r.rep_auc_median)} [{f(r.rep_auc_p05)}, {f(r.rep_auc_p95)}] | "
                 f"{f(r.rep_balacc_median)} | {f(r.rep_failure_recall_median)} | {f(r.outer_acc_median)} [{f(r.outer_acc_min)}, {f(r.outer_acc_max)}] | "
                 f"{f(r.half_front_to_back_auc)} | {f(r.half_back_to_front_auc)} |")
    L += ["", "## 실패 유형별 정답률 (바깥 Test 예측 전체, 성공 행은 성공을 맞힌 비율)", ""]
    cols = [c for c in types_tbl.columns if c not in ("failure_type", "n_episodes")]
    L += ["| 유형 | 에피소드 수 | " + " | ".join(f"`{c}`" for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for _, r in types_tbl.iterrows():
        L.append(f"| {r.failure_type} | {int(r.n_episodes)} | " + " | ".join(f(r[c]) for c in cols) + " |")
    if scene_tbl is not None and len(scene_tbl):
        L += ["", f"## 장면별 정답률 (`{cfg['annotations']['scene']}`, 해석 전용·모델 입력 아님; _fail 행 = 실패를 맞힌 비율, _success 행 = 성공을 맞힌 비율)", ""]
        cols = [c for c in scene_tbl.columns if c not in ("scene_group", "n_episodes")]
        L += ["| 장면_라벨 | 에피소드 수 | " + " | ".join(f"`{c}`" for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
        for _, r in scene_tbl.iterrows():
            L.append(f"| {r.scene_group} | {int(r.n_episodes)} | " + " | ".join(f(r[c]) for c in cols) + " |")
    L += ["", "## 반복별 AUC 차이 (같은 바깥 분할, A − B)", "", "| A | B | 중앙값 | 5% | 95% | 판정 |", "|---|---|---|---|---|---|"]
    for _, r in diffs.iterrows():
        L.append(f"| `{r.A}` | `{r.B}` | {r['median']:+.3f} | {r['p05']:+.3f} | {r['p95']:+.3f} | {r['verdict']} |")
    L += ["", f"## 특징 진단 ({n}개)", "", "| 특징 | 성공 중앙값 | 실패 중앙값 | AUC P(성공>실패) | MWU p | ρ(번호) | review_needed |",
          "|---|---|---|---|---|---|---|"]
    for _, r in diag.iterrows():
        L.append(f"| `{r.feature}` | {r.median_success:.4f} | {r.median_fail:.4f} | {r.auc_raw_P_success_gt_fail:.3f} | "
                 f"{r.mwu_p_dev:.4f} | {r.spearman_ep_no_all48:+.2f} | {r.review_needed} |")
    if coef_tbl is not None and len(coef_tbl):
        n_out = int(coef_tbl.n_outer.iloc[0])
        L += ["", f"## 계수 안정성 (표준화 계수, 바깥 평가 {n_out}번; 양수 = 값이 클수록 성공 쪽)", "",
              "| 모델 | 특징 | 양수 | 음수 | 0 | 같은 부호 최대 | 중앙값 [5%, 95%] | 최종 모델 계수 | 방향 |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in coef_tbl.iterrows():
            L.append(f"| `{r.model}` | `{r.feature}` | {r.n_positive}/{n_out} | {r.n_negative}/{n_out} | "
                     f"{n_out - r.n_positive - r.n_negative}/{n_out} | {r.n_same_sign_max}/{n_out} | "
                     f"{r.coef_median:+.3f} [{r.coef_p05:+.3f}, {r.coef_p95:+.3f}] | {r.final_model_coef:+.3f} | {r.direction} |")
    if zero_tbl is not None and len(zero_tbl):
        z = zero_tbl.drop_duplicates("model")
        L += ["", "## 계수가 모두 0인 바깥 평가 (L1 등)", "", "| 모델 | 모든 계수가 0인 바깥 평가 |", "|---|---|"]
        L += [f"| `{r.model}` | {r.n_outer_all_coef_zero}/{r.n_outer} |" for _, r in z.iterrows()]
    if perm_tbl is not None and len(perm_tbl):
        n_out = int(perm_tbl.n_outer.iloc[0])
        L += ["", f"## 순열 중요도 (바깥 Test에서 특징 하나를 {N_PERM_SHUFFLES}번 섞었을 때 AUC 감소의 평균, 바깥 평가 {n_out}번)", "",
              f"Test가 {size_text(n, k)}개라 AUC 한 칸이 크고, 서로 상관된 특징은 하나만 섞어도 다른 특징이 대신해 감소가 작게 나올 수 있다.", "",
              "| 모델 | 특징 | 평균 | 중앙값 [5%, 95%] | 최소~최대 | 감소>0 / =0 / <0 |", "|---|---|---|---|---|---|"]
        for _, r in perm_tbl.iterrows():
            L.append(f"| `{r.model}` | `{r.feature}` | {r.auc_drop_mean:+.3f} | {r.auc_drop_median:+.3f} [{r.auc_drop_p05:+.3f}, "
                     f"{r.auc_drop_p95:+.3f}] | {r.auc_drop_min:+.3f}~{r.auc_drop_max:+.3f} | "
                     f"{r.n_drop_positive}/{r.n_drop_zero}/{r.n_drop_negative} (총 {n_out}) |")
    if len(refs):
        L += ["", "## 대조 확인", ""]
        for _, r in refs.iterrows():
            L.append(f"- `{r.feature}` vs `{r.reference_file}`:`{r.reference_column}` → {r.result} "
                     f"(n={r.get('n_matched', '-')}, 최대 차이 {r.get('max_abs_diff', float('nan')):.2e})")
    if len(skipped):
        L += ["", "## 제외된 에피소드", ""] + [f"- {r.episode_id}: {r.status_reason}" for _, r in skipped.iterrows()]
    L += ["", "## 사전 등록", ""] + [f"- **{k}**: {v}" for k, v in cfg["preregistration"].items()]
    L += ["", "에피소드별 Test 기록은 각 모델 폴더의 `outer_test_assignments.csv`, 바깥 평가별 지표는 `outer_metrics.csv`."]
    (out / "comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def run_nested(cfg, cfg_path, make_figures=True):
    t0 = time.time()
    started = datetime.now().astimezone()
    out = create_run_dir(cfg["experiment_name"], started)
    run_id = out.name
    (out / "features").mkdir()
    sp = cfg["split"]
    seed, n_outer, n_rep, n_inner = int(sp["seed"]), int(sp["outer_n_splits"]), int(sp["outer_n_repeats"]), int(sp["inner_n_splits"])
    names = cfg["feature_names"]

    ds = DS.resolve(cfg)
    manifest = DS.load_manifest(cfg, sp.get("dir", "data/splits"))   # 에피소드 전체(고정 분할은 쓰지 않고 목록만 사용)
    meta = []
    feats = extract(manifest, names, cfg["feature_config"], data_root=ds["data_root"], arm=ds["arm"], meta=meta)
    meta = pd.DataFrame(meta)
    skipped = feats[feats.status != "ok"]
    alln = feats[feats.status == "ok"].copy()
    alln["label"] = alln.label.astype(int)
    alln = load_scene(cfg, load_types(cfg, alln)).sort_values("ep_no").reset_index(drop=True)
    alln.to_csv(out / "features" / "all_features.csv", index=False, encoding="utf-8-sig")
    meta.to_csv(out / "features" / "episode_meta.csv", index=False, encoding="utf-8-sig")
    diag = feature_diagnostics(alln, alln, names)
    diag.to_csv(out / "features" / "feature_diagnostics.csv", index=False, encoding="utf-8-sig")
    refs = reference_checks(cfg, alln)
    refs.to_csv(out / "features" / "reference_checks.csv", index=False, encoding="utf-8-sig")

    rskf = RepeatedStratifiedKFold(n_splits=n_outer, n_repeats=n_rep, random_state=seed)
    splits = list(rskf.split(alln[names].to_numpy(), alln.label.to_numpy()))
    # 바깥 분할 자체를 기록(어떤 에피소드가 어느 반복·fold에서 Test였는지)
    split_rows = []
    for i, (_, te) in enumerate(splits):
        for j in te:
            split_rows.append(dict(repeat=i // n_outer + 1, outer_fold=i % n_outer + 1, episode_id=alln.episode_id[j],
                                   ep_no=int(alln.ep_no[j]), label=int(alln.label[j]), failure_type=alln.failure_type[j]))
    pd.DataFrame(split_rows).to_csv(out / "outer_splits.csv", index=False, encoding="utf-8-sig")

    entries = make_entries(cfg)
    for e in entries:                                   # 안쪽 루프 fold 수는 split.inner_n_splits로 통일
        if isinstance(e["spec"], dict) and e["spec"].get("grid"):
            e["spec"] = {**e["spec"], "inner_cv": n_inner}
    summary, rep_auc, results, resolved, type_cols, scene_cols = [], {}, {}, [], {}, {}
    zero_tables = []
    has_scene = "scene_group" in alln
    coef_tables, coef_long, perm_tables, perm_long = [], {}, [], {}
    for e in entries:
        d = out / e["key"]
        d.mkdir(exist_ok=True)
        assign, folds, reps, err, by_type, params, coefs, trees, perm = evaluate_entry(e, alln, splits, n_outer, seed)
        if len(trees):                                   # 결정 트리: 바깥 평가마다 분기 기준값(원래 단위) + 첫 분기 요약
            trees.to_csv(d / "outer_tree_splits.csv", index=False, encoding="utf-8-sig")
        if len(perm):                                    # 순열 중요도(models[].permutation_importance: true일 때만)
            perm.to_csv(d / "permutation_importance_by_outer_fold.csv", index=False, encoding="utf-8-sig")
            perm_tables.append(permutation_summary(perm, e["key"]))
            perm_long[e["key"]] = perm
        halves = run_halves(e, alln, seed)
        final, _, _ = fit_predict(e, alln, alln.iloc[:1], seed)
        if len(trees):
            pd.DataFrame(tree_splits(final, e["features"])).to_csv(d / "final_tree_rules.csv", index=False, encoding="utf-8-sig")
            tree_stability(trees).to_csv(d / "tree_split_stability.csv", index=False, encoding="utf-8-sig")
        if len(coefs):                                   # 선형 모델: 바깥 평가마다 표준화 계수 + 부호 안정성
            coefs.to_csv(d / "outer_coefficients.csv", index=False, encoding="utf-8-sig")
            stab = sign_stability(coefs, linear_coefs(final, e["features"]), e["key"])
            stab.to_csv(d / "coefficient_sign_stability.csv", index=False, encoding="utf-8-sig")
            zs = coefficient_zero_summary(coefs, e["key"])
            zs.to_csv(d / "coefficient_zero_summary.csv", index=False, encoding="utf-8-sig")
            if e["kind"] == "model":
                zero_tables.append(zs)
            if e["kind"] == "model":
                coef_tables.append(stab)
                coef_long[e["key"]] = coefs
        assign.to_csv(d / "outer_test_assignments.csv", index=False, encoding="utf-8-sig")
        folds.to_csv(d / "outer_metrics.csv", index=False, encoding="utf-8-sig")
        reps.to_csv(d / "repeat_pooled_metrics.csv", index=False, encoding="utf-8-sig")
        err.to_csv(d / "episode_test_error_rate.csv", index=False, encoding="utf-8-sig")
        by_type.to_csv(d / "failure_type_results.csv", index=False, encoding="utf-8-sig")
        if has_scene:
            by_scene = group_results(assign, "scene_group")
            by_scene.to_csv(d / "scene_results.csv", index=False, encoding="utf-8-sig")
            scene_cols[e["key"]] = by_scene.set_index("scene_group").correct_rate
        halves.to_csv(d / "half_split_metrics.csv", index=False, encoding="utf-8-sig")
        if len(params):
            params.to_csv(d / "chosen_hyperparameters_by_outer_fold.csv", index=False, encoding="utf-8-sig")
        joblib.dump(final, d / "model.joblib")
        mc = dict(key=e["key"], kind=e["kind"], features=e["features"], spec=e["spec"],
                  final_model_chosen_params=chosen_params(final),
                  note=f"model.joblib = {len(alln)}개 전체로 학습한 최종 모델(데모용 후보). 성능은 바깥 루프 추정치를 본다.")
        (d / "model_config.json").write_text(json.dumps(mc, ensure_ascii=False, indent=2), encoding="utf-8")
        resolved.append(mc)
        rep_auc[e["key"]] = reps.auc.to_numpy()
        r1 = assign[assign.repeat == 1].set_index("episode_id").reindex(alln.episode_id).reset_index()
        results[e["key"]] = dict(entry=e, oof=r1, final=final, assign=assign, folds=folds, err=err,
                                 test_pred=pd.DataFrame(columns=["episode_id", "correct"]).set_index("episode_id").reset_index())
        type_cols[e["key"]] = by_type.set_index("failure_type").correct_rate
        hv = halves.set_index("direction")
        summary.append(dict(
            entry=e["key"], kind=e["kind"], features="+".join(e["features"]),
            rep_auc_median=float(np.median(reps.auc)), rep_auc_p05=q(reps.auc, 5), rep_auc_p95=q(reps.auc, 95),
            rep_balacc_median=float(np.median(reps.balanced_accuracy)), rep_acc_median=float(np.median(reps.accuracy)),
            rep_failure_recall_median=float(np.median(reps.failure_recall)),
            outer_acc_median=float(folds.accuracy.median()), outer_acc_p05=q(folds.accuracy, 5), outer_acc_p95=q(folds.accuracy, 95),
            outer_acc_min=float(folds.accuracy.min()), outer_acc_max=float(folds.accuracy.max()),
            outer_auc_median=float(folds.auc.median()), outer_auc_min=float(folds.auc.min()), outer_auc_max=float(folds.auc.max()),
            half_front_to_back_auc=hv.get("auc", pd.Series(dtype=float)).get("front_to_back", np.nan),
            half_back_to_front_auc=hv.get("auc", pd.Series(dtype=float)).get("back_to_front", np.nan),
            **{f"type_{t}": float(v) for t, v in type_cols[e["key"]].items()},
            **({f"scene_{t}": float(v) for t, v in scene_cols[e["key"]].items()} if has_scene else {})))
        print(f"  {e['key']:45s} AUC {np.median(reps.auc):.3f}  Test 정확도 {folds.accuracy.median():.3f} "
              f"[{folds.accuracy.min():.3f}, {folds.accuracy.max():.3f}]")
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    types_tbl = pd.DataFrame(type_cols)
    counts = alln.groupby("failure_type").size()
    types_tbl.insert(0, "n_episodes", counts.reindex(types_tbl.index))
    types_tbl = types_tbl.reindex([t for t in TYPE_ORDER if t in types_tbl.index]).reset_index().rename(columns={"index": "failure_type"})
    types_tbl.to_csv(out / "failure_type_results.csv", index=False, encoding="utf-8-sig")
    scene_tbl = None
    if has_scene:
        scene_tbl = pd.DataFrame(scene_cols)
        scene_tbl.insert(0, "n_episodes", alln.groupby("scene_group").size().reindex(scene_tbl.index))
        scene_tbl = scene_tbl.sort_index().reset_index().rename(columns={"index": "scene_group"})
        scene_tbl.to_csv(out / "scene_results.csv", index=False, encoding="utf-8-sig")

    keys = [e["key"] for e in entries]
    main = [e["key"] for e in entries if e["kind"] == "model"]
    pairs = [(a, b) for i, a in enumerate(main) for b in main[i + 1:]]
    pairs += [(a, b) for a in main for b in keys if b not in main and b != "baseline__majority_class"]
    diffs = []
    for a, b in pairs:
        dl = rep_auc[a] - rep_auc[b]
        lo, hi = q(dl, 5), q(dl, 95)
        diffs.append(dict(A=a, B=b, median=float(np.median(dl)), p05=lo, p95=hi,
                          verdict="A가 높음(구간>0)" if lo > 0 else "B가 높음(구간<0)" if hi < 0 else "차이 불분명(구간이 0 포함)"))
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(out / "repeated_cv_auc_differences.csv", index=False, encoding="utf-8-sig")

    coef_tbl = pd.concat(coef_tables, ignore_index=True) if coef_tables else pd.DataFrame()
    if len(coef_tbl):
        coef_tbl.to_csv(out / "coefficient_sign_stability.csv", index=False, encoding="utf-8-sig")
    perm_tbl = pd.concat(perm_tables, ignore_index=True) if perm_tables else pd.DataFrame()
    if len(perm_tbl):
        perm_tbl.to_csv(out / "permutation_importance.csv", index=False, encoding="utf-8-sig")
    zero_tbl = pd.concat(zero_tables, ignore_index=True) if zero_tables else pd.DataFrame()
    if len(zero_tbl):
        zero_tbl.to_csv(out / "coefficient_zero_summary.csv", index=False, encoding="utf-8-sig")
    run_info = dict(run_id=run_id, config_file=str(Path(cfg_path).relative_to(PROJECT_ROOT)).replace("\\", "/"))
    write_comparison(out, cfg, summary, diffs, diag, refs, types_tbl, alln, skipped, run_info, coef_tbl, perm_tbl,
                     scene_tbl, zero_tbl)
    if make_figures:
        from visualization.nested_plots import coefficient_stability, make_all_nested
        make_all_nested(out, cfg, alln, results, rep_auc, summary, types_tbl, scene_tbl)
        if coef_long:
            import matplotlib.pyplot as plt
            fig = coefficient_stability(coef_long, cfg["split"]["outer_n_splits"] * cfg["split"]["outer_n_repeats"])
            fig.savefig(out / "figures" / "09_coefficient_stability.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        if perm_long:
            import matplotlib.pyplot as plt
            from visualization.nested_plots import permutation_importance_plot
            fig = permutation_importance_plot(perm_long, cfg["split"]["outer_n_splits"] * cfg["split"]["outer_n_repeats"],
                                              N_PERM_SHUFFLES)
            fig.savefig(out / "figures" / "10_permutation_importance.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    finished = datetime.now().astimezone()
    record = dict(
        **run_info, scheme="repeated_nested_cv", started=started.isoformat(), finished=finished.isoformat(),
        elapsed_seconds=round(time.time() - t0, 2),
        what_was_analyzed=dict(
            features=feature_definitions(names), models=cfg["models"],
            model_features={e["key"]: e["features"] for e in entries if e["kind"] == "model"},
            comparisons=[e["key"] for e in entries if e["kind"] != "model"],
            evaluation=dict(
                scheme="반복 중첩 교차검증(repeated nested CV)",
                outer=f"{len(alln)}개 전체를 층화 {n_outer}-fold × {n_rep}회(seed {seed}). 반복마다 모든 에피소드가 Test 1번. 바깥 평가 {n_outer*n_rep}번",
                inner=f"바깥 학습 부분 안에서 {n_inner}-fold GridSearchCV(AUC 기준). grid가 있는 모델만",
                primary=f"반복마다 바깥 Test 예측 {len(alln)}개를 모아 계산한 AUC의 중앙값과 5~95%",
                spread=f"바깥 Test({size_text(len(alln), n_outer)}개) 하나하나의 정확도 분포 = Test 구성에 따른 흔들림",
                failure_types=cfg.get("annotations", {}).get("failure_types", "없음") + " (분할·해석용, 모델 입력 아님)",
                scene=(cfg.get("annotations", {}).get("scene", "없음") + " (장면×라벨별 정답률, 해석 전용·모델 입력 아님)"),
                order_bias_check=f"{len(alln)}개를 에피소드 번호 순 앞 {len(alln)//2}/뒤 {len(alln)-len(alln)//2}로 나눈 앞→뒤, 뒤→앞",
                threshold="model.predict 고정(로지스틱 확률 0.5 = decision 0, SVM decision 0)",
                permutation_importance=(f"models[].permutation_importance=true인 모델만: 바깥 Test마다 특징 하나의 열을 "
                                        f"{N_PERM_SHUFFLES}번 섞어 AUC 감소 평균(재학습 없음, 난수 = [seed, 바깥 평가 번호]). "
                                        f"대상: {list(perm_long) or '없음'}"))),
        data=dict(dataset=DS.describe(cfg), episode_meta="features/episode_meta.csv",
                  arm_counts=meta.arm.value_counts().to_dict() if len(meta) else {},
                  fps_loader_values=sorted(meta.fps_loader.round(4).unique().tolist()) if len(meta) else [],
                  thumb_mapping_assumption=THUMB_ASSUMPTION if (meta.format == "2nd").any() else "해당 없음(1차 형식)",
                  mirror="오른팔 에피소드는 FK 손바닥 y 부호를 바꾼 작업 팔 기준 좌표로 구간 분할·vy 계산(가정: 좌우 거울)"
                  if (meta.arm == "right").any() else "해당 없음(왼팔)",
                  scene_counts=alln.scene_group.value_counts().sort_index().to_dict() if has_scene else None,
                  total=len(alln), counts=dict(fail=int((alln.label == 0).sum()), success=int((alln.label == 1).sum())),
                  failure_type_counts=alln[alln.label == 0].failure_type.value_counts().to_dict(),
                  skipped=skipped[["episode_id", "status_reason"]].to_dict("records")),
        input_config=cfg, resolved_models=resolved,
        environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                         scikit_learn=sklearn.__version__, scipy=scipy.__version__, platform=platform.platform()),
        outputs=sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*") if p.is_file())
        + list(run_record_names(cfg)))
    write_run_record(out, cfg, record)
    shutil.copy(cfg_path, out / "input_config_copy.json")
    print(f"\n결과 폴더: {out}")
    return out
