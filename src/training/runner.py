"""실험 1회 실행: 특징 추출 → 고정 5-fold CV → 반복 층화 5-fold×R → 앞/뒤 절반 → Test 1회 → 저장 → 시각화.
- 분할은 data/splits(염승민 저장소와 같은 파일)를 그대로 쓴다. Test 8개는 모델 선택에 쓰지 않는다.
- 모든 모델·기준선이 같은 분할을 쓴다.
"""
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
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import RepeatedStratifiedKFold

from experiment.paths import PROJECT_ROOT, SPLIT_DIR, create_run_dir
from features.extractor import extract, feature_definitions
from models.registry import build_model, chosen_params
from training import metrics as M


# ------------------------------------------------------------------ 분할
def read_manifest(path):
    return pd.read_csv(path)


def load_splits(split_cfg):
    d = PROJECT_ROOT / split_cfg.get("dir", "data/splits")
    dev = read_manifest(d / "development.csv")
    test = read_manifest(d / "test.csv")
    folds = []
    for k in range(1, int(split_cfg.get("n_folds", 5)) + 1):
        folds.append((k, read_manifest(d / f"fold_{k}" / "train.csv")["episode_id"].tolist(),
                      read_manifest(d / f"fold_{k}" / "valid.csv")["episode_id"].tolist()))
    # 무결성 검사: dev/test 겹침 없음, valid 합집합 = dev, 각 fold에서 train/valid 겹침 없음
    assert not set(dev.episode_id) & set(test.episode_id), "development와 test가 겹칩니다"
    assert sorted(sum((v for _, _, v in folds), [])) == sorted(dev.episode_id), "fold valid 합집합 ≠ development"
    for k, tr, va in folds:
        assert not set(tr) & set(va), f"fold_{k} train/valid 겹침"
    return dev, test, folds


# ------------------------------------------------------------------ 평가 단위
def _score(model, X):
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]          # DummyClassifier


def make_entries(cfg):
    """평가할 항목 목록: 설정 모델 + 단일 특징 로지스틱 + 기준선. kind로 구분한다.
    모델에 feature_names가 있으면 그 모델만 그 특징을 쓴다(최상위 feature_names의 부분집합, settings에서 검증)."""
    feats, b = cfg["feature_names"], cfg["baselines"]
    entries = [dict(key=m["key"], kind="model", features=list(m.get("feature_names", feats)), spec=m)
               for m in cfg["models"]]
    if b.get("single_feature_logistic") and len(feats) > 1:
        spec = b["single_feature_logistic"]
        for f in feats:
            entries.append(dict(key=f"single__{f}", kind="single_feature", features=[f], spec=spec))
    if b.get("majority_class", True):
        entries.append(dict(key="baseline__majority_class", kind="baseline", features=feats[:1], spec="majority"))
    if b.get("episode_number_logistic"):
        entries.append(dict(key="baseline__episode_number(diagnostic)", kind="baseline", features=["ep_no"],
                            spec=b["episode_number_logistic"]))
    return entries


def new_model(entry, seed):
    if entry["spec"] == "majority":
        return DummyClassifier(strategy="most_frequent")
    return build_model(entry["spec"], seed=seed)


def fit_predict(entry, tr, te, seed):
    model = new_model(entry, seed)
    X_tr, y_tr = tr[entry["features"]].to_numpy(float), tr["label"].to_numpy(int)
    model.fit(X_tr, y_tr)
    X_te = te[entry["features"]].to_numpy(float)
    return model, model.predict(X_te), _score(model, X_te)


def run_fixed_folds(entry, dev, folds, seed):
    idx = dev.set_index("episode_id")
    fold_rows, oof, params = [], [], []
    for k, tr_ids, va_ids in folds:
        tr, va = idx.loc[[i for i in tr_ids if i in idx.index]], idx.loc[[i for i in va_ids if i in idx.index]]
        model, pred, s = fit_predict(entry, tr, va, seed)
        fold_rows.append(dict(fold=k, **M.compute(va["label"], pred, s)))
        params.append(dict(fold=k, **chosen_params(model)))
        oof.append(pd.DataFrame(dict(episode_id=va.index, ep_no=va["ep_no"].to_numpy(), fold=k,
                                     label=va["label"].to_numpy(), pred=pred, score=s,
                                     correct=(pred == va["label"].to_numpy()))))
    oof = pd.concat(oof, ignore_index=True)
    return pd.DataFrame(fold_rows), oof, M.compute(oof.label, oof.pred, oof.score), pd.DataFrame(params)


def run_repeated(entry, dev, n_splits, n_repeats, seed):
    X, y = dev[entry["features"]].to_numpy(float), dev["label"].to_numpy(int)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    pred, s = np.zeros(len(y), int), np.zeros(len(y))
    rows, wrong = [], np.zeros(len(y))
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        model = new_model(entry, seed)
        model.fit(X[tr], y[tr])
        pred[te], s[te] = model.predict(X[te]), _score(model, X[te])
        if (i + 1) % n_splits == 0:                 # 반복 1회 끝: 40개 OOF 합산
            rows.append(dict(repeat=(i + 1) // n_splits, **M.compute(y, pred, s)))
            wrong += (pred != y)
    err = pd.DataFrame(dict(episode_id=dev.episode_id, ep_no=dev.ep_no, label=y, error_rate=wrong / n_repeats))
    return pd.DataFrame(rows), err


def run_halves(entry, dev, seed):
    """Development 40개를 에피소드 번호 순으로 앞 20 / 뒤 20으로 나눠 앞→뒤, 뒤→앞 평가(순서 편향 점검)."""
    d = dev.sort_values("ep_no").reset_index(drop=True)
    h = len(d) // 2
    front, back = d.iloc[:h], d.iloc[h:]
    out = []
    for name, tr, te in (("front_to_back", front, back), ("back_to_front", back, front)):
        row = dict(direction=name, train_fail=int((tr.label == 0).sum()), train_success=int((tr.label == 1).sum()),
                   eval_fail=int((te.label == 0).sum()), eval_success=int((te.label == 1).sum()))
        if tr.label.nunique() < 2:
            row["note"] = "학습 쪽 클래스가 하나뿐이라 생략"
        else:
            _, pred, s = fit_predict(entry, tr, te, seed)
            row.update(M.compute(te.label, pred, s))
        out.append(row)
    return pd.DataFrame(out)


def q(x, p):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else np.nan


# ------------------------------------------------------------------ 특징 진단
def feature_diagnostics(dev, alln, names):
    rows = []
    for f in names:
        a = dev[f].to_numpy(float)
        s1, s0 = a[dev.label == 1], a[dev.label == 0]
        U, p = mannwhitneyu(s1, s0, alternative="two-sided")
        r_dev = spearmanr(dev[f], dev.ep_no).statistic
        r_all = spearmanr(alln[f], alln.ep_no).statistic
        row = dict(feature=f, n_dev=len(a), median_success=float(np.median(s1)), median_fail=float(np.median(s0)),
                   auc_raw_P_success_gt_fail=float(U / (len(s1) * len(s0))), mwu_p_dev=float(p),
                   spearman_ep_no_dev=float(r_dev), spearman_ep_no_all48=float(r_all),
                   review_needed=bool(abs(r_dev) >= 0.5 or abs(r_all) >= 0.5))
        for lab, nm in ((0, "fail"), (1, "success")):
            g = alln[alln.label == lab]
            row[f"{nm}_median_ep_le_24"] = float(g[g.ep_no <= 24][f].median())
            row[f"{nm}_median_ep_gt_24"] = float(g[g.ep_no > 24][f].median())
        rows.append(row)
    return pd.DataFrame(rows)


def reference_checks(cfg, alln):
    """이전 계산·팀원 계산과의 대조(정의를 바꾸지 않고 기록만)."""
    out = []
    for chk in cfg.get("reference_checks", []):
        p = PROJECT_ROOT / chk["file"]
        row = dict(feature=chk["feature"], reference_file=chk["file"], reference_column=chk["column"], kind=chk["kind"])
        if not p.exists():
            row["result"] = "참고 파일 없음"
            out.append(row)
            continue
        ref = pd.read_csv(p, encoding="utf-8-sig")
        key = chk.get("key_column", "file")
        ref["_ep"] = ref[key].astype(str).str.extract(r"(\d+)").astype(int)[0]
        ref = ref[["_ep", chk["column"]]].rename(columns={chk["column"]: "_ref"})   # 특징 이름과 기준 열 이름이 같아도 되게
        m = alln[["ep_no", chk["feature"]]].merge(ref, left_on="ep_no", right_on="_ep")
        row["n_matched"] = len(m)
        if chk["kind"] == "equal":
            d = (m[chk["feature"]] - m["_ref"]).abs()
            row["max_abs_diff"] = float(d.max())
            row["result"] = "일치" if d.max() <= chk.get("tol", 1e-6) else "불일치"
        else:
            r = spearmanr(m[chk["feature"]], m["_ref"]).statistic
            row["spearman"] = float(r)
            row["sign_agreement"] = float((np.sign(m[chk["feature"]]) == np.sign(m["_ref"])).mean())
            row["result"] = "기록만(정의 변경 없음)"
        out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 보고서
def fmt(m, sd=None, lo=None, hi=None):
    if m is None or not np.isfinite(m):
        return "-"
    if sd is not None:
        return f"{m:.3f} ± {sd:.3f}"
    if lo is not None:
        return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
    return f"{m:.3f}"


def write_comparison(out, cfg, summary, diffs, diag, refs, dev, test, skipped, run_info):
    L = [f"# {cfg['experiment_name']}", "", cfg["description"], "",
         f"- 실행: `{run_info['run_id']}` · 설정 파일: `{run_info['config_file']}`",
         f"- 특징({len(cfg['feature_names'])}): " + ", ".join(f"`{f}`" for f in cfg["feature_names"]),
         f"- Development {len(dev)}개(실패 {int((dev.label==0).sum())} / 성공 {int((dev.label==1).sum())}), "
         f"Test {len(test)}개(실패 {int((test.label==0).sum())} / 성공 {int((test.label==1).sum())}), 제외 {len(skipped)}개",
         f"- 주 지표: 반복 층화 {cfg['cv']['n_splits']}-fold×{cfg['cv']['n_repeats']} OOF AUC 중앙값 [5%, 95%]. "
         "고정 5-fold는 팀 비교용(염승민 분할), Test 8개는 참고값(1개 오답 = 12.5%p).", "",
         "## 성능 비교", "",
         "| 항목 | 종류 | 반복CV AUC | 반복CV 균형정확도 | 고정5fold OOF AUC | 고정5fold OOF 정확도 | 실패 재현율(OOF) | 앞→뒤 AUC | 뒤→앞 AUC | Test 정확도 | Test AUC |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        L.append(f"| `{r.entry}` | {r.kind} | {fmt(r.rep_auc_median, lo=r.rep_auc_p05, hi=r.rep_auc_p95)} | "
                 f"{fmt(r.rep_balacc_median, lo=r.rep_balacc_p05, hi=r.rep_balacc_p95)} | {fmt(r.oof_auc)} | "
                 f"{fmt(r.oof_accuracy)} | {fmt(r.oof_failure_recall)} | {fmt(r.half_front_to_back_auc)} | "
                 f"{fmt(r.half_back_to_front_auc)} | {fmt(r.test_accuracy)} | {fmt(r.test_auc)} |")
    L += ["", "## 반복CV AUC 차이 (같은 분할, 반복별 A − B)", "",
          "| A | B | 중앙값 | 5% | 95% | 판정 |", "|---|---|---|---|---|---|"]
    for _, r in diffs.iterrows():
        L.append(f"| `{r.A}` | `{r.B}` | {r['median']:+.3f} | {r['p05']:+.3f} | {r['p95']:+.3f} | {r['verdict']} |")
    L += ["", "## 특징 진단 (Development 40개, 에피소드 번호는 진단 전용)", "",
          "| 특징 | 성공 중앙값 | 실패 중앙값 | AUC P(성공>실패) | MWU p | ρ(번호) dev | ρ(번호) 48 | review_needed |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in diag.iterrows():
        L.append(f"| `{r.feature}` | {r.median_success:.4f} | {r.median_fail:.4f} | {r.auc_raw_P_success_gt_fail:.3f} | "
                 f"{r.mwu_p_dev:.4f} | {r.spearman_ep_no_dev:+.2f} | {r.spearman_ep_no_all48:+.2f} | {r.review_needed} |")
    if len(refs):
        L += ["", "## 대조 확인", ""]
        for _, r in refs.iterrows():
            extra = (f"최대 차이 {r.get('max_abs_diff', np.nan):.2e}" if r.kind == "equal"
                     else f"Spearman {r.get('spearman', np.nan):+.2f}, 부호 일치 {r.get('sign_agreement', np.nan):.2f}")
            L.append(f"- `{r.feature}` vs `{r.reference_file}`:`{r.reference_column}` → {r.result} ({extra})")
    if len(skipped):
        L += ["", "## 제외된 에피소드", ""] + [f"- {r.episode_id}: {r.status_reason}" for _, r in skipped.iterrows()]
    L += ["", "## 사전 등록(설정 JSON의 preregistration, 실행 전 작성)", ""]
    for k, v in cfg["preregistration"].items():
        L.append(f"- **{k}**: {v}")
    L += ["", "그림은 `figures/`, 에피소드별 예측은 각 모델 폴더의 `oof_predictions.csv`·`test_predictions.csv`."]
    (out / "comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ 실행 기록
def run_record_names(cfg):
    """실행 기록 파일 이름 2개: 기존 experiment_config.json + AGENTS.md 4절의 <실험이름>__run.json(같은 내용)."""
    return "experiment_config.json", f"{cfg['experiment_name']}__run.json"


def write_run_record(out, cfg, record):
    text = json.dumps(record, ensure_ascii=False, indent=2, default=str)
    for name in run_record_names(cfg):
        (out / name).write_text(text, encoding="utf-8")


def read_run_record(run_dir):
    """<실험이름>__run.json이 있으면 그것을, 없으면 experiment_config.json을 읽는다."""
    run_dir = Path(run_dir)
    cands = sorted(run_dir.glob("*__run.json")) + [run_dir / "experiment_config.json"]
    for p in cands:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"실행 기록이 없습니다: {run_dir}")


# ------------------------------------------------------------------ 실행
def run(cfg, cfg_path, make_figures=True):
    if cfg["split"].get("scheme", "fixed_holdout") == "repeated_nested_cv":
        from training.nested import run_nested
        return run_nested(cfg, cfg_path, make_figures)
    t0 = time.time()
    started = datetime.now().astimezone()
    out = create_run_dir(cfg["experiment_name"], started)
    run_id = out.name
    (out / "features").mkdir()
    seed = int(cfg["cv"].get("seed", 0))
    names = cfg["feature_names"]

    dev_m, test_m, folds = load_splits(cfg["split"])
    dev_all = extract(dev_m, names, cfg["feature_config"]).assign(split="development")
    test_all = extract(test_m, names, cfg["feature_config"]).assign(split="test")
    alln = pd.concat([dev_all, test_all], ignore_index=True)
    skipped = alln[alln.status != "ok"]
    dev, test = dev_all[dev_all.status == "ok"].copy(), test_all[test_all.status == "ok"].copy()
    dev["label"], test["label"] = dev.label.astype(int), test.label.astype(int)
    ok_all = alln[alln.status == "ok"].copy()
    dev_all.to_csv(out / "features" / "development_features.csv", index=False, encoding="utf-8-sig")
    test_all.to_csv(out / "features" / "test_features.csv", index=False, encoding="utf-8-sig")

    diag = feature_diagnostics(dev, ok_all, names)
    diag.to_csv(out / "features" / "feature_diagnostics.csv", index=False, encoding="utf-8-sig")
    refs = reference_checks(cfg, ok_all)
    refs.to_csv(out / "features" / "reference_checks.csv", index=False, encoding="utf-8-sig")

    entries = make_entries(cfg)
    n_splits, n_rep = int(cfg["cv"]["n_splits"]), int(cfg["cv"]["n_repeats"])
    summary, rep_auc, results, resolved = [], {}, {}, []
    for e in entries:
        d = out / e["key"]
        d.mkdir(exist_ok=True)
        fold_df, oof, oof_m, params = run_fixed_folds(e, dev, folds, seed)
        rep_df, rep_err = run_repeated(e, dev, n_splits, n_rep, seed)
        halves = run_halves(e, dev, seed)
        final, t_pred, t_s = fit_predict(e, dev, test, seed)
        test_m_ = M.compute(test.label, t_pred, t_s)
        test_pred = pd.DataFrame(dict(episode_id=test.episode_id, ep_no=test.ep_no, label=test.label,
                                      pred=t_pred, score=t_s, correct=(t_pred == test.label.to_numpy())))
        fold_df.to_csv(d / "cv_metrics.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([oof_m]).to_csv(d / "oof_metrics.csv", index=False, encoding="utf-8-sig")
        oof.to_csv(d / "oof_predictions.csv", index=False, encoding="utf-8-sig")
        rep_df.to_csv(d / "repeated_cv_metrics.csv", index=False, encoding="utf-8-sig")
        rep_err.to_csv(d / "repeated_cv_episode_error_rate.csv", index=False, encoding="utf-8-sig")
        halves.to_csv(d / "half_split_metrics.csv", index=False, encoding="utf-8-sig")
        test_pred.to_csv(d / "test_predictions.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([test_m_]).to_csv(d / "test_metrics.csv", index=False, encoding="utf-8-sig")
        if len(params.columns) > 1:
            params.to_csv(d / "chosen_hyperparameters_by_fold.csv", index=False, encoding="utf-8-sig")
        joblib.dump(final, d / "model.joblib")
        model_cfg = dict(key=e["key"], kind=e["kind"], features=e["features"],
                         spec=e["spec"], final_model_chosen_params=chosen_params(final),
                         note="model.joblib = Development 전체로 학습한 최종 모델(Test 평가에 사용)")
        (d / "model_config.json").write_text(json.dumps(model_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        resolved.append(model_cfg)
        rep_auc[e["key"]] = rep_df.auc.to_numpy()
        results[e["key"]] = dict(entry=e, oof=oof, final=final, test_pred=test_pred, rep_err=rep_err)
        hv = halves.set_index("direction")
        summary.append(dict(
            entry=e["key"], kind=e["kind"], features="+".join(e["features"]),
            rep_auc_median=float(np.median(rep_df.auc)), rep_auc_p05=q(rep_df.auc, 5), rep_auc_p95=q(rep_df.auc, 95),
            rep_balacc_median=float(np.median(rep_df.balanced_accuracy)),
            rep_balacc_p05=q(rep_df.balanced_accuracy, 5), rep_balacc_p95=q(rep_df.balanced_accuracy, 95),
            rep_acc_median=float(np.median(rep_df.accuracy)),
            fold_acc_mean=float(fold_df.accuracy.mean()), fold_acc_sd=float(fold_df.accuracy.std(ddof=1)),
            fold_auc_mean=float(fold_df.auc.mean()), fold_auc_sd=float(fold_df.auc.std(ddof=1)),
            **{f"oof_{k}": oof_m[k] for k in M.METRICS},
            half_front_to_back_auc=hv.get("auc", pd.Series(dtype=float)).get("front_to_back", np.nan),
            half_back_to_front_auc=hv.get("auc", pd.Series(dtype=float)).get("back_to_front", np.nan),
            half_front_to_back_accuracy=hv.get("accuracy", pd.Series(dtype=float)).get("front_to_back", np.nan),
            half_back_to_front_accuracy=hv.get("accuracy", pd.Series(dtype=float)).get("back_to_front", np.nan),
            **{f"test_{k}": test_m_[k] for k in M.METRICS}))
        print(f"  {e['key']:45s} 반복CV AUC {np.median(rep_df.auc):.3f}  고정5fold OOF 정확도 {oof_m['accuracy']:.3f}")
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")

    # 반복별 AUC 차이: 설정 모델끼리, 설정 모델 vs 단일 특징, 설정 모델 vs 번호 기준선
    keys = [e["key"] for e in entries]
    main = [e["key"] for e in entries if e["kind"] == "model"]
    pairs = [(a, b) for i, a in enumerate(main) for b in main[i + 1:]]
    pairs += [(a, b) for a in main for b in keys if b not in main and b != "baseline__majority_class"]
    diffs = []
    for a, b in pairs:
        dlt = rep_auc[a] - rep_auc[b]
        lo, hi = q(dlt, 5), q(dlt, 95)
        diffs.append(dict(A=a, B=b, median=float(np.median(dlt)), p05=lo, p95=hi,
                          verdict="A가 높음(구간>0)" if lo > 0 else "B가 높음(구간<0)" if hi < 0 else "차이 불분명(구간이 0 포함)"))
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(out / "repeated_cv_auc_differences.csv", index=False, encoding="utf-8-sig")

    finished = datetime.now().astimezone()
    run_info = dict(run_id=run_id, config_file=str(Path(cfg_path).relative_to(PROJECT_ROOT)).replace("\\", "/"))
    write_comparison(out, cfg, summary, diffs, diag, refs, dev, test, skipped, run_info)

    figs = []
    if make_figures:
        from visualization.plots import make_all
        figs = make_all(out, cfg, dev, test, ok_all, results, rep_auc, summary)

    record = dict(
        **run_info, scheme="fixed_holdout", started=started.isoformat(), finished=finished.isoformat(),
        elapsed_seconds=round(time.time() - t0, 2),
        what_was_analyzed=dict(
            features=feature_definitions(names), models=[m for m in cfg["models"]],
            comparisons=[e["key"] for e in entries if e["kind"] != "model"],
            evaluation=dict(primary=f"반복 층화 {n_splits}-fold×{n_rep} (seed {seed}) Development OOF AUC 중앙값과 5~95%",
                            team_comparable="data/splits/fold_1~5 고정 5-fold (염승민 저장소와 같은 파일)",
                            order_bias_check="Development를 에피소드 번호 순 앞 20/뒤 20으로 나눈 앞→뒤, 뒤→앞",
                            test="Development 40개 전체로 다시 학습 → Test 8개 1회 평가(참고값)",
                            threshold="model.predict 고정(로지스틱 확률 0.5 = decision 0, SVM decision 0), 결과 보고 조정 금지")),
        data=dict(development=len(dev), test=len(test), skipped=skipped[["episode_id", "status_reason"]].to_dict("records"),
                  development_counts=dict(fail=int((dev.label == 0).sum()), success=int((dev.label == 1).sum())),
                  test_counts=dict(fail=int((test.label == 0).sum()), success=int((test.label == 1).sum()))),
        input_config=cfg, resolved_models=resolved,
        environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                         scikit_learn=sklearn.__version__, scipy=scipy.__version__, platform=platform.platform()),
        outputs=sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*") if p.is_file())
        + list(run_record_names(cfg)))
    write_run_record(out, cfg, record)
    shutil.copy(cfg_path, out / "input_config_copy.json")
    print(f"\n결과 폴더: {out}")
    return out
