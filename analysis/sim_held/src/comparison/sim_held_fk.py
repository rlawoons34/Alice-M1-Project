"""exp26. Run 'dev' to freeze the policy, 'test ID' for the single reference evaluation."""
import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ANALYSIS = Path(__file__).resolve().parents[2]
TEAM = ANALYSIS.parents[1]
for sub in ("features", "training", "visualization"):
    sys.path.insert(0, str(ANALYSIS/"src"/sub))
from sim_held_fk import URDF, extract
from held_logreg import choose, folds, make_fit, predict, select_inside
from held_plots import plot, write_comparison

CONFIG = next((ANALYSIS/"experiments").glob("exp26__*json"))
CFG = json.loads(CONFIG.read_text(encoding="utf8"))
ROOT = ANALYSIS / "runs"
MODELS = CFG["models"]
FEATURES = list(CFG["features"])
VALID = CFG["validation"]
KST = timezone(timedelta(hours=9))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")


def csv(path, df):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def source_hashes():
    paths = [CONFIG, URDF, Path(__file__), ANALYSIS/"src/features/sim_held_fk.py",
             ANALYSIS/"src/training/held_logreg.py", ANALYSIS/"src/visualization/held_plots.py"]
    paths.extend((TEAM/"src/robot").glob("*_arm_chain.json"))
    for mod in tuple(sys.modules.values()):
        f = getattr(mod,"__file__",None)
        if f and Path(f).is_relative_to(TEAM/"src"):
            paths.append(Path(f))
    # The shared Python and URDF checkout can have either LF or CRLF.
    return {p.relative_to(TEAM).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(set(paths))}


def manifest():
    path = TEAM/CFG["manifest"]
    assert sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == CFG["manifest_sha256"]
    sim = pd.read_csv(path).query("source == 'sim'")
    assert sim.csv_sha256.nunique() == sim.file_name.nunique() == len(sim) == 43
    assert sim.groupby(["split_role","label"]).size().to_dict() == {
        ("dev",1):13, ("dev",0):21, ("holdout",1):4, ("holdout",0):5}
    return sim


def data_for(role, dest):
    items, wins = [], []
    for row in manifest().query("split_role == @role").itertuples():
        key = ("success/" if row.label else "fail/")+row.file_name
        path = TEAM/CFG["raw_root"]/key
        assert digest(path) == row.csv_sha256
        f, meta, windows = extract(pd.read_csv(path), CFG)
        i = int(path.stem.split("_")[-1])
        items.append(dict(episode_id=key, ep_no=i, label=row.label, scene="A" if i<=24 else "B",
                          csv_sha256=row.csv_sha256, **f, **meta))
        wins.append(windows.assign(ep_no=i))
    df = pd.DataFrame(items).sort_values("ep_no").reset_index(drop=True)
    csv(dest/"episode_features.csv", df)
    csv(dest/"held_windows.csv", pd.concat(wins, ignore_index=True))
    return df


def evaluate(d, split, params, nested=False, models=MODELS):
    frames, fit_log, choices = [], [], []
    for rep, fold, tr, va in split:
        a, b = d.iloc[tr], d.iloc[va]
        assert not set(a.ep_no) & set(b.ep_no)
        if nested:
            choice, ba = select_inside(a[FEATURES].to_numpy(), a.label.to_numpy(), CFG)
            choices.append(dict(repeat=rep, fold=fold, chosen=choice, **ba))
        for m, names in models.items():
            fit = make_fit(names, a[names].to_numpy(), a.label.to_numpy(), params)
            outputs = predict(fit, b[names].to_numpy())
            pred = b[["episode_id","ep_no","label","scene"]].assign(
                repeat=rep, fold=fold, model=m, fitted_group=m, intercept=fit["intercept"],
                imputed=b[names].isna().sum(axis=1), **outputs)
            frames.append(pred)
            if nested and choice == m:
                frames.append(pred.assign(model="NESTED"))
            fit_log.append(dict(repeat=rep, fold=fold, model=m, train=a.ep_no.tolist(),
                                valid=b.ep_no.tolist(), **fit))
    pred = pd.concat(frames, ignore_index=True)
    assert not pred.duplicated(["model","repeat","episode_id"]).any()
    return pred, fit_log, pd.DataFrame(choices)


def metrics(d):
    s, f = d[d.label == 1], d[d.label == 0]
    cs, cf = int(s.predicted_label.sum()), int(f.predicted_label.eq(0).sum())
    return dict(n=len(d), success=len(s), fail=len(f), correct_success=cs, correct_fail=cf,
                accuracy=(cs+cf)/len(d), auc=float(roc_auc_score(d.label,d.score_success)),
                success_recall=cs/len(s), fail_recall=cf/len(f), ba=(cs/len(s)+cf/len(f))/2)


def summarize(pred, by_scene=True):
    records = []
    for (m,r), p in pred.groupby(["model","repeat"]):
        for scope in (["all","A","B"] if by_scene else ["all"]):
            records.append(dict(model=m, repeat=r, scope=scope, **metrics(p if scope=="all" else p[p.scene==scope])))
    reps = pd.DataFrame(records)
    by = reps.groupby(["model","scope"])
    stats = by[["auc","ba","success_recall","fail_recall","accuracy"]].agg(["mean","min","max"])
    stats.columns = ["_".join(t) for t in stats.columns]
    return reps, by[["n","success","fail"]].first().join(stats).reset_index()


def diagnostics(d, out):
    rows = []
    for name in FEATURES:
        for scope in ("all", "A","B"):
            sub = (d if scope=="all" else d[d.scene==scope]).dropna(subset=[name])
            v = sub[name]
            exposure = {"held_second_close_rad":"n_held", "held_frame_rotation_deg":"n_fk",
                        "held_tip_shift_mm":"n_fk"}.get(name)
            rows.append(dict(feature=name, scope=scope, valid=len(v),
                fail_median=v[sub.label==0].median(), success_median=v[sub.label==1].median(),
                auc_larger_is_failure=roc_auc_score(1-sub.label, v),
                rho_order=spearmanr(sub.ep_no,v).statistic,
                rho_windows=spearmanr(sub[exposure],v).statistic if exposure else np.nan))
    csv(out/"feature_diagnostics.csv", pd.DataFrame(rows))
    csv(out/"feature_spearman.csv", d[FEATURES].corr(method="spearman").rename_axis("feature").reset_index())
    alt = dict(CFG["logistic"], C=VALID["secondary_C"])
    for name, sub, params in [("C1", d, alt), ("without_49_51",d[~d.ep_no.isin([49,51])],CFG["logistic"])]:
        sub = sub.reset_index(drop=True)
        pp, _, _ = evaluate(sub, folds(sub.label.to_numpy(),VALID), params)
        csv(out/(name+"_predictions.csv"), pp)
        csv(out/(name+"_summary.csv"), summarize(pp)[1])
        if name == "C1":
            past = pd.read_csv(ANALYSIS/"inputs/exp23_tilt_oof.csv")
            idx = ["episode_id","repeat","fold"]
            x = pp[pp.model=="M0"].set_index(idx).sort_index()
            y = past[past.model=="tilt90"].set_index(idx).sort_index()
            assert x.index.equals(y.index) and x.predicted_label.equals(y.predicted_label)
            assert np.allclose(x.p_success,y.score_success,atol=1e-6)
    transfer = []
    for scene in ("A","B"):
        tr = np.flatnonzero(d.scene!=scene)
        va = np.flatnonzero(d.scene==scene)
        pp, _, _ = evaluate(d, [(1,1,tr,va)], CFG["logistic"])
        csv(out/f"transfer_to_{scene}.csv", pp)
        for m, p in pp.groupby("model"):
            transfer.append(dict(test_scene=scene,model=m,**metrics(p)))
    csv(out/"scene_transfer.csv", pd.DataFrame(transfer))


def development(out, stamp):
    d = data_for("dev", out)
    y = d.label.to_numpy()
    split = list(folds(y,VALID))
    part = ANALYSIS/CFG["partitions"]
    assert digest(part) == CFG["partitions_sha256"]
    assignments = pd.read_csv(part)
    assert len(assignments) == len(d)*VALID["repeats"]
    for rep, k, tr, va in split:
        s = assignments.query("repeat == @rep and fold == @k")
        assert set(s.episode_id) == set(d.iloc[va].episode_id)
    csv(out/"outer_splits.csv", assignments)
    pred, fits, choices = evaluate(d, split, CFG["logistic"], nested=True)
    assert len(pred) == len(d)*VALID["repeats"]*(len(MODELS)+1)
    reps, summary = summarize(pred)
    scores = summary.query("scope == 'all' and model != 'NESTED'").set_index("model").ba_mean.to_dict()
    chosen = choose(scores, CFG)
    names = MODELS[chosen]
    final = make_fit(names, d[names].to_numpy(), y, CFG["logistic"])
    save(out/"outer_fits.json",fits)
    csv(out/"inner_selection.csv",choices)
    csv(out/"oof_predictions.csv",pred)
    csv(out/"oof_metrics.csv",reps)
    csv(out/"summary.csv",summary)
    fold_metrics = [dict(model=m,repeat=r,fold=f,**metrics(p))
                    for (m,r,f),p in pred.groupby(["model","repeat","fold"])]
    csv(out/"cv_metrics.csv",pd.DataFrame(fold_metrics))
    episodes = pred.assign(correct=pred.label.eq(pred.predicted_label)).groupby(
        ["ep_no","scene","label","model"]).agg(n_correct=("correct","sum"),n_success=("predicted_label","sum"),
        median_rank=("rank_score","median"),mean_logit=("score_success","mean")).reset_index()
    csv(out/"episode_oof.csv", episodes)
    diagnostics(d,out)
    plot(out, stamp, d, episodes, CFG)
    write_comparison(out,summary,chosen,choices,CFG)
    save(out/"frozen.json",dict(model=chosen, fit=final, features=CFG["features"],
        training_ids=d.ep_no.tolist(), dev_ba=scores, source_sha256=source_hashes()))
    print(summary[["model","scope","ba_mean","auc_mean","success_recall_mean","fail_recall_mean"]].round(4).to_string(index=False))
    print("fixed:",chosen, "inner:", choices.chosen.value_counts().to_dict())
    return dict(model=chosen, metrics=summary.to_dict("records"), n_train=34, n_test=0, n_holdout_excluded=9,
                rows=len(pred), n_outer=len(split), inner_choices=choices.chosen.value_counts().to_dict())


def get_frozen(stamp):
    if len(stamp)!=22 or not stamp.replace("_","").isdigit():
        raise ValueError("실행 ID를 확인하세요")
    folder = ROOT/stamp
    record = json.loads((folder/(CFG["name"]+"__run.json")).read_text(encoding="utf8"))
    file = folder/"frozen.json"
    assert record["status"]=="complete" and record["files"][file.name]==digest(file)
    frozen = json.loads(file.read_text(encoding="utf8"))
    assert source_hashes()==frozen["source_sha256"], "개발 후 코드 또는 설정 변경"
    assert frozen["fit"]["features"]==MODELS[frozen["model"]]
    return frozen


def report_result(frozen, df):
    feat, meta, _ = extract(df, CFG)
    fit = frozen["fit"]
    x = np.array([[feat[n] for n in fit["features"]]])
    p = predict(fit,x)
    print(f"Sim / {meta['hand']} / {frozen['model']} / " +
          ("성공" if p["predicted_label"][0] else "실패") + f" / 훈련 34개 기준 상대점수 {p['rank_score'][0]:.1f}점")
    print(f"절편 {fit['intercept']:+.5f}, 합계 {p['score_success'][0]:+.5f} (0 초과 성공)")
    for j,n in enumerate(fit["features"]):
        label, unit, _ = CFG["features"][n]
        term = p["contrib__"+n][0]
        value = f"{feat[n]:.4f}" if np.isfinite(feat[n]) else f"결측 → 중앙값 {fit['median'][j]:.4f}"
        print(f"{label} {value} {unit}, 훈련 평균 {fit['mean'][j]:.4f}, 기여 {term:+.5f}")
    print("점수는 모델의 상대 순위이며 큐브의 자세와 실제 성공률은 측정하지 않습니다.")


def reference(out, frozen):
    fit, m = frozen["fit"], frozen["model"]
    d = data_for("holdout", out)
    assert len(frozen["training_ids"])==34 and set(d.ep_no).isdisjoint(frozen["training_ids"])
    names = fit["features"]
    pred = d[["episode_id","ep_no","scene","label",*names]].assign(model=m,intercept=fit["intercept"],
            imputed=d[names].isna().sum(axis=1), **predict(fit,d[names].to_numpy()))
    stats = metrics(pred)
    csv(out/"test_predictions.csv",pred)
    save(out/"test_metrics.json",stats)
    print(pred[["ep_no","label","predicted_label","score_success","rank_score"]].to_string(index=False))
    print(stats)
    return dict(model=m, metrics=stats, n_test=9, n_train=34, refit=False,
                note="이미 열람한 9개로 고정 모델만 확인. 모델 선택과 독립 일반화 주장에 사용 금지.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dev","test","predict"])
    ap.add_argument("id", nargs="?")
    ap.add_argument("csv", nargs="?", type=Path)
    args = ap.parse_args()
    stamp = datetime.now(KST).strftime("%Y%m%d_%H%M%S_%f")
    if args.mode=="dev":
        out = ROOT/stamp
    else:
        frozen = get_frozen(args.id)
        if args.mode=="predict":
            return report_result(frozen,pd.read_csv(args.csv))
        out = ROOT/args.id/"reference_test"
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    run_path = out/(CFG["name"]+"__run.json")
    rec = dict(experiment=CFG, status="running", run_id=stamp, mode=args.mode, parent_id=args.id,
               source_sha256=source_hashes(), command="python -I -B -X utf8 analysis/sim_held/src/comparison/sim_held_fk.py "+" ".join(sys.argv[1:]),
               python=platform.python_version(),packages={k:version(k) for k in
                   ["scikit-learn","scipy","numpy","pandas","matplotlib","threadpoolctl"]})
    save(run_path,rec)
    try:
        with threadpool_limits(limits=1):
            result = development(out,stamp) if args.mode=="dev" else reference(out,frozen)
        rec.update(status="complete", **result)
    except Exception as exc:
        rec.update(status="failed", error=repr(exc))
        raise
    finally:
        rec.update(files={p.relative_to(out).as_posix():digest(p) for p in out.rglob("*") if p.is_file() and p!=run_path})
        save(run_path,rec)


if __name__=="__main__":
    main()
