"""Separate development search and one-shot holdout evaluation for exp05-07."""
import argparse
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from threadpoolctl import threadpool_limits

from src.dataset_split.sim_hand_holdout import RAW, SPLIT, freeze
from src.features.sim_hand_bank import FEATURES, catalog, extract
from src.features.sim_right_time5 import CONFIG, URDF
from src.training.relative_height_cv import ROOT, KST, digest, save_json
from src.training.sim_hand_search import TrainSpace, cm_metrics, kmeans, ledger, search

BASE = ROOT/"output_v2/baseline/batch_cv"
REFERENCE = BASE/"20261203_224458_058877/episode_features.csv"
ROUNDS = ("exp05","exp06","exp07")


def now():
    return datetime.now(KST).isoformat()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(df, path, index=False):
    df.to_csv(path,index=index,encoding="utf-8-sig")


def config_paths():
    return [next((ROOT/"experiments").glob(no+"__*sim-right*__kmeans__nested-cv5.json")) for no in ROUNDS]


def extract_set(rows, folder, prefix, definitions):
    values, diagnostics = [], []
    for eid,row in rows.iterrows():
        path = RAW/row.path
        assert digest(path)==row.sha256
        with path.open("rb") as stream:
            vals,diag = extract(stream)
        assert list(vals)==list(definitions) and diag["csv_episode_index"]==int(eid.split("_")[-1])
        values.append(vals)
        diagnostics.append(diag)
    x = pd.DataFrame(values,index=rows.index)
    d = pd.DataFrame(diagnostics,index=rows.index)
    assert not np.isinf(x).any().any() and d.trajectory_sha256.is_unique
    # Previously verified Strict5 used only to check formula parity, never as test performance.
    ref = pd.read_csv(REFERENCE,index_col="episode_id",usecols=["episode_id",*FEATURES]).loc[x.index]
    np.testing.assert_allclose(x[FEATURES],ref[FEATURES],atol=1e-10,rtol=0,equal_nan=True)
    write(x,folder/f"sim_{prefix}_features.csv",True)
    write(d,folder/f"sim_{prefix}_diagnostics.csv",True)
    return x,d


def fit_model(space,y,choice):
    c = choice["candidate"]
    cols = space.selected(c)
    ix = [space.pos[k] for k in cols]
    model = kmeans(choice["k"]).fit(space.x[:,ix],y)
    return dict(space=space,columns=cols,model=model,k=choice["k"],tag=c.tag,stage=c.stage)


def assign(bundle, x):
    space,model = bundle["space"],bundle["model"]
    ix = [space.pos[k] for k in bundle["columns"]]
    z = space.transform(x)[:,ix]
    cluster = model.kmeans_.predict(z)
    counts = model.cluster_class_counts_
    return pd.DataFrame(dict(cluster=cluster,prediction=model.cluster_classes_[cluster],
        success_score=counts[cluster,1]/counts[cluster].sum(axis=1)),index=x.index),z


def geometry(z, assignment, y):
    cl = assignment.cluster
    return dict(ari=adjusted_rand_score(y,cl),nmi=normalized_mutual_info_score(y,cl),
                silhouette=float(silhouette_score(z,cl)) if 1<cl.nunique()<len(cl) else None)


def details(bundle):
    model,space,cols = bundle["model"],bundle["space"],bundle["columns"]
    ix = [space.pos[k] for k in cols]
    centers = model.kmeans_.cluster_centers_
    return dict(stage=bundle["stage"],tag=bundle["tag"],k=bundle["k"],feature_order=cols,
        train_ids=space.train_ids,median=space.median.loc[cols].tolist(),scale=space.scaler.scale_[ix].tolist(),
        mean=space.scaler.mean_[ix].tolist(),cluster_train_counts_fail_success=model.cluster_class_counts_.tolist(),
        cluster_labels=model.cluster_classes_.tolist(),centers_standardized=centers.tolist(),
        centers_raw_units=(centers*space.scaler.scale_[ix]+space.scaler.mean_[ix]).tolist())


def develop():
    rows,meta = freeze()
    paths = config_paths()
    configs = [read(p) for p in paths]
    defs = catalog()
    assert all(c["definitions"]==defs and c["features"]==list(defs) for c in configs)
    out = BASE/datetime.now(KST).strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("RUN",out,flush=True)
    sources = [*paths, *[p for d in ("experiment","features","training","dataset_split") for p in
               (ROOT/"src"/d).glob("sim_hand*.py")],CONFIG, URDF, ROOT/"src/features/sim_right_time5.py",
               ROOT/"src/features/strict5.py",ROOT/"src/training/relative_height_cv.py",
               ROOT.parent/"염승민/alice-action-project/src/models/kmeans.py", ROOT.parent/"염승민/alice-action-project/src/robot/joints.py",
               ROOT.parent/"김세민/viz/build_phase_features.py", ROOT.parent/"김세민/ml/run_pipeline.py",
               ROOT.parent/"염승민/alice-action-project/docs/feature_guide.md",REFERENCE]
    rec = dict(started_at=now(),run_id=out.name,status="development_running",source_dir="GPT",
        experiments=[p.name for p in paths],versions={p:version(p) for p in ("numpy","scipy","pandas","scikit-learn","joblib","matplotlib","threadpoolctl")},
        python=platform.python_version(),seed=42,raw_sha256=rows.sha256.to_dict(),
        code_sha256={Path(os.path.relpath(p,ROOT)).as_posix():digest(p) for p in sources},
        split_sha256={p.relative_to(SPLIT).as_posix():digest(p) for p in SPLIT.rglob("*") if p.is_file()},
        raw_root="../26_2_machinelearning_2nd_data/data",split_root=SPLIT.relative_to(ROOT).as_posix(),
        commands=[".\\.venv-strict5\\Scripts\\python.exe -E -B -X utf8 -m src.training.sim_hand_nested develop",
                  ".\\.venv-strict5\\Scripts\\python.exe -E -B -X utf8 -m src.training.sim_hand_nested test <실행폴더>",
                  ".\\.venv-strict5\\Scripts\\python.exe -E -B -X utf8 -m src.comparison.sim_hand_report <실행폴더>"])
    log = out/"sim_batch_run.json"
    save_json(log,rec)
    for path in paths:
        shutil.copyfile(path,out/path.name)
    dev = rows.loc[meta["development"]]
    x,_ = extract_set(dev,out,"development",defs)
    y = dev.label
    save_json(out/"sim_feature_dictionary.json",defs)
    write(pd.DataFrame(dict(feature=x.columns,observed=x.count().values,missing=x.isna().sum().values)),out/"sim_feature_coverage.csv")
    predictions,fold_metrics = [],[]
    for i,split in enumerate([*meta["outer"],dict(train=meta["development"],valid=[],inner=meta["final_inner"])],1):
        final = i==6
        folder = out/("sim_dev_refit" if final else f"fold_{i}")
        folder.mkdir()
        a,b=split["train"],split["valid"]
        assert not (set(a)|set(b))&set(meta["test"]) and not set(a)&set(b)
        candidates,winners,inner_spaces = search(x.loc[a],y.loc[a],split["inner"],configs)
        write(ledger(candidates),folder/"sim_inner_candidates.csv")
        space = TrainSpace(x.loc[a])
        write(pd.DataFrame(space.clusters),folder/"sim_feature_clusters.csv")
        selected = {}
        for name,choice in winners.items():
            bundle = fit_model(space,y.loc[a],choice)
            info = details(bundle)
            info.update(inner_ba=choice["inner_ba"],inner_f1=choice["inner_f1"],rationale=choice["candidate"].reason)
            selected[name] = info
            if final:
                if name=="selected":
                    joblib.dump(bundle,out/"sim_locked_model.joblib")
                continue
            pred,z = assign(bundle,x.loc[b])
            pred["label"],pred["fold"],pred["variant"] = y.loc[b],i,name
            predictions.append(pred)
            tr,trz = assign(bundle,x.loc[a])
            m = cm_metrics(pred.label,pred.prediction)
            fold_metrics.append(dict(fold=i,variant=name,tag=info["tag"],k=bundle["k"],**m,
                **geometry(z,pred,pred.label),train_silhouette=geometry(trz,tr,y.loc[a])["silhouette"]))
        if not final:
            # Supervised reference uses the same inner/outer training and median treatment as clustering.
            lrcols = [space.pos[c] for c in FEATURES]
            lr = LogisticRegression(C=1,class_weight="balanced",solver="lbfgs",max_iter=2000).fit(space.x[:,lrcols],y.loc[a])
            test_x = space.transform(x.loc[b])[:,lrcols]
            for name,values,prob in [("strict5_logreg",lr.predict(test_x),lr.predict_proba(test_x)[:,1]),
                    ("majority",np.repeat(y.loc[a].value_counts().idxmax(),len(b)),np.repeat(y.loc[a].mean(),len(b)))]:
                predictions.append(pd.DataFrame(dict(label=y.loc[b],prediction=values,success_score=prob,
                                                      fold=i,variant=name,cluster=np.nan),index=b).rename_axis("episode_id"))
        save_json(folder/"sim_fold_evidence.json",dict(train=a,valid=b,inner=split["inner"],choices=selected,
            inner_train_audit=[dict(fit_ids=s.train_ids,columns=s.columns,representatives=s.reps) for s,_,_,_ in inner_spaces]))
        print(folder.name,"selected",selected["selected"]["tag"],selected["selected"]["k"],flush=True)
    oof = pd.concat(predictions).reset_index()
    write(oof,out/"sim_oof_predictions.csv")
    write(pd.DataFrame(fold_metrics),out/"sim_cv_metrics.csv")
    summary = []
    for name,g in oof.groupby("variant",sort=False):
        assert len(g)==g.episode_id.nunique()==len(dev) and set(g.episode_id)==set(dev.index)
        summary.append(dict(variant=name,n=len(g),**cm_metrics(g.label,g.prediction)))
    write(pd.DataFrame(summary),out/"sim_summary.csv")
    lock = dict(locked_at=now(),train=meta["development"],test=meta["test"],choice=selected["selected"],
                model_sha256=digest(out/"sim_locked_model.joblib"),oof_sha256=digest(out/"sim_oof_predictions.csv"),
                config_sha256={p.name:digest(p) for p in paths},prior_exposure=meta["prior_exposure"])
    save_json(out/"sim_model_lock.json",lock)
    rec.update(status="development_locked",lock_sha256=digest(out/"sim_model_lock.json"),locked_at=lock["locked_at"])
    save_json(log,rec)
    print("LOCKED",out,flush=True)


def test(out):
    log=out/"sim_batch_run.json"
    rec,lock = read(log),read(out/"sim_model_lock.json")
    if rec["status"]!="development_locked" or digest(out/"sim_model_lock.json")!=rec["lock_sha256"]:
        raise ValueError("Holdout requires a new locked development run")
    assert digest(out/"sim_locked_model.joblib")==lock["model_sha256"] and digest(out/"sim_oof_predictions.csv")==lock["oof_sha256"]
    assert all(digest(ROOT/p)==v for p,v in rec["code_sha256"].items())
    rows = pd.read_csv(SPLIT/"sim_test.csv",index_col="episode_id")
    assert rows.index.tolist()==lock["test"] and not set(rows.index)&set(lock["train"])
    x,diagnostics = extract_set(rows,out,"test",catalog())
    dev_d = pd.read_csv(out/"sim_development_diagnostics.csv")
    assert not set(diagnostics.trajectory_sha256)&set(dev_d.trajectory_sha256)
    model = joblib.load(out/"sim_locked_model.joblib")
    pred,z = assign(model,x)
    write(pred,out/"sim_test_prediction_lock.csv",True)
    # Decode provided labels only after assignments and predictions have been written.
    pred["label"]=rows.label
    write(pred,out/"sim_test_predictions.csv",True)
    tr = pd.read_csv(out/"sim_development_features.csv",index_col="episode_id")
    pred_train,_=assign(model,tr)
    write(pred_train,out/"sim_train_assignments.csv",True)
    result=dict(**cm_metrics(rows.label,pred.prediction),**geometry(z,pred,rows.label),
                n=len(rows),coverage=1.,prediction_sha256=digest(out/"sim_test_prediction_lock.csv"))
    save_json(out/"sim_test_metrics.json",result)
    rec.update(status="test_scored",test_scored_at=now(),test_metrics=result)
    save_json(log,rec)
    print("SCORED",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["develop","test"])
    parser.add_argument("run",nargs="?",type=Path)
    args=parser.parse_args()
    with threadpool_limits(1):
        if args.stage=="develop":
            develop()
        else:
            test(args.run.resolve())
