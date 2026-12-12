"""Build the offline exp26/27 explainer from saved results, with no training."""
import json
from pathlib import Path
from hashlib import sha256
import pandas as pd
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ANALYSIS = Path(__file__).resolve().parents[2]
RUNS = ANALYSIS/"runs"
MAIN = RUNS/"20261212_155514_569429"
LATE = RUNS/"20261212_155642_509912"
TEST = MAIN/"reference_test"
TILT, CLOSE = "release_object_tilt_deg","grasp_hand_closure_max_rad"
TEMPLATE = Path(__file__).with_name("held_review.html")
OUTPUT = ANALYSIS/"review/index.html"


def check(base):
    run = json.loads(next(base.glob("*__run.json")).read_text(encoding="utf8"))
    assert run["status"]=="complete"
    for name,h in run["files"].items():
        assert sha256((base/name).read_bytes()).hexdigest()==h, name
    return run


def check_late():
    for prefix in ("","without_49_51_"):
        p = pd.read_csv(LATE/(prefix+"oof_predictions.csv"))
        assert not p.duplicated(["model","repeat","ep_no"]).any()
        for row in pd.read_csv(LATE/(prefix+"summary.csv")).itertuples():
            q = p[p.model==row.model]
            if row.scope!="all":
                q = q[q.scene==row.scope]
            metrics = [(balanced_accuracy_score(g.label,g.predicted_label),roc_auc_score(g.label,g.score_success))
                       for _,g in q.groupby("repeat")]
            np.testing.assert_allclose(np.mean(metrics,axis=0),[row.ba_mean,row.auc_mean])
    path = LATE/"scatter"/LATE.name
    pts = pd.read_csv(path/"scatter_points.csv")
    pred = pd.read_csv(LATE/"oof_predictions.csv")
    for x in pd.read_csv(path/"pair_index.csv").itertuples():
        sub = pred[pred.model==x.model]
        assert x.n==len(pts[[x.x,x.y]].dropna())
        assert x.errors==sub.label.ne(sub.predicted_label).sum()==pts["errors_"+x.model].sum()


def prepare():
    for base in (MAIN,LATE,TEST):
        check(base)
    check_late()
    frozen = json.loads((MAIN/"frozen.json").read_text(encoding="utf8"))
    assert frozen["model"]=="M1"
    dev = pd.read_csv(LATE/"episode_features.csv")
    test = pd.read_csv(TEST/"episode_features.csv")
    oof = pd.read_csv(MAIN/"oof_predictions.csv").query("model=='M1'")
    ref = pd.read_csv(TEST/"test_predictions.csv").assign(repeat=0,fold=0)
    all_rows = pd.concat([dev,test],ignore_index=True).set_index("ep_no",verify_integrity=True)
    cases = []
    for num, rows in pd.concat([oof,ref]).groupby("ep_no"):
        e = all_rows.loc[num]
        held = len(rows)==1
        assert len(rows) in (1,10)
        results = []
        for _,r in rows.sort_values("repeat").iterrows():
            terms = [r.intercept,r["contrib__"+TILT],r["contrib__"+CLOSE]]
            assert abs(sum(terms)-r.score_success)<1e-8
            results.append(dict(k=int(r["repeat"]),fold=int(r.fold),terms=terms,
                         logit=r.score_success,p=r.p_success,score=r.rank_score,y=int(r.predicted_label)))
        cases.append(dict(id=int(num),test=held,scene=e.scene,label=int(e.label),tilt=e[TILT],close=e[CLOSE],
             g=e.g_s,o=e.o_s,r=e.r_s,results=results))
    assert len(cases)==43
    summary = []
    for base in (MAIN,LATE):
        s = pd.read_csv(base/"summary.csv")
        for model,group in s.groupby("model"):
            v = group.set_index("scope")
            summary.append(dict(id=model,ba=v.loc["all","ba_mean"],a=v.loc["A","ba_mean"],b=v.loc["B","ba_mean"],
                        auc=v.loc["all","auc_mean"],sr=v.loc["all","success_recall_mean"],fr=v.loc["all","fail_recall_mean"]))
    traces = {}
    for num in (49,51):
        e = all_rows.loc[num]
        raw = pd.read_csv(ANALYSIS.parents[1]/"dataset/26_2_machinelearning_2nd_data_sim"/e.episode_id)
        cols = ["right_"+n for n in ("index","middle","ring","pinky")]
        vals = raw[["observation.state."+n for n in cols]+["action."+n for n in cols]].to_numpy()
        t = raw.timestamp-raw.timestamp.iloc[0]-e.o_s
        traces[num] = np.column_stack([t,vals])[(t>=-3.4)&(t<=.05)].round(5).tolist()
    return dict(cases=cases, summary=summary, traces=traces, fit=frozen["fit"])


if __name__=="__main__":
    data = json.dumps(prepare(),ensure_ascii=False,allow_nan=False,separators=(",",":"))
    OUTPUT.parent.mkdir(exist_ok=True,parents=True)
    OUTPUT.write_text(TEMPLATE.read_text(encoding="utf8").replace("/*RESULTS*/null",data),encoding="utf8")
    print("Verified exp27 plots, scores and all run hashes.",OUTPUT)
