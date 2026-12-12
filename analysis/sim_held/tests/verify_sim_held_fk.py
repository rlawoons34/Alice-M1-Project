"""Run with -I -B tests/verify_sim_held_fk.py RUN_ID [--test]. No training or output writes."""
import json
from pathlib import Path
import sys
from hashlib import sha256

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from scipy.spatial.transform import Rotation

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS/"src/features"))
sys.path.insert(0, str(ANALYSIS/"src/training"))
from sim_held_fk import extract, fingertips, virtual_frame, windows, opening
from held_logreg import predict, choose
from features.physics import compute_file
from dataset_split.build_mirrored_data import mirror_frame

ROOT = ANALYSIS/"runs"/sys.argv[1]


def check_files(base):
    rec = json.loads(next(base.glob("exp26*__run.json")).read_text(encoding="utf8"))
    assert rec["status"]=="complete"
    for file, h in rec["files"].items():
        assert sha256((base/file).read_bytes()).hexdigest()==h
    return rec["experiment"]


def signals(cfg):
    t = np.arange(10)/10
    q = np.zeros((10,4))
    a = np.ones_like(q)*1.5
    q[-1,0] = .5
    def measure():
        return windows(t,q,a,0,.9,cfg["held_window"])
    assert measure().held_second_close_rad.iloc[0]==0
    q[-1,2] = .3
    assert measure().held_second_close_rad.iloc[0]==.3
    a[4,2] -= .1
    assert measure().held_second_close_rad.iloc[0]==0 and measure().held_tip_shift_mm.isna().all()
    a *= 0
    assert measure().empty
    tips = fingertips(q)
    # Independent scalar reference, URDF index finger, no thumb.
    R = Rotation.from_euler("xyz",[.11819,.14743,.17422])
    v = np.array([-.0021349,-.029578,.080876]) + R.apply(
        Rotation.from_euler("y",.5).apply(np.array([0,0,.032])+Rotation.from_euler("y",.5*1.155).apply([.011097,0,.035739])))
    np.testing.assert_allclose(tips[-1,0],v,atol=1e-10)
    _, axes = virtual_frame(tips)
    np.testing.assert_allclose(np.linalg.det(axes),1,atol=1e-10)
    np.testing.assert_allclose(axes@axes.swapaxes(1,2),np.tile(np.eye(3),(10,1,1)),atol=1e-10)
    k = dict(t=t,r=2,hand_q=np.tile([1.,.5,0.,0.,0.,0.,0.,0.,0.,0.],(4,1)).T,
             R=Rotation.from_euler("z", 10*np.arange(10), degrees=True).as_matrix())
    assert opening(k,0)[0]==0
    k["hand_q"][1]=[1,1,0,0]
    assert abs(opening(k,0)[0]-5.)<1e-10
    k["R"][:]=np.eye(3)
    assert opening(k,0)[0]==0
    print("OK synthetic gates / independent FK / frame / opening")


def check_dev(cfg, frozen):
    d = pd.read_csv(ROOT/"episode_features.csv")
    assert len(d)==34 and d[list(cfg["features"])].notna().all().all()
    for row in d.itertuples():
        path = ANALYSIS.parents[1]/cfg["raw_root"]/row.episode_id
        old, events, _ = compute_file(path)
        assert np.isclose(old["release_object_tilt_deg"],row.release_object_tilt_deg,atol=1e-9)
        assert np.isclose(events["closure_top"],row.grasp_hand_closure_max_rad,atol=1e-9)
        mirror, _, _ = mirror_frame(pd.read_csv(path))
        f, meta, _ = extract(mirror,cfg)
        assert row.hand=="right" and meta["hand"]=="left"
        for n,v in f.items():
            assert np.isclose(v,getattr(row,n),rtol=1e-6,atol=1e-7), (n,v,getattr(row,n))
    print("OK 34 Claude feature pairs / 34 mirrored inputs x 6")
    pp = pd.read_csv(ROOT/"oof_predictions.csv")
    choices = pd.read_csv(ROOT/"inner_selection.csv")
    assert len(pp)==3060 and pp.groupby(["model","episode_id"]).size().eq(10).all()
    assert np.allclose(pp.intercept+pp.filter(regex="^contrib__").sum(axis=1),pp.score_success)
    assert pp.predicted_label.eq(pp.rank_score>=50).all()
    for m in json.loads((ROOT/"outer_fits.json").read_text(encoding="utf8")):
        assert set(m["valid"]).isdisjoint(m["train"])
        assert set(m["train"]+m["valid"])==set(d.ep_no)
        x = d[d.ep_no.isin(m["train"])][m["features"]]
        np.testing.assert_allclose(x.mean(),m["mean"],atol=1e-9)
        np.testing.assert_allclose(x.std(ddof=0),m["sd"],atol=1e-9)
    for c in choices.itertuples():
        assert c.chosen==choose({key:getattr(c,key) for key in cfg["models"]},cfg)
        part = pp[(pp["repeat"]==c.repeat)&(pp.fold==c.fold)]
        a = part[part.model=="NESTED"].set_index("ep_no")
        b = part[part.model==c.chosen].set_index("ep_no")
        assert a.score_success.equals(b.score_success)
    for s in pd.read_csv(ROOT/"summary.csv").itertuples():
        part = pp[pp.model==s.model]
        if s.scope!="all":
            part = part[part.scene==s.scope]
        x = [(roc_auc_score(p.label,p.score_success),balanced_accuracy_score(p.label,p.predicted_label))
             for _,p in part.groupby("repeat")]
        np.testing.assert_allclose(np.mean(x,axis=0),[s.auc_mean,s.ba_mean],atol=1e-10)
    folder = ROOT/"scatter"/ROOT.name
    pts = pd.read_csv(folder/"scatter_points.csv").set_index("ep_no")
    assert len(pts)==34
    for row in pd.read_csv(folder/"pair_index.csv").itertuples():
        p = pp[pp.model==row.model]
        wrong = p.label.ne(p.predicted_label).groupby(p.ep_no).sum()
        assert row.n==34 and row.errors==wrong.sum()
        np.testing.assert_equal(pts["errors_"+row.model].to_numpy(),wrong.loc[pts.index].to_numpy())
    assert frozen["model"]==choose(frozen["dev_ba"],cfg)
    print("OK folds / contributions / nested choices / metrics / plots / frozen selection")


def check_reference(frozen):
    base = ROOT/"reference_test"
    check_files(base)
    d = pd.read_csv(base/"episode_features.csv")
    p = pd.read_csv(base/"test_predictions.csv")
    assert len(p)==9 and set(p.ep_no).isdisjoint(frozen["training_ids"])
    assert list(d.ep_no)==list(p.ep_no)
    fit = frozen["fit"]
    out = predict(fit,d[fit["features"]].to_numpy())
    for n,v in out.items():
        np.testing.assert_allclose(v,p[n],atol=1e-9)
    stats = json.loads((base/"test_metrics.json").read_text(encoding="utf8"))
    assert np.isclose(roc_auc_score(p.label,p.score_success),stats["auc"])
    assert np.isclose(balanced_accuracy_score(p.label,p.predicted_label),stats["ba"])
    print("OK frozen model / reference 9 only / metrics")


if __name__=="__main__":
    cfg = check_files(ROOT)
    frozen = json.loads((ROOT/"frozen.json").read_text(encoding="utf8"))
    signals(cfg)
    check_dev(cfg,frozen)
    if "--test" in sys.argv:
        check_reference(frozen)
