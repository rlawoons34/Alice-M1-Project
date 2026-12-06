"""Independent extraction, membership, candidate-ranking and saved-centroid checks."""
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.dataset_split.sim_hand_holdout import RAW,SPLIT
from src.features.sim_hand_bank import ACTION_HAND,STATE_ARM,STATE_HAND,extract
from src.training.sim_hand_nested import read,ROOT,digest
from src.robot.alice_arm_fk import RIGHT_ARM,forward_kinematics


def source_checks(dev):
    reports=[]
    for eid in dev.index[::10]:
        path=RAW/dev.at[eid,"path"]
        f=pd.read_csv(path,float_precision="round_trip")
        actual,d=extract(path)
        release=d["release_index"]
        t=f.timestamp.to_numpy()
        q=f[STATE_ARM].to_numpy()
        p1,p0=[forward_kinematics(RIGHT_ARM,q[i])[-1] for i in (release,release-1)]
        v=(p1-p0)/(t[release]-t[release-1])
        np.testing.assert_allclose(v,[actual["release_palm_v"+k] for k in "xyz"],atol=1e-11)
        # Exact piecewise-linear integration of the sampled absolute error over the pre window.
        err=np.abs(f[ACTION_HAND[3]].to_numpy()-f[STATE_HAND[3]].to_numpy())
        integral=0.
        for i in range(1,len(t)):
            left=max(t[i-1],t[release]-.4)
            right=min(t[i],t[release])
            if right<=left:
                continue
            slope=(err[i]-err[i-1])/(t[i]-t[i-1])
            integral+=(right-left)*(err[i-1]+slope*((right+left)/2-t[i-1]))
        np.testing.assert_allclose(integral/.4,actual["right_pinky_pre_track"],atol=1e-11)
        # Change all left-hand signals and reverse CSV column order.
        altered=f.iloc[:,::-1].copy()
        left=[k for k in altered if k.split(".")[-1].startswith(("left_","l_"))]
        altered[left]=123.45
        check,_=extract(BytesIO(altered.to_csv(index=False).encode()))
        np.testing.assert_allclose(list(check.values()),list(actual.values()),equal_nan=True,atol=1e-10)
        reports.append(dict(id=eid,release_fk_and_left_invariance=True,pre_error_abs_diff=abs(integral/.4-actual["right_pinky_pre_track"])))
    return reports


def reconstruction(info,x):
    data=x[info["feature_order"]].fillna(dict(zip(info["feature_order"],info["median"]))).to_numpy()
    z=(data-np.array(info["mean"]))/np.array(info["scale"])
    centers=np.array(info["centers_standardized"])
    cl=np.argmin(((z[:,None,:]-centers[None,:,:])**2).sum(axis=2),axis=1)
    pred=np.array(info["cluster_labels"])[cl]
    return cl,pred


def audit(out):
    dev=pd.read_csv(SPLIT/"sim_development.csv",index_col="episode_id")
    test=pd.read_csv(SPLIT/"sim_test.csv",index_col="episode_id")
    meta=read(SPLIT/"sim_metadata.json")
    rec=read(out/"sim_batch_run.json")
    lock=read(out/"sim_model_lock.json")
    assert len(set(dev.index)|set(test.index))==43 and not set(dev.index)&set(test.index)
    assert digest(out/"sim_model_lock.json")==rec["lock_sha256"] and lock["locked_at"]<rec["test_scored_at"]
    for path,h in rec["code_sha256"].items():
        assert digest(ROOT/path)==h
    for path,h in rec["split_sha256"].items():
        assert digest(SPLIT/path)==h
    for eid,row in pd.concat([dev,test]).iterrows():
        assert digest(RAW/row.path)==row.sha256==rec["raw_sha256"][eid]
    x=pd.read_csv(out/"sim_development_features.csv",index_col="episode_id",float_precision="round_trip")
    tx=pd.read_csv(out/"sim_test_features.csv",index_col="episode_id",float_precision="round_trip")
    assert x.index.equals(dev.index) and tx.index.equals(test.index) and x.columns.equals(tx.columns)
    assert len(x.columns)==185 and list(x)==list(read(out/"sim_feature_dictionary.json"))
    oof=pd.read_csv(out/"sim_oof_predictions.csv")
    summary=pd.read_csv(out/"sim_summary.csv").set_index("variant")
    for tag,g in oof.groupby("variant"):
        assert len(g)==g.episode_id.nunique()==len(dev) and set(g.episode_id)==set(dev.index)
        m=summary.loc[tag]
        np.testing.assert_allclose([balanced_accuracy_score(g.label,g.prediction),f1_score(g.label,g.prediction,average="macro")],
                                   [m.balanced_accuracy,m.macro_f1])
    folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(dev,dev.label))
    arrays=[]
    for i in range(1,7):
        folder=out/(f"fold_{i}" if i<=5 else "sim_dev_refit")
        evidence=read(folder/"sim_fold_evidence.json")
        a,b=evidence["train"],evidence["valid"]
        if i<=5:
            ta,va=folds[i-1]
            assert a==dev.index[ta].tolist() and b==dev.index[va].tolist()
        assert not set(a)&set(b) and not (set(a)|set(b))&set(test.index)
        for (ni,nj),inner,s in zip(StratifiedKFold(3,shuffle=True,random_state=42).split(dev.loc[a],dev.loc[a].label),
                                  evidence["inner"],evidence["inner_train_audit"],strict=True):
            assert inner["train"]==dev.loc[a].index[ni].tolist()==s["fit_ids"]
            assert inner["valid"]==dev.loc[a].index[nj].tolist()
        ledger=pd.read_csv(folder/"sim_inner_candidates.csv")
        for label,info in evidence["choices"].items():
            assert info["train_ids"]==a
            cols=info["feature_order"]
            z=x.loc[a,cols]
            np.testing.assert_allclose(z.median(),info["median"],atol=1e-12)
            filled=z.fillna(z.median())
            np.testing.assert_allclose(filled.mean(),info["mean"],atol=1e-12)
            np.testing.assert_allclose(filled.std(ddof=0),info["scale"],atol=1e-12)
            ac,ap=reconstruction(info,x.loc[a])
            counts=np.zeros((info["k"],2),int)
            np.add.at(counts,(ac,dev.loc[a].label.to_numpy()),1)
            np.testing.assert_array_equal(counts,info["cluster_train_counts_fail_success"])
            if label in ("exp05","exp06","exp07","selected"):
                pool=ledger[ledger.valid].copy()
                if label!="selected":
                    pool=pool[pool.stage==label]
                pool[["inner_ba","inner_f1"]]=pool[["inner_ba","inner_f1"]].round(12)
                win=pool.sort_values(["inner_ba","inner_f1","size","k"],ascending=[False,False,True,True],kind="stable").iloc[0]
                assert win.tag==info["tag"] and win.k==info["k"]
            if i<=5:
                valid=oof[(oof.variant==label)&(oof.fold==i)].set_index("episode_id").loc[b]
                cl,pred=reconstruction(info,x.loc[b])
                np.testing.assert_array_equal(cl,valid.cluster)
                np.testing.assert_array_equal(pred,valid.prediction)
                np.testing.assert_array_equal(dev.loc[b].label,valid.label)
        arrays.append(len(ledger))
    pred=pd.read_csv(out/"sim_test_predictions.csv",index_col="episode_id")
    blinded=pd.read_csv(out/"sim_test_prediction_lock.csv",index_col="episode_id")
    assert list(pred.index)==lock["test"] and "label" not in blinded
    pd.testing.assert_frame_equal(blinded,pred[blinded.columns])
    cl,hat=reconstruction(lock["choice"],tx)
    np.testing.assert_array_equal(cl,pred.cluster)
    np.testing.assert_array_equal(hat,pred.prediction)
    np.testing.assert_allclose(balanced_accuracy_score(test.label,hat),rec["test_metrics"]["balanced_accuracy"])
    assert digest(out/"sim_locked_model.joblib")==lock["model_sha256"]
    assert digest(out/"sim_test_prediction_lock.csv")==rec["test_metrics"]["prediction_sha256"]
    diagnostics=pd.concat([pd.read_csv(out/f"sim_{s}_diagnostics.csv") for s in ("development","test")])
    assert diagnostics.trajectory_sha256.nunique()==43
    return dict(passed=True,episodes=43,development=34,test=9,feature_count=185,
        raw_right_signal_hashes_unique=43,outer_splits=5,inner_partitions_checked=18,
        candidate_k_rows_by_outer_then_final=arrays,heldout_scored_after_lock=True,
        raw_checks=source_checks(dev),strict5_cells_checked_including_missing=43*5,
        evidence="스케일·중앙값·훈련 군집 다수표 및 저장된 중심으로 모든 K-means OOF/시험 배정 재계산")
