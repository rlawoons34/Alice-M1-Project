"""Train-only preprocessing, feature clustering and bounded nested subset search."""
from dataclasses import dataclass
from itertools import chain

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.preprocessing import StandardScaler

from src.experiment.sim_hand_protocol import inputs
from models.kmeans import KMeansClassifier


class TrainSpace:
    def __init__(self, frame):
        self.train_ids = frame.index.tolist()
        rate = frame.notna().mean()
        keep = (rate >= .60) & (frame.std(ddof=0) > 1e-10)
        self.dropped = frame.columns[~keep].tolist()
        f = frame.loc[:,keep]
        self.columns = f.columns.tolist()
        self.pos = {k:i for i,k in enumerate(self.columns)}
        self.median = f.median()
        filled = f.fillna(self.median)
        self.scaler = StandardScaler().fit(filled)
        self.x = self.scaler.transform(filled)
        corr = filled.corr(method="spearman").abs().to_numpy()
        corr = np.clip((corr+corr.T)/2,0,1)
        np.fill_diagonal(corr,1)
        groups = fcluster(linkage(squareform(1-corr), method="average"),.20, criterion="distance")
        self.reps, self.clusters = [], []
        for group in np.unique(groups):
            loc = np.flatnonzero(groups==group)
            average = corr[np.ix_(loc,loc)].mean(axis=1)
            best = max(range(len(loc)),key=lambda j:(round(average[j],12),rate[self.columns[loc[j]]],-loc[j]))
            rep = self.columns[loc[best]]
            self.reps.append(rep)
            for j,k in enumerate(loc):
                self.clusters.append(dict(feature=self.columns[k],feature_cluster=int(group),
                    representative=rep,mean_abs_spearman=average[j],observed_fraction=rate[self.columns[k]]))
        for name in self.dropped:
            self.clusters.append(dict(feature=name,feature_cluster=None,representative=None,
                    mean_abs_spearman=None,observed_fraction=rate[name]))

    def transform(self, frame):
        return self.scaler.transform(frame[self.columns].fillna(self.median))

    def selected(self, candidate):
        if candidate.tag=="correlation_reps":
            return self.reps
        cols = [name for name in candidate.features if name in self.pos]
        if candidate.stage in ("exp06","exp07") and len(cols)!=len(candidate.features):
            return []
        return cols


@dataclass(frozen=True)
class Candidate:
    stage: str
    tag: str
    features: tuple
    reason: str


def kmeans(k):
    return KMeansClassifier(n_clusters=k,n_init=10,max_iter=300,tol=.0001,random_state=42)


def cm_metrics(y, pred):
    ff,fs,sf,ss = np.bincount(2*np.asarray(y,int)+np.asarray(pred,int),minlength=4).tolist()
    f0 = 2*ff/max(1,2*ff+fs+sf)
    f1 = 2*ss/max(1,2*ss+fs+sf)
    return dict(fail_as_fail=ff,fail_as_success=fs,success_as_fail=sf,success_as_success=ss,
                balanced_accuracy=(ff/(ff+fs)+ss/(ss+sf))/2, macro_f1=(f0+f1)/2,success_f1=f1,
                accuracy=(ff+ss)/len(y),failure_recall=ff/(ff+fs),success_recall=ss/(ss+sf))


def search(train, labels, inner, configs):
    base, pairs_cfg, refine = configs
    prepared = []
    for split in inner:
        a,b = split["train"],split["valid"]
        assert not set(a)&set(b) and set(a)|set(b)==set(train.index)
        space = TrainSpace(train.loc[a])
        prepared.append((space,space.transform(train.loc[b]),labels.loc[a].to_numpy(),labels.loc[b].to_numpy()))
    rows, cache = [], {}
    def evaluate(candidate):
        for k in base["model"]["k"]:
            score, dimensions = [], []
            for fold,(space,z,y,v) in enumerate(prepared):
                cols = space.selected(candidate)
                if not cols:
                    break
                ix = tuple(space.pos[c] for c in cols)
                key = (fold,ix,k)
                if key not in cache:
                    x = space.x[:,ix]
                    if len(np.unique(x,axis=0)) < k:
                        break
                    model = kmeans(k).fit(x,y)
                    if not np.all(model.cluster_class_counts_.sum(axis=1)>0):
                        break
                    m = cm_metrics(v,model.predict(z[:,ix]))
                    cache[key] = (m["balanced_accuracy"],m["macro_f1"])
                score.append(cache[key])
                dimensions.append(len(ix))
            valid = len(score)==len(inner)
            means = np.mean(score,axis=0) if valid else [np.nan,np.nan]
            rows.append(dict(candidate=candidate,k=k,valid=valid,inner_ba=float(means[0]),inner_f1=float(means[1]),
                         size=max(dimensions,default=0),fold_ba=[s[0] for s in score],fold_f1=[s[1] for s in score]))
    def rank(row):
        return (-round(row["inner_ba"],12),-round(row["inner_f1"],12),row["size"],row["k"])
    def ordered(stage=None):
        return sorted([r for r in rows if r["valid"] and (stage is None or r["candidate"].stage==stage)],key=rank)
    reasons = {"all":"모든 유효 특징을 넣은 기준선","strict5":"기존 Sim 다섯 물리량 기준선",
               "right_hand":"오른손과 개방 전후 신호만 사용","correlation_reps":"중복 운동 신호의 거리 가중을 줄임"}
    for tag,cols in base["groups"].items():
        evaluate(Candidate("exp05",tag,tuple(cols),reasons[tag]))
    for i,p in enumerate(pairs_cfg["pairs"],1):
        evaluate(Candidate("exp06",f"pair_{i:03}",tuple(p["features"]),p["rationale"]))
    parents = []
    for row in ordered("exp06"):
        c = row["candidate"]
        if c not in parents:
            parents.append(c)
        if len(parents)==refine["top_distinct_pairs"]:
            break
    donors = list(dict.fromkeys(chain.from_iterable([p.features for p in parents]+[refine["anchors"]])))
    seen = set()
    def refinement(cols,why):
        keys = tuple(sorted(cols,key=train.columns.get_loc))
        if keys not in seen:
            seen.add(keys)
            evaluate(Candidate("exp07","edit_"+"+".join(keys),keys,why))
    for p in parents:
        for k in p.features:
            refinement([k],f"{p.tag}에서 상대 특징 제거. 단독 신호의 설명력 확인")
        for k in donors:
            if k not in p.features:
                refinement([*p.features,k],f"{p.tag}에 {k} 추가. 기존 쌍에 보완 정보가 있는지 평가")
    winners = {stage:ordered(stage)[0] for stage in ("exp05","exp06","exp07")}
    winners["selected"] = ordered()[0]
    for tag in ("all","strict5","correlation_reps","right_hand"):
        winners[tag] = next(r for r in ordered("exp05") if r["candidate"].tag==tag)
    return rows,winners,prepared


def ledger(rows):
    return pd.DataFrame([dict(stage=r["candidate"].stage,tag=r["candidate"].tag,
        feature_ids="|".join(r["candidate"].features),rationale=r["candidate"].reason,
        **{k:v for k,v in r.items() if k!="candidate"}) for r in rows])
