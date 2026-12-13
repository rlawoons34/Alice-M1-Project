"""Condition on scene counts. Keep the historical feature identities fixed, rerun all inner selection."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
import sim64_train as T
import numpy as np,pandas as pd
from joblib import Parallel,delayed
def one(x,y,s):
    pr=np.zeros(len(y),int); picked=[]
    for i,(_,_,_,a,b) in enumerate(T.old.folds(y,s)):
        if i>=6:break
        fit,V,sel,_=T.nested(x[a],y[a],s[a])
        j,t,_=sel['select_B']; k=T.KEY[j]
        picked.append(k)
        pr[b]=(T.M.score(fit[k],x[b])>=t)
    return ((pr[y==0]==0).mean()+pr[y==1].mean())/2,','.join(picked),''.join(map(str,pr)),''.join(map(str,y))
def main(r):
    d=pd.read_csv(r/'features.csv');x=d[T.M.NAMES].values;y=d.y.values;s=d.scene.values
    rng=np.random.default_rng(64); ys=[y]
    for j in range(99):
        z=y.copy()
        for g in 'AB': z[s==g]=rng.permutation(y[s==g])
        ys.append(z)
    v=Parallel(n_jobs=4,verbose=5,backend='loky')(delayed(one)(x,z,s) for z in ys)
    a=pd.DataFrame(v,columns=['ba','selected','predictions','labels'])
    t=pd.read_csv(r/'oof_predictions.csv').query("test=='main' and repeat==0 and model=='select_B'").sort_values('episode')
    assert ''.join(map(str,t.pred))==v[0][2]
    a.to_csv(r/'null.csv',index_label='iteration')
    T.dump(r/'permutation.json',dict(observed=v[0][0],p=float((a.ba>=a.ba[0]).mean()),p95=float(a.ba[1:].quantile(.95)),mean=float(a.ba[1:].mean()),refits=100,seed=64))
if __name__=='__main__':main(Path(sys.argv[1]))
