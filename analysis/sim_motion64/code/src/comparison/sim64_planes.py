"""Post-fit geometry. All-data coordinates used only for visual alignment and sensitivity."""
from pathlib import Path
import sys,joblib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
import sim64_train as T
import sim64_models as M
import numpy as np,pandas as pd
from scipy.special import logit,expit
r=Path(sys.argv[1])
d=pd.read_csv(r/'features.csv');x=d[M.NAMES].values; y=d.y.values;e=d.episode.values;sc=d.scene.values
sd=x.std(0);mu=x.mean(0); Z=(x-mu)/sd
def norm(a):return np.linalg.norm(a)
def angle(a,b):
    return np.degrees(np.arccos(np.clip(a@b/(norm(a)*norm(b)),-1.,1.))) if norm(a)*norm(b)>1.e-12 else np.nan
def plane(m,t):
    w=m['coef']; u=w/m['sd']; v=u*sd; b=m['b']-u@m['mu']
    loc=(b+u@mu-logit(t))/norm(v) if 0<t<1 and norm(v)>1.e-10 else np.nan
    np.testing.assert_allclose((x-m['mu'])/m['sd']@w+m['b'],Z@v+b+u@mu,rtol=0,atol=2.e-12)
    return w,u,v,b,loc
def fields(prefix,w):
    return {prefix+'_'+k:v for k,v in zip(M.NAMES,w)}
def keys(sel):
    return {name:(T.KEY[i],t) for name,(i,t,o) in sel.items()}
def save(a,name): pd.DataFrame(a).to_csv(r/(name+'.csv'),index=False)
sp=T.load(r/'splits.json')
bundle=M.load_bundle(r)
cache=joblib.load(r/'outer.joblib')
rows=[]; distances=[]; train_grid=[]; sv=[]; coord=[]; impact=[];votes=[];roots=[]
search=pd.read_csv(r/'search.csv',float_precision='round_trip').query("split<60 and role=='B'").set_index(['split','key'])
for j,(ms,sel) in enumerate(cache):
    train=np.array(sp[j]['train']);test=sp[j]['valid']
    for k,m in ms.items():
        if m['g'] in ('svm','rbf'):
            for id0,dual in zip(train[m['clf'].support_],m['clf'].dual_coef_[0]):
                sv.append([j,k,id0,dual])
        if m['g'] in ('tree','oblique'):
            tree=m['clf'].tree_
            roots.append([j,k,tree.feature[0],tree.threshold[0],tree.n_leaves,tree.max_depth])
        if m['g'] not in M.LINEAR:continue
        t=search.at[(j,k),'threshold'];w,u,v,b,h=plane(m,t)
        train_grid.append(dict(split=j,key=k,threshold=t,**fields('w',w),**fields('common',v),location=h,angle_equal=angle(v,-np.ones(3))))
    for policy,(k,t) in keys(sel).items():
        m=ms[k];info=dict(model=policy,repeat=j//6,fold=j%6+1,key=k,threshold=t)
        S=M.score(m,x)
        if policy.endswith('_B'):votes.append((policy,j,(S>=t).astype(int)))
        if m['g'] not in M.LINEAR:continue
        w,u,v,b,h=plane(m,t);n=v/norm(v) if norm(v)>1e-12 else v*np.nan
        rf,cut=bundle['policies'][policy]; mm=bundle['models'][rf]
        theta=angle(v,plane(mm,cut)[2]) if mm['g'] in M.LINEAR else np.nan
        rows.append(dict(**info,**fields('mu',m['mu']),**fields('sd',m['sd']),**fields('w',w),**fields('raw',u),
                         **fields('normal',n),**fields('sign',np.sign(w)),**fields('share',abs(w)/max(abs(w).sum(),1e-12)),
                         b=m['b'],b_raw=b,b_common=b+u@mu,aligned=np.all(w<=1.e-8),angle_refit=theta,
                         angle_equal=angle(v,-np.ones(3)),location=h))
        z=M.zscore(m,x)
        np.testing.assert_allclose(S,expit(z@w+m['b']),rtol=0,atol=2.e-14)
        if policy.endswith('_B'):
            clipped=(abs((x-m['mu'])/m['sd'])>3).any(1)
            for i in range(len(x)):
                distances.append(dict(**info,episode=e[i],is_oof=e[i] in test,clipped=clipped[i],
                    extended_distance=Z[i]@n+h,margin=S[i]-t,score=S[i],pred=int(S[i]>=t)))
save(rows,'coefficients');save(train_grid,'grid_coefficients');save(distances,'distances')
save(pd.DataFrame(sv,columns='split key episode dual'.split()),'support')
save(pd.DataFrame(roots,columns='split key root cut leaves depth'.split()),'trees')
rows=pd.DataFrame(rows)
stat=rows.groupby('model')[['w_'+k for k in M.NAMES]+['aligned','angle_refit','angle_equal','location','threshold']].agg(['mean','std','min','max'])
stat.columns=['_'.join(v) for v in stat.columns];stat.to_csv(r/'coefficient_summary.csv')
rows.groupby(['model','repeat']).mean(numeric_only=True).to_csv(r/'coefficient_repeats.csv')
bb=sorted(set(m for m,_,_ in votes))
for name in bb:
    P=np.vstack([q for k,_,q in votes if k==name]).mean(0)
    coord.append(dict(model=name,split_disagree=(2*P*(1-P)*60/59).mean(),flipping=(P*(1-P)>0).sum()))
save(coord,'boundary_consistency')
# Delete each episode. Refit inner CV, hyperparameters, threshold and outer estimator.
for i in range(len(e)):
    keep=np.arange(len(e))!=i
    fit,_,sel,_=T.nested(x[keep],y[keep],sc[keep])
    for policy in bb:
        k,t=keys(sel)[policy]; k0,t0=bundle['policies'][policy]; m=fit[k]; m0=bundle['models'][k0]
        q=M.score(m,x);q0=M.score(m0,x)
        diff=(q>=t)!=(q0>=t0)
        row=dict(episode=e[i],model=policy,key=k,original=k0,dt=t-t0,flips=int(diff[keep].sum()),
                 leftout_correct=int((q[i]>=t)==y[i]),shift=float(abs(q-q0)[keep].mean()))
        if m['g'] in M.LINEAR and m0['g'] in M.LINEAR:
            w,u,v,b,h=plane(m,t);w0,u0,v0,b0,h0=plane(m0,t0)
            row.update(**fields('delta',w-w0),angle=angle(v,v0),move=h-h0)
        impact.append(row)
save(impact,'influence')
t=pd.DataFrame(coord).set_index('model').join(stat).join(pd.DataFrame(impact).groupby('model').agg(max_angle=('angle','max'),max_flips=('flips','max')))
print(t[['aligned_mean','angle_refit_mean','location_std','split_disagree','max_angle','max_flips']].round(4).sort_values('split_disagree').to_string())
