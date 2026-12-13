"""Run from GPT. Use --register for first registration only. No other run is modified."""
from pathlib import Path
import sys,os,datetime,hashlib,shutil,json
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import numpy as np,pandas as pd
import sim62_train as old
import sim64_models as M
from sklearn.model_selection import StratifiedKFold
from scipy.special import logit
import joblib
EXP='exp64__3feat_tilt-lift-unwind__linear_vs_kernel_vs_tree__nested6x10'
CFG=Path('experiments')/(EXP+'.json')
PRE=['20261213_134951_378792','20261213_135804_346742']
RAW=Path('../26_2_machinelearning_2nd_data')
KEY=list(M.SPECS); G={g:np.array([KEY.index(c) for c in ks]) for g,ks in M.GROUP.items()}
load=lambda f:json.loads(Path(f).read_text(encoding='utf-8-sig'))
dump=old.dump
def config(r):
    a=r.parent/PRE[0]; cfg=load(a/'batch_config.json')
    spec=pd.read_csv(a/'feature_spec.csv').set_index('feature_id')
    defs=spec.loc[M.NAMES,'name source window_id samples_inclusive formula unit expected_success caveat'.split()].reset_index()
    return dict(experiment=EXP,question='세 운동량에서 방향 지식, 경계 유연성, 모델 선택이 Sim 성공 탐지에 미치는 영향',task='binary classification',dataset='../26_2_machinelearning_2nd_data/data',labels={'1':'success','0':'fail'},n=43,excluded=0,source=cfg['source'],events=cfg['events'],features=defs.to_dict('records'),
        preplan=Path('docs/analysis/sim64/protocol.md').read_text(encoding='utf8'),validation=cfg['validation'],split_source=PRE[1]+'/splits.json',criteria=cfg['criteria'].split('positive-only')[0]+' F default .5 (ties negative for tree), hyperparameter by inner BA. G min scene BA then pooled BA. select searches all settings jointly with threshold.',
        scores=cfg['scores']+' macro_f1 = mean(F1 of both labels). G uses scenes with both classes only.',
        augmentation=False,missing='reject',preprocess='train mean/population SD floored 1e-6, z clipped ±3, rank uses train raw mid-ECDF',specs=M.SPECS,groups=M.GROUP,budgets={k:len(v) for k,v in M.GROUP.items()},
        params=dict(equal='sigmoid(-2 mean z)',rank='sigmoid(-2 mean sqrt(12)*(midCDF-.5))',saturate='sigmoid(-2 mean tanh z)',blend='mix max fraction, remaining mean, sigmoid(-2risk)',maximum='blend=1',ridge=cfg['params']['ridge'],kernel=cfg['params']['kernel'],logit='balanced L2 lbfgs C max_iter=1000',svm='SVC linear C balanced random_state=0 sigmoid(margin)',sign='balanced L2 C beta<=0',anchor='mean balanced log loss + lambda*sum((w-1/3)^2), beta=-2w simplex, free b, SLSQP ftol=1e-10',lda='lsqr shrinkage priors=.5',cross='logit plus 3 pair products',rbf='SVC balanced (C,gamma) random_state=0 sigmoid(margin)',tree='CART Gini balanced random_state=0 (max_depth,min_samples_leaf), lift tilt unwind',oblique='CART same + 3 pair averages and triple average',knn='uniform incl ties k',cone='k smallest class-wise one-sided Euclidean distances, sigmoid(2*(failure-success))',center='sigmoid(distance to failure center - distance to success center)'),
        permutation='99 within-scene label permutations, 1st 6-fold repeat, full inner grid + thresholds + family selection B. seed64',
        command='python -B src/training/sim64_train.py <new-run>')
def prepare(r):
    from sim62_features import get_episode
    a,b=[r.parent/i for i in PRE]
    h=pd.read_csv(a/'raw_hash.csv'); assert len(h)==86
    for q in h.itertuples(): assert hashlib.sha256((RAW/q.path).read_bytes()).hexdigest()==q.sha256
    E=pd.read_csv(a/'events.csv')
    assert len(list((RAW/'data').glob('*/*.csv')))==len(list((RAW/'video').glob('*/*.mp4')))==43
    rows=[]; D=[]
    for f in sorted((RAW/'data').glob('*/*.csv'),key=lambda t:t.name):
        ep=int(f.stem.split('_')[-1]); label=int(f.parent.name=='success')
        ev=E[E.episode==ep].iloc[0]; assert ev.csv==f.relative_to(RAW).as_posix() and ev.y==label
        for shift in (0,-1,1):
            vals,meta=get_episode(f,shift); cols={k:vals[k] for k in M.NAMES}
            assert meta['grip']==ev.grip and meta['event']==ev.event+shift and meta['hand']==ev.hand
            rows.append(dict(episode=ep,scene=ev.scene,y=label,shift=shift,**cols))
    W=pd.DataFrame(rows); F=W[W['shift']==0].drop(columns='shift').reset_index(drop=True)
    assert F.episode.nunique()==43 and F.groupby(['scene','y']).size().tolist()==[9,9,17,8]
    for p in [a,b]:
        ref=pd.read_csv(p/'features.csv')[F.columns]
        pd.testing.assert_frame_equal(F,ref,atol=1e-12,rtol=0)
        D.append(float(abs(F[M.NAMES]-ref[M.NAMES]).max().max()))
    ref.to_csv(r/'features.csv',index=False); W.to_csv(r/'windows.csv',index=False)
    shutil.copyfile(a/'events.csv',r/'events.csv');shutil.copyfile(a/'raw_hash.csv',r/'raw_hash.csv')
    dump(r/'source_check.json',dict(max_delta=D,labels=[17,26],frames=int(E.n.sum()),files=len(h),hand=E.hand.value_counts().to_dict()))
    print('raw',D,flush=True)
def inner(y):
    return list(StratifiedKFold(min(5,int(np.bincount(y).min())),shuffle=True,random_state=0).split(y,y))
def choose(V,y,s):
    v=np.sort(V,axis=0); L=len(KEY)
    cuts=np.vstack([np.zeros(L),(v[1:]+v[:-1])/2,np.ones(L)+1e-8]).T
    f=np.array([np.nextafter(.5,1.) if M.SPECS[k][0] in ('tree','oblique') else .5 for k in KEY])
    cuts=np.c_[cuts,f]
    P=(V.T[:,None,:]>=cuts[:,:,None]).reshape(-1,len(y))
    r,t,p,h,j=old.rates(P,y); ba=(r+t)/2
    by=[]
    for sc in np.unique(s):
        mask=s==sc
        if len(np.unique(y[mask]))==2:
            u,w,*_=old.rates(P[:,mask],y[mask]); by.append((u+w)/2)
    worst=np.min(by,axis=0) if by else ba
    v=r*1e4+t*100+p
    obj={c:np.where(t>=a,v,-1.) for c,a in zip('ABC',[.7,.8,.9])}
    obj.update(D=np.where(p>=.8,v,-2+p+.001*r),E=(ba+h+j+worst)/4,F=ba,G=worst+ba*1e-6)
    selection={}; audit=[]
    for role,o in obj.items():
        z=o.reshape(cuts.shape)
        idx=np.full(L,cuts.shape[1]-1) if role=='F' else z[:,:-1].argmax(1)
        val=z[np.arange(L),idx]; opt=cuts[np.arange(L),idx]
        audit.extend(zip(KEY,[role]*L,opt,val))
        for g,indices in G.items():
            k=indices[val[indices].argmax()]
            selection[g+'_'+role]=(k,opt[k],val[k])
    return selection,audit
def nested(x,y,s):
    V=np.zeros((len(y),len(KEY))); splits=inner(y)
    for i,j in splits: V[j]=M.predictall(M.fitall(x[i],y[i]),x[j])
    sel,audit=choose(V,y,s)
    return M.fitall(x,y),V,sel,audit
def metric(P,y,S):
    d=old.evaluate(P,y,S)
    d['macro_f1']=(d['f1']+old.ratio(2*d['tn'],2*d['tn']+d['fp']+d['fn']))/2
    return pd.DataFrame(d)
def summarize(r,df):
    stats=[]
    for (test,rep),d in df.groupby(['test','repeat']):
        for sc in (['all','A','B'] if test in ['main','joint','loo'] else ['all']):
            q=(d if sc=='all' else d[d.scene==sc]).sort_values(['model','episode'])
            n=q.episode.nunique()
            assert not q.duplicated(['model','episode']).any() and q.groupby('model').size().eq(n).all()
            z=metric(q.pred.values.reshape(-1,n),q.y.values[:n],q.score.values.reshape(-1,n))
            stats.append(z.assign(test=test,repeat=rep,scene=sc,model=q.model.unique()))
    d=pd.concat(stats,ignore_index=True); cols=list(d)[:-4]
    d[['test','repeat','scene','model']+cols].to_csv(r/'oof_metrics.csv',index=False)
    s=d.groupby(['test','scene','model'])[cols].agg(['mean','std','median','min','max'])
    s.columns=['_'.join(i) for i in s.columns];s.to_csv(r/'summary.csv')
    print(s.loc['main','all'].filter(regex='^ba_mean').sort_values('ba_mean',ascending=False).head(6))
def run(r):
    r.mkdir(parents=True,exist_ok=True)
    assert not (r/'oof_predictions.csv').exists(), 'Use a new run ID.'
    assert load(CFG)==json.loads(json.dumps(config(r)))
    prepare(r); shutil.copyfile(CFG,r/'batch_config.json')
    F=pd.read_csv(r/'features.csv'); W=pd.read_csv(r/'windows.csv')
    x=F[M.NAMES].to_numpy(); y=F.y.to_numpy();s=F.scene.to_numpy(); e=F.episode.to_numpy()
    shifts={f'shift{h:+d}':W[W['shift']==h][M.NAMES].to_numpy() for h in (-1,1)}
    splits=[]; frames=[]; audit=[]; choices=[]; fm=[]; param=[]; gaps=[]; cache=[]; vlist=[]
    for j,(tag,rep,fold,tr,te) in enumerate(old.folds(y,s)):
        iv=[e[tr[b]].tolist() for a,b in inner(y[tr])]
        assert not set(te)&set(tr) and sorted(sum(iv,[]))==sorted(e[tr])
        splits.append(dict(test=tag,repeat=rep,fold=fold,train=e[tr].tolist(),valid=e[te].tolist(),inner_valid=iv))
        if j%25==0:print(datetime.datetime.now(),j,tag,flush=True)
        fit,V,sel,au=nested(x[tr],y[tr],s[tr]); vlist.append(V)
        audit.extend([(j,*a) for a in au])
        names=list(sel); idx,t,obj=map(np.asarray,zip(*sel.values())); keys=np.array(KEY)[idx]
        choices.extend(zip([j]*len(names),names,keys,t,obj))
        data={'orig':x}
        if tag=='main':
            cache.append((fit,sel));data.update(shifts)
            S=M.predictall(fit,x[tr])[:,idx].T
            gaps.append(metric((S>=t[:,None]).astype(int),y[tr],S).assign(repeat=rep,fold=fold,model=names))
            fixed=M.predictall(fit,x[te]).T
            c=np.array([z[2] for z in au if z[1]=='B'])
            param.append(pd.DataFrame(dict(episode=np.tile(e[te],len(KEY)),repeat=rep,fold=fold,key=np.repeat(KEY,len(te)),y=np.tile(y[te],len(KEY)),score=fixed.ravel(),threshold=np.repeat(c,len(te)),pred=(fixed>=c[:,None]).astype(int).ravel())))
        for k,X in data.items():
            S=M.predictall(fit,X[te])[:,idx].T; P=(S>=t[:,None]).astype(int)
            mode=tag if k=='orig' else k
            n=len(te)
            frames.append(pd.DataFrame(dict(test=mode,repeat=rep,fold=fold,model=np.repeat(names,n),fitted=np.repeat(keys,n),threshold=np.repeat(t,n),episode=np.tile(e[te],len(names)),scene=np.tile(s[te],len(names)),y=np.tile(y[te],len(names)),score=S.ravel(),pred=P.ravel())))
            if mode=='main':fm.append(metric(P,y[te],S).assign(repeat=rep,fold=fold,model=names))
    assert splits==load(r.parent/PRE[1]/'splits.json')==load(r.parent/PRE[0]/'splits.json')
    dump(r/'splits.json',splits); np.savez_compressed(r/'inner_scores.npz',*vlist)
    pd.DataFrame(audit,columns=['split','key','role','threshold','objective']).to_csv(r/'search.csv',index=False)
    pd.DataFrame(choices,columns=['split','model','key','threshold','objective']).to_csv(r/'choices.csv',index=False)
    for file,lst in [('cv_metrics',fm),('train_metrics',gaps),('grid_oof_B',param)]:pd.concat(lst,ignore_index=True).to_csv(r/(file+'.csv'),index=False)
    df=pd.concat(frames,ignore_index=True);df.to_csv(r/'oof_predictions.csv',index=False);summarize(r,df)
    fit,V,sel,au=nested(x,y,s)
    pol={k:[KEY[i],float(t)] for k,(i,t,o) in sel.items()}
    md=dict(features=M.NAMES,policies=pol,inner_valid=[e[b].tolist() for a,b in inner(y)],keys=KEY)
    dump(r/'model.json',md); joblib.dump(dict(**md,models=fit),r/'model.joblib',compress=3)
    joblib.dump(cache,r/'outer.joblib',compress=3)
    pd.DataFrame(V,index=e,columns=KEY).to_csv(r/'refit_inner.csv',index_label='episode')
if __name__=='__main__':
    r=Path(sys.argv[1])
    if '--register' in sys.argv:dump(CFG,config(r),'x')
    else:run(r)
