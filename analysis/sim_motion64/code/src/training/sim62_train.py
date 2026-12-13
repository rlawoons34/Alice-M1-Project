"""Run from GPT. Use --init once to register a new, independent plan."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,datetime,platform
import numpy as np,pandas as pd,sklearn,scipy
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, LeaveOneOut
from scipy.stats import rankdata
src=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(src/'features'),str(src/'models')]
from sim62_features import DEFS,IDS,TRACE,CHANNELS,extract
from sim62_models import specifications,train_scores,predict
EXP='exp62__18feat_grip-motion__ridge_vs_rbf_vs_proto__nested6x10'
CFG=Path('experiments')/(EXP+'.json')
NAMES=IDS+TRACE
SPEC=specifications(IDS,TRACE); KEYS=list(SPEC)
POOL=[k for k in KEYS if not k.startswith(('drop_','s_'))]
SIMPLE=['grip','contact','physics','couple']
def dump(path,obj,mode='w'):
    with path.open(mode,encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist())
def configuration():
    return dict(experiment=EXP,question='한 편의 Sim 배치 로그에서 물체가 크게 돌아가거나 기울지 않은 성공을 찾을 수 있는가?',
        dataset='../26_2_machinelearning_2nd_data/data',n=43,excluded=0,labels={'1':'success','0':'fail'},
        protocol=Path('docs/analysis/sim62/protocol.md').read_text(encoding='utf8'),
        features=[dict(zip(['id','name','window','formula','unit','prior_success','reason','limit'],d)) for d in DEFS],
        trace=dict(order=TRACE,channels=CHANNELS,unit='손 rad, 높이 mm, 기울기 deg, 명령 rad',definition='e−6…e+8, 채널 우선. 검중약 엄지 보조엄지 소지 state, 높이와 tilt_change 시계열, 네 손가락 평균 action'),
        source='작업 손은 state 검중약소 각각 P95−P5의 평균이 큰 쪽. arm sh_p sh_r sh_y el_p wr_y wr_p wr_r rad. I M R은 검중약 실측, F_IMR은 세 열. p와 R은 URDF 팔 FK 손 기저 m, 회전행렬. 왼쪽은 몸통 y축 반사. 시간은 timestamp 초.',
        events='네 손가락 평균 action ≥1 rad 표본을 간격 ≤6으로 연결, 8개 이상인 마지막 묶음 처음 g, 끝 다음 e. H=e−6…e−1, L=g+5…g+12, W=e−1…e+3. 구간 양 끝 포함. 회전각은 trace 공식, sd ddof=0. 9.31 또는 9.43 Hz 원표본 그대로.',
        specs=SPEC,pool=POOL,params={'scale':'train mean, population std floor 1e-6 then clip ±3, positive-only for one/two','ridge':'±1 class-balanced least squares λ=4, free intercept, sigmoid(2f)','kernel':'RBF exp(−d²/(2p)), λ=.5, balanced, sigmoid(2f)','one/two':'mean or average-link 2 centers of positives only, exp(−min d²/(2p))','local':'class mean exp(−2d²/p) ratio +1e−9 smoothing','vote':'equal weights, uncalibrated','p':'dimension','missing':'reject','augmentation':False},
        validation='seed=0 sklearn repeated stratified 6×10 by y and separately scene×y. stratified 5-fold inside (reduce to minority count when necessary); LOEO, A→B, B→A, A/B internal 4-fold ×10. test-time event ±1, deletion sensitivity. Episode only.',
        criteria='A/B/C require failure recall ≥.70/.80/.90, D precision ≥.80, maximize recall then failure recall then precision. D infeasible fallback maximize precision then recall. E mean of BA,F1,F2,min scene BA. Tie by candidate order. Thresholds from inner OOF adjacent midpoints plus endpoints. positive-only q20 uses inner success scores only. default .5 for fixed supervised comparators. No calibration.',
        scores='per-repeat OOF 43, report mean, median, sample std, min, max. TP success=1 TN failure=0. AUC ties average ranks, AP tied thresholds grouped, undefined precision set to 0. No probability claims.')
def ratio(a,b): return a/np.where(b==0,1,b)
def counts(P,y):
    tp=P[:,y==1].sum(1); fp=P[:,y==0].sum(1)
    return tp,fp,(y==0).sum()-fp,(y==1).sum()-tp
def rates(P,y):
    tp,fp,tn,fn=counts(P,y)
    r=ratio(tp,tp+fn); t=ratio(tn,tn+fp); p=ratio(tp,tp+fp)
    return r,t,p,ratio(2*tp,2*tp+fp+fn),ratio(5*tp,5*tp+fp+4*fn)
def evaluate(P,y,S):
    tp,fp,tn,fn=counts(P,y); r,t,p,f,g=rates(P,y)
    n=y.sum(); b=len(y)-n
    if n*b:
        auc=((rankdata(S,axis=1)*y).sum(1)-n*(n+1)/2)/(n*b)
        order=np.argsort(-S,axis=1); ys=y[order]
        prec=ys.cumsum(1)/np.arange(1,len(y)+1)
        sc=np.take_along_axis(S,order,1)
        for j in range(len(y)-2,-1,-1):
            prec[:,j]=np.where(sc[:,j]==sc[:,j+1],prec[:,j+1],prec[:,j])
        ap=(prec*ys).sum(1)/n
    else: auc=ap=np.full(len(S),np.nan)
    return dict(tp=tp,fn=fn,tn=tn,fp=fp,recall=r,specificity=t,precision=p,failure_precision=ratio(tn,tn+fn),f1=f,f2=g,
                ba=(r+t)/2,accuracy=(tp+tn)/len(y),auc=auc,ap=ap,mcc=ratio(tp*tn-fp*fn,np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))))
def select(scores,y,scene):
    # Each candidate's cut points are generated exclusively from inner OOF scores.
    v=np.sort(scores,axis=0)
    cuts=np.vstack([np.zeros(len(KEYS)),(v[1:]+v[:-1])/2,np.ones(len(KEYS))+1e-8]).T
    P=(scores.T[:,None,:]>=cuts[:,:,None]).reshape(-1,len(y))
    r,t,p,f,g=rates(P,y)
    by=[]
    for s in np.unique(scene):
        m=scene==s
        if len(np.unique(y[m]))==2:
            a,b,*_=rates(P[:,m],y[m]); by.append((a+b)/2)
    E=((r+t)/2+f+g+np.min(by,axis=0))/4
    objectives={'A':np.where(t>=.70,r*10000+t*100+p,-1),'B':np.where(t>=.80,r*10000+t*100+p,-1),
                'C':np.where(t>=.90,r*10000+t*100+p,-1),'D':np.where(p>=.80,r*10000+t*100+p,-2+p+.001*r),'E':E}
    out={}
    for j,k in enumerate(KEYS):
        if k in ['center','modes']:
            out[k+'_q20']=(j,np.quantile(scores[y==1,j],.20))
        else: out[k+'_fixed']=(j,.50)
    for role,obj in objectives.items():
        z=obj.reshape(cuts.shape)
        for j,k in enumerate(KEYS):
            if role=='E' or k in POOL: out[k+'_'+role]=(j,cuts[j,z[j].argmax()])
        for prefix,group in [('select',POOL),('single',[k for k in KEYS if k.startswith('s_')]),('simple',SIMPLE)]:
            idx=[KEYS.index(k) for k in group]; best=idx[z[idx].max(1).argmax()]
            out[prefix+'_'+role]=(best,cuts[best,z[best].argmax()])
    return out
def fitfold(X,y,scene,tr,te,variants):
    yt=y[tr]; V=np.zeros((len(tr),len(KEYS))); parts=[]
    cv=StratifiedKFold(min(5,int(np.bincount(yt).min())),shuffle=True,random_state=0)
    for a,b in cv.split(tr,yt):
        assert not set(tr[a])&set(tr[b]) and not set(tr)&set(te)
        V[b],_=train_scores(X[tr[a]],yt[a],X[tr[b]],SPEC,NAMES)
        parts.append(tr[b].tolist())
    policy=select(V,yt,scene[tr])
    scores,models=train_scores(X[tr],yt,X[te],SPEC,NAMES)
    result={'orig':scores}
    for k,Z in variants.items():
        d={}
        for name,m in models.items(): d[name]=predict(Z[te],m,d)
        result[k]=np.column_stack(list(d.values()))
    return result,policy,parts,models,V
def folds(y,scene):
    ix=np.arange(len(y)); strat=scene.astype(str)
    for tag,labels in [('main',y),('joint',np.char.add(strat,y.astype(str)))]:
        for j,(a,b) in enumerate(RepeatedStratifiedKFold(n_splits=6,n_repeats=10,random_state=0).split(ix,labels)):
            yield tag,j//6,j%6+1,a,b
    for j,(a,b) in enumerate(LeaveOneOut().split(ix)): yield 'loo',0,j+1,a,b
    for s in 'AB':
        v=ix[scene==s]
        yield s+'to'+('A' if s=='B' else 'B'),0,1,v,ix[scene!=s]
        for j,(a,b) in enumerate(RepeatedStratifiedKFold(n_splits=4,n_repeats=10,random_state=0).split(v,y[v])):
            yield 'within'+s,j//4,j%4+1,v[a],v[b]
def main(run,refresh=True):
    cfg=json.loads(CFG.read_text(encoding='utf8')); assert cfg==configuration()
    run.mkdir(parents=True,exist_ok=True)
    if refresh: extract(Path(cfg['dataset']).parent,run)
    base=pd.read_csv(run/'features.csv'); raw=pd.read_csv(run/'windows.csv')
    X=base[NAMES].to_numpy(); y=base.y.values; scene=base.scene.values; ep=base.episode.values
    shifts={f'shift{h:+d}':raw[raw['shift']==h][NAMES].values for h in (-1,1)}
    frames=[]; splitlog=[]; foldstats=[]
    for tag,rep,fold,tr,te in folds(y,scene):
        res,choices,parts,_,_=fitfold(X,y,scene,tr,te,shifts if tag=='main' else {})
        splitlog.append(dict(test=tag,repeat=rep,fold=fold,train=ep[tr],valid=ep[te],inner_valid=[ep[p] for p in parts]))
        key=np.array(list(choices)); jj=np.array([i for i,v in choices.values()]); cuts=np.array([v for i,v in choices.values()])
        for variant,values in res.items():
            mode=tag if variant=='orig' else variant
            S=values[:,jj].T; P=(S>=cuts[:,None]).astype(int); k=len(te)
            frames.append(pd.DataFrame(dict(test=mode,repeat=rep,fold=fold,model=np.repeat(key,k),
                fitted=np.repeat(np.array(KEYS)[jj],k),threshold=np.repeat(cuts,k),episode=np.tile(ep[te],len(key)),
                scene=np.tile(scene[te],len(key)),y=np.tile(y[te],len(key)),score=S.ravel(),pred=P.ravel())))
            if mode=='main':
                met=pd.DataFrame(evaluate(P,y[te],S)); met['model']=key; met['repeat']=rep; met['fold']=fold; foldstats.append(met)
    dump(run/'splits.json',splitlog)
    oof=pd.concat(frames,ignore_index=True); oof.to_csv(run/'oof_predictions.csv',index=False)
    pd.concat(foldstats).to_csv(run/'cv_metrics.csv',index=False)
    stats=[]
    for (tag,rep),frame in oof.groupby(['test','repeat']):
        for s in ['all','A','B'] if tag in ['main','joint','loo'] else ['all']:
            z=frame if s=='all' else frame[frame.scene==s]
            z=z.sort_values(['model','episode']); n=z.episode.nunique()
            assert not z.duplicated(['model','episode']).any()
            P=z.pred.values.reshape(-1,n); S=z.score.values.reshape(-1,n)
            met=pd.DataFrame(evaluate(P,z.y.values[:n],S))
            met.insert(0,'model',z.model.unique()); met.insert(0,'scene',s); met.insert(0,'repeat',rep); met.insert(0,'test',tag)
            stats.append(met)
    results=pd.concat(stats,ignore_index=True); results.to_csv(run/'oof_metrics.csv',index=False)
    summary=results.groupby(['test','scene','model']).agg({c:['mean','std','median','min','max'] for c in results.columns[4:]})
    summary.columns=['_'.join(c) for c in summary.columns]; summary.to_csv(run/'summary.csv')
    _,decisions,parts,models,V=fitfold(X,y,scene,np.arange(len(y)),np.array([],dtype=int),{})
    dump(run/'model.json',dict(features=NAMES,models=models,policies={k:[KEYS[j],v] for k,(j,v) in decisions.items()},inner_valid=[ep[p] for p in parts],config=cfg))
    pd.DataFrame(V,columns=KEYS,index=ep).to_csv(run/'refit_inner.csv',index_label='episode')
    dump(run/'batch_config.json',cfg)
    print(summary.loc['main','all'][['recall_mean','specificity_mean','precision_mean','ba_mean']].sort_values('ba_mean',ascending=False).head(15))
if __name__=='__main__':
    if sys.argv[1]=='--init': dump(CFG,configuration(),'x')
    else: main(Path(sys.argv[1]),'--reuse' not in sys.argv)
