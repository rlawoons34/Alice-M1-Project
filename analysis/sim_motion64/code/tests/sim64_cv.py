"""Independent CV audit. From GPT run python -B tests/sim64_cv.py <exp64-run>.

Uses the fitted estimator API, never the training script, its evaluator or selector.
Only open trusted local joblib bundles. No CV result is rewritten.
"""
from pathlib import Path
import json, os, sys
if not __debug__:
    raise RuntimeError('Assertions required. Do not set PYTHONOPTIMIZE or -O.')
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import sim62_verify as prior
from sim62_verify import close, csv, load, digest
import sim64_models as models
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

EXP62='20261213_134951_378792'
EXP63='20261213_135804_346742'
KEYS=list(models.SPECS)
ROLES='ABCDEFG'
NAMES=['tilt_change','lift_turn','unwind']
COLS=[g+'_'+r for r in ROLES for g in models.GROUP]
STAT=prior.METRICS[:-3]+['macro_f1']+prior.METRICS[-3:]
raw_metric=prior.independent_metrics

def metric(y,p,s):
    v=raw_metric(y,p,s)
    tp,fn,tn,fp=v[:4]
    return v[:-3]+[(v[8]+2*tn/(2*tn+fp+fn))/2]+v[-3:]

def method_match(run,oof,report):
    old=csv(run.parent/EXP63/'oof_predictions.csv')
    mapping={'sync_prior':'equal','sync_ridge':'ridge','sync_kernel':'kernel'}
    paired={k+'_'+('fixed' if r=='F' else r):v+'_'+r for k,v in mapping.items() for r in 'ABCDEF'}
    a=old[old.model.isin(paired)].copy()
    a['model']=a.model.map(paired)
    a['fitted']=a.fitted.map(mapping)+'0'
    b=oof[oof.model.isin(paired.values())]
    index=['model','test','repeat','fold','episode','scene','y','fitted']
    a,b=[x.set_index(index,verify_integrity=True).sort_index() for x in (a,b)]
    assert a.index.equals(b.index) and len(a)==18*2236
    deltas=(a-b).abs()
    mx=deltas.max()
    print('exp63 vs exp64', mx.to_dict(),flush=True)
    close(a[['score','threshold']],b[['score','threshold']])
    assert mx.pred==0
    report['exp63']=dict(mapping=paired,rows=len(a),main_rows=int((a.index.get_level_values('test')=='main').sum()),
                         tests=sorted(set(a.index.get_level_values('test'))),max_error=mx.to_dict(),
                         by_method=deltas.groupby(level='model').max().to_dict(orient='index'))
    s=csv(run/'summary.csv')
    s=s[(s.test=='main')&(s.scene=='all')].set_index('model')
    names='recall specificity precision ba'.split()
    published={'logit1_B':[.559,.850,.713,.704],'tree1_B':[.335,.819,.568,.577]}
    now={k:s.loc[k,[c+'_mean' for c in names]].to_numpy(float).tolist() for k in published}
    for k,values in now.items():
        close(values,published[k],.0005)
    report['exploratory_baselines']=dict(test='main',order=names,previous_rounded=published,observed=now)

def choices(V,y,scene):
    """Independent integer counts for each (threshold, estimator) pair."""
    a=np.sort(V,axis=0)
    cuts=np.vstack([np.zeros(len(KEYS)),(a[:-1]+a[1:])*.5,np.full(len(KEYS),1.00000001),
                       [np.nextafter(.5,1.) if models.SPECS[k][0] in {'tree','oblique'} else .5 for k in KEYS]])
    votes=V[:,None,:]>=cuts
    pos=y==1
    tp=votes[pos].sum(0)
    fp=votes[~pos].sum(0)
    tr=tp/pos.sum()
    fr=((~pos).sum()-fp)/(~pos).sum()
    pp=tp/np.maximum(1,tp+fp)
    f1=2*tp/(tp+fp+pos.sum())
    f2=5*tp/(tp+fp+4*pos.sum())
    ba=(tr+fr)/2
    region=[]
    for c in sorted(set(scene)):
        ip=(scene==c)&pos
        iq=(scene==c)&~pos
        if ip.any() and iq.any():
            region.append((votes[ip].mean(0)+(~votes[iq]).mean(0))*.5)
    worst=np.minimum.reduce(region) if region else ba
    tab={}
    chosen={}
    score=tr*10000+fr*100+pp
    for r in ROLES:
        if r in 'ABC':
            # Exact inclusion of points on a recall bound.
            valid=((~pos).sum()-fp)*10>=dict(A=7,B=8,C=9)[r]*(~pos).sum()
            obj=np.where(valid,score,-1.)
        elif r=='D':
            obj=np.where((tp>=4*fp)&(tp>0),score,pp-2+.001*tr)
        elif r=='E':
            obj=(ba+f1+f2+worst)/4
        elif r=='F':
            obj=ba
        elif r=='G':
            obj=worst+ba/1e6
        for j,k in enumerate(KEYS):
            i=len(cuts)-1 if r=='F' else int(np.argmax(obj[:-1,j]))
            tab[k,r]=(cuts[i,j],obj[i,j])
        for g,subset in models.GROUP.items():
            key=max(subset,key=lambda k:tab[k,r][1])
            chosen[g+'_'+r]=(key,*tab[key,r])
    assert list(chosen)==COLS
    return tab,chosen

def refit(x,y):
    assert x.shape==(len(y),3) and np.isfinite(x).all()
    fit=models.fitall(x,y)
    assert list(fit)==KEYS
    mu=x.mean(axis=0)
    sd=np.maximum(x.std(axis=0),1e-6)
    close(np.asarray([m['mu'] for m in fit.values()]),np.tile(mu,(len(KEYS),1)))
    close(np.asarray([m['sd'] for m in fit.values()]),np.tile(sd,(len(KEYS),1)))
    Z=np.clip((x-mu)/sd,-3,3)
    close(fit['rank0']['order'],np.sort(x,axis=0))
    close(fit['center0']['c'],[Z[y==a].mean(0) for a in [0,1]])
    for k,m in fit.items():
        if 'z' in m: close(m['z'],Z)
        if 'y' in m: assert np.array_equal(m['y'],y)
        if m['g'] in ('sign','anchor'):
            assert max(m['coef'])<1e-8
            if m['g']=='anchor': close(m['coef'].sum(),-2,1e-8)
    return fit

def inner(x,y,ids,folds):
    n=min(5,np.bincount(y).min())
    assert n==len(folds) and sorted(sum(folds,[]))==sorted(ids)
    z=np.full((len(y),len(KEYS)),np.nan)
    for j,(i,v) in enumerate(StratifiedKFold(n,shuffle=True,random_state=0).split(x,y)):
        assert ids[v].tolist()==folds[j] and set(ids[i]).isdisjoint(ids[v])
        z[v]=models.predictall(refit(x[i],y[i]),x[v])
    assert np.isfinite(z).all()
    return z

def lookup(frame,columns):
    return {k:v for k,v in frame.groupby(columns,sort=False)}

def check_scores(fit,x,scores):
    """Check actual saved parameters against estimator-native outputs."""
    for j,(k,m) in enumerate(fit.items()):
        z=np.clip((x-m['mu'])/m['sd'],-3,3)
        g=m['g']
        if g in models.LINEAR:
            close(expit(np.sum(z*m['coef'],axis=1)+m['b']),scores[:,j])
        if g=='rank':
            diff=x[:,None,:]-m['order'][None,:,:]
            mid=((diff>1e-12).sum(1)+.5*(abs(diff)<=1e-12).sum(1))/diff.shape[1]
            close(expit(-2*np.sqrt(12)*(mid-.5).mean(1)),scores[:,j])
        if 'clf' in m:
            part=models.design(z,g)
            expected=(expit(m['clf'].decision_function(part)) if g in ['svm','rbf']
                      else m['clf'].predict_proba(part)[:,1])
            close(expected,scores[:,j],2e-9)

def audit(run):
    report={'verified':False,'command':'python -B tests/sim64_cv.py '+run.as_posix(),
            'scope':'Independent split, scorer, selector and aggregation audit using the production estimator API. Observed data only. Historical feature and method choices are not nested.'}
    cfg=load(run/'batch_config.json')
    assert cfg['augmentation'] is False and list(cfg['specs'])==KEYS and cfg['groups']==models.GROUP
    assert cfg['specs']==json.loads(json.dumps(models.SPECS))
    assert [row['feature_id'] for row in cfg['features']]==models.NAMES==NAMES
    base=pd.read_csv(run/'features.csv').set_index('episode',verify_integrity=True)
    ids=base.index.to_numpy()
    x=base[NAMES].to_numpy()
    y=base.y.to_numpy()
    s=base.scene.to_numpy()
    assert len(y)==43 and np.bincount(y).tolist()==[26,17] and np.isfinite(x).all()
    windows=pd.read_csv(run/'windows.csv')
    shifts={}
    for u in [-1,0,1]:
        z=windows.loc[windows['shift']==u].set_index('episode')
        assert z.index.equals(base.index) and z[['y','scene']].equals(base[['y','scene']])
        if u: shifts[f'shift{u:+}']=z[NAMES].to_numpy()
        else: close(z[NAMES].to_numpy(),x)
    oof=csv(run/'oof_predictions.csv')
    assert not oof.duplicated(['test','repeat','model','episode']).any()
    assert np.array_equal(oof.y,oof.episode.map(base.y)) and np.array_equal(oof.scene,oof.episode.map(base.scene))
    assert ((oof.score>=oof.threshold)==oof.pred).all()
    assert len(oof)==len(COLS)*2236 and set(oof.model)==set(COLS)
    method_match(run,oof,report)
    splits=load(run/'splits.json')
    assert splits==load(run.parent/EXP63/'splits.json')==load(run.parent/EXP62/'splits.json')
    independent=dict(prior.regenerate_splits(base))
    assert len(splits)==len(independent)==245
    by_test=lookup(oof,['test','repeat','fold'])
    search=csv(run/'search.csv')
    decisions=csv(run/'choices.csv')
    assert len(search)==245*len(KEYS)*7 and len(decisions)==245*len(COLS)
    search=search.set_index(['split','key','role'],verify_integrity=True).sort_index()
    decisions=decisions.set_index(['split','model'],verify_integrity=True).sort_index()
    grid=lookup(csv(run/'grid_oof_B.csv'),['repeat','fold'])
    train=lookup(csv(run/'train_metrics.csv'),['repeat','fold'])
    scores=np.load(run/'inner_scores.npz',allow_pickle=False)
    cache=iter(joblib.load(run/'outer.joblib'))
    assert len(grid)==len(train)==60 and len(scores.files)==245
    ni=nv=checked=saved=nc=ng=0
    tally={}; delta={'inner_scores':0.,'outer_scores':0.,'saved_outer':0.,'threshold':0.}
    def compare(a,b,key):
        close(a,b)
        delta[key]=max(delta[key],float(np.max(abs(np.array(a)-np.array(b)))))
    for j,part in enumerate(splits):
        tag,rep,fold=[part[h] for h in ['test','repeat','fold']]
        tr,te=independent.pop((tag,rep,fold))
        assert (tr,te)==(part['train'],part['valid']) and set(tr).isdisjoint(te)
        it,iv=map(base.index.get_indexer,(tr,te))
        I=inner(x[it],y[it],ids[it],part['inner_valid'])
        compare(I,scores['arr_'+str(j)],'inner_scores')
        ni+=len(part['inner_valid']);nv+=I.size
        tab,chosen=choices(I,y[it],s[it])
        a=search.loc[j]
        close(a[['threshold','objective']].to_numpy(),[tab[index] for index in a.index])
        b=decisions.loc[j].loc[COLS]
        keys,threshold,obj=zip(*chosen.values())
        assert b.key.tolist()==list(keys)
        compare(b.threshold,threshold,'threshold')
        close(b.objective,obj)
        idx=[KEYS.index(k) for k in keys]
        cut=np.asarray(threshold)[:,None]
        fit=refit(x[it],y[it])
        views={tag:x}
        if tag=='main':
            views.update(shifts)
            model,policy=next(cache)
            assert set(policy)==set(chosen)
            close([policy[c] for c in COLS],np.column_stack([idx,threshold,obj]))
            S=models.predictall(fit,x[it])[:,idx].T
            P=(S>=cut).astype(int)
            M=train.pop((rep,fold)).set_index('model',verify_integrity=True)
            assert len(M)==len(COLS)
            close(M.loc[COLS,STAT].to_numpy(),[metric(y[it],p,q) for p,q in zip(P,S)])
            G=grid.pop((rep,fold))
            assert G.episode.tolist()==te*len(KEYS) and G.key.tolist()==list(np.repeat(KEYS,len(te)))
            assert np.array_equal(G.y,np.tile(y[iv],len(KEYS)))
            close(G.score,models.predictall(fit,x[iv]).T.ravel())
            close(G.threshold,np.repeat([tab[k,'B'][0] for k in KEYS],len(te)))
            assert ((G.score>=G.threshold)==G.pred).all()
            ng+=len(G)
        for key,d in views.items():
            held=d[iv]; S=models.predictall(fit,held)
            if tag=='main':
                old=models.predictall(model,held)
                compare(old,S,'saved_outer')
                check_scores(model,held,old)
                saved+=S.size
            rows=by_test.pop((key,rep,fold))
            assert rows.episode.tolist()==te*len(COLS)
            assert rows.model.tolist()==list(np.repeat(COLS,len(te)))
            assert rows.fitted.tolist()==list(np.repeat(keys,len(te)))
            compare(rows.threshold,np.repeat(threshold,len(te)),'threshold')
            compare(rows.score,S[:,idx].T.ravel(),'outer_scores')
            assert np.array_equal(rows.pred,(S[:,idx].T>=cut).ravel())
            checked+=len(rows);nc+=len(rows) if tag=='main' else 0
            tally[key]=tally.get(key,0)+len(rows)
        if j%25==0: print('Replayed',j+1,tag,flush=True)
    assert not independent and not by_test and not grid and not train and checked==len(oof)
    assert next(cache,None) is None
    report['nested']=dict(outer_splits=len(splits),inner_splits=ni,features=NAMES,settings=len(KEYS),
        procedures=len(models.GROUP),roles=ROLES,inner_scores=nv,optimal_per_setting=len(search),
        selected=len(decisions),oof=checked,by_test=tally,saved_estimator_scores=saved,
        saved_policy_predictions=nc,grid_predictions=ng,max_absolute_error=delta,
        leak_checks=['disjoint episode IDs, outer and inner strata regenerated with seed 0',
         'train-only means, SD, ranks, class centers, distances and clip, no metadata in X',
         'train-only refits for every candidate in every inner and outer split',
         'all threshold and group choices regenerated before looking at validation predictions',
         'scene used for stratification, E/G inner policy and reporting only'])
    # All-data bundle is verified separately from validation predictions.
    recorded=load(run/'model.json')
    bundle=models.load_bundle(run)
    assert recorded=={k:v for k,v in bundle.items() if k!='models'}
    assert recorded['features']==NAMES and recorded['keys']==KEYS
    full=inner(x,y,ids,recorded['inner_valid'])
    rows=csv(run/'refit_inner.csv').set_index('episode',verify_integrity=True)
    assert rows.index.equals(base.index) and list(rows)==KEYS
    close(rows.values,full)
    _,chosen=choices(full,y,s)
    prior.check_choices({k:v[:2] for k,v in chosen.items()},recorded['policies'])
    f=refit(x,y)
    z=models.predictall(bundle['models'],x)
    check_scores(bundle['models'],x,z)
    close(z,models.predictall(f,x))
    rank=models.score(bundle['models']['rank0'],x)
    for v in [np.nextafter(x,-np.inf),np.nextafter(x,np.inf),csv(run/'features.csv')[NAMES].values]:
        close(rank,models.score(bundle['models']['rank0'],v),0.)
    report['rank_ties']=dict(atol=1e-12,observed_min_gap=np.diff(np.sort(x,axis=0),axis=0).min(axis=0).tolist(),
        rank_score_changed_for_nextafter_or_round_trip=0)
    report['refit']=dict(scores=int(z.size),inner_splits=len(recorded['inner_valid']),policies=len(chosen))
    prior.METRICS=STAT
    prior.independent_metrics=metric
    prior.metrics(run,oof,report)
    report['metrics']['training_groups']=len(COLS)*60
    report['hashes']={f:digest(run/f) for f in ['features.csv','windows.csv','splits.json','batch_config.json',
        'oof_predictions.csv','choices.csv','search.csv','summary.csv','inner_scores.npz','outer.joblib','model.joblib']}
    report['verified']=True
    (run/'cv_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('PASS',report['nested'],report['metrics'],flush=True)

if __name__=='__main__':
    audit(Path(sys.argv[1]))
