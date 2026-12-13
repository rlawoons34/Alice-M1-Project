"""Post-selection descriptive comparisons. Never retune the original thresholds."""
from pathlib import Path
import numpy as np,pandas as pd,sys
from scipy.stats import rankdata
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
import sim64_train as T
r=Path(sys.argv[1]);old=r.parent/T.PRE[0]
def read(f):return pd.read_csv(r/(f+'.csv'),float_precision='round_trip')
def save(df,f,index=False):df.to_csv(r/(f+'.csv'),index=index,encoding='utf-8-sig')
m=read('oof_metrics');main=m.query("test=='main' and scene=='all'").copy()
sm=read('summary'); combos=sm.query("scene=='all'").pivot(index='model',columns='test',values='ba_mean')
main['min_scene']=m.query("test=='main' and scene!='all'").groupby(['model','repeat']).ba.min().reindex(pd.MultiIndex.from_frame(main[['model','repeat']])).values
main['composite']=main[['min_scene','ba','f1','f2']].mean(axis=1)
s=main.groupby('model').mean(numeric_only=True).drop(columns='repeat').join(combos.drop(columns='main'))
s['worst_transfer']=s[['AtoB','BtoA']].min(axis=1)
s['role']=s.index.str[-1];s['procedure']=s.index.str[:-2]
for c,(field,bar) in dict(A=('specificity',.7),B=('specificity',.8),C=('specificity',.9),D=('precision',.8)).items():
    s['meet_'+c]=main[field].ge(bar).groupby(main.model).sum()
    s['mean_'+c]=s[field]>=bar-1e-12
    s['all_'+c]=s['meet_'+c]==10
s['rank_BA_sd']=main.groupby('repeat').ba.rank(ascending=False).groupby(main.model).std()
s['ba_sd']=main.groupby('model').ba.std()
s['ba_train']=read('train_metrics').groupby('model').ba.mean()
s['ba_gap']=s.ba_train-s.ba
q=read('choices').query('split<60')
z=q.groupby(['model','key']).size().rename('n').reset_index().sort_values('n',ascending=False)
save(z,'choice_counts')
s['common_key']=z.drop_duplicates('model').set_index('model').key
s['common_n']=z.groupby('model').n.max()
s['threshold_sd']=q.groupby('model').threshold.std()
s['budget']=s.procedure.map(T.load(r/'batch_config.json')['budgets'])
s['rank_sd_same_role']=main.groupby(['repeat',main.model.str[-1]]).ba.rank(ascending=False).groupby(main.model).std()
save(s,'comparison',True)
target=[]
for role in 'ABCDEFG':
    a=s[s.role==role]
    if role in 'ABCD':
        for kind,u in [('mean',a[a['mean_'+role]]),('every_repeat',a[a['all_'+role]]),('other_roles_posthoc',s[s['mean_'+role]])]:
            if u.empty:
                target.append(dict(condition=role,standard=kind,status='no qualifying model'))
                continue
            key=u.sort_values(['recall','specificity','precision'],ascending=False).index[0]
            target.append(dict(condition=role,standard=kind,status='met',model=key,met_count=s.at[key,'meet_'+role]))
    else:
        order={'E':['composite','ba'],'F':['ba'],'G':['worst_transfer','min_scene']}[role]
        key=a.sort_values(order,ascending=False).index[0]
        target.append(dict(condition=role,standard='/'.join(order),model=key,status='rank'))
t=pd.DataFrame(target).join(s.drop(columns='role'),on='model');save(t,'conditions')
print(t[['condition','standard','model','recall','specificity','precision','ba','met_count']].round(4).to_string(index=False))
df=read('oof_predictions').query("test=='main'"); meta=read('features').set_index('episode')
v=pd.read_csv(old/'paired_oof.csv').query("model in ['M1','F_NEAR','FAIL_TWO','plus_W','four_prior_A','sync_prior_B']")
ix=['episode','y','scene','repeat','fold']
a=pd.concat([df[ix+['pred','model','score']],v])
assert a.groupby(['episode','repeat']).fold.nunique().max()==1
P=a.pivot(index=ix,columns='model',values='pred').sort_index()
assert len(P)==430 and not P.isna().any().any() and P.equal_B.equals(P.sync_prior_B)
votes=P.groupby('episode').sum().astype(int)
save(meta.join(votes),'episode_votes',True)
save(a[a.model.isin(v.model.unique())],'legacy_oof')
res=[]; probs=[]; errors=[]
for name in P:
    U=P[name].to_numpy().reshape(43,10)
    for j,l in enumerate(meta.itertuples()):
        mistakes=int((U[j]!=l.y).sum())
        if mistakes: errors.append([name,l.Index,l.scene,l.y,mistakes,','.join(map(str,np.flatnonzero(U[j]!=l.y)))])
    scores=a[a.model==name].sort_values(ix).score.values.reshape(43,10)
    z=T.metric(U.T,meta.y.values,scores.T)
    res.append(z.assign(model=name,repeat=range(10)))
save(pd.DataFrame(errors,columns=['model','episode','scene','y','errors','wrong_repeats']),'errors')
met=pd.concat(res,ignore_index=True)
save(met.groupby('model').mean().drop(columns='repeat'),'paired_metrics',True)
assert np.allclose(met.groupby('model').ba.mean()[s.index],s.ba)
B=s[s.role=='B'].index.tolist()
ranks=met[met.model.isin(B)].copy()
ranks['rank']=ranks.groupby('repeat').ba.rank(ascending=False)
save(ranks,'rank_B')
yy=meta.y.values
rng=np.random.default_rng(6401); N=20000
win=(P.values==P.index.get_level_values('y').values[:,None]).reshape(43,10,-1)
# For the class-balanced total, episode weights are fixed in each of the four strata.
w=.5/np.bincount(yy)[yy]
ids=np.arange(43)
sample=np.column_stack([rng.choice(j,(N,len(j))) for j in meta.groupby(['scene','y']).indices.values()])
sign=rng.choice([-1.,1.],(N,43))
paired=[]; delta=[]; byrep=[]
for ref in ['equal_B','M1','F_NEAR','FAIL_TWO','plus_W','tree_B','logit_B']:
    for method in B:
        if method==ref:continue
        first=win[:,:,P.columns.get_loc(method)].astype(int); second=win[:,:,P.columns.get_loc(ref)].astype(int)
        dif=first-second
        val=dif.mean(1)*w
        d=val.sum()
        boot=val[sample].sum(1)
        p=(1+np.sum(np.abs(sign@val)>=abs(d)-1.e-12))/(N+1)
        rep=w@dif
        vals=dict(model=method,reference=ref,delta=d,lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),p=p,
                  better=(rep>1e-10).sum(),worse=(rep< -1e-10).sum())
        for c in (0,1):
            vals['won_'+str(c)]=(dif[yy==c]>0).sum()/10
            vals['lost_'+str(c)]=(dif[yy==c]<0).sum()/10
        deletions=[]
        for k in ids:
            keep=ids!=k
            dd=sum(dif[(yy==h)&keep].mean() for h in [0,1])/2
            deletions.append(dd)
            delta.append([method,ref,meta.index[k],yy[k],(dif[k]>0).sum(),(dif[k]<0).sum(),val[k],dd])
        vals['delete_min']=min(deletions);vals['delete_max']=max(deletions)
        paired.append(vals)
        for j,v0 in enumerate(rep):byrep.append([method,ref,j,v0])
pair=pd.DataFrame(paired)
def holm(v):
    x=v.sort_values()
    return (x*np.arange(len(x),0,-1)).cummax().clip(upper=1).reindex(v.index)
pair['holm_by_ref']=pair.groupby('reference').p.transform(holm)
pair['holm_all']=holm(pair.p)
save(pair,'paired');save(pd.DataFrame(delta,columns='model reference episode y won lost contribution deletion_delta'.split()),'episode_deltas')
save(pd.DataFrame(byrep,columns='model reference repeat delta'.split()),'paired_repeats')
print(pair[pair.model=='saturate_B'].round(4).to_string(index=False))
# Uncertain decisions, strategy-exclusive majority votes, and movement/event context
C=meta.join(votes[B+['M1','F_NEAR','plus_W']]); H=votes[B].copy()
H.loc[yy==0]=10-H[yy==0]
families=dict(linear='equal logit sign svm anchor ridge lda',nonlinear='saturate rank blend maximum rbf kernel cross knn center cone',tree='tree oblique')
for name,cols in families.items():
    u=H[[x+'_B' for x in cols.split()]]
    C[name+'_best_correct']=u.max(axis=1)
    C[name+'_worst_correct']=u.min(axis=1)
C['all_wrong']=H.max(axis=1)==0;C['no_majority']=H.max(axis=1)<=5
C['wrong_all_procedures']=((votes[s.index].values!=10*yy[:,None]) & (votes[s.index].values==10*(1-yy[:,None]))).all(axis=1)
for name in families:
    C[name+'_only']=(C[name+'_best_correct']>5)&(C[[k+'_best_correct' for k in families if k!=name]].max(axis=1)<=5)
C['uncertain_B']=H.isin(range(3,8)).sum(1)
C['all_B_max_correct']=H.max(axis=1)
for name in ['saturate_B','rank_B','equal_B','logit_B','tree_B','svm_B']:
    f=df[df.model==name]; dist=(f.score-f.threshold).groupby(f.episode)
    C[name+'_margin']=dist.mean();C[name+'_sd']=dist.std()
save(C,'casebook',True);print(C[['M1','F_NEAR','equal_B','saturate_B','rank_B','all_B_max_correct']].to_string())
gr=read('grid_oof_B'); runs=[]
for (k,i),d in gr.groupby(['key','repeat']):
    row=T.metric(d.pred.values[None],d.y.values,d.score.values[None]).iloc[0].to_dict()
    runs.append(dict(key=k,repeat=i,**row))
save(pd.DataFrame(runs),'grid_metrics_B')
save(pd.DataFrame(runs).groupby('key').mean().drop(columns='repeat'),'grid_summary_B',True)
