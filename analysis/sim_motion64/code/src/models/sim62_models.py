"""Transparent NumPy models. Store only fitted constants and training prototypes in JSON."""
import numpy as np
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import cdist
from scipy.special import expit

def specifications(ids,traces):
    sets={'early':[12,13,4,16], 'grip':range(6),'motion':range(6,12),
          'contact':[0,1,2,3,14,16],'couple':[0,1,2,6,9,11,17],
          'physics':[6,8,9,17],'whole':range(len(ids))}
    G={k:[ids[j] for j in seq] for k,seq in sets.items()}
    m={k:dict(method='ridge',features=v) for k,v in G.items()}
    for k in ['grip','couple','whole']:
        m['rbf_'+k]=dict(method='kernel',features=G[k])
    m['path']=dict(method='kernel',features=traces)
    for name,method in [('center','one'),('modes','two'),('neighbor','local')]:
        m[name]=dict(method=method,features=G['grip'])
    m['vote']=dict(method='vote',features=G['grip']+G['physics'],components=['rbf_grip','physics','path'])
    m['vote']['features']+=traces
    for name in ids:
        m['s_'+name]=dict(method='ridge',features=[name])
        m['drop_'+name]=dict(method='ridge',features=[k for k in ids if k!=name])
    return m

def fit(X,y,spec,names):
    kind=spec['method']
    if kind=='vote': return dict(kind=kind,components=spec['components'])
    j=[names.index(i) for i in spec['features']]
    a=X[:,j]; data=a[y==1] if kind in ('one','two') else a
    mu=data.mean(0); sd=np.maximum(data.std(0),1e-6)
    z=np.clip((a-mu)/sd,-3,3)
    model=dict(kind=kind,idx=j,mean=mu,sd=sd)
    if kind=='ridge':
        # Weighted least squares. Intercept is not penalized.
        b=np.column_stack([np.ones(len(y)),z]); w=len(y)/(2*np.bincount(y)[y])
        reg=np.diag([0.]+[4.]*len(j))
        model['coef']=np.linalg.solve((b.T*w)@b+reg,b.T@(w*(2*y-1)))
    if kind=='kernel':
        K=np.exp(-cdist(z,z,'sqeuclidean')/(2*len(j)))
        model.update(z=z,alpha=np.linalg.solve(K+np.diag(.5*2*np.bincount(y)[y]/len(y)),2*y-1))
    if kind=='local':
        model.update(z=z,y=y)
    if kind in ('one','two'):
        p=z[y==1]; labels=cut_tree(linkage(p,'average'),n_clusters=2).ravel() if kind=='two' else np.zeros(len(p))
        model['centers']=np.array([p[labels==k].mean(0) for k in np.unique(labels)])
    return model

def predict(X,model,all_scores=None):
    k=model['kind']
    if k=='vote': return np.mean([all_scores[i] for i in model['components']],axis=0)
    z=np.clip((X[:,model['idx']]-model['mean'])/model['sd'],-3,3)
    d=z.shape[1]
    if k=='prior': return expit(-2*z.mean(1))
    if k=='ridge':
        b=np.asarray(model['coef']); return expit(2*(z@b[1:]+b[0]))
    if k=='kernel': return expit(2*(np.exp(-cdist(z,model['z'],'sqeuclidean')/(2*d))@model['alpha']))
    if k=='local':
        w=np.exp(-cdist(z,model['z'],'sqeuclidean')/(.5*d))
        y=np.array(model['y'])
        a=w[:,y==1].mean(1); b=w[:,y==0].mean(1)
        return (a+1e-9)/(a+b+2e-9)
    return np.exp(-cdist(z,model['centers'],'sqeuclidean').min(1)/(2*d))

def train_scores(train,y,test,specs,names):
    scores={}; fitted={}
    for key,spec in specs.items():
        m=fit(train,y,spec,names); scores[key]=predict(test,m,scores); fitted[key]=m
    return np.column_stack(list(scores.values())),fitted
