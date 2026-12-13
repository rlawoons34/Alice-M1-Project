"""Three-feature, episode-level scores. No metadata arguments. Only load trusted local joblib bundles."""
from pathlib import Path
import numpy as np
import joblib
from scipy.special import expit
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

NAMES=['tilt_change','lift_turn','unwind']
# Ordered grid. Parameters here are the only axes searched.
GRID=dict(equal=[None], rank=[None], saturate=[None], maximum=[None], blend=[.25,.5],
          ridge=[4], kernel=[.5], logit=[.1,1,10], svm=[.1,1,10], lda=[.8,0.],
          sign=[.1,1,10], anchor=[1.,.1,0.], cross=[.1,1],
          rbf=[(.5,.1),(2,.1),(.5,.5),(2,.5)], knn=[9,5], cone=[4,2],
          center=[None], tree=[(1,4),(2,4),(3,4)],oblique=[(1,4),(2,4),(3,4)])
SPECS={f'{g}{i}':(g,a) for g,v in GRID.items() for i,a in enumerate(v)}
GROUP={g:[k for k,(h,v) in SPECS.items() if h==g] for g in GRID}
GROUP.update(logit1=['logit1'],tree1=['tree1'],svm1=['svm1'],oblique1=['oblique1'],select=list(SPECS))
LINEAR=['equal','logit','svm','sign','anchor','ridge','lda']
def load_bundle(run):
    return joblib.load(Path(run)/'model.joblib')
def zscore(m,x):
    return np.clip((x-m['mu'])/m['sd'],-3.,3.)
def design(z,g):
    if g=='cross':
        return np.c_[z,z[:,0]*z[:,1],z[:,0]*z[:,2],z[:,1]*z[:,2]]
    # Match column permutation of the previous two exploratory estimators for CART split ties.
    if g in ('tree','oblique'):
        a=z[:,[1,0,2]]
        if g=='oblique': a=np.c_[a,(z[:,0]+z[:,1])/2,(z[:,0]+z[:,2])/2,(z[:,1]+z[:,2])/2,z.mean(1)]
        return a
    return z
def fit(x,y,key):
    g,a=SPECS[key]
    mu=x.mean(0); sd=np.maximum(x.std(0),1e-6)
    m=dict(key=key,g=g,a=a,mu=mu,sd=sd)
    z=zscore(m,x); n=len(y); w=n/(2*np.bincount(y)[y])
    clf=None
    if g=='equal':
        m.update(b=0.,coef=np.full(3,-2./3))
    elif g=='rank': m['order']=np.sort(x,axis=0)
    elif g=='ridge':
        B=np.c_[np.ones(n),z]
        b=np.linalg.solve((B.T*w)@B+np.diag([0,a,a,a]),B.T@(w*(2*y-1)))
        m.update(b=2*b[0],coef=2*b[1:])
    elif g=='kernel':
        K=np.exp(-cdist(z,z,'sqeuclidean')/6)
        m.update(z=z,alpha=np.linalg.solve(K+np.diag(a/w),2*y-1))
    elif g in ('logit','cross'):
        clf=LogisticRegression(C=a,solver='lbfgs',max_iter=1000,class_weight='balanced')
    elif g=='lda':
        clf=LinearDiscriminantAnalysis(solver='lsqr',shrinkage=a,priors=[.5,.5])
    elif g in ('svm','rbf'):
        clf=SVC(C=a if g=='svm' else a[0],kernel='linear' if g=='svm' else 'rbf',
                gamma='scale' if g=='svm' else a[1],class_weight='balanced',random_state=0)
    elif g in ('sign','anchor'):
        # sign: mean loss + ||beta||²/(2nC), beta<=0. anchor: beta=-2v, v in simplex.
        anchor=g=='anchor'
        B=np.c_[np.ones(n),-2*z if anchor else z]
        target=np.full(3,1./3 if anchor else 0.)
        lam=a if anchor else 1/(2*a*n)
        def loss(q):
            eta=B@q; diff=q[1:]-target
            val=w@(np.logaddexp(0,eta)-y*eta)/n+lam*(diff@diff)
            grad=(w*(expit(eta)-y))@B/n+2*lam*np.r_[0,diff]
            return val,grad
        bounds=[(None,None)]+([(0,1)] if anchor else [(None,0)])*3
        con=[dict(type='eq',fun=lambda q:q[1:].sum()-1,jac=lambda q:np.array([0.,1.,1.,1.]))] if anchor else []
        opt=minimize(loss,np.r_[0.,target],method='SLSQP',jac=True,constraints=con,bounds=bounds,options={'ftol':1e-10,'maxiter':300})
        if not opt.success: raise RuntimeError(opt.message)
        m.update(b=opt.x[0],coef=opt.x[1:]*(-2 if anchor else 1))
    elif g in ('tree','oblique'):
        clf=DecisionTreeClassifier(max_depth=a[0],min_samples_leaf=a[1],random_state=0,class_weight='balanced')
    elif g=='center':
        m['c']=np.array([z[y==i].mean(0) for i in [0,1]])
    elif g in ('knn','cone'):
        m.update(z=z,y=y)
    elif g not in ('saturate','maximum','blend'): raise KeyError(key)
    if clf is not None:
        clf.fit(design(z,g),y)
        m['clf']=clf
        if g in LINEAR: m.update(b=clf.intercept_[0],coef=clf.coef_[0].copy())
    return m
def additive(m,x):
    z=zscore(m,x)
    if m['g']=='rank':
        # Identical raw inputs can differ from a CSV round trip by a few ulps.
        # Treat them as ties. This is well below the minimum observed nonzero gap.
        q=np.array([(np.searchsorted(s,t-1e-12)+np.searchsorted(s,t+1e-12,side='right'))/(2*len(s)) for t,s in zip(x.T,m['order'].T)]).T
        return -2*(q-.5)*np.sqrt(12)/3
    if m['g']=='saturate': return -2*np.tanh(z)/3
    return z*m['coef']
def score(m,x):
    x=np.asarray(x,float)
    assert x.ndim==2 and x.shape[1]==3
    g=m['g']; a=m['a']; z=zscore(m,x)
    if g in ('rank','saturate'): return expit(additive(m,x).sum(1))
    if g=='equal': return expit(-2*z.mean(1))
    if g in LINEAR: return expit(z@m['coef']+m['b'])
    if g in ('maximum','blend'):
        r=1 if g=='maximum' else a
        return expit(-2*((1-r)*z.mean(1)+r*z.max(1)))
    if g=='kernel': return expit(2*np.exp(-cdist(z,m['z'],'sqeuclidean')/6)@m['alpha'])
    if g=='center': return expit(-np.diff(cdist(z,m['c']),axis=1).ravel())
    if g=='knn':
        D=cdist(z,m['z']); j=np.partition(D,a-1,axis=1)[:,a-1]
        return ((D<=j[:,None])@m['y'])/(D<=j[:,None]).sum(1)
    if g=='cone':
        # mean of the k shortest distances to lower (success) or upper (failure) orthants
        def dist(c):
            ref=m['z'][m['y']==c]; k=min(a,len(ref))
            D=np.zeros((len(z),len(ref)))
            for j in range(3):
                D+=np.maximum((z[:,j,None]-ref[None,:,j])*(2*c-1),0)**2
            return np.sqrt(np.partition(D,k-1,axis=1)[:,:k]).mean(1)
        if len(z)>8192: return np.concatenate([score(m,x[i:i+8192]) for i in range(0,len(z),8192)])
        return expit(2*(dist(0)-dist(1)))
    if g=='rbf': return expit(m['clf'].decision_function(z))
    return m['clf'].predict_proba(design(z,g))[:,1]
def fitall(x,y):
    return {k:fit(x,y,k) for k in SPECS}
def predictall(models,x):
    return np.array([score(m,x) for m in models.values()]).T
