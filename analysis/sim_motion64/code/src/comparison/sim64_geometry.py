"""Descriptive geometry and exact training ceilings. Never used for validation or inference."""

import csv
from decimal import Decimal
from itertools import combinations, product
from math import comb
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.stats import skew
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

COLORS={1:'#007C81',0:'#C4542A'}
MARK={'A':'o','B':'D'}
INK='#17324C'
VIOLET='#7560AD'
GRID='#DCE4EB'

KEYS = ['tilt_change', 'lift_turn', 'unwind']
NAMES = ['수직축 변화각 (°)', '초기 회전량 (°)', '풀림 차이 (rad)']
TRI = (0,1,2)
PAIRS = list(combinations(TRI, 2))
SPACES = [TRI] + PAIRS + [(i,) for i in TRI]


def write_json(name, obj):
    (OUT / (name+'.json')).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()), encoding='utf-8')


def save(name, obj):
    pd.DataFrame(obj).to_csv(OUT / (name+'.csv'), index=False, encoding='utf-8-sig')


def space(cols):
    return '+'.join(KEYS[j] for j in cols)


def integer_cloud(path):
    """Exact determinants for decimal coordinates. No floating-point comparisons here."""
    with path.open(encoding='utf-8-sig',newline='') as f:
        items = list(csv.DictReader(f))
    columns, scales = [], []
    for key in KEYS:
        v = [Decimal(row[key]) for row in items]
        scale = 10 ** max(-x.as_tuple().exponent for x in v)
        assert all(Decimal(int(x*scale))/scale==x for x in v)
        columns.append([int(x*scale) for x in v])
        scales.append(scale)
    return list(zip(*columns)), scales


def patterns(points, scales, cols):
    """Enumerate every strict affine labeling by visiting all rays in the dual arrangement."""
    x = [tuple(row[j] for j in cols) for row in points]
    n, d = len(x), len(cols)
    allbits = (1<<n)-1
    found, min_det = set(), None
    for sel in combinations(range(n),d):
        origin = x[sel[0]]
        if d == 3:
            a,b,c = (v-u for v,u in zip(x[sel[1]],origin))
            e,f,g = (v-u for v,u in zip(x[sel[2]],origin))
            normal = (b*g-c*f, c*e-a*g, a*f-b*e)
        elif d == 2:
            a,b = (v-u for v,u in zip(x[sel[1]],origin))
            normal = (-b,a)
        else:
            normal = (1,)
        bias = -sum(a*b for a,b in zip(origin,normal))
        mask = 0
        for i, pt in enumerate(x):
            det = bias+sum(a*b for a,b in zip(pt,normal))
            if det == 0:
                if i not in sel:
                    raise ValueError(f"General position failed {sel=} {i=} {cols=}")
                continue
            if min_det is None or abs(det)<min_det:
                min_det = abs(det)
            if det > 0:
                mask |= 1<<i
        choices = [mask]
        for i in sel:
            choices += [v | (1<<i) for v in choices]
        found.update(choices)
        found.update(allbits ^ v for v in choices)
    expected = 2*sum(comb(n-1,j) for j in range(d+1))
    assert len(found)==expected and all(allbits^v in found for v in found)
    audit = dict(space=space(cols), n=n, dimension=d, integer_scales=[scales[i] for i in cols],
        min_abs_integer_det=str(min_det), min_abs_raw_det=min_det/np.prod([float(scales[i]) for i in cols]),
        general_position=True, simplexes=comb(n,d+1), bases=comb(n,d),
        before_dedup=comb(n,d)*2**(d+1), distinct=len(found), expected=expected)
    return np.array(sorted(found), np.int64),audit


def plane(x, z, beta, bias, p):
    """Normalize normal in z-space. Map signs to raw units and verify every prediction."""
    beta = np.asarray(beta,float)
    norm = np.linalg.norm(beta)
    if norm<1e-12:
        # A constant prediction needs no plane, but can also use a remote threshold.
        assert np.unique(p).size == 1
        beta = np.ones(z.shape[1])
        bias = (2*int(p[0])-1)*(1+abs(z@beta).max())
        norm = np.linalg.norm(beta)
    beta, bias = beta/norm, bias/norm
    w = beta/x.std(0)
    b = bias-x.mean(0)@w
    score = x@w+b
    np.testing.assert_allclose(score,z@beta+bias,rtol=1e-10,atol=1e-11)
    assert np.array_equal(score>0,p) and abs(score).min()>1e-10
    return dict(w=w,b=b,w_z=beta,b_z=bias, min_abs_z_distance=abs(score).min(),
                min_linf_z=abs(score).min()/np.abs(beta).sum())


def fit_pattern(x,z,p):
    # Given a feasible pattern, maximize L_inf margin via L1 regularization.
    y = 2*p.astype(int)-1
    d = z.shape[1]
    model = linprog(np.r_[np.ones(2*d), 0.],
                    A_ub=-y[:,None]*np.c_[z,-z,np.ones(len(x))],
                    b_ub=-np.ones(len(x)),bounds=[(0,None)]*(2*d)+[(None,None)],method='highs')
    assert model.success
    return plane(x,z,model.x[:d]-model.x[d:2*d],model.x[-1],p)


def counts(y,p):
    tp=int(((y==1)&p).sum())
    tn=int(((y==0)&~p).sum())
    fp=int((y==0).sum()-tn)
    fn=int((y==1).sum()-tp)
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,errors=fp+fn,accuracy=(tp+tn)/len(y),
                balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,recall=tp/(tp+fn),
                specificity=tn/(tn+fp),precision=tp/max(1,tp+fp))


def exact(x,y,ids,masks,cols,scope):
    n, s, f = len(y), int(y.sum()), int((1-y).sum())
    bits = np.arange(n, dtype=np.int64)
    preds = ((masks[:,None]>>bits)&1).astype(bool)
    z=(x-x.mean(0))/x.std(0)
    tp,tn=preds[:,y==1].sum(1), (~preds[:,y==0]).sum(1)
    fp=f-tn
    acc=tp+tn
    ba=tp*f+tn*s
    objectives = {'accuracy':acc,'balanced_accuracy':ba,'recall':tp}
    # Use integer arithmetic for the constraints as well as the objectives.
    for name,m in [('A',7),('B',8),('C',9)]:
        objectives[name] = np.where(10*tn>=m*f,tp,-1)
    objectives['D'] = np.where((tp>0)&(tp>=4*fp),tp,-1)
    rows,solutions,cache = [],{},{}
    for name,criterion in objectives.items():
        if criterion.max()<0:
            rows.append(dict(scope=scope,space=space(cols),objective=name,status='infeasible'))
            continue
        best = np.flatnonzero(criterion==criterion.max())
        # Resolve recall ties by fewer false positives. Resolve accuracy ties by BA and vice versa.
        second = ba if name=='accuracy' else acc if name=='balanced_accuracy' else tn
        ties = best[second[best]==second[best].max()]
        for i in ties:
            if i not in cache:
                cache[i] = fit_pattern(x,z,preds[i])
        i = max(ties, key=lambda j:cache[j]['min_linf_z'])
        p=preds[i]
        info=dict(**counts(y,p),n_primary=len(best),n_secondary=len(ties),
                  errors_id=ids[p!=y].tolist(),fn_id=ids[(y==1)&~p].tolist(),
                  fp_id=ids[(y==0)&p].tolist(), **cache[i])
        solutions[name]=info
        rows.append(dict(scope=scope,space=space(cols),objective=name,status='optimal',**{
            k: ' '.join(map(str,v)) if isinstance(v,(list,np.ndarray)) else v for k,v in info.items()}))
    soft = SVC(C=1,kernel='linear',class_weight='balanced',tol=1e-9).fit(z,y)
    p=soft.predict(z).astype(bool)
    info=plane(x,z,soft.coef_[0],soft.intercept_[0],p)
    solutions['soft_svm'] = dict(**counts(y,p),**info, support_id=ids[soft.support_].tolist(),
                errors_id=ids[p!=y].tolist(),slab_halfwidth_z=1/np.linalg.norm(soft.coef_[0]))
    solutions['mu']=x.mean(0)
    solutions['sigma']=x.std(0)
    return rows,solutions


def ceiling_analysis(run, data):
    points,scales=integer_cloud(run/'features.csv')
    grid, audits,planes = [],[],{}
    for cols in SPACES:
        mask,audit=patterns(points,scales,cols)
        audits.append(audit)
        for scope in ('all','A','B'):
            keep=np.ones(len(data),bool) if scope=='all' else data.scene.eq(scope).to_numpy()
            # A restricted pattern on a subset can always be extended to all points.
            sub=np.zeros_like(mask)
            for j,k in enumerate(np.where(keep)[0]):
                sub |= ((mask>>k)&1)<<j
            sub=np.unique(sub)
            assert len(sub)==2*sum(comb(int(keep.sum())-1,j) for j in range(len(cols)+1))
            x=data[KEYS].values[keep][:,cols]
            y=data.y.values[keep]
            ids=data.episode.values[keep]
            rows, fitted = exact(x,y,ids,sub,cols,scope)
            grid.extend(rows)
            planes[(space(cols),scope)]=fitted
            if scope=='all':
                print(space(cols), 'errors', fitted['accuracy']['errors'], 'BA', fitted['balanced_accuracy']['balanced_accuracy'],
                    'patterns',audit['distinct'],flush=True)
                if cols==TRI:
                    write_json('optimal_planes',dict(features=KEYS,rule='b+w@x>0',mode='training_only', **fitted))
                    print('3D accuracy solution', fitted['accuracy'],flush=True)
    save('linear_ceiling',grid)
    write_json('general_position',audits)
    write_json('planes_by_space',{scope:{space(cols):planes[space(cols),scope] for cols in SPACES}
                                  for scope in ['all','A','B']})
    return planes


def oned(data):
    tables, overlap, windows = [],[],[]
    for scope,sub in [('all',data),*data.groupby('scene')]:
        for key in KEYS:
            for label in ['all',1,0]:
                block=sub if label=='all' else sub[sub.y==label]
                v=block[key].to_numpy()
                a,b,c,d,e=np.percentile(v,[0,25,50,75,100])
                out=(v<b-1.5*(d-b))|(v>d+1.5*(d-b))
                tables.append(dict(scope=scope,label=label,key=key,n=len(v),mean=np.mean(v),
                    median=c,sd=np.std(v,ddof=1),variance=np.var(v,ddof=1),q25=b,q75=d,minimum=a,
                    maximum=e,skew=skew(v,bias=False),tukey_outliers=' '.join(map(str,block.episode.values[out]))))
            s=sub.loc[sub.y==1,key].values
            f=sub.loc[sub.y==0,key].values
            lo,hi=max(s.min(),f.min()),min(s.max(),f.max())
            overlap.append(dict(scope=scope,key=key,lo=lo,hi=hi,success_inside=((s>=lo)&(s<=hi)).sum(),
                       failure_inside=((f>=lo)&(f<=hi)).sum(),cliff_delta=np.sign(s[:,None]-f).mean()))
            # Four bins from all labels of the indicated scope, for display only.
            for k,g in sub.groupby(pd.qcut(sub[key],4,labels=False)):
                windows.append(dict(scope=scope,key=key,quartile=k+1,min=g[key].min(),max=g[key].max(),
                  successes=g.y.sum(),failures=(1-g.y).sum(),episodes=' '.join(map(str,g.episode))))
    save('descriptive',tables)
    save('range_overlap',overlap)
    save('mixed_intervals',windows)


def hulls(z,y):
    """Compute the intersection via halfspaces; check containment of every vertex."""
    hull=[ConvexHull(z[y==k]) for k in (0,1)]
    eq=np.vstack([h.equations for h in hull])
    d=z.shape[1]
    opt=linprog(np.r_[np.zeros(d),-1],A_ub=np.c_[eq[:,:d],np.ones(len(eq))],
                b_ub=-eq[:,d],bounds=[(None,None)]*(d+1),method='highs')
    assert opt.success
    cross=None
    if opt.x[-1]>1e-10:
        vertices=HalfspaceIntersection(eq,opt.x[:-1]).intersections
        assert np.max(vertices@eq[:,:d].T+eq[:,d])<1e-8
        cross=ConvexHull(vertices)
    inside=np.array([np.max(z@h.equations[:,:d].T+h.equations[:,d],axis=1)<=1e-10 for h in hull])
    assert inside[y,np.arange(len(y))].all()
    return hull, cross, inside[1-y,np.arange(len(y))]


def geometry(data,planes):
    results, distances, cov, labelsets, local, views=[],[],[],[],[],{}
    for scope,sub in [('all',data),*data.groupby('scene')]:
        x=sub[KEYS].to_numpy()
        ids=sub.episode.to_numpy()
        y=sub.y.to_numpy(int)
        z=(x-x.mean(0))/x.std(0)
        for k in ['all',1,0]:
            mask=(y==k) if k!='all' else np.ones(len(y),bool)
            pca=PCA().fit(z[mask])
            coords=pca.transform(z)
            np.testing.assert_allclose(pca.inverse_transform(coords),z,atol=1e-12)
            cov.append(dict(scope=scope,label=k,mean_raw=x[mask].mean(0),mean_z=z[mask].mean(0),
              covariance_raw=np.cov(x[mask].T),covariance_common_z=np.cov(z[mask].T),
              correlation=np.corrcoef(x[mask].T),pca_directions_z=pca.components_,
              pca_variances=pca.explained_variance_,pca_shares=pca.explained_variance_ratio_))
            if scope=='all' and k=='all':
                save('pca_points',pd.DataFrame(coords,columns=['PC1','PC2','PC3']).assign(episode=ids,scene=sub.scene,y=y))
        for cols in [TRI,*PAIRS]:
            h,cross,inside=hulls(z[:,cols],y)
            views[(scope,cols)]=(h,cross,inside)
            inter=0. if cross is None else cross.volume
            assert 0<=inter<=min(h[1].volume,h[0].volume)+1e-9
            labelsets.append(dict(scope=scope,space=space(cols),center=x[:,cols].mean(0),scale=x[:,cols].std(0),
                success_hull=ids[y==1][h[1].vertices],failure_hull=ids[y==0][h[0].vertices],
                intersection_raw=[] if cross is None else cross.points[cross.vertices]*x[:,cols].std(0)+x[:,cols].mean(0)))
            m=cdist(z[:,cols],z[:,cols])
            np.fill_diagonal(m,np.inf)
            opp=np.where(y[:,None]!=y[None,:],m,np.inf)
            nn=opp.argmin(1)
            n3=np.argsort(m,axis=1)[:,:3]
            a=np.where(y==1,opp.min(1),np.inf).argmin()
            fit=planes[(space(cols),scope)]
            distances_by_fit={name:x[:,cols]@fit[name]['w']+fit[name]['b'] for name in ('accuracy','balanced_accuracy','soft_svm')}
            center=[z[y==k][:,cols].mean(0) for k in (0,1)]
            for i,eid in enumerate(ids):
                distances.append(dict(scope=scope,space=space(cols),episode=eid,scene=sub.scene.iloc[i],y=y[i],
                    in_opposite_hull=inside[i],near_opposite=ids[nn[i]],opposite_dist=opp[i,nn[i]],
                    same_dist=m[i,y==y[i]].min(),nearest_3=' '.join(map(str,ids[n3[i]])),
                    successes_near_3=y[n3[i]].sum(),radius_3=m[i,n3[i,-1]],
                    d_success_center=np.linalg.norm(z[i,list(cols)]-center[1]),
                    d_failure_center=np.linalg.norm(z[i,list(cols)]-center[0]),
                    svm_support=eid in fit['soft_svm']['support_id'],
                    **{name+'_signed_distance':v[i] for name,v in distances_by_fit.items()}))
            results.append(dict(scope=scope,space=space(cols),success_hull=h[1].volume,
                    failure_hull=h[0].volume,intersection=inter,iou=inter/(h[1].volume+h[0].volume-inter),
                    fraction_success=inter/h[1].volume,fraction_failure=inter/h[0].volume,
                    positive_inside=inside[y==1].sum(),negative_inside=inside[y==0].sum(),
                    closest_success=ids[a],closest_failure=ids[nn[a]],distance=opp[a,nn[a]],
                    center_distance=np.linalg.norm(center[1]-center[0])))
            if len(cols)==2:
                b0,b1=z[:,cols].T
                for i in [0,1]:
                    for j in [0,1]:
                        idx=((b0>np.median(b0))==i)&((b1>np.median(b1))==j)
                        local.append(dict(scope=scope,space=space(cols),first_above_median=i,second_above_median=j,
                                          n=idx.sum(),success=y[idx].sum(),failure=(1-y[idx]).sum(),
                                          ids=' '.join(map(str,ids[idx]))))
    save('hull_overlap',results)
    save('distances',distances)
    save('quadrants',local)
    write_json('hull_vertices',labelsets)
    write_json('covariance_pca',cov)
    print(pd.DataFrame(results).round(4).to_string(index=False),flush=True)
    return views


def order_analysis(data):
    # Find disjoint contradictory pairs, then explicitly construct a tight monotone classifier.
    x=data[KEYS].to_numpy()
    y=data.y.to_numpy()
    ids=data.episode.to_numpy()
    idx_p,idx_n=np.where(y==1)[0],np.where(y==0)[0]
    graph=np.all(x[idx_p,None,:]>=x[None,idx_n,:],axis=2)
    match=maximum_bipartite_matching(csr_matrix(graph),perm_type='column')
    # Alternating paths from unmatched positives. Reached positives are retained.
    retained=match<0
    while True:
        neighbors=graph[retained].any(0)
        updated=retained | ((match>=0) & neighbors[match])
        if np.array_equal(retained,updated):
            break
        retained=updated
    pred=(x[:,None,:]<=x[idx_p[retained]][None,:,:]).all(2).any(1)
    assert (pred!=y).sum()==(match>=0).sum()
    cert=dict(mode='descriptive_posthoc',matches=int((match>=0).sum()),
              witnesses=[[int(ids[idx_p[i]]),int(ids[idx_n[j]])] for i,j in enumerate(match) if j>=0],
              dominance_pairs=graph.sum(),retained_success=ids[idx_p[retained]],errors=ids[pred!=y],metrics=counts(y,pred))
    table=[]
    for i,j in zip(*np.where(graph)):
        table.append(dict(success=ids[idx_p[i]],failure=ids[idx_n[j]],matched=match[i]==j,
                          **dict(zip(KEYS,x[idx_p[i]]-x[idx_n[j]]))))
    save('dominance_pairs',table)
    write_json('monotone_bound',cert)
    z=(x-x.mean(0))/x.std(0)
    scores={'z_sum':z.sum(1),'z_max':z.max(1),'z_origin':np.linalg.norm(z,axis=1),
            'sample_low_corner':np.linalg.norm(z-z.min(0),axis=1),
            'physical_origin_sd':np.linalg.norm(x/x.std(0),axis=1)}
    save('direction_checks',[dict(measure=k,auc_descriptive=roc_auc_score(y,-v),
        median_success=np.median(v[y==1]),median_failure=np.median(v[y==0])) for k,v in scores.items()])
    print(cert,flush=True)


def influence(data,planes):
    x=data[KEYS].to_numpy()
    y=data.y.to_numpy()
    ids=data.episode.to_numpy()
    best=planes[space(TRI),'all']['soft_svm']
    raw=x@best['w']+best['b']
    rows=[]
    for i,eid in enumerate(ids):
        keep=ids!=eid
        m=x[keep].mean(0)
        s=x[keep].std(0)
        model=SVC(C=1,kernel='linear',class_weight='balanced',tol=1e-9).fit((x[keep]-m)/s,y[keep])
        beta=model.coef_[0]/s
        normal=beta*x.std(0)
        dist=model.decision_function((x-m)/s)/np.linalg.norm(normal)
        angle=np.degrees(np.arccos(np.clip(normal@best['w_z']/np.linalg.norm(normal),-1,1)))
        flips=np.flatnonzero((dist>0)!=(raw>0))
        rows.append(dict(omitted=eid,y=y[i],scene=data.scene.iloc[i],angle_deg=angle,
                         signed_before=raw[i],signed_after=dist[i],changed=len(flips),
                         changed_other=(flips!=i).sum(),changed_ids=' '.join(map(str,ids[flips]))))
    save('svm_influence',rows)


def setup_plots():
    from matplotlib import font_manager
    names={f.name for f in font_manager.fontManager.ttflist}
    family=next(x for x in ['Malgun Gothic','Noto Sans CJK KR','AppleGothic','NanumGothic'] if x in names)
    mpl.rcParams.update({'font.family':family, 'font.size':11, 'axes.labelsize':11,
        'text.color':INK, 'axes.labelcolor':INK,'axes.edgecolor':'#A2B4C2',
        'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,
        'axes.unicode_minus':False,'axes.axisbelow':True,'svg.fonttype':'path','svg.hashsalt':'sim64geometry'})


def export(fig,name):
    for ext in ['png','svg']:
        fig.savefig(OUT/(name+'.'+ext),dpi=155,bbox_inches='tight',pad_inches=.12,
                    metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)


def legend(fig,extra=()):
    hs=[Line2D([],[],marker=MARK[s],color=COLORS[k],lw=0,ms=8,
               label=f'{s} {"성공" if k else "실패"} {n}') for s,k,n in [('A',1,9),('A',0,9),('B',1,8),('B',0,17)]]
    hs.extend(extra)
    fig.legend(handles=hs,loc='upper center',ncol=len(hs),frameon=False,columnspacing=1.15,
               handlelength=1.45,handletextpad=.45,fontsize=10.5)


def points(ax,x,sub):
    n=0
    for s,k in product(MARK,COLORS):
        ix=(sub.y.eq(k)&sub.scene.eq(s)).values
        n+=ix.sum()
        a=ax.scatter(*x[ix].T,c=COLORS[k],marker=MARK[s],s=50,linewidths=.8,
            edgecolors='white',zorder=4,**({'depthshade':False} if x.shape[1]==3 else {}))
        if x.shape[1]==3:
            np.testing.assert_allclose(np.array(a._offsets3d).T,x[ix],rtol=0,atol=0)
        else:
            np.testing.assert_allclose(a.get_offsets(),x[ix])
    assert n==len(sub)


def limits(x):
    low,high=x.min(0),x.max(0)
    return np.vstack([low-.085*(high-low),high+.085*(high-low)]).T


def distributions(data):
    fig,axs=plt.subplots(1,3,figsize=(13.1,3.8))
    fig.subplots_adjust(top=.84,wspace=.28)
    for j,ax in enumerate(axs):
        key=KEYS[j]
        ax.grid(axis='x',color=GRID,lw=.7)
        cuts=np.percentile(data[key],[25,75])
        radius=(cuts[1]-cuts[0])*1.5
        for row,(s,k) in enumerate(product(MARK,COLORS)):
            sub=data[(data.scene==s)&(data.y==k)].sort_values(key)
            x=sub[key].to_numpy()
            a,b,c=np.percentile(x,[25,50,75])
            y=3-row
            ax.plot([a,c],[y-.20]*2,color=COLORS[k],lw=4,solid_capstyle='round',alpha=.55)
            ax.plot([b,b],[y-.27,y-.12],color=INK,lw=1.5)
            height=y+.08+np.resize([0,.105,-.105,.18],len(x))
            ax.scatter(x,height,s=50,marker=MARK[s],c=COLORS[k],edgecolors='white',lw=.8,zorder=4)
            for value,level,eid in zip(x,height,sub.episode):
                if value<cuts[0]-radius or value>cuts[1]+radius:
                    ax.annotate(str(eid),(value,level),xytext=(0,9),textcoords='offset points',
                                ha='center',fontweight='bold',fontsize=10)
        ax.set(yticks=[3,2,1,0],yticklabels=['A 성공','A 실패','B 성공','B 실패'],
               ylim=(-.48,3.65),xlabel=NAMES[j])
        ax.tick_params(axis='y',length=0)
    legend(fig,[Line2D([],[],color='#64839B',lw=3,label='가운데 50% 구간'),
                Line2D([],[],color=INK,marker='|',markersize=11,lw=0,label='중앙값')])
    export(fig,'distributions')


def projections(data,planes,views):
    for by_scene in (False,True):
        scopes=['A','B'] if by_scene else ['all']
        fig,axs=plt.subplots(len(scopes),3,figsize=(13.4,7.9 if by_scene else 4.45),squeeze=False)
        fig.subplots_adjust(wspace=.32,hspace=.46,top=.86 if by_scene else .775)
        for r,scope in enumerate(scopes):
            sub=data if scope=='all' else data[data.scene==scope]
            for j,cols in enumerate(PAIRS):
                ax=axs[r,j]
                x=sub[KEYS].values[:,cols]
                xlim,ylim=limits(data[KEYS].values[:,cols])
                h,cross,_=views[(scope,cols)]
                for k in (1,0):
                    v=x[sub.y.values==k][h[k].vertices]
                    ax.fill(*v.T,facecolor=mpl.colors.to_rgba(COLORS[k],.06),edgecolor=COLORS[k],lw=1.35)
                if cross:
                    verts=cross.points[cross.vertices]*x.std(0)+x.mean(0)
                    ax.fill(*verts.T,color=VIOLET,alpha=.19)
                fit=planes[(space(cols),scope)]['accuracy']
                w=fit['w']
                if abs(w[1])>1e-10:
                    ax.plot(xlim,(-fit['b']-w[0]*xlim)/w[1],ls='--',lw=1.4,color=INK)
                else:
                    ax.axvline(-fit['b']/w[0],ls='--',lw=1.4,color=INK)
                points(ax,x,sub)
                m=cdist(x/x.std(0),x/x.std(0))
                m[sub.y.values[:,None]==sub.y.values]=np.inf
                closest=np.array(np.unravel_index(m.argmin(),m.shape))
                ax.plot(*x[closest].T,color=VIOLET,lw=2.5,zorder=5)
                ax.set(xlim=xlim,ylim=ylim)
                p=ax.transData.transform(x)*72/fig.dpi
                labels=[]
                for k,other in [closest,closest[::-1]]:
                    # Maximize clearance from points and axes, favoring a short leader.
                    choices=[]
                    for v in np.linspace(0,2*np.pi,24,endpoint=False):
                        delta=np.array([np.cos(v),np.sin(v)])
                        if delta@(p[k]-p[other])<0:
                            continue
                        for dist in (18,23,30,37):
                            loc=p[k]+dist*delta
                            inside=(ax.transAxes.inverted().transform(loc*fig.dpi/72))
                            if (inside<.055).any() or (inside>.945).any():
                                continue
                            space_left=np.linalg.norm(np.vstack([p,*labels])-loc,axis=1).min()
                            choices.append((min(space_left,20)-.19*dist,dist*delta,loc))
                    _,offset,loc=max(choices,key=lambda q:q[0])
                    labels.append(loc)
                    ax.annotate(str(sub.episode.iloc[k]),x[k],xytext=tuple(offset),textcoords='offset points',
                                ha='center',va='center',fontsize=9.5,zorder=6,
                                bbox=dict(boxstyle='round,pad=.11',fc='white',ec='none',alpha=.95),
                                arrowprops=dict(arrowstyle='-',color=VIOLET,shrinkB=4))
                ax.grid(color=GRID,lw=.7)
                ax.set(xlim=xlim,ylim=ylim,xlabel=NAMES[cols[0]],ylabel=NAMES[cols[1]])
                title='전체' if scope=='all' else f'장면 {scope}'
                ax.set_title(f'{title}  ·  최소 오분류 {fit["errors"]} / {len(sub)}',fontsize=11.5,pad=8,fontweight='bold')
        legend(fig,[Patch(color=VIOLET,alpha=.25,label='겹치는 영역'),
                    Line2D([],[],ls='--',color=INK,label='두 변수 최적선'),
                    Line2D([],[],color=VIOLET,label='가장 가까운 반대 쌍')])
        export(fig,'scenes' if by_scene else 'pairs')


def plane_polygon(ranges,fit):
    """Intersect the fitted plane with a raw-coordinate bounding box."""
    pts=[]
    for j in range(3):
        if abs(fit['w'][j])<1e-10:
            continue
        for ends in product([0,1],repeat=2):
            p=np.zeros(3)
            for i,end in zip([m for m in range(3) if m!=j],ends):
                p[i]=ranges[i,end]
            p[j]=-(fit['b']+p@fit['w'])/fit['w'][j]
            if ranges[j,0]<=p[j]<=ranges[j,1]:
                pts.append(p)
    pts=np.asarray(pts)
    np.testing.assert_allclose(pts@fit['w']+fit['b'],0,atol=1e-10)
    projected=np.delete(pts,np.argmax(abs(fit['w'])),axis=1)
    return pts[ConvexHull(projected).vertices]


def spatial(data,planes,views):
    x=data[KEYS].to_numpy()
    y=data.y.to_numpy()
    fit=planes[(space(TRI),'all')]['accuracy']
    box=limits(x)
    polygon=plane_polygon(box,fit)
    h,cross,_=views[('all',TRI)]
    for show_hulls in (False,True):
        fig=plt.figure(figsize=(12,5.6))
        fig.subplots_adjust(left=.03,right=.97,bottom=.11,top=.89,wspace=.03)
        for j,(elev,az) in enumerate([(21,-56),(24,39)]):
            ax=fig.add_subplot(1,2,j+1,projection='3d',computed_zorder=False)
            ax.set_proj_type('ortho')
            ax.set_box_aspect((1.1,1,.8))
            for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
                axis.set_pane_color((.98,.99,1,.70))
                axis._axinfo['grid']['color']=GRID
                axis.set_tick_params(labelsize=9,pad=1)
            ax.set(xlim=box[0],ylim=box[1],zlim=box[2],xticks=[30,33,36,39],yticks=[2,4,6,8],
                   zticks=[0,.03,.06,.09,.12])
            ax.set_xlabel(NAMES[0],labelpad=7)
            ax.set_ylabel(NAMES[1],labelpad=6)
            ax.set_zlabel(NAMES[2],labelpad=9)
            ax.view_init(elev=elev,azim=az)
            ax.set_title(f'방위각 {az}°   ·   고도각 {elev}°',fontsize=11,pad=-3)
            if show_hulls:
                for k in [1,0]:
                    mesh=x[y==k][h[k].simplices]
                    ax.add_collection3d(Poly3DCollection(mesh,facecolor=mpl.colors.to_rgba(COLORS[k],.03),
                        edgecolor=mpl.colors.to_rgba(COLORS[k],.46),lw=.65,zorder=1))
                mesh=cross.points[cross.simplices]*x.std(0)+x.mean(0)
                ax.add_collection3d(Poly3DCollection(mesh,facecolor=mpl.colors.to_rgba(VIOLET,.20),
                    edgecolor=mpl.colors.to_rgba(VIOLET,.30),lw=.45,zorder=2))
            else:
                ax.add_collection3d(Poly3DCollection([polygon],facecolor=mpl.colors.to_rgba(VIOLET,.20),
                    edgecolor=VIOLET,lw=1,zorder=2))
                wrong=(x@fit['w']+fit['b']>0)!=y
                assert wrong.sum()==fit['errors']
                ax.scatter(*x[wrong].T,s=120,facecolor='none',edgecolors=INK,depthshade=False,zorder=5,lw=1.3)
            points(ax,x,data)
        extra=[Patch(color=VIOLET,alpha=.4,label='두 볼록껍질의 교집합' if show_hulls else '최대 훈련 정확도 평면')]
        if not show_hulls:
            extra.append(Line2D([],[],marker='o',mfc='none',color=INK,lw=0,ms=9,label='오분류 7편'))
        legend(fig,extra)
        export(fig,'hulls_3d' if show_hulls else 'three_views')


def diagnostics(data):
    pca=pd.read_csv(OUT/'pca_points.csv')
    ev=json.loads((OUT/'covariance_pca.json').read_text(encoding='utf-8'))[0]['pca_shares']
    geom=pd.read_csv(OUT/'distances.csv')
    g=geom[(geom.scope=='all')&(geom.space==space(TRI))].reset_index(drop=True)
    rows=pd.read_csv(OUT/'svm_influence.csv').sort_values('angle_deg').tail(9)
    fig,axs=plt.subplots(1,3,figsize=(13.2,4.45),gridspec_kw={'width_ratios':[1.2,1.15,.85]})
    fig.subplots_adjust(top=.77,wspace=.32)
    ax=axs[0]
    points(ax,pca[['PC1','PC2']].to_numpy(),data)
    for k in [0,1]:
        c=pca[pca.y==k][['PC1','PC2']].mean().to_numpy()
        ax.scatter(*c,marker='X',color=COLORS[k],s=155,edgecolors=INK,lw=1,zorder=5)
    ax.set(xlabel=f'PC1 ({ev[0]:.1%})',ylabel=f'PC2 ({ev[1]:.1%})')
    ax=axs[1]
    points(ax,g[['soft_svm_signed_distance','radius_3']].to_numpy(),data)
    ax.scatter(*g[g.svm_support][['soft_svm_signed_distance','radius_3']].to_numpy().T,
               s=118,facecolors='none',edgecolors=INK,lw=.85,zorder=3)
    ax.axvline(0,color=INK,lw=1,ls='--')
    ax.set(xlabel='SVM 평면까지 부호 있는 거리 (z)',ylabel='세 번째 이웃까지 거리 (z)',ylim=(0,3.22))
    for row in g.nlargest(5,'radius_3').itertuples():
        ax.annotate(str(row.episode),(row.soft_svm_signed_distance,row.radius_3),xytext=(6,5),
                    textcoords='offset points',fontsize=10,zorder=6)
    ax=axs[2]
    ax.barh([str(k) for k in rows.omitted],rows.angle_deg,color=rows.y.map(COLORS),height=.67)
    for i,v in enumerate(rows.angle_deg):
        ax.text(v+.6,i,f'{v:.1f}',va='center',fontsize=9)
    ax.set(xlim=(0,46),xlabel='법선 변화각 (°)',ylabel='제외한 에피소드')
    for ax,title in zip(axs,['표준화 후 주성분','주변 밀도와 경계','한 편 제외 후 SVM']):
        ax.set_title(title,fontsize=11.5,pad=10,fontweight='bold')
        ax.grid(color=GRID,lw=.65)
    legend(fig,[Line2D([],[],color=INK,marker='X',ms=8,lw=0,label='평균 위치'),
                Line2D([],[],color=INK,marker='o',mfc='none',ms=9,lw=0,label='지지 벡터')])
    export(fig,'influence')


def contradictions(data):
    pairs=pd.read_csv(OUT/'dominance_pairs.csv')
    bound=json.loads((OUT/'monotone_bound.json').read_text(encoding='utf-8'))
    grid=pairs.pivot(index='success',columns='failure',values='matched')
    fig,ax=plt.subplots(figsize=(10.2,3.9))
    fig.subplots_adjust(top=.8)
    for i,s in enumerate(grid.index):
        for j,f in enumerate(grid.columns):
            if pd.notna(grid.at[s,f]):
                ax.scatter(j,i,s=125,marker='D' if grid.at[s,f] else 'o',
                           color=VIOLET if grid.at[s,f] else INK,zorder=3)
    ax.set(xticks=range(len(grid.columns)),xticklabels=grid.columns,yticks=range(len(grid.index)),
           yticklabels=grid.index,xlim=(-.65,len(grid.columns)-.35),ylim=(len(grid.index)-.4,-.6),
           xlabel='실패 에피소드  ·  세 값 모두 더 작음',ylabel='성공 에피소드')
    ax.tick_params(axis='x',labelcolor=COLORS[0])
    ax.tick_params(axis='y',labelcolor=COLORS[1])
    ax.grid(lw=.7,color=GRID)
    for i,k in enumerate(grid.index):
        if k in bound['errors']:
            ax.axhspan(i-.44,i+.44,color=VIOLET,alpha=.13)
    for j,k in enumerate(grid.columns):
        if k in bound['errors']:
            ax.axvspan(j-.45,j+.45,color=VIOLET,alpha=.13)
    fig.legend(handles=[Line2D([],[],marker='D',color=VIOLET,ms=9,lw=0,label='서로 겹치지 않는 4쌍'),
               Line2D([],[],marker='o',color=INK,ms=9,lw=0,label='나머지 17쌍'),
               Patch(color=VIOLET,alpha=.23,label='모든 모순을 덮는 4편')],loc='upper center',ncol=3,frameon=False)
    export(fig,'dominance')


def check(data,planes):
    import hashlib
    from xml.etree import ElementTree
    from PIL import Image
    delta={}
    for previous in ('20261213_134951_378792','20261213_135804_346742'):
        file=RUN.parent/previous/'features.csv'
        if file.exists():
            original=pd.read_csv(file,float_precision='round_trip')
            np.testing.assert_array_equal(data[['episode','scene','y']].values, original[['episode','scene','y']].values)
            delta[previous]=abs(data[KEYS]-original[KEYS]).max().to_dict()
            np.testing.assert_allclose(data[KEYS],original[KEYS],rtol=0,atol=1e-11)
    checks=0
    for (key,scope),p in planes.items():
        sub=data if scope=='all' else data[data.scene==scope]
        x=sub[key.split('+')].values
        z=(x-p['mu'])/p['sigma']
        np.testing.assert_allclose(x,z*p['sigma']+p['mu'],atol=1e-13,rtol=0)
        for name,info in p.items():
            if name in ('mu','sigma'):
                continue
            a=x@info['w']+info['b']
            np.testing.assert_allclose(a,z@info['w_z']+info['b_z'],atol=1e-10)
            np.testing.assert_array_equal(sub.episode.values[(a>0)!=sub.y.values],info['errors_id'])
            checks+=1
    raw=json.loads((OUT/'optimal_planes.json').read_text(encoding='utf8'))
    assert raw['accuracy']['errors']==7
    assert [planes[(space(pair),'all')]['accuracy']['errors'] for pair in PAIRS]==[9,8,10]
    cert=json.loads((OUT/'monotone_bound.json').read_text(encoding='utf8'))
    table=pd.read_csv(OUT/'dominance_pairs.csv')
    idx=data.set_index('episode')
    assert len(table)==21 and len({i for pair in cert['witnesses'] for i in pair})==8
    for r in table.itertuples():
        assert (idx.loc[r.success,KEYS]>idx.loc[r.failure,KEYS]).all()
        assert r.success in cert['errors'] or r.failure in cert['errors']
    sources={}
    for name in ['distributions','pairs','scenes','three_views','hulls_3d','influence','dominance']:
        with Image.open(OUT/(name+'.png')) as image:
            image.verify()
        root=ElementTree.parse(OUT/(name+'.svg')).getroot()
        assert root.tag.endswith('svg')
        sources[name]=[name+'.png',name+'.svg']
    write_json('source',dict(features=KEYS,source='../features.csv',mode='descriptive training only',n=43,
        label='y 1 success 0 failure',scene='A circle B diamond',files=sources,
        sha256=hashlib.sha256((RUN/'features.csv').read_bytes()).hexdigest(),old_features_abs_max=delta,
        raw_and_z_planes_checked=checks,scatter_xyz_checked=True,optimal_errors=[9,8,10,7],
        contradictions=len(table),disjoint_pairs=4,mono_certificate=True,verified=True))


if __name__=='__main__':
    RUN=Path(sys.argv[1])
    OUT=RUN/'geometry'
    OUT.mkdir(exist_ok=True)
    D=pd.read_csv(RUN/'features.csv',float_precision='round_trip')
    assert len(D)==D.episode.nunique()==43 and D.groupby(['scene','y']).size().tolist()==[9,9,17,8]
    assert np.isfinite(D[KEYS].to_numpy()).all()
    FIT=ceiling_analysis(RUN,D)
    oned(D)
    VIEWS=geometry(D,FIT)
    order_analysis(D)
    influence(D,FIT)
    setup_plots()
    distributions(D)
    projections(D,FIT,VIEWS)
    spatial(D,FIT,VIEWS)
    diagnostics(D)
    contradictions(D)
    check(D,FIT)
