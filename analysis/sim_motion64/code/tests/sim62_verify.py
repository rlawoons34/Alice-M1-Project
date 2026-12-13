"""Independent audit for exp62/63. Run in GPT with an output directory argument.

Checks saved tables and partitions without importing the experiment's evaluator or splitter.
Reuses the runtime extractor and fitted-model API only where explicitly checked.
"""
from pathlib import Path
import hashlib, os, sys, json, tempfile, subprocess, shutil
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree

if not __debug__:
    raise RuntimeError("Verification requires assertions. Remove -O or PYTHONOPTIMIZE.")
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[k] = '1'
# Some host sessions inherit a different interpreter's site-packages.
GPT = Path(__file__).resolve().parents[1]
sys.path[:] = [p for p in sys.path if p not in os.getenv('PYTHONPATH','').split(os.pathsep)]
sys.path[:0] = [str(GPT / 'src' / part) for part in ('features', 'models')]
import numpy as np
import pandas as pd
import sklearn
from scipy.spatial.transform import Rotation
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.linear_model import Ridge
from scipy.special import expit
from sim62_features import get_episode, IDS, TRACE
from sim62_models import train_scores, predict

RAW = GPT.parent / '26_2_machinelearning_2nd_data'
NAMES = IDS + TRACE
ARM = 'sh_p sh_r sh_y el_p wr_y wr_p wr_r'.split()
FINGERS = 'thumb thumb_aux index middle ring pinky'.split()
MIRROR = [1,-1,-1,1,-1,1,-1] + [1]*6
METRICS = 'tp fn tn fp recall specificity precision failure_precision f1 f2 ba accuracy auc ap mcc'.split()
def close(a,b,tol=2e-10):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol,equal_nan=True)
def load(file):
    return json.loads(file.read_text(encoding='utf8'))
def csv(path):
    return pd.read_csv(path, float_precision='round_trip')
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def fk_reference(q,robot):
    """Compute right arm transforms from the actual model file, independently of sim62_fk."""
    T = np.repeat(np.eye(4)[None],len(q),0)
    for j,name in enumerate(ARM+['hand']):
        joint = robot.find("joint[@name='r_"+name+"']")
        origin = joint.find('origin')
        H = np.eye(4)
        H[:3,3] = np.fromstring(origin.get('xyz'),sep=' ')
        H[:3,:3] = Rotation.from_euler('xyz',np.fromstring(origin.get('rpy'),sep=' ')).as_matrix()
        T = T @ H
        if j < 7:
            axis = np.fromstring(joint.find('axis').get('xyz'),sep=' ')
            T[:,:3,:3] = T[:,:3,:3] @ Rotation.from_rotvec(q[:,j,None]*axis).as_matrix()
    return T[:,:3,3], T[:,:3,:3]

def reference(d, row, robot):
    st = d.filter(regex='^observation[.]state[.]right_').to_numpy()
    ac = d[['action.right_'+k for k in FINGERS]].to_numpy()
    f = st[:,2:5]
    t = d.timestamp.to_numpy()
    cmd = ac[:,2:].mean(axis=1)
    groups = []
    for j,c in enumerate(cmd):
        if c >= 1:
            if not groups or j - groups[-1][-1] > 6:
                groups.append([])
            groups[-1].append(j)
    valid = [a for a in groups if len(a)>=8]
    g,e = valid[-1][0],valid[-1][-1]+1
    assert (g,e,len(valid)) == (row.grip,row.event,row.bouts)
    H,L = np.arange(e-6,e), np.arange(g+5,g+13)
    a,b = e-1,e+3
    m,n = np.median(f[H],axis=0),np.median(f[L],axis=0)
    target = .7*np.median(f[H].mean(axis=1))
    pos = [i for i in range(e,e+13) if f[i].mean()<=target]
    u = min(pos,default=e+12)
    assert u==row.open70 and int(not pos)==row.clipped
    p,r = fk_reference(d[['observation.state.r_'+k for k in ARM]].to_numpy(),robot)
    rot = Rotation.from_matrix(r)
    change = np.degrees((rot[1:]*rot[:-1].inv()).magnitude())
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(r[:,2],r[g+7,2]),axis=1),
                                  r[:,2]@r[g+7,2]))
    dt = t[b]-t[a]
    speed = (p[b]-p[a])/dt
    contact = p+rot.apply([.05,0,.08])
    diff = f[:,0]-f[:,2]
    x = [sum(max(v-.9,0) for v in f[H].ravel())/18,
         np.median(abs(f[H,0]-f[H,1])), np.median(abs(f[H,1]-f[H,2])),
         np.median(st[H,0]), np.linalg.norm(n-m), np.std(f[e+4]-m), angle[e],
         np.degrees(np.arcsin(r[e,2,2])), sum(change[a:b])/dt,p[e,2]*1000,
         speed[2],np.hypot(*speed[:2]),sum(change[g+3:g+12]),
         abs(f[L[1:]]-f[L[:-1]]).mean(),np.median((ac[H,2:5]-f[H]).mean(axis=1)),
         t[u]-t[e],abs(np.median(diff[L])-np.median(diff[H])),
         np.linalg.norm(contact[b]-contact[a])/dt]
    signals = [*f.T, st[:,0], st[:,1], st[:,5], 1000*p[:,2], angle, cmd]
    return np.r_[x,np.concatenate([v[e-6:e+9] for v in signals])]

def mirror(d):
    result = d.copy()
    for source in ('observation.state.','action.'):
        right = [source+'r_'+i for i in ARM]+[source+'right_'+i for i in FINGERS]
        left = [source+'l_'+i for i in ARM]+[source+'left_'+i for i in FINGERS]
        for r,l,s in zip(right,left,MIRROR):
            for new,old in [(r,l),(l,r)]:
                result[new] = d[old] if s>0 else d[old].map(lambda x:x[1:] if x.startswith('-') else '-'+x)
    return result

def check_video(item):
    path,t = item
    # PTS may arrive out of order in the coded bitstream. Sort to presentation order.
    output = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','packet=pts_time','-of','csv=p=0',str(path)],timeout=30)
    pts = np.sort(np.fromstring(output.decode('ascii'),sep='\n'))
    assert len(pts)==len(t) and np.all(np.diff(pts)>0),path.name
    error = float(max(abs(pts-t)))
    assert error < 1e-6,path.name
    return error

def audit_sources(run, base, F, policy, report):
    root = ElementTree.parse(GPT.parent/'urdf_alice_m1/alice_m1_urdf/alice_m1.urdf').getroot()
    audit = csv(run/'events.csv').set_index('episode',verify_integrity=True)
    manifest = csv(run/'raw_hash.csv').set_index('path',verify_integrity=True)
    assert len(manifest)==86 and len(audit)==len(base)==43
    files = [p for kind in ('data/*/*.csv','video/*/*.mp4') for p in RAW.glob(kind)]
    assert {p.relative_to(RAW).as_posix() for p in files}==set(manifest.index)
    assert all(digest(p)==manifest.at[p.relative_to(RAW).as_posix(),'sha256'] for p in files)
    assert list(base.index)==list(audit.index)
    assert audit.groupby(['scene','y']).size().to_dict()=={('A',1):9,('A',0):9,('B',1):8,('B',0):17}
    windows = csv(run/'windows.csv').set_index(['episode','shift'],verify_integrity=True)
    assert len(windows)==129
    by_hand = {h:[] for h in ('left','right')}
    checks = []
    err = np.zeros(len(NAMES))
    hz = []
    with tempfile.TemporaryDirectory(dir=run,prefix='audit_') as tmp:
        for i,row in audit.iterrows():
            path,video = RAW/row.csv,RAW/row.video
            assert video.stem==path.stem and int(path.stem.split('_')[-1])==i
            assert video.parent.name==path.parent.name==('success' if row.y else 'fail')
            assert (row.scene,row.y)==tuple(base.loc[i,['scene','y']]) and row.hand=='right'
            d = pd.read_csv(path)
            assert d.shape==(row.n,57) and np.isfinite(d.values).all()
            assert d.columns.tolist()==(run/'header.txt').read_text(encoding='utf8').strip().split(',')
            assert d.episode_index.eq(i).all() and list(d.frame_index)==list(range(len(d)))
            t = d.timestamp.to_numpy()
            close(np.diff(t),1/row.hz)
            assert np.all(np.diff(t)>0)
            hz.append(round(row.hz,2))
            checks.append((video,t))
            original = base.loc[i,NAMES].to_numpy(float)
            ref = reference(d,row,root)
            close(original,ref,3e-6)
            err=np.maximum(err,abs(original-ref))
            for shift in (-1,0,1):
                out,meta = get_episode(path,shift)
                assert meta['event']==row.event+shift and list(out)==NAMES
                close(windows.loc[(i,shift),NAMES].to_numpy(float),list(out.values()))
                if not shift:
                    close(original,list(out.values()))
            # Preserve decimal strings. Remove all four indices and permute 53 columns.
            anon = pd.read_csv(path,dtype=str).drop(columns=['index','frame_index','episode_index','task_index'])
            for h,df in [('right',anon),('left',mirror(anon))]:
                new = Path(tmp)/('unseen.csv' if h=='right' else 'anonymous.csv')
                df.sample(frac=1,axis=1,random_state=0).to_csv(new,index=False)
                x,meta = get_episode(new)
                assert meta['hand']==h and meta['event']==row.event
                close(original,list(x.values()))
                by_hand[h].append(list(x.values()))
    for h,z in by_hand.items():
        loaded = {}
        for name,m in F.items():
            loaded[name]=predict(np.asarray(z),m,loaded)
        if h=='left':
            scores = loaded
        else:
            for name,cut in policy.values():
                close(loaded[name],scores[name])
                assert ((loaded[name]>=cut)==(scores[name]>=cut)).all()
    report['sources'] = dict(csv=43,video=43,frames=int(audit.n.sum()),hashes=86,
        success=17,fail=26,hz={str(k):hz.count(k) for k in sorted(set(hz))},
        anonymous_right=43,synthetic_left=43,shuffled_columns=53,
        feature_replays=129,independent_xml_fk_and_equations_max_delta=float(err.max()),
        largest_error_feature=NAMES[int(np.argmax(err))],
        note='Synthetic left mirrors arm angles and swaps fingers. This tests the implementation only.')
    if (run/'video/video.csv').is_file():
        v=csv(run/'video/video.csv').set_index('episode',verify_integrity=True).loc[audit.index]
        assert (v[['scene','y','n']]==audit[['scene','y','n']]).all().all()
        assert list(v.file)==[Path(f).name for f in audit.video]
        assert v.blind.nunique()==43 and set(v.blind)==set(csv(run/'video/blind.csv').blind)
        assert (np.where(v.red_area_sum>v.green_area_sum,'A','B')==audit.scene).all()
        close(v.fps,audit.hz)
        assert shutil.which('ffprobe'),'ffprobe is required to validate raw video presentation times'
        with ThreadPoolExecutor(max_workers=3) as pool:
            errors=list(pool.map(check_video,checks))
        close(v.max_pts_delta_s,errors,1e-8)
        report['video']=dict(ffprobe_files=43,max_pts_error_s=max(errors),
            color_vs_scene_matches=43,method='Cross-check video reviewer red/green pixel sums and blind IDs')
    else:
        report['video']='File names and input hashes only. Detailed video audit in shared exp62.'

def independent_metrics(y,p,s):
    """Use all pairwise rankings and precision at each positive (ties included)."""
    tp = int((y & p).sum())
    fp = int(p.sum())-tp
    fn = int(y.sum())-tp
    tn = len(y)-tp-fp-fn
    r,t = tp/(tp+fn), tn/(tn+fp)
    pos,neg = s[y==1],s[y==0]
    cmp = pos[:,None]-neg
    auc = ((cmp>0).sum()+.5*(cmp==0).sum())/cmp.size
    ap = ((pos>=pos[:,None]).sum(1)/(s>=pos[:,None]).sum(1)).mean()
    mcc = (tp*tn-fp*fn)/max(1,np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
    return [tp,fn,tn,fp,r,t,tp/max(1,tp+fp),tn/max(1,tn+fn),2*tp/(2*tp+fp+fn),
            5*tp/(5*tp+fp+4*fn),(r+t)/2,(tp+tn)/len(y),auc,ap,mcc]

def metrics(run,oof,report):
    group = ['test','repeat','scene','model']
    fkeys = ['repeat','fold','model']
    checks=[]
    def recalc(data,keys):
        rows = []
        for i,(idx,chunk) in enumerate(data.groupby(keys,sort=False)):
            y,p,s = (chunk[c].to_numpy() for c in ['y','pred','score'])
            row = independent_metrics(y,p,s)
            if i%137==0:
                close(row[-3:],[roc_auc_score(y,s),average_precision_score(y,s),matthews_corrcoef(y,p)])
                checks.append(1)
            rows.append([*idx,*row])
        return pd.DataFrame(rows,columns=keys+METRICS)
    allrows = recalc(oof.assign(scene='all'),group)
    byscene = recalc(oof[oof.test.isin(['main','joint','loo'])],group)
    repeated = pd.concat([allrows,byscene])
    byfold = recalc(oof[oof.test=='main'],fkeys)
    def check(frame,path,keys,atol=2e-10):
        expected = frame.set_index(keys,verify_integrity=True).sort_index()
        saved = csv(run/path).set_index(keys,verify_integrity=True).sort_index()
        assert expected.index.equals(saved.index) and set(expected.columns)==set(saved.columns)
        close(expected.to_numpy(float),saved[expected.columns].to_numpy(float),atol)
    check(repeated,'oof_metrics.csv',group)
    check(byfold,'cv_metrics.csv',fkeys)
    skeys = ['test','scene','model']
    summary=[]
    for idx,chunk in repeated.groupby(skeys):
        arr=chunk[METRICS].to_numpy()
        sd = arr.std(0,ddof=1) if len(arr)>1 else np.full(len(METRICS),np.nan)
        vals = np.stack([arr.mean(0),sd,np.median(arr,axis=0),arr.min(0),arr.max(0)],axis=1)
        summary.append([*idx,*vals.ravel()])
    columns = skeys + [k+'_'+t for k in METRICS for t in ['mean','std','median','min','max']]
    check(pd.DataFrame(summary,columns=columns),'summary.csv',skeys,1e-8)
    report['metrics']=dict(oof_rows=len(oof),repeat_groups=len(repeated),fold_groups=len(byfold),
        summary_groups=len(summary),metrics=METRICS,independent_auc_ap='pairwise, ties grouped',
        sklearn_auc_ap_mcc_groups=len(checks),summary='mean, sample SD, median, min, max')

def regenerate_splits(base):
    ids=base.index.to_numpy()
    for tag in ['main','joint','withinA','withinB']:
        subset = base if tag in ['main','joint'] else base[base.scene==tag[-1]]
        y = subset.scene+subset.y.astype(str) if tag=='joint' else subset.y
        n = 4 if tag.startswith('within') else 6
        rng = np.random.RandomState(0)
        for rep in range(10):
            kfold=StratifiedKFold(n_splits=n,shuffle=True,random_state=rng)
            for fold,(tr,te) in enumerate(kfold.split(subset,y),1):
                yield (tag,rep,fold), (subset.index[tr].tolist(), subset.index[te].tolist())
    for j,ep in enumerate(ids,1):
        yield ('loo',0,j), (ids[ids!=ep].tolist(),[ep])
    for a,b in [('A','B'),('B','A')]:
        yield (a+'to'+b,0,1), (ids[base.scene==a].tolist(),ids[base.scene==b].tolist())

def reselect(V, truth, scene, cfg):
    """Regenerate choices independently from the inner predictions, including tie breaks."""
    choices={}
    ranked={}
    for model,series in V.items():
        x = series.to_numpy()
        if model in ['center','modes']:
            choices[model+'_q20']=(model,np.percentile(x[truth==1],20))
        else:
            choices[model+'_fixed']=(model,.50)
        u = sorted(x)
        thresholds = [0.] + [(a+b)/2 for a,b in zip(u,u[1:])] + [1.00000001]
        ranks = []
        for cut in thresholds:
            yes = x>=cut
            tp = int(yes[truth==1].sum())
            fp = int(yes[truth==0].sum())
            fn = int(truth.sum())-tp
            r = tp/(tp+fn)
            t = (len(x)-tp-fn-fp)/(len(x)-tp-fn)
            p = tp/max(1,tp+fp)
            regional = []
            for s in np.unique(scene):
                pos,neg = (scene==s)&(truth==1),(scene==s)&(truth==0)
                if pos.any() and neg.any():
                    regional.append((yes[pos].mean()+(~yes[neg]).mean())/2)
            f1 = 2*tp/(2*tp+fn+fp)
            f2 = 5*tp/(5*tp+4*fn+fp)
            E = ((r+t)/2+f1+f2+min(regional))/4
            scores = {role: (r,t,p) if t>=limit else (-1.,)
                      for role,limit in zip('ABC',[.7,.8,.9])}
            scores['D']=(1,r,t,p) if p>=.8 else (0,p,r)
            scores['E']=(E,)
            ranks.append(scores)
        for role in 'ABCDE':
            best = max(range(len(thresholds)),key=lambda j:ranks[j][role])
            ranked[model,role]=(ranks[best][role],thresholds[best])
            if role=='E' or model in cfg['pool']:
                choices[model+'_'+role]=(model,thresholds[best])
    simple = (['grip','contact','physics','couple'] if cfg['experiment'].startswith('exp62')
              else ['duo_ridge','release_ridge','trio_ridge','four_ridge'])
    for prefix,subset in [('simple',simple),('single',[k for k in V if k.startswith('s_')]),('select',cfg['pool'])]:
        for role in 'ABCDE':
            best=max(subset,key=lambda name:ranked[name,role][0])
            choices[prefix+'_'+role]=(best,ranked[best,role][1])
    return choices

def recalculate_inner(X,base,train,parts,cfg,replay):
    tr = np.array(train)
    y = base.loc[tr,'y'].to_numpy()
    n = min(5,min(np.bincount(y)))
    assert len(parts)==n and sorted(sum(parts,[]))==sorted(train)
    out = pd.DataFrame(index=tr,columns=cfg['specs'],dtype=float)
    for (a,b),part in zip(StratifiedKFold(n,shuffle=True,random_state=0).split(tr,y),parts):
        assert tr[b].tolist()==part and set(tr[a]).isdisjoint(part)
        if replay:
            v,_ = train_scores(X.loc[tr[a]].values,y[a],X.loc[part].values,cfg['specs'],NAMES)
            out.loc[part] = v
    if replay:
        assert np.isfinite(out.values).all()
        return out,reselect(out,y,base.loc[tr,'scene'].to_numpy(),cfg)

def check_choices(expected,observed):
    assert set(observed)==set(expected)
    for k,(m,c) in expected.items():
        assert observed[k][0]==m,(k,m,observed[k])
        close(c,observed[k][1])

def predictions(run,base,oof,model,cfg,report):
    # Match decimal parsing at training time. Round-trip parsing is used for reported scores.
    X = pd.read_csv(run/'features.csv').set_index('episode')[NAMES]
    y = base.y.to_numpy()
    assert (X.index==base.index).all() and list(X.columns)==model['features']==NAMES
    specs=cfg['specs']
    assert list(specs)==list(model['models'])
    assert cfg['params']['augmentation'] is False
    assert not set(NAMES) & {'y','episode','scene','index','timestamp','frame_index','episode_index'}
    for k,v in specs.items():
        assert set(v['features'])<=set(NAMES)
        if v['method']!='vote':
            assert [NAMES[j] for j in model['models'][k]['idx']]==v['features']
    refit,policy = recalculate_inner(X,base,list(base.index),model['inner_valid'],cfg,True)
    recorded = csv(run/'refit_inner.csv').set_index('episode')
    assert recorded.index.equals(refit.index) and list(recorded)==list(refit)
    close(recorded.to_numpy(),refit.to_numpy())
    check_choices(policy,model['policies'])
    full,_ = train_scores(X.values,y,X.values,specs,NAMES)
    loaded = {}
    for j,(name,entry) in enumerate(model['models'].items()):
        loaded[name] = predict(X.values,entry,loaded)
        close(loaded[name],full[:,j])
        if entry['kind']=='ridge':
            xx=X[specs[name]['features']].values
            z=np.clip((xx-xx.mean(0))/np.maximum(xx.std(0),1e-6),-3,3)
            w=len(y)/(2*np.bincount(y)[y])
            m=Ridge(alpha=4,fit_intercept=True).fit(z,2*y-1,sample_weight=w)
            close(expit(2*m.predict(z)),loaded[name])
    ids = set(base.index)
    assert set(oof.episode)==ids and set(oof.model)==set(policy)
    assert not oof.duplicated(['test','repeat','model','episode']).any()
    assert ((oof.score>=oof.threshold)==oof.pred).all() and set(oof.pred)=={0,1}
    assert np.isfinite(oof[['score','threshold']].to_numpy()).all()
    assert (oof.scene==oof.episode.map(base.scene)).all() and (oof.y==oof.episode.map(base.y)).all()
    parts = load(run/'splits.json')
    protocols = dict(regenerate_splits(base))
    saved = {(p['test'],p['repeat'],p['fold']):p for p in parts}
    assert set(saved)==set(protocols) and len(parts)==len(protocols)==245
    groups = oof.groupby(['test','repeat','fold'])
    assert set(groups.groups)==set(saved)|{(s,r,f) for t,r,f in saved if t=='main' for s in ['shift-1','shift+1']}
    assert (groups[['model','episode']].nunique().model==len(policy)).all()
    windows = pd.read_csv(run/'windows.csv')
    shifts={h:windows[windows['shift']==h].set_index('episode')[NAMES] for h in [-1,1]}
    replayed=[]
    inner_count=0
    for key,(tr,te) in protocols.items():
        rec=saved[key]
        assert rec['train']==tr and rec['valid']==te and not set(tr)&set(te)
        tag,rep,fold=key
        replay=(rep==0 and fold==1) or key==('main',9,6)
        inner_count+=len(rec['inner_valid'])
        proof = recalculate_inner(X,base,tr,rec['inner_valid'],cfg,replay)
        chunk=groups.get_group(key)
        assert set(chunk.episode)==set(te) and len(chunk)==len(te)*len(policy)
        pairs=chunk[['model','fitted','threshold']].drop_duplicates()
        assert len(pairs)==len(policy)
        observed={k:(m,v) for k,m,v in pairs.itertuples(index=False,name=None)}
        if replay:
            check_choices(proof[1],observed)
            replayed.append(list(key))
        S,fitted=train_scores(X.loc[tr].values,base.loc[tr,'y'].to_numpy(),X.loc[te].values,specs,NAMES)
        col=np.array([list(specs).index(m) for m in chunk.fitted])
        row=np.array([te.index(i) for i in chunk.episode])
        close(chunk.score.to_numpy(),S[row,col])
        if tag=='main':
            for offset in [-1,1]:
                alt=groups.get_group((f'shift{offset:+d}',rep,fold))
                assert alt[['episode','model','fitted','threshold']].reset_index(drop=True).equals(
                    chunk[['episode','model','fitted','threshold']].reset_index(drop=True))
                scores={}
                Z=shifts[offset].loc[te].values
                for k,item in fitted.items():
                    scores[k]=predict(Z,item,scores)
                close(alt.score.to_numpy(),np.column_stack(list(scores.values()))[row,col])
    report['split_and_model']=dict(outer=len(parts),inner_partitions=inner_count,shared_split_seed=0,
        outer_scores_replayed=len(protocols),shifted_outer_score_groups=120,
        inner_thresholds_replayed=replayed,all_refit_thresholds=True,
        policies=len(policy),final_models_loaded=len(loaded),
        sklearn_ridge_full=sum(m['kind']=='ridge' for m in model['models'].values()),
        augmentation=False,train_valid_episode_overlap=0,
        scope='All outer scores refitted using the model API. Threshold selection independently implemented for listed folds and final refit.')

def main(run):
    cfg = load(run/'batch_config.json')
    model = load(run/'model.json')
    assert cfg==model['config']==load(GPT/'experiments'/(cfg['experiment']+'.json'))
    assert cfg['n']==43 and cfg['excluded']==0
    base=csv(run/'features.csv').set_index('episode',verify_integrity=True)
    oof=csv(run/'oof_predictions.csv')
    report = dict(experiment=cfg['experiment'],versions=dict(python=sys.version.split()[0],sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__))
    print('Replaying split, threshold and model checks',flush=True)
    predictions(run,base,oof,model,cfg,report)
    print('Checking raw data, event, FK, blinded and mirrored inputs',flush=True)
    audit_sources(run,base,model['models'],model['policies'],report)
    print('Recalculating confusion matrices, AUC, AP and repeat summaries',flush=True)
    metrics(run,oof,report)
    report['files_sha256']={p:digest(run/p) for p in ['batch_config.json','features.csv','model.json','splits.json','oof_predictions.csv','oof_metrics.csv','cv_metrics.csv','summary.csv','refit_inner.csv','raw_hash.csv','windows.csv','events.csv']}
    report['script_sha256']=digest(Path(__file__))
    report['status']='passed'
    (run/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print('PASS',cfg['experiment'],report['metrics'])

if __name__=='__main__':
    main(Path(sys.argv[1]))


