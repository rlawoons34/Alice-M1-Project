"""Audit the exp64 deliverables, archive the code and test a clean copy. Run from GPT."""
from pathlib import Path
import io,sys,platform,hashlib,datetime,json,shutil,zipfile,re,tempfile,subprocess
import numpy as np,pandas as pd
import sklearn,joblib,scipy,matplotlib,PIL
from PIL import Image
from xml.etree import ElementTree as ET
from urllib.parse import unquote
r=Path(sys.argv[1]).resolve(); replay=Path(sys.argv[2]).resolve()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
def allfiles(root):
    return sorted([p for p in root.rglob('*') if p.is_file() and 'qa' not in p.relative_to(root).parts and '__pycache__' not in p.parts and p.suffix!='.zip'])
def stamp():return datetime.datetime.now().astimezone().isoformat()
def csv(f):return pd.read_csv(r/f,float_precision='round_trip')
cfg=load(r/'batch_config.json');exp=cfg['experiment'];log=exp+'__run.json'
assert exp.startswith('exp64__3feat') and cfg==load(Path('experiments')/(exp+'.json'))
assert r!=replay and replay.parent==r.parent and load(replay/'batch_config.json')==cfg
archive=r/'code'
parts=[*Path('src').glob('*/sim64*.py'),*Path('tests').glob('sim64*.*'),Path('experiments')/(exp+'.json'),Path('docs/analysis/sim64/protocol.md')]
parts += [Path(z) for z in ['src/features/sim62_features.py','src/features/sim62_fk.py','src/training/sim62_train.py','src/models/sim62_models.py','src/visualization/sim62_render.ps1','tests/sim62_verify.py']]
for f in parts:
    dest=archive/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dest)
versions={k:m.__version__ for k,m in zip('numpy pandas scipy scikit-learn joblib matplotlib pillow'.split(),[np,pd,scipy,sklearn,joblib,matplotlib,PIL])}
(archive/'requirements.txt').write_text('\n'.join(k+'=='+v for k,v in versions.items())+'\n',encoding='utf8')
versions['python']=platform.python_version()
code={f.relative_to(r).as_posix():sha(f) for f in allfiles(archive)}
cv=load(r/'cv_verification.json'); assert cv['verified'] and all(sha(r/f)==value for f,value in cv['hashes'].items())
assert sha(r/'features.csv')==load(r/'geometry/source.json')['sha256']
compared={q.name:sha(q) for q in replay.glob('*.csv')}
assert len(compared)==22 and all(sha(r/k)==h for k,h in compared.items())
assert load(r/'model.json')==load(replay/'model.json') and load(r/'splits.json')==load(replay/'splits.json')
files=allfiles(replay)
rec=dict(**cfg,run_id=replay.name,finished=stamp(),status='verified_replay',purpose='CSV 반올림 동점 처리 보완 후 분할·전체 훈련·경계 재계산',primary=r.name,
         versions=versions,commands=['python -B src/training/sim64_train.py '+replay.relative_to(Path.cwd()).as_posix(),'python -B src/comparison/sim64_planes.py '+replay.relative_to(Path.cwd()).as_posix()],
         file_hashes={f.name:sha(f) for f in files if f.name!=log},identical_csv=compared,source_hashes=code,main_scores=csv('comparison.csv').query("role=='B'").to_dict('records'))
dump(replay/log,rec)
check=load(r/'interactive/browser_qa.json');assert check['ok'] and not check['network'] and not check['errors'] and check['html_sha256']==sha(r/'interactive/index.html')
assert len(check['models'])==28
df=csv('oof_predictions.csv');sub=df.query("test=='main'")
assert len(df)==375648 and len(sub)==168*430
comp=csv('comparison.csv').set_index('model')
m=load(r/'model.json'); assert set(m['policies'])==set(comp.index) and len(m['keys'])==39
assert m['features']==[f['feature_id'] for f in cfg['features']]==['tilt_change','lift_turn','unwind']
assert set(sub.model)==set(m['policies'])
for method,qs in sub.groupby('model'):
    assert len(qs)==430 and qs.episode.nunique()==43
    assert np.array_equal(qs.score>=qs.threshold,qs.pred)
    assert np.isclose((qs.pred==qs.y).mean(),comp.at[method,'accuracy'])
folds=csv('cv_metrics.csv');metrics=csv('oof_metrics.csv')
for n,idx in sub.groupby(sub.model.str[:-2]):
    dest=r/'three'/n;dest.mkdir(parents=True,exist_ok=True)
    models=sorted(idx.model.unique())
    dump(dest/'model_config.json',dict(group=n,features=m['features'],params=cfg['params'],grid=cfg['groups'][n],settings={k:cfg['specs'][k] for k in cfg['groups'][n]},policies={k:m['policies'][k] for k in models},split='main',folds='../../splits.json'))
    idx.to_csv(dest/'oof_predictions.csv',index=False)
    folds[folds.model.isin(models)].to_csv(dest/'cv_metrics.csv',index=False)
    metrics[(metrics.model.isin(models))&(metrics.test=='main')].to_csv(dest/'oof_metrics.csv',index=False)
    comp.loc[models].to_csv(dest/'summary.csv')
    for f,s in idx.groupby('fold'):
        folder=dest/('fold_'+str(f));folder.mkdir(exist_ok=True)
        s.to_csv(folder/'oof_predictions.csv',index=False)
scatter=next((r/'scatter').glob('*/scatter_points.csv'));sc=pd.read_csv(scatter)
assert len(sc)==24*430 and sc.episode.nunique()==43
assert sc.groupby('model').error.sum().to_dict()==(sub.pred!=sub.y)[sub.model.str.endswith('_B')].groupby(sub.model).sum().to_dict()
idx=pd.read_csv(scatter.parent/'pair_index.csv')
assert len(idx)==72 and idx.points.eq(43).all() and idx.errors_total.eq(idx.model.map(sc.groupby('model').error.sum())).all()
for p in allfiles(r):
    if p.suffix=='.png':
        with Image.open(p) as im:im.verify()
    if p.suffix=='.svg':assert ET.parse(p).getroot().tag.endswith('svg')
    if p.suffix=='.json':load(p)
# Compare exact percentages/typeset values in the full report B table
report=(r/'report.md').read_text(encoding='utf8')
rows=[s for s in report.splitlines() if s.endswith('/10|') and s.startswith('|')]
order='saturate rank equal anchor blend lda logit1 sign logit cone ridge svm rbf kernel oblique tree1 tree select'.split()
for row,k in zip(rows[:18],order,strict=True):
    z=comp.loc[k+'_B'];assert [f'{z[c]*100:.1f}%' for c in ['recall','specificity','precision','ba']]==row.split('|')[2:6] and row.split('|')[6]==str(z.meet_B)+'/10',row
verify=dict(verified=True,cv='cv_verification.json',inference=load(r/'inference_check.json'),browser='interactive/browser_qa.json',browser_choices=len(check['models']),geometry=load(r/'geometry/source.json')['optimal_errors'],render=load(r/'render_check.json'),replay_id=replay.name,identical_csv=compared,identical_policy_and_split=True,report_B_rows=18,scatter_oof=len(sc),procedures=168,outer_predictions=len(df),original_feature_delta=load(r/'source_check.json')['max_delta'])
dump(r/'verification.json',verify)
fields=['recall','specificity','precision','ba','ba_sd','f1','f2','accuracy','auc','ap','mcc','macro_f1','meet_B']
record=dict(**cfg,run_id=r.name,started_local=r.name,finish_local=stamp(),timezone='Asia/Seoul',status='verified',code_hashes=code,environment=versions,
            commands=['python -B src/training/sim64_train.py '+r.relative_to(Path.cwd()).as_posix(),'python -B tests/sim64_cv.py '+r.relative_to(Path.cwd()).as_posix(),'python -B tests/sim64_inference.py '+r.relative_to(Path.cwd()).as_posix()],
            notes='Sim 9.31/9.37/9.43 Hz = 25/2/16. Midrank ties within 1e-12. No original edits. Historical feature and model choices not nested. Primary candidate screen exploratory.',
            thresholds=m['policies'],actual_scores=comp[fields].to_dict('index'),grid='search.csv',final_model='model.joblib',recommendations={'stable':'equal_B','research':'saturate_B','success':'rank_A','precision':'no D mean pass','demo':'no change'},
            results={p.relative_to(r).as_posix():sha(p) for p in allfiles(r) if p.name not in (log,'archive_check.json')})
dump(r/log,record)
paths=load(r/log)['results'];assert all((r/k).is_file() and sha(r/k)==h for k,h in paths.items())
bad=[]
for p in r.rglob('*.md'):
    for target in re.findall(r'\]\(([^)\n]+)\)',p.read_text(encoding='utf-8-sig')):
        if target.startswith(('https://','http://','#')):continue
        a=(p.parent/unquote(target.split('#')[0])).resolve()
        if not a.is_file() or not a.is_relative_to(r):bad.append((p.name,target))
assert not bad,bad
zpath=r/'ALICE_M1_Sim64.zip'
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in list(paths)+[log]:z.write(r/f,f)
with zipfile.ZipFile(zpath) as z:
    assert z.testzip() is None and len(z.namelist())==len(paths)+1
    assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in paths.items())
    with tempfile.TemporaryDirectory(dir=r) as tmp:
        root=Path(tmp)
        for k in z.namelist():
            if k.startswith('code/') or k=='model.joblib':z.extract(k,tmp)
        src=Path('../26_2_machinelearning_2nd_data/data/success/episode_000049.csv')
        inp=root/'anonymous.csv'
        frame=pd.read_csv(src,dtype=str)
        frame[[c for c in frame if c=='timestamp' or c.startswith(('action.','observation.state.'))]].to_csv(inp,index=False)
        ans=json.loads(subprocess.check_output([sys.executable,'-B','code/src/models/sim64_predict.py',inp.name,'.','--policy','saturate_B'],cwd=tmp))
        assert ans['prediction']==1 and abs(ans['score']-.64477372384267)<1.e-10
    report=dict(file=zpath.name,sha256=sha(zpath),files=len(z.namelist()),bytes=zpath.stat().st_size,crc='pass',hashes='pass',clean_inference=ans,checked=stamp())
dump(r/'archive_check.json',report)
print(report)
