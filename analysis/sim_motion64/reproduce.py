"""Rebuild exp64 from the repository's 43 simulation CSVs without videos or earlier experiment folders."""
from pathlib import Path
import sys
import argparse
import json

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code/src/training'))
import sim64_train as training
import sim64_models as models
import numpy as np
import pandas as pd
import joblib
from sim62_features import get_episode

def extract(source, table):
    files = sorted(source.glob('*/*.csv'), key=lambda p: p.name)
    if len(files) != len(table):
        raise ValueError(f'Expected {len(table)} Sim CSVs under {source}, got {len(files)}')
    rows = []
    for f, example in zip(files, table.itertuples(), strict=True):
        if f.name != f'episode_{example.episode:06d}.csv' or f.parent.name != ('success' if example.y else 'fail'):
            raise ValueError(f'Unexpected dataset entry {f}')
        # Only the joint/time columns are used for inference. File names above check the reference split.
        feat, event = get_episode(f)
        rows.append([feat[name] for name in models.NAMES])
    np.testing.assert_allclose(np.array(rows), table[models.NAMES].values, atol=1e-12, rtol=0)
    # Follow the original experiment's recorded CSV precision.
    return table[models.NAMES].values

def validate_main(x, labels, scene, ids):
    ref = pd.read_csv(ROOT/'oof_predictions.csv', float_precision='round_trip')
    ref = ref[ref.test=='main'].set_index(['repeat','model','episode']).sort_index()
    counts = 0
    for tag,rep,fold,tr,te in training.old.folds(labels,scene):
        if tag!='main':
            break
        fitted,_,selection,_ = training.nested(x[tr],labels[tr],scene[tr])
        scores = models.predictall(fitted,x[te])
        for name,(index,t,_) in selection.items():
            held = ref.loc[(rep,name)].loc[ids[te]]
            np.testing.assert_array_equal(held.fold, np.full(len(te),fold))
            np.testing.assert_array_equal(held.y,labels[te])
            np.testing.assert_array_equal(held.fitted,np.full(len(te),training.KEY[index]))
            np.testing.assert_allclose(held.threshold,t,atol=1e-9,rtol=0)
            np.testing.assert_allclose(held.score,scores[:,index],atol=1e-9,rtol=0)
            np.testing.assert_array_equal(held.pred, scores[:,index]>=t)
            counts += len(te)
    if counts != len(ref) or counts != 72240:
        raise AssertionError(counts)
    print('Verified main OOF decisions:',counts)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT.parents[1]/'dataset/26_2_machinelearning_2nd_data_sim')
    p.add_argument('--check-cv',action='store_true',help='Replay all 60 main folds and verify settings, thresholds, scores and decisions')
    p.add_argument('--out',type=Path,default=ROOT/'output')
    args=p.parse_args()
    table=pd.read_csv(ROOT/'features.csv')
    x=extract(args.data,table)
    labels,scene=table.y.values,table.scene.values
    if args.check_cv:
        validate_main(x,labels,scene,table.episode.values)
    fitted,_,selection,_=training.nested(x,labels,scene)
    metadata=json.loads((ROOT/'model.json').read_text(encoding='utf8'))
    if metadata['features']!=models.NAMES or set(selection)!=set(metadata['policies']):
        raise ValueError('Unexpected model manifest')
    ref=pd.read_csv(ROOT/'refit_predictions.csv',float_precision='round_trip')
    scores=models.predictall(fitted,x)
    for name,(index,t,_) in selection.items():
        key,cut=metadata['policies'][name]
        if key!=training.KEY[index]:
            raise ValueError(f'Selected setting differs for {name}')
        np.testing.assert_allclose(cut,t,atol=1e-9,rtol=0)
        q=ref[ref.model==name].sort_values('episode')
        np.testing.assert_allclose(q.score,scores[:,index],atol=1e-9,rtol=0)
        np.testing.assert_array_equal(q.pred,scores[:,index]>=t)
        metadata['policies'][name]=[key,float(t)]
    args.out.mkdir(parents=True,exist_ok=True)
    dest=args.out/'model.joblib'
    joblib.dump(dict(**metadata,models=fitted),dest,compress=3)
    check=models.load_bundle(args.out)
    np.testing.assert_allclose(models.predictall(check['models'],x),scores,rtol=0,atol=1e-12)
    print('Verified CSVs:',len(table),'policies:',len(selection),'saved',dest)

if __name__=='__main__':
    main()
