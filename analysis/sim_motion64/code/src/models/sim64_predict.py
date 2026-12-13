"""Sim only. Predict one complete CSV with an explicitly trusted model bundle."""
from pathlib import Path
import sys,json,argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'features'))
from sim62_features import get_episode
import sim64_models as M
def infer(path,bundle,policy='equal_B'):
    feat,e=get_episode(path)
    assert bundle['features']==M.NAMES
    X=np.array([[feat[n] for n in M.NAMES]])
    k,t=bundle['policies'][policy]
    m=bundle['models'][k]; s=float(M.score(m,X)[0])
    result=dict(policy=policy,setting=k,hand=e['hand'],grip=e['grip'],opening=e['event'],hz=e['hz'],
         features=dict(zip(M.NAMES,X[0].tolist())),score=s,threshold=t,prediction=int(s>=t),
         decision='성공' if s>=t else '실패',note='Sim 전용. 판정 점수의 확률 보정 및 물체 품질과의 일치 여부는 검증되지 않았습니다.')
    if m['g'] in M.LINEAR+['saturate','rank']:
        result['intercept']=float(m.get('b',0))
        result['contribution_before_sigmoid']=dict(zip(M.NAMES,M.additive(m,X)[0].tolist()))
    if m['g']=='equal':
        result['motion_index_100']=round(100*s,1)
        result['meaning']='작은 회전·기울기와 고른 풀림에 높은 값을 주는 훈련 표본 대비 상대 동작 지수입니다.'
    if e['hand']=='left' or min(e['left'],e['right'])>.8*max(e['left'],e['right']) or e['clipped']:
        result['warning']='실제 왼손 미검증, 양손 움직임 유사 또는 관측창 내 개방 미도달을 점검하세요.'
    return result
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('csv'); parser.add_argument('run',type=Path); parser.add_argument('--policy',default='equal_B')
    a=parser.parse_args()
    print(json.dumps(infer(a.csv,M.load_bundle(a.run),a.policy),indent=2,ensure_ascii=False))
