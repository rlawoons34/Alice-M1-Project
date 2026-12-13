"""Sim62. One independent episode, no labels and no prior fitted quantities."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
from sim62_fk import fk, ARM_ORDER

FINGERS='thumb thumb_aux index middle ring pinky'.split()
# id / label / window / formula / unit / predicted direction / rationale / caveat
DEFS = [
('extra_fold','세 손가락 초과 굽힘','H','mean(max(F_IMR−0.90,0))','rad','↓','물체가 막아 줄 손가락이 끝까지 접히면 지지점이 사라질 수 있다','0.90은 원신호 두 평탄부 사이의 경험값'),
('im_gap','검지와 중지의 단차','H','median(abs(I−M))','rad','↓','두 손가락이 면을 비슷하게 받치는지 본다','손가락 길이가 달라 균등각이 균등한 힘을 뜻하지 않는다'),
('mr_gap','중지와 약지의 단차','H','median(abs(M−R))','rad','↓','약지가 별도로 말리는 상태를 구분한다','모서리 파지에도 큰 값이 가능하다'),
('thumb_hold','엄지 굽힘 잔량','H','median(thumb)','rad','↓','엄지의 대립 위치가 바뀌면 지지 형상이 달라진다','엄지 축 대응이 불확실하다'),
('grip_drift','운반 중 세 손가락 변화','L,H','norm(median_H(F_IMR)−median_L(F_IMR))','rad','↓','들 때와 놓을 때 형상이 유지되는지 본다','파지 정착에 따른 변화도 포함한다'),
('unwind','개방 시 손가락 간 풀림 차이','H,e+4','sd_IMR(median_H(F_IMR)−F_IMR[e+4])','rad','↓','한쪽이 더 오래 남아 물체를 끌 수 있다','각도 변화는 접촉 해제 시각과 다르다'),
('tilt_change','파지 기준 수직축 변화각','g+7,e','acos(dot(R[g+7,2,:],R[e,2,:])) × 180/π','deg','↓','파지 시 물체가 섰다면 운반 중 기울어짐을 근사한다','손 안 미끄러짐과 수직축 주위 회전을 놓친다'),
('palm_pitch','손 장축의 고도각','e','asin(R[e,2,2]) × 180/π','deg','↓','손의 기울기가 분리 방향을 바꿀 수 있다','물체의 절대 기울기가 아니다'),
('turn','개방 주변 손 회전 속력','W','sum(angle(R[t−1].T R[t]))/Δt_W','deg/s','↓','분리 직전 회전이 물체에 전달될 수 있다','기저가 움직이면 절대 회전과 다르다'),
('height','손 기저 높이','e','1000 p_z[e]','mm','↓','같은 상자라면 낙하 여유와 관련된다','바닥 높이와 물체 중심을 모른다'),
('vertical','수직 속도','W','Δp_z/Δt_W','m/s','↓','위로 당기며 놓는 위험을 본다','하강 중 충돌도 가능하다'),
('lateral','수평 속력','W','norm(Δp_xy)/Δt_W','m/s','↓','잔여 횡운동이 벽 충돌에 영향을 줄 수 있다','벽 위치와 충돌은 알 수 없다'),
('lift_turn','들어올릴 때 회전량','g+3…g+12','sum(angle(R[t−1].T R[t]))','deg','↓','초기 회전이 접촉을 재배열할 수 있다','실제 이륙 시각은 불명이다'),
('settle','닫힘 후 손가락 흔들림','L','mean(abs(diff(F_IMR,시간)))','rad/표본','↓','접촉 형성이 늦을 때 변화가 이어진다','낮은 기록률에서 빠른 진동은 보이지 않는다'),
('cmd_margin','닫힘 명령 여유','H','median_H(mean_IMR(action−state))','rad','↑','실측 굽힘을 제한한 장애물의 간접 지표다','포화와 제어 지연이 섞여 힘으로 환산할 수 없다'),
('delay','명령 후 개방 지연','e…e+12','t[first mean(F_IMR) ≤ 0.7 median_H(mean(F_IMR))]−t[e]','s','↓','해제에 걸린 시간이 길수록 끌릴 수 있다','미도달 시 12표본으로 절단한다'),
('shear','두 지지축의 상대 변화','L,H','abs(median_H(I−R)−median_L(I−R))','rad','↓','공통으로 닫히는 양을 빼고 양끝의 비대칭 변화를 본다','물체가 아닌 손 자체의 변화를 본다'),
('sweep','가상 접점 쓸림 속력','W','norm(Δ(p+R@[0.05,0,0.08]))/Δt_W','m/s','↓','회전과 병진이 접점에서 보상되는 경우를 반영한다','가정한 5 cm, 8 cm는 실제 접점 측정값이 아니다')]
IDS=[d[0] for d in DEFS]
CHANNELS=['index','middle','ring','thumb','aux','pinky','height_mm','tilt_deg','cmd_mean']
TRACE=[f'{k}_t{j:+d}' for k in CHANNELS for j in range(-6,9)]
def cols(hand):
    return [hand[0]+'_'+k for k in ARM_ORDER]+[hand+'_'+k for k in FINGERS]
def turns(R):
    return np.degrees(np.arccos(np.clip(((R[1:]*R[:-1]).sum((1,2))-1)/2,-1,1)))
def get_episode(path,shift=0):
    d=pd.read_csv(path)
    t=d.timestamp.to_numpy(float)
    if len(t)<35 or not np.isfinite(t).all() or not (np.diff(t)>0).all() or not .08<np.median(np.diff(t))<.14:
        raise ValueError('Sim timestamp 또는 파일 길이를 확인하세요.')
    def arr(key,side):
        x=d[[key+'.'+j for j in cols(side)]].to_numpy(float)
        if not np.isfinite(x).all(): raise ValueError('관절 신호 결측 또는 비유한값')
        return x
    S={h:arr('observation.state',h) for h in ['left','right']}
    scores={h:np.ptp(np.percentile(x[:,9:],[5,95],axis=0),axis=0).mean() for h,x in S.items()}
    hand=max(scores,key=scores.get)
    if scores[hand]<.10: raise ValueError('작업 손 범위 부족')
    s=S[hand]; a=arr('action',hand); f=s[:,9:12]; cmd=a[:,9:].mean(1)
    u=np.flatnonzero(cmd>=1.)
    bouts=[b for b in np.split(u,np.where(np.diff(u)>6)[0]+1) if len(b)>=8]
    if not bouts: raise ValueError('지속 닫힘 명령 없음')
    g=int(bouts[-1][0]); e=int(bouts[-1][-1])+1+shift
    if e-g<18 or e+12>=len(t): raise ValueError('파지 또는 개방 관측창 부족')
    H=slice(e-6,e); L=slice(g+5,g+13); W=slice(e-1,e+4)
    p,R=fk(s[:,:7],hand)
    if hand=='left':
        m=np.diag([1,-1,1]); p=p@m; R=m@R@m
    med=lambda z:np.median(z,axis=0)
    tilt=np.degrees(np.arccos(np.clip(R[:,2]@R[g+7,2],-1,1)))
    dt=t[e+3]-t[e-1]; velocity=lambda x:(x[e+3]-x[e-1])/dt
    v=velocity(p); diff=f[:,0]-f[:,2]; norm=np.linalg.norm
    release=np.flatnonzero(f[e:e+13].mean(1)<=.7*med(f[H].mean(1)))
    h=f[H]; de=int(release[0]) if len(release) else 12
    x=[np.maximum(h-.9,0).mean(),med(abs(h[:,0]-h[:,1])),med(abs(h[:,1]-h[:,2])),
       med(s[H,7]),norm(med(h)-med(f[L])),(med(h)-f[e+4]).std(),tilt[e],
       np.degrees(np.arcsin(R[e,2,2])),turns(R[W]).sum()/dt,p[e,2]*1000,v[2],norm(v[:2]),
       turns(R[g+3:g+13]).sum(),abs(np.diff(f[L],axis=0)).mean(),med((a[H,9:12]-h).mean(1)),
       t[e+de]-t[e],abs(med(diff[H])-med(diff[L])),norm(velocity(p+R@np.array([.05,0,.08])))]
    trace=np.column_stack([f,s[:,7:9],s[:,12],1000*p[:,2],tilt,cmd])[e-6:e+9].T.ravel()
    meta=dict(hand=hand,**scores,grip=g,event=e,open70=e+de,bouts=len(bouts),time_s=t[e],hz=(len(t)-1)/(t[-1]-t[0]),
              n=len(t),dt_min=np.diff(t).min(),dt_max=np.diff(t).max(),clipped=int(not len(release)))
    return dict(zip(IDS+TRACE,np.r_[x,trace],strict=True)),meta

def extract(root,run):
    paths=sorted((root/'data').glob('*/*.csv'),key=lambda p:p.name)
    tables=[]; audits=[]; signals=[]; hashes=[]; header=None
    for path in paths:
        d=pd.read_csv(path); ep=int(path.stem.split('_')[-1])
        if header is None: header=d.columns.tolist()
        assert d.columns.tolist()==header and d.shape[1]==57 and np.isfinite(d.values).all()
        assert (d.episode_index==ep).all() and np.array_equal(d.frame_index,np.arange(len(d)))
        video=root/'video'/path.parent.name/(path.stem+'.mp4')
        assert video.is_file()
        y=int(path.parent.name=='success')
        # Audit-only scene key, verified against blinded video coding. Never passed to get_episode.
        key=dict(episode=ep,scene='A' if ep<=24 else 'B',y=y)
        for shift in (0,-1,1):
            x,m=get_episode(path,shift)
            tables.append(dict(**key,shift=shift,**x))
            if not shift: audits.append(dict(**key,**m,csv=path.relative_to(root).as_posix(),video=video.relative_to(root).as_posix()))
        for filename in [path,video]:
            hashes.append([filename.relative_to(root).as_posix(),hashlib.sha256(filename.read_bytes()).hexdigest()])
        signals.append(d)
    df=pd.DataFrame(tables); audit=pd.DataFrame(audits)
    assert len(paths)==audit.episode.nunique()==43 and audit.y.sum()==17
    assert audit.groupby(['scene','y']).size().tolist()==[9,9,17,8]
    df.to_csv(run/'windows.csv',index=False); df[df['shift']==0].drop(columns='shift').to_csv(run/'features.csv',index=False)
    audit.to_csv(run/'events.csv',index=False)
    pd.DataFrame(hashes,columns=['path','sha256']).to_csv(run/'raw_hash.csv',index=False)
    (run/'header.txt').write_text(','.join(header),encoding='utf8')
    rows=[]
    for k in cols('left')+cols('right'):
        xy=[d[['action.'+k,'observation.state.'+k]].to_numpy() for d in signals]
        a,b=np.vstack(xy).T
        corr=[]
        for lag in range(-5,6):
            ac,st=np.vstack([np.column_stack((z[max(-lag,0):len(z)-max(lag,0),0],z[max(lag,0):len(z)-max(-lag,0),1])) for z in xy]).T
            corr.append(np.corrcoef(ac,st)[0,1] if ac.std()*st.std()>0 else np.nan)
        rows.append([k,a.min(),a.max(),b.min(),b.max(),abs(a-b).mean(),(a==b).mean(),np.nanargmax(corr)-5 if np.isfinite(corr).any() else None,*corr])
    pd.DataFrame(rows,columns=['joint','act_min','act_max','state_min','state_max','mae','equal_frac','best_lag']+[f'lag{i}' for i in range(-5,6)]).to_csv(run/'joints.csv',index=False)
    return audit
if __name__=='__main__':
    print(extract(Path('../26_2_machinelearning_2nd_data'),Path(sys.argv[1])).drop(columns=['y','scene','csv','video']).describe().T)
