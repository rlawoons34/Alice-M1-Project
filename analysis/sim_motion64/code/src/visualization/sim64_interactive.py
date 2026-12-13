"""Offline 3D diagnostics for Sim exp64. Reads numerical results only. No classifier fit."""
from pathlib import Path
import sys,json,itertools,math,hashlib,os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection,LineCollection
from matplotlib.lines import Line2D
from matplotlib import font_manager
from scipy.spatial import ConvexHull

KEYS=['tilt_change','lift_turn','unwind']
LABELS=['수직축 변화각 (°)','들어올릴 때 회전량 (°)','손가락 풀림 차이 (rad)']
MIN=np.array([28.,1.,0.])
MAX=np.array([42.,8.,.12])
TICK=[[28,32,36,40],[1,3,5,7],[0,.03,.06,.09,.12]]
COLORS=['#C4542A','#007C81']
MARKERS={'A':'o','B':'D'}
INK='#172F43'
EDGE='#73899D'
FACE='#6257B3'
plt.rcParams.update({'font.family':('Malgun Gothic' if os.name=='nt' else 'Noto Sans CJK KR'),
    'svg.fonttype':'path','axes.unicode_minus':False,'svg.hashsalt':'exp64'})

def raw_to_unit(x):
    return (np.asarray(x)-MIN)/(MAX-MIN)
def unit_to_raw(x):
    return MIN+np.asarray(x)*(MAX-MIN)

def project(p,a=42,b=31):
    az,el=np.deg2rad([a,b])
    xx,yy,zz=(np.asarray(p)-.5).T
    cx,sx,ce,se=np.cos(az),np.sin(az),np.cos(el),np.sin(el)
    depth=-xx*sx+yy*cx
    return np.stack([xx*cx+yy*sx, depth*se+zz*ce, depth*ce-zz*se],axis=-1)

def xy(p): return project(p)[...,:2]

def points(run):
    df=pd.read_csv(run/'features.csv',float_precision='round_trip')
    assert len(df)==43 and df.episode.nunique()==43 and df.y.sum()==17
    assert df.groupby(['scene','y']).size().to_dict()=={('A',0):9,('A',1):9,('B',0):17,('B',1):8}
    x=df[KEYS].to_numpy()
    assert np.all((x>=MIN)&(x<=MAX)) and np.allclose(unit_to_raw(raw_to_unit(x)),x,rtol=0,atol=1e-13)
    return df,x

def write_static(out,df,x,key='cloud',title='세 축에서 본 성공과 실패',model=None):
    fig,ax=plt.subplots(figsize=(11.2,8.4),dpi=190)
    fig.subplots_adjust(left=.015,right=.985,bottom=.085,top=.84)
    ax.set(aspect='equal',xlim=(-.9,.9),ylim=(-.87,.87))
    ax.axis('off')
    corners=np.array(list(itertools.product([0,1],repeat=3)))
    for face in ([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],[[0,1,0],[1,1,0],[1,1,1],[0,1,1]],
                 [[0,0,0],[0,1,0],[0,1,1],[0,0,1]]):
        ax.add_collection(PolyCollection([xy(face)],facecolors='#F3F7FA',edgecolors='#BFCCD5',lw=.7,zorder=-4))
    starts=[[0,0,0],[1,0,0],[0,0,0]]
    delta=[(.006,-.055),(.041,-.028),(-.035,0)]
    for j,ticks in enumerate(TICK):
        for tick in ticks:
            u=(tick-MIN[j])/(MAX[j]-MIN[j])
            t=np.array(starts[j],float)
            t[j]=u
            lo=t.copy()
            hi=t.copy()
            if j==0:
                lo[1]=1
                hi[1:]=1
            elif j==1:
                lo[0]=0
                hi[0],hi[2]=0,1
            else:
                lo[1]=1
                hi[:2]=1
            ax.plot(*xy([t,lo,hi]).T,lw=.65,c='#D4DFE7',zorder=-3)
            where=xy(t)+delta[j]
            ax.text(*where,f'{tick:g}',ha=['center','left','right'][j],va='center',c='#486077',fontsize=11)
    for c,d0 in itertools.combinations(corners,2):
        if abs(c-d0).sum()==1:
            path=xy([c,d0])
            ax.plot(*path.T,lw=.8,c='#A3B5C2',zorder=-2)
    ax.text(-.37,-.76,LABELS[0],fontsize=13,c=INK,ha='center',va='center',rotation=-25,weight='bold')
    ax.text(.515,-.71,LABELS[1],fontsize=13,c=INK,ha='center',va='center',rotation=30,weight='bold')
    ax.text(-.865,-.02,LABELS[2],fontsize=13,c=INK,ha='center',va='center',rotation=90,weight='bold')
    if model:
        tri=np.asarray(model['mesh'],float).reshape(-1,3,3)
        if len(tri):
            vertices=xy(tri.reshape(-1,3)).reshape(-1,3,2)
            ax.add_collection(PolyCollection(vertices,facecolors='#7866D834',edgecolors='none',zorder=1))
            # Grid traces expose curvature and reduce visual occlusion.
            wire=np.asarray(model.get('wire',[])).reshape(-1,3)
            if len(wire):
                ax.add_collection(LineCollection(xy(wire).reshape(-1,2,2),linewidth=.65,color='#5945AB68',zorder=1.5))
    p=raw_to_unit(x)
    order=project(p)[:,2].argsort()[::-1]
    for i in order:
        ep=int(df.episode.iat[i])
        v=xy(p[i]); base=p[i].copy();base[2]=0
        col=COLORS[int(df.y.iat[i])]
        ax.plot(*xy([p[i],base]).T,c=col,alpha=.23,lw=.65,zorder=2)
        ax.scatter(*v,c=col,marker=MARKERS[df.scene.iat[i]],s=75,edgecolors='white',lw=1,zorder=3)
        if model and model['pred'][i]!=df.y.iat[i]:
            ax.scatter(*v,marker='o',s=153,facecolors='none',edgecolors=INK,lw=1.25,zorder=3.5)
        if ep in [3,7,24,38,46,52,53]:
            ox,oy={3:(7,10),7:(-18,6),24:(-18,6),38:(6,-16),46:(6,7),52:(8,9),53:(8,7)}[ep]
            ax.annotate(str(ep),v,xytext=(ox,oy),textcoords='offset points',fontsize=11,c=INK,
                        weight='bold',zorder=4,bbox=dict(fc='#FFFFFFCC',ec='none',pad=.3))
    fig.text(.055,.919,title,fontsize=21,weight='bold',c=INK)
    fig.text(.056,.865,'ALICE M1    /    Sim 43편    /    원단위    /    숫자는 에피소드 번호',fontsize=12,c='#4F677D')
    handles=[Line2D([],[],lw=0,marker=MARKERS[s],color=COLORS[y],label=f"{s} {['실패','성공'][y]}",
                    markersize=8) for s in ['A','B'] for y in [1,0]]
    if model:handles.append(Line2D([],[],lw=0,marker='o',mfc='none',mec=INK,label='재학습 오분류',markersize=9))
    fig.legend(handles=handles,loc='upper right',ncol=1,bbox_to_anchor=(.965,.79),fontsize=11,
               frameon=False,labelcolor=INK,handletextpad=.4,labelspacing=.7)
    note=('보라색은 전체 자료의 경계다. 검증 예측은 HTML에서 별도로 확인할 수 있다.' if model
          else '38번은 세 값이 작아도 실패했다. 52번은 수직축 변화각과 손가락 풀림 차이가 모두 큰 성공이다.')
    fig.text(.5,.037,note,ha='center',c=INK,fontsize=12.2)
    for ext in ('png','svg'): fig.savefig(out/(key+'.'+ext),metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)

HTML=r'''<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>세 가지 운동 특징과 성공 판정 · ALICE M1</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f8;color:#142f40;font-family:"Malgun Gothic","Apple SD Gothic Neo",sans-serif;font-size:14px;line-height:1.56;font-variant-numeric:tabular-nums;word-break:keep-all}main{max-width:1530px;margin:auto;padding:21px clamp(12px,2.6vw,48px) 28px}
h1,h2,p{margin:0}h1{font-size:clamp(22px,2vw,31px);letter-spacing:-1.3px}h2{font-size:17px}small,.muted{color:#50677a;font-size:13px}button,select{font:inherit;background:#fff;color:#18394c;border:1px solid #c1cfd9;border-radius:7px;min-height:34px;padding:4px 9px;cursor:pointer;max-width:100%}button:hover,select:hover{background:#e7eff6}button:focus-visible,select:focus-visible,canvas:focus-visible{outline:3px solid #3683a4;outline-offset:2px}button[aria-pressed=true]{background:#163e51;color:white;border-color:#163e51}button:disabled,select:disabled{opacity:.48;cursor:default}
header,.line,.legend,.check,.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header{justify-content:space-between;margin-bottom:19px}header small{font-weight:bold;letter-spacing:1.5px;font-size:12px;color:#006e73}.counts{font-size:14px;background:white;padding:8px 15px;border-radius:9px;border:1px solid #d9e2e8}.layout{display:grid;grid-template-columns:minmax(0,1fr) 365px;gap:15px}
.card{background:white;border:1px solid #d7e0e8;border-radius:13px;min-width:0;overflow:hidden}.controls{padding:15px 18px;border-bottom:1px solid #e0e9f0;gap:15px}.group{display:inline-flex;gap:3px}.caption{font-weight:bold;color:#3b5567;font-size:13px;margin-right:5px}.controls label{display:flex;align-items:center;gap:3px}
.legend{font-size:13px;padding:10px 17px 0;gap:12px;justify-content:space-between}.legend span:first-child{color:#007C81}.legend span:nth-child(2){color:#C4542A}.legend span:nth-child(3){color:#6558b5}
.stage{position:relative;height:clamp(460px,59vh,760px);min-width:0}canvas{display:block;width:100%;height:100%;touch-action:none;cursor:grab}canvas:active{cursor:grabbing}
.tools{position:absolute;top:15px;right:13px;display:grid;gap:4px}.tools button{min-width:36px;line-height:1;font-size:17px}.tools #reset{font-size:12px}.tools b{font-size:11px;color:#50677a;text-align:center}#tip{position:absolute;pointer-events:none;line-height:1.6;background:#102f42f5;color:white;padding:10px 13px;border-radius:8px;font-size:13px;z-index:2;box-shadow:0 4px 12px #102f4220}
.check{border-top:1px solid #e2e8ee;padding:12px 17px;background:#f8fbfd;gap:9px 16px;font-size:13px}.check label{display:flex;align-items:center;gap:5px;cursor:pointer}input{margin:0;accent-color:#08777a;width:15px;height:15px}
.info{padding:16px 17px}.line{justify-content:space-between}.label{background:#e5f5f2;color:#00736c;font-weight:bold;font-size:13px;padding:3px 8px;border-radius:6px}.fail{background:#fcefe8;color:#a9441c}dl{display:grid;grid-template-columns:1fr auto;gap:6px;margin:14px 0}dd{font-weight:bold;text-align:right;margin:0}hr{border:0;border-top:1px solid #dfe7ec;margin:15px 0}.score{margin:9px 0;display:flex;align-items:center;justify-content:space-between;border-radius:6px;padding:8px 11px;background:#f1f5f9}
#scores,#hint,#note{font-size:13px}#hint{color:#5f548e}#note{padding:11px 17px;line-height:1.65;color:#425f72}.chip{background:#eeeafa;color:#514888;border-radius:6px;padding:2px 7px;font-size:12px}#votes{display:flex;gap:4px;margin:10px 0}#votes button{flex:1;min-width:0;padding:0 1px;font-weight:bold;min-height:27px;font-size:12px;color:#00726c;background:#def1ed;border-color:transparent}#votes button.no{background:#fbeadf;color:#af4924}#votes button.pick{outline:2px solid #1a3748;outline-offset:1px}
#compare{margin-top:15px;padding:15px 18px}table{width:100%;border-collapse:collapse;margin-top:9px;white-space:nowrap}th,td{border-bottom:1px solid #e0e7ed;text-align:right;padding:6px 10px;font-size:13px}th{font-weight:normal;color:#51687a;background:#f8fafc}td:first-child,th:first-child{text-align:left}td button{border:0;padding:0;background:transparent;color:#036a74;text-decoration:underline;text-underline-offset:3px;min-height:24px}.current{background:#eaf5f6}footer{margin-top:14px;font-size:13px;color:#526475}
@media(max-width:1090px){.layout{grid-template-columns:minmax(0,1fr) 324px}.controls{gap:8px}.group button{padding:5px 8px}.legend{gap:6px}.stage{height:495px}}
@media(max-width:850px){.layout{grid-template-columns:minmax(0,1fr)}.stage{height:clamp(345px,86vw,550px)}.controls,.check{padding:12px}.legend{padding:10px 11px 0;font-size:12px}.tools{top:6px;right:6px}.tools button{min-width:30px;padding:4px;min-height:29px}.counts{font-size:13px}.info{padding:13px}}
</style></head><body><main>
<header><div><small>ALICE M1　/　SIM　·　실험 64</small><h1>세 가지 운동 특징과 성공 판정</h1></div><div class="counts" id="counts"></div></header>
<div class="layout"><section class="card">
<div class="controls">
<label><span class="caption">모델</span><select id="model" aria-label="모델 선택"></select></label>
<div class="line"><span class="caption">장면</span><div class="group" id="scene"><button data-s="all">전체</button><button data-s="A">A</button><button data-s="B">B</button></div></div>
<label><span class="caption">점 표시</span><select id="view" aria-label="예측 선택"><option value="-1">전체 재학습</option></select></label>
</div>
<div class="legend"><div class="line"><span>● ◆ 성공</span><span>● ◆ 실패</span><span>━ 결정경계</span></div><div class="line">● 장면 A　◆ 장면 B　◎ 오분류</div></div>
<div class="stage"><canvas id="plot" tabindex="0" aria-label="3차원 산점도. 방향키로 회전하고 더하기와 빼기 키로 확대하거나 축소합니다."></canvas>
<div id="tip" hidden></div><div class="tools"><button id="plus" title="확대">＋</button><b id="zoom">100%</b><button id="minus" title="축소">−</button><button id="reset" title="시점 복원">복원</button></div></div>
<div class="check">
<label><input type="checkbox" id="surface" checked>경계</label><label><input type="checkbox" id="error" checked>오분류 강조</label><label><input type="checkbox" id="numbers">번호</label><label><input type="checkbox" id="normalized">표준점수 축</label><label><input type="checkbox" id="hull">전체 볼록껍질</label><label><input type="checkbox" id="neighbor">최근접 반대 라벨</label><label id="svLabel"><input type="checkbox" id="sv">지지 벡터</label></div>
<div id="note"></div></section>
<aside class="card info">
<div class="line"><h2>에피소드</h2><div class="line"><select id="episode" aria-label="에피소드 번호"></select><span id="truth"></span></div></div>
<dl id="values"></dl><div id="nearest"></div>
<hr><div class="line"><h2>전체 43편 재학습</h2><span class="chip" id="trainKey"></span></div><div id="refit"></div>
<hr><div class="line"><h2>외부 검증 예측</h2><small id="voteText"></small></div><div id="votes"></div><div id="scores"></div><hr>
<p class="muted">마우스로 끌어 회전하고 휠로 확대하세요. 점을 누르면 상세값이 바뀝니다. 검증 칸은 해당 편을 학습에서 뺀 모델의 반복별 판정입니다.</p>
</aside></div>
<section class="card" id="compare"><div class="line"><h2 id="tableName"></h2><small>모델 이름을 눌러 경계를 비교하세요.</small></div><div style="overflow:auto"><table><thead><tr><th>모델</th><th>재학습 점수</th><th>임계값</th><th>재학습 판정</th><th>검증 성공 횟수</th><th id="repeatTitle"></th></tr></thead><tbody id="rows"></tbody></table></div></section>
<footer>각 축은 손의 운동을 나타냅니다. 물체의 기울기와 충돌을 직접 측정하지 않았습니다. 표준점수와 이웃 거리는 전체 43편의 평균·모표준편차로 계산한 표시용 값입니다. 모델별 판정 점수는 서로 척도가 다르며 보정된 성공 확률로 해석할 수 없습니다.</footer>
</main>
<script type="application/json" id="data">PAYLOAD</script>
<script>
'use strict';
const $=id=>document.getElementById(id), D=JSON.parse($('data').textContent), keys=Object.keys(D.models),cv=$('plot'),g=cv.getContext('2d');
const fmt=(x,d=4)=>Number(x).toFixed(d), yn=x=>x?'성공':'실패', el=(tag,txt)=>{let n=document.createElement(tag);n.textContent=txt;return n};
let az=42,elv=31,zoom=1,key=keys.includes('equal_B')?'equal_B':keys[0],scene='all',sel=D.id.indexOf(38),repeat=-1,hover=-1,drag=null,items=[],width,height,wheelRAF=0;
const mdl=()=>D.models[key], visible=()=>D.id.map((_,i)=>i).filter(i=>scene==='all'||D.scene[i]===scene);
const pred=(i,m=mdl())=>(repeat<0||!m.oof.length)?m.pred[i]:m.oof[repeat][i][2];
const number=i=>String(D.id[i]).padStart(2,'0');
function formatScores(s,t,y,strict=false){return '<div class="score"><b>'+yn(y)+'</b><span>점수 '+fmt(s)+'　<span style="color:#54677d">기준 '+fmt(t)+'</span></span></div>'}
function sync(){
  let m=mdl(),ids=visible();
  if(!ids.includes(sel))sel=ids[0];
  if(!m.oof.length)repeat=-1;
  $('model').value=key;$('view').value=String(repeat);$('view').disabled=!m.oof.length;
  $('svLabel').style.display=m.sv.length?'flex':'none';
  $('episode').replaceChildren(...ids.map(i=>new Option(D.scene[i]+' '+number(i),String(i))));$('episode').value=String(sel);
  document.querySelectorAll('[data-s]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.s===scene));
  let count=ids.filter(i=>D.truth[i]).length,miss=ids.filter(i=>D.truth[i]!==pred(i)).length;
  $('counts').innerHTML='<b>'+ids.length+'편</b>　성공 '+count+'　실패 '+(ids.length-count)+'　<b>오분류 '+miss+'</b>';
  $('truth').innerHTML='<span class="label '+(D.truth[sel]?'':'fail')+'">실제 '+yn(D.truth[sel])+'</span>';
  $('values').innerHTML=D.labels.map((n,k)=>'<dt>'+n+'<br><small>'+D.names[k]+'</small></dt><dd>'+fmt(D.raw[sel][k],k===2?6:4)+'<br><small>z '+fmt(D.z[sel][k],3)+'</small></dd>').join('');
  let j=D.near[sel];
  $('nearest').innerHTML='<small>가장 가까운 반대 라벨　'+D.scene[j]+' '+number(j)+' · 거리 '+fmt(D.nearDist[sel],3)+'</small>';
  $('trainKey').textContent=key;
  $('refit').innerHTML=formatScores(m.score[sel],m.t,m.pred[sel])+'<small>'+(m.strict?'점수 > 0일 때 성공':'점수 ≥ 임계값이면 성공')+(m.distance?' · 평면까지 부호 거리 '+fmt(m.distance[sel],3)+' z':'')+'</small>';
  $('votes').replaceChildren();$('voteText').textContent='';$('scores').textContent='';
  if(m.oof.length){
    const count=m.oof.reduce((s,r)=>s+r[sel][2],0);
    $('voteText').textContent='성공 '+count+' / 10회';
    m.oof.forEach((rows,r)=>{let [s,t,y,f]=rows[sel],b=el('button',String(r+1));
      b.title=(r+1)+'회 · fold '+f+' · '+yn(y)+' · 점수 '+fmt(s)+' · 기준 '+fmt(t);b.className=(y?'':'no ')+(repeat===r?'pick':'');
      b.onclick=()=>{repeat=r;sync()};$('votes').append(b)});
    if(repeat>=0){let [s,t,y,f]=m.oof[repeat][sel];$('scores').innerHTML='<small>반복 '+(repeat+1)+' · 외부 fold '+f+'</small>'+formatScores(s,t,y)}
    else $('scores').textContent='반복 번호를 누르면 그 회차의 검증 판정과 임계값을 볼 수 있습니다.';
  }else $('scores').textContent='전체 데이터의 기하 구조를 설명하기 위한 평면입니다. 외부 검증은 없습니다.';
  $('tableName').textContent=D.scene[sel]+' '+number(sel)+'의 모델별 판정';
  $('repeatTitle').textContent=repeat<0?'전체 재학습 오류':'반복 '+(repeat+1)+'의 외부 예측';
  $('rows').replaceChildren();
  keys.forEach(k=>{const a=D.models[k];let tr=document.createElement('tr'),th=document.createElement('td'),b=el('button',a.name+' · '+k);
    b.onclick=()=>{key=k;sync()}; th.append(b);tr.append(th);if(k===key)tr.className='current';
    let v=a.oof.length?a.oof.filter(r=>r[sel][2]).length+' / 10':'해당 없음', last=repeat<0?(a.pred[sel]===D.truth[sel]?'정분류':'오분류'):(a.oof.length?(yn(pred(sel,a))+' · '+fmt(a.oof[repeat][sel][0])):'해당 없음');
    for(let text of [fmt(a.score[sel]),fmt(a.t),yn(a.pred[sel]),v,last])tr.append(el('td',text));$('rows').append(tr)});
  let msg=repeat<0?'점의 색은 실제 결과, 검은 고리는 전체 자료로 맞춘 모델의 오분류입니다.':'검은 고리는 외부 검증 '+(repeat+1)+'회차의 오분류입니다. 서로 다른 fold에서 나온 판정이므로 전체 재학습 경계와 다를 수 있습니다.';
  if(!$('error').checked)msg=repeat<0?'점의 색은 실제 결과입니다.':'점의 색은 실제 결과입니다. 상단 오분류 수는 외부 검증 '+(repeat+1)+'회차 기준입니다.';
  if($('surface').checked)msg+=' 보라색은 전체 43편으로 구한 결정경계의 근사입니다.';
  if($('hull').checked)msg+=' 볼록껍질은 장면 필터와 무관하게 전체 자료를 사용합니다.';
  if($('neighbor').checked&&!ids.includes(j))msg+=' 반대 라벨 이웃은 다른 장면에 있습니다.';
  if($('sv').checked&&m.sv.length)msg+=' 노란 테두리는 지지 벡터입니다.';
  $('note').textContent=msg;
  hover=-1;$('tip').hidden=true;draw();
}
function draw(){
 const dpr=Math.min(2,devicePixelRatio||1);width=cv.clientWidth;height=cv.clientHeight;
 if(cv.width!==Math.round(width*dpr)||cv.height!==Math.round(height*dpr)){cv.width=Math.round(width*dpr);cv.height=Math.round(height*dpr)}
 g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,width,height);
 const tiny=width<500,scale=Math.min(width*.52,height*.516)*zoom, a=az*Math.PI/180,b=elv*Math.PI/180,ca=Math.cos(a),sa=Math.sin(a),ce=Math.cos(b),se=Math.sin(b);
 const project=([x,y,z])=>{x-=.5;y-=.5;z-=.5;const dp=-x*sa+y*ca;return [width*.5+scale*(x*ca+y*sa),height*.48-scale*(dp*se+z*ce),dp*ce-z*se]};
 function path(p,stroke,fill=null,lw=1){
   g.beginPath();p.forEach(([x,y],j)=>j?g.lineTo(x,y):g.moveTo(x,y));
   if(fill){g.fillStyle=fill;g.fill()}if(stroke){g.strokeStyle=stroke;g.lineWidth=lw;g.stroke()}
 }
 function text(txt,x,y,color='#50677a',size=12,align='center',rot=0){
   g.save();g.translate(x,y);g.rotate(rot);g.font=(size>12?'bold ':'')+size+'px "Malgun Gothic",sans-serif';g.textAlign=align;g.textBaseline='middle';
   g.strokeStyle='rgba(255,255,255,.95)';g.lineWidth=3;g.strokeText(txt,0,0);g.fillStyle=color;g.fillText(txt,0,0);g.restore()
 }
 const xfront=sa>=0?1:0,yfront=ca>=0?0:1;
 const corners=[];for(let x of [0,1])for(let y of [0,1])for(let z of [0,1])corners.push([x,y,z]);
 for(let [i,j] of [[0,1],[1,2],[0,2]]){
   let base=[1-xfront,1-yfront,0];
   const at=(s,t)=>{let p=base.slice();p[i]=s;p[j]=t;return project(p)};
   path([at(0,0),at(0,1),at(1,1),at(1,0)],null,'#f4f8fa');
   for(let k of [1,2,3]){path([at(0,k/4),at(1,k/4)],'#d8e2e8');path([at(k/4,0),at(k/4,1)],'#d8e2e8')}
 }
 for(let p of corners)for(let j=0;j<3;j++)if(!p[j]){let q=p.slice();q[j]=1;path([project(p),project(q)],'#9fb5c3')}
 let vLeft=corners.filter(p=>!p[2]).sort((l,r)=>project(l)[0]-project(r)[0])[0];
 const orig=[[0,yfront,0],[xfront,0,0],vLeft];
 for(let j=0;j<3;j++){
   const at=t=>{let q=orig[j].slice();q[j]=t;return project(q)};
   const [x0,y0]=at(0),[x1,y1]=at(1),[xm,ym]=at(.5),len=Math.hypot(x1-x0,y1-y0);
   let nx=(y1-y0)/len,ny=(x0-x1)/len;
   if(nx*(xm-width*.5)+ny*(ym-height*.48)<0){nx=-nx;ny=-ny}
   if(len<48)continue;
   let angle=Math.atan2(y1-y0,x1-x0);if(angle>Math.PI/2)angle-=Math.PI;if(angle< -Math.PI/2)angle+=Math.PI;
   const z=$('normalized').checked;
   D.tick[j].forEach((t,k)=>{
     const frac=(t-D.lo[j])/(D.hi[j]-D.lo[j]);
     if((len<120&&k%2)||((j===0||j===1)&&((j===0?xfront:yfront)===frac)))return;
     const [x,y]=at(frac);
     text(z?fmt((t-D.mu[j])/D.sd[j],1):String(t),x+nx*(tiny?12:17),y+ny*(tiny?12:17),'#536a7a',tiny?10:12);
   });
   const label=tiny?['수직축 변화','들기 회전','풀림 차이'][j]+(z?' (z)':j===2?' (rad)':' (°)'):z?D.labels[j].split(' (')[0]+' (z)':D.labels[j];
   const offset=j===2?(tiny?34:49):(tiny?29:38);
   text(label,xm+nx*offset,ym+ny*offset,'#1c4056',tiny?11:13,'center',angle)
 }
 const m=mdl(),face=m.surface;
 if($('surface').checked&&face.v.length){
   let raw=face.v.map(project), f=face.f;
   g.fillStyle='#7563d156';g.beginPath();
   for(let k=0;k<f.length;k+=3){let p=raw[f[k]],q=raw[f[k+1]],r=raw[f[k+2]];
     if((q[0]-p[0])*(r[1]-p[1])<(r[0]-p[0])*(q[1]-p[1]))[q,r]=[r,q];
     g.moveTo(p[0],p[1]);g.lineTo(q[0],q[1]);g.lineTo(r[0],r[1]);g.closePath()
   }g.fill();
   g.strokeStyle='#5746ad8e';g.lineWidth=.8;g.beginPath();
   for(let k=0;k<face.w.length;k+=2){let p=raw[face.w[k]],q=raw[face.w[k+1]];g.moveTo(p[0],p[1]);g.lineTo(q[0],q[1])}g.stroke();
 }
 if($('hull').checked)D.hulls.forEach((faces,y)=>faces.forEach(f=>path([...f,f[0]].map(i=>project(D.xyz[i])),D.colors[y]+'67',D.colors[y]+'07',.8)));
 items=visible().map(i=>[...project(D.xyz[i]),i]).sort((p,q)=>q[2]-p[2]);
 let nb=D.near[sel];
 if($('neighbor').checked&&visible().includes(nb)){
   g.setLineDash([5,4]);path([project(D.xyz[sel]),project(D.xyz[nb])],'#233d4e',null,1.8);g.setLineDash([]);
 }
 for(let [x,y,z,i] of items){
   let floor=D.xyz[i].slice();floor[2]=0;
   path([[x,y],project(floor)],D.colors[D.truth[i]]+(i===sel?'bc':'49'),null,i===sel?1.8:.8)
 }
 const ring=(x,y,r,c,w)=>{g.beginPath();g.arc(x,y,r,0,2*Math.PI);g.strokeStyle=c;g.lineWidth=w;g.stroke()};
 let miss=0;
 for(let [x,y,z,i] of items.slice().sort((a,b)=>Number(a[3]===sel)-Number(b[3]===sel))){
   let size=(tiny?4.7:6.5)*(i===hover?1.3:1),color=D.colors[D.truth[i]];
   if(D.truth[i]!==pred(i)&&$('error').checked){ring(x,y,size+3.2,'#193444',1.7);miss++}
   if($('sv').checked&&m.sv.includes(D.id[i]))ring(x,y,size+5,'#d39800',2);
   if(i===sel){ring(x,y,size+8,'#19739f',2)}
   g.beginPath();if(D.scene[i]==='A')g.arc(x,y,size,0,2*Math.PI);
   else {size*=1.22;g.moveTo(x-size,y);g.lineTo(x,y-size);g.lineTo(x+size,y);g.lineTo(x,y+size);g.closePath()}
   g.fillStyle=color;g.fill();g.strokeStyle='white';g.lineWidth=1.4;g.stroke();
   if($('numbers').checked||i===sel||($('neighbor').checked&&i===nb))text(number(i),x+10,y-12,'#102f40',i===sel?14:11,'left')
 }
 cv.dataset.count=items.length;cv.dataset.rings=miss;cv.dataset.triangles=$('surface').checked?face.f.length/3:0;
 cv.dataset.azimuth=az;cv.dataset.elevation=elv;cv.dataset.zoom=zoom;
 $('zoom').textContent=Math.round(100*zoom)+'%';
}
function changeScale(f){zoom=Math.max(.65,Math.min(3,zoom*f));draw()}
function reset(){az=42;elv=31;zoom=1;draw()}
function hit(e){
 const r=cv.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
 let nearest=-1,dist=15;
 for(let p of items){let d=Math.hypot(p[0]-x,p[1]-y);if(d<dist){nearest=p[3];dist=d}}
 return [nearest,x,y]
}
cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,a:az,b:elv,m:false};$('tip').hidden=true};
cv.onpointermove=e=>{
 if(drag){let dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.m ||= Math.hypot(dx,dy)>3;
  if(drag.m){az=drag.a+dx*.45;elv=Math.min(83,Math.max(7,drag.b+dy*.35));draw()}return}
 const [i,x,y]=hit(e);
 if(hover!==i){hover=i;draw()}
 $('tip').hidden=i<0;if(i<0)return;
 $('tip').innerHTML='<b>'+D.scene[i]+' '+number(i)+' · 실제 '+yn(D.truth[i])+'</b><br>'+D.raw[i].map((v,k)=>fmt(v,k===2?5:2)+(k===2?' rad':'°')).join(' / ')+'<br>'+(repeat<0?'재학습':'검증 '+(repeat+1)+'회')+' 판정 '+yn(pred(i))+'　'+fmt(repeat<0?mdl().score[i]:mdl().oof[repeat][i][0]);
 $('tip').style.left=Math.max(3,Math.min(width-$('tip').offsetWidth-3,x+12))+'px';$('tip').style.top=Math.max(3,Math.min(height-$('tip').offsetHeight-3,y+9))+'px'
};
cv.onpointerup=e=>{if(drag&&!drag.m){let [i]=hit(e);if(i!==-1){sel=i;sync()}}drag=null};
cv.onpointercancel=()=>{drag=null};cv.onpointerleave=()=>{hover=-1;$('tip').hidden=true;draw()};
cv.onwheel=e=>{e.preventDefault();changeScale(e.deltaY>0?.9:1/.9)};
cv.onkeydown=e=>{if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','0','='].includes(e.key)){
 e.preventDefault();if(e.key==='0')return reset();if(['+','=','-'].includes(e.key))return changeScale(e.key==='-'?.9:1/.9);
 if(e.key==='ArrowLeft')az-=6;else if(e.key==='ArrowRight')az+=6;else elv=Math.min(83,Math.max(7,elv+(e.key==='ArrowUp'?5:-5)));draw()}};
for(const k of keys)$('model').add(new Option(D.models[k].name+' · '+k,k));
for(let r=0;r<10;r++)$('view').add(new Option('외부 검증 '+(r+1)+'회',String(r)));
$('model').onchange=e=>{key=e.target.value;sync()};
$('episode').onchange=e=>{sel=+e.target.value;sync()};$('view').onchange=e=>{repeat=+e.target.value;sync()};
for(let e of document.querySelectorAll('[data-s]'))e.onclick=()=>{scene=e.dataset.s;sync()};
for(let id of ['numbers','normalized','hull','surface','error','neighbor','sv'])$(id).onchange=sync;
$('plus').onclick=()=>changeScale(1.15);$('minus').onclick=()=>changeScale(1/1.15);$('reset').onclick=reset;
new ResizeObserver(draw).observe(cv);
sync();
</script></body></html>'''
def grid_mesh(decision,n=18):
    """Triangulate the threshold by a consistent six-tetrahedra cube decomposition.
    Bisect crossing edges to bracket jumps too. Wire lines lie on grid faces."""
    v=np.linspace(0.,1.,n+1)
    grid=np.stack(np.meshgrid(v,v,v,indexing='ij'),axis=-1).reshape(-1,3)
    side=decision(unit_to_raw(grid))
    assert len(side)==len(grid) and side.dtype==bool
    weights=np.array([(n+1)**2,n+1,1])
    subs=np.arange(len(grid)).reshape((n+1,)*3)[:-1,:-1,:-1].ravel()
    edge_batches=[]
    for perm in itertools.permutations(range(3)):
        ids=subs[:,None]+np.r_[0,weights[list(perm)].cumsum()]
        tags=side[ids]@np.array([1,2,4,8])
        for tag in range(1,15):
            pos,neg=[np.flatnonzero((((tag>>np.arange(4))&1)==b)) for b in (1,0)]
            block=ids[tags==tag]
            # tetrahedron edges positive -> negative; split a crossing quadrilateral on one diagonal
            E=np.array(list(itertools.product(pos,neg)))
            if len(block):
                for order in ([[0,1,2],[1,3,2]] if len(E)==4 else [[0,1,2]]):
                    edge_batches.append(block[:,E[order]])
    if not edge_batches: return dict(mesh=[],wire=[],bracket=0.)
    edges=np.concatenate(edge_batches)
    unique,ids=np.unique(edges.reshape(-1,2),axis=0,return_inverse=True)
    yes=grid[unique[:,0]].copy()
    no=grid[unique[:,1]].copy()
    for _ in range(13):
        mid=(yes+no)*.5
        flag=decision(unit_to_raw(mid))
        yes[flag]=mid[flag]; no[~flag]=mid[~flag]
    assert decision(unit_to_raw(yes)).all() and not decision(unit_to_raw(no)).any()
    maxspan=float(np.abs(yes-no).max())
    xyz=(yes+no)*.5
    tri=xyz[ids.reshape(-1,3)]
    segments=np.concatenate([tri[:,[j,(j+1)%3]] for j in range(3)],axis=0)
    matching=np.abs(segments[:,0]-segments[:,1])<1e-9
    atgrid=np.abs(segments[:,0]*n/2-np.rint(segments[:,0]*n/2))<1e-9
    lines=segments[np.any(matching&atgrid,axis=1)]
    return dict(mesh=tri.round(7),wire=lines.round(7),bracket=maxspan)

def pack_mesh(geometry):
    if not len(geometry['mesh']): return dict(v=[],f=[],w=[])
    coords=np.concatenate([geometry[k].reshape(-1,3) for k in ('mesh','wire')])
    points,ids=np.unique(coords,axis=0,return_inverse=True)
    stop=len(geometry['mesh'])*3
    wire=np.unique(np.sort(ids[stop:].reshape(-1,2),axis=1),axis=0)
    return dict(v=points.tolist(),f=ids[:stop].tolist(),w=wire.ravel().tolist())

def scene_info(df,x):
    ids=np.flatnonzero(df.y.to_numpy())
    hulls=[]
    for y in (0,1):
        ix=np.flatnonzero(df.y.to_numpy()==y)
        faces=ix[ConvexHull(x[ix]).simplices]
        hulls.append(faces.tolist())
    mu=x.mean(0); sd=x.std(0)
    z=(x-mu)/sd
    assert np.allclose(z*sd+mu,x,rtol=0,atol=1e-13)
    opposite=np.linalg.norm(z[:,None,:]-z[None,:,:],axis=-1)
    same=df.y.to_numpy()[:,None]==df.y.to_numpy()[None,:]
    opposite[same]=np.inf
    near=opposite.argmin(1)
    return dict(names=KEYS,labels=LABELS,colors=COLORS,lo=MIN.tolist(),hi=MAX.tolist(),tick=TICK,
                mu=mu.tolist(),sd=sd.tolist(),id=df.episode.tolist(),scene=df.scene.tolist(),truth=df.y.tolist(),
                raw=x.tolist(),z=z.tolist(),xyz=raw_to_unit(x).tolist(),near=near.tolist(),
                nearDist=opposite.min(1).tolist(),hulls=hulls,models={})

def oof_table(frame,key,data):
    rows=frame[(frame['test']=='main')&(frame.model==key)].copy()
    if rows.empty: return []
    assert len(rows)==430 and sorted(rows['repeat'].unique())==list(range(10))
    table=[]
    for r in range(10):
        sub=rows[rows['repeat']==r].set_index('episode').loc[data['id']]
        assert sub.index.is_unique and len(sub)==43
        assert sub.y.tolist()==data['truth'] and sub.scene.tolist()==data['scene']
        assert np.array_equal(sub.score.to_numpy()>=sub.threshold.to_numpy(),sub.pred.to_numpy())
        table.append(sub[['score','threshold','pred','fold']].to_numpy().tolist())
    return table

def layers(run,out,data,df,x,include_fit):
    checks=[]
    def add(key,name,score,threshold,oof=None,strict=False,w=None,b=None,sv=(),source=''):
        def pred(z): return score(z)>threshold if strict else score(z)>=threshold
        geom=grid_mesh(pred,n=24 if key.startswith(('rbf','tree')) else 18)
        yhat=pred(x)
        model=dict(key=key,name=name,score=score(x).tolist(),t=float(threshold),pred=yhat.astype(int).tolist(),
                   strict=strict,sv=list(map(int,sv)),oof=oof or [],surface=pack_mesh(geom),source=source)
        if w is not None:
            np.testing.assert_allclose(score(x),x@np.array(w)+b,atol=1e-12)
            model['distance']=(score(x)/np.linalg.norm(np.array(w)*x.std(0))).tolist()
            model['w']=list(w);model['b']=b
        if key in ('optimal','rbf_B','equal_B','saturate_B'):
            write_static(out,df,x,key,name+'의 결정경계',dict(pred=model['pred'],**geom))
        data['models'][key]=model
        errors=df.episode.to_numpy()[yhat!=df.y.to_numpy()].tolist()
        stat=dict(key=key,mesh_faces=len(geom['mesh']),max_unit_bracket=geom['bracket'],
                  threshold=float(threshold),refit_errors=errors,oof_rows=len(model['oof'])*43)
        if w is not None and len(geom['mesh']):
            residual=float(abs(score(unit_to_raw(geom['mesh'].reshape(-1,3)))).max())
            stat['max_abs_plane_score_at_vertex']=residual
            assert residual<1e-4
        checks.append(stat)
        print(key,stat['mesh_faces'],'faces, errors',len(errors),flush=True)
        return errors
    planes=json.loads((run/'geometry'/'optimal_planes.json').read_text(encoding='utf-8-sig'))
    assert planes['features']==KEYS and planes['mode']=='training_only'
    assert np.allclose(planes['mu'],data['mu']) and np.allclose(planes['sigma'],data['sd'])
    for label,key,name in [('accuracy','optimal','최소 오분류 평면'),('soft_svm','soft_svm','기하 분석용 선형 SVM')]:
        p=planes[label]
        w=p['w']; b=p['b']
        f=lambda z:z@w+b
        np.testing.assert_allclose(f(x),np.array(data['z'])@p['w_z']+p['b_z'],atol=1e-11)
        assert sorted(add(key,name,f,0.,strict=True,w=w,b=b,sv=p.get('support_id',[]),source='geometry'))==sorted(p['errors_id'])
    if include_fit:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'models'))
        from sim64_models import load_bundle,score
        bundle=load_bundle(run)
        oof=pd.read_csv(run/'oof_predictions.csv',float_precision='round_trip')
        policies=bundle['policies']
        names={'equal_B':'동등 가중','logit_B':'로지스틱 회귀','svm_B':'선형 SVM','rbf_B':'RBF SVM',
               'tree_B':'결정나무','oblique_B':'경사 분할','anchor_B':'기준 가중 규제','rank_B':'순위 변환',
               'maximum_B':'최댓값','blend_B':'혼합','cone_B':'직교 영역 거리','saturate_B':'포화 변환',
               'sign_B':'부호 제약','kernel_B':'커널 릿지','ridge_B':'릿지','cross_B':'교호작용',
               'center_B':'중심 거리','knn_B':'최근접 이웃','lda_B':'선형 판별'}
        for key in ['rank_A','blend_C','lda_C','rank_E','rank_F','saturate_G','equal_G']:
            names[key]=names[key[:-1]+'B']
        for key in names:
            if key not in policies: continue
            m,t=policies[key]
            fitted=bundle['models'][m]
            def fn(z):
                return np.asarray(score(fitted,z),dtype=float).reshape(-1)
            sub=oof_table(oof,key,data)
            assert sub, key
            support=df.episode.to_numpy()[fitted['clf'].support_] if fitted['g'] in ('svm','rbf') else []
            add(key,names[key],fn,t,sub,sv=support,source=str(m))
    return checks

def main(run):
    out=run/'interactive'
    out.mkdir(exist_ok=True)
    df,x=points(run)
    data=scene_info(df,x)
    write_static(out,df,x)
    checks=layers(run,out,data,df,x,'--geometry' not in sys.argv)
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    (out/'index.html').write_text(HTML.replace('PAYLOAD',payload),encoding='utf-8')
    preview={k:data[k] for k in ('names','labels','id','scene','truth','raw','z','mu','sd')}
    preview['models']={k:{'score':m['score'],'threshold':m['t'],'strict':m['strict'],'pred':m['pred'],
                          'oof_successes':np.array(m['oof'])[:,:,2].sum(0).astype(int).tolist() if m['oof'] else None}
                       for k,m in data['models'].items()}
    (out/'preview.json').write_text(json.dumps(preview,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    info=dict(axes=KEYS,units=['deg','deg','rad'],scaler='all 43 for display only, ddof=0',
              points='../features.csv',geometry='../geometry/optimal_planes.json',
              validation='../oof_predictions.csv',split='main, 10 repetitions',
              symbols={'A':'circle','B':'diamond','0':COLORS[0],'1':COLORS[1]},count=len(x),
              min=MIN.tolist(),max=MAX.tolist(),mu=data['mu'],sd=data['sd'],
              tests=checks,html_sha256=hashlib.sha256((out/'index.html').read_bytes()).hexdigest())
    (out/'source.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__': main(Path(sys.argv[1]).resolve())
