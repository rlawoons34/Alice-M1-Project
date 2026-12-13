"""Reproduce exp64 performance figures from the saved held-out predictions, with trace tables."""
from pathlib import Path
import json,sys,os,hashlib,itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_curve,roc_auc_score,precision_recall_curve,average_precision_score

NAVY='#183C55'; DARK='#132E42'; SUCCESS='#007C81'; FAILURE='#C4542A'; SLATE='#536C7F'; LINE='#D9E3E9'; VIOLET='#6856A9'
HEAT=LinearSegmentedColormap.from_list('teal',['#F5F8FA','#BEDDDD','#359B9D','#006166'])
HEAT_F=LinearSegmentedColormap.from_list('brown',['#FCF7F3','#F4D3B7','#D77D50','#9D3413'])
plt.rcParams.update({'font.family':'Malgun Gothic' if os.name=='nt' else 'Noto Sans CJK KR',
 'axes.unicode_minus':False,'svg.fonttype':'path','svg.hashsalt':'sim64-performance',
 'axes.labelcolor':NAVY,'text.color':DARK,'xtick.color':SLATE,'ytick.color':NAVY,
 'font.size':13,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
META={}
def figure(title,subtitle,wide=14.4,high=7.55):
    fig=plt.figure(figsize=(wide,high),facecolor='white',dpi=170)
    fig.text(.042,.92,title,weight='bold',size=22)
    fig.text(.044,.859,subtitle,color=SLATE,size=13.7)
    return fig
def finish(fig,out,key,note,tables,inputs):
    fig.text(.044,.04,note,color=SLATE,fontsize=13.2)
    for ext in ('png','svg'):
        fig.savefig(out/(key+'.'+ext),metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)
    for suffix,table in tables.items():
        table.to_csv(out/(key+suffix+'.csv'),index=False,encoding='utf-8-sig')
    META[key]=dict(inputs=['../'+s+'.csv' for s in inputs],tables=[key+s+'.csv' for s in tables],png=key+'.png',svg=key+'.svg')
def annotation(ax,z,minimum,maximum,fmt='.1f',size=13):
    for i,row in enumerate(z):
        for j,val in enumerate(row):
            ax.text(j,i,format(val,fmt),ha='center',va='center',fontsize=size,weight='bold',
                    color='white' if val>minimum+.57*(maximum-minimum) else DARK)
def heat(ax,m,minimum,maximum,cmap=HEAT,size=13,fmt='.1f'):
    z=m.to_numpy()
    assert np.isfinite(z).all()
    ax.imshow(z,aspect='auto',vmin=minimum,vmax=maximum,cmap=cmap,interpolation='nearest')
    ax.set_xticks(range(len(m.columns)),m.columns)
    ax.set_yticks(range(len(m)),m.index,fontsize=13)
    ax.set_xticks(np.arange(-.5,len(m.columns),1),minor=True)
    ax.set_yticks(np.arange(-.5,len(m),1),minor=True)
    ax.tick_params(which='minor',size=0)
    ax.tick_params(axis='x',pad=10)
    ax.tick_params(axis='y',pad=10)
    ax.grid(which='minor',color='white',lw=1.35)
    annotation(ax,z,minimum,maximum,fmt=fmt,size=size)

BASE=['saturate_B','rank_A','rank_B','equal_B','select_B','logit_B','svm_B','rbf_B','tree_B']
LEGACY=['M1','F_NEAR']
def bars(out,pm):
    tbl=pm.loc[BASE+LEGACY,['ba','recall','specificity']]*100
    fig=figure('세 특징으로 학습한 모델과 기존 모델의 판정 성능',
               '반복별 외부 예측 43건을 합쳐 계산한 뒤 10회 평균  ·  성공 17편, 실패 26편  ·  단위 %')
    y=np.arange(len(tbl))+.47*(np.arange(len(tbl))>=len(BASE))
    for j,(col,title,color) in enumerate(zip(tbl.columns,['균형 정확도 (BA)','성공 재현율','실패 재현율'],[NAVY,SUCCESS,FAILURE])):
        ax=fig.add_axes([.153+j*.28,.12,.254,.63])
        ax.set_ylim(y[-1]+.65,-.65);ax.set_xlim(0,106)
        ax.axhspan(8.86,11.13,color='#EFF4F7')
        ax.set_yticks(y,tbl.index if j==0 else ['']*len(y))
        ax.tick_params(axis='y',pad=11,labelsize=13)
        ax.set_xticks([0,50,100]);ax.tick_params(axis='x',pad=5,labelsize=11)
        ax.grid(axis='x',lw=.7,color=LINE)
        ax.barh(y,tbl[col],color=color,height=.58)
        for t,val in zip(y,tbl[col]):
            ax.text(val+1.8,t,f'{val:.1f}',va='center',fontsize=12,weight='bold',color=color)
        ax.set_title(title,loc='left',color=color,fontsize=16,weight='bold',pad=11)
    finish(fig,out,'bars','아래 두 행은 다른 특징도 쓰는 기존 모델이다. select_B는 각 외부 훈련 집합 안에서 모델까지 선택한 결과다.',
           {'':tbl.reset_index()},['paired_metrics'])

def scenes(out,summary):
    piv=summary.pivot(index='model',columns=['test','scene'],values='ba_mean')
    keys=[('main','all'),('main','A'),('main','B'),('withinA','all'),('withinB','all'),('AtoB','all'),('BtoA','all')]
    tab=piv.loc[BASE[:4]+['saturate_G','equal_G']+BASE[4:],keys]*100
    tab.columns=['전체','혼합 중 A','혼합 중 B','A 내부','B 내부','A → B','B → A']
    fig=figure('같은 분할에서도 장면 B의 균형 정확도가 낮다',
               '균형 정확도(%)  ·  A 18편과 B 25편  ·  혼합 및 장면 내부는 10회 평균, 장면 간 전이는 각 1회')
    ax=fig.add_axes([.156,.157,.793,.615]);heat(ax,tab,48,86,size=13.4)
    for q in [2.5,4.5]:ax.axvline(q,color='white',lw=6)
    for pos,label in [(1,'두 장면을 섞어 검증'),(3.5,'한 장면 안에서 검증'),(5.5,'학습 장면 → 평가 장면')]:
        ax.text(pos,-.99,label,ha='center',va='center',weight='bold',color=NAVY,fontsize=14)
    finish(fig,out,'scenes','진한 칸일수록 BA가 높다. 혼합 중 A와 B는 같은 외부 예측을 장면별로 나눈 결과다. 전이는 다른 장면의 원본 전체를 평가했다.',
           {'':tab.reset_index()},['summary'])

def votes(out,ep,y):
    a=ep[ep.y==y].copy().sort_values(['scene','episode'])
    order=['saturate_B','rank_A','rank_B','equal_B','select_B','logit_B','svm_B','rbf_B','tree_B','M1','F_NEAR']
    z=a[order].T
    z.columns=[f'{e:02d}' for e in a.episode]
    z.index.name='model'
    key='success' if y else 'failure'
    name='성공' if y else '실패'
    title=f'실제 {name} {len(a)}편을 각 모델이 성공으로 판정한 횟수'
    fig=figure(title,'에피소드마다 학습에서 제외한 뒤 10회 예측  ·  칸의 숫자는 성공 판정 횟수  ·  '+('진할수록 성공을 잘 찾음' if y else '진할수록 실패를 자주 놓침'),wide=14.4 if y else 16.6)
    ax=fig.add_axes([.145,.156,.819,.634]);heat(ax,z,0,10,HEAT if y else HEAT_F,size=13 if y else 11.5,fmt='.0f')
    ax.tick_params(axis='x',labelsize=12.5 if y else 11)
    cut=int((a.scene=='A').sum())
    ax.axvline(cut-.5,color='white',lw=6);ax.axhline(8.5,color='white',lw=6)
    ax.text((cut-1)/2,-1.05,f'장면 A  ·  {cut}편',ha='center',va='center',weight='bold',fontsize=14)
    ax.text((cut+len(a)-1)/2,-1.05,f'장면 B  ·  {len(a)-cut}편',ha='center',va='center',weight='bold',fontsize=14)
    note=('49번은 saturate_B가 10회 모두 찾았지만 M1과 F_NEAR는 놓쳤다. 52번은 표시한 모델 중 tree_B만 한 번 찾았다.'
          if y else '26·38번은 saturate_B가 10회 모두 성공으로 오판했다. F_NEAR는 두 편을 각각 한 번씩 성공으로 오판했다.')
    finish(fig,out,key,note,{'':z.reset_index()},['episode_votes','oof_predictions','legacy_oof'])

def confusion(out,pm):
    order=['saturate_B','equal_B','rank_A','F_NEAR']
    fig=figure('성공을 더 찾을 때 함께 늘어나는 실패 오판',
               '실제 결과가 행, 예측이 열  ·  10회 평균 편수  ·  각 행의 합은 실패 26편과 성공 17편',wide=14.4,high=6.1)
    tab=pm.loc[order,['tn','fp','fn','tp']]
    for i,(key,row) in enumerate(tab.iterrows()):
        ax=fig.add_axes([.085+i*.232,.235,.19,.455])
        z=row.to_numpy().reshape(2,2); assert np.allclose(z.sum(1),[26,17])
        ax.imshow([[0,1],[1,0]],cmap=LinearSegmentedColormap.from_list('cf',['#D5EDEC','#FAE6D7']),aspect='auto')
        ax.set_xticks([0,1],['실패 예측','성공 예측'],fontsize=12)
        ax.set_yticks([0,1],['실제 실패','실제 성공'] if i==0 else ['',''],fontsize=12)
        ax.tick_params(pad=8);ax.set_title(key,fontsize=15,weight='bold',pad=14)
        for j,k in itertools.product([0,1],repeat=2):
            ax.text(k,j,f'{z[j,k]:.1f}',ha='center',va='center',fontsize=20,weight='bold',color=NAVY if j==k else FAILURE)
        ax.axhline(.5,lw=2,color='white');ax.axvline(.5,lw=2,color='white')
    finish(fig,out,'confusion','오른쪽 위 주황 칸은 실패를 성공으로 판정한 수, 왼쪽 아래는 실제 성공을 놓친 수다. F_NEAR는 기존 비교 모델이다.',
           {'':tab.reset_index()},['paired_metrics'])

def curves(out,pm,rows):
    keys=['saturate_B','rank_B','equal_B','rbf_B','F_NEAR']
    fig=figure('점수로 성공을 얼마나 앞에 놓는가',
               '성공 17편, 실패 26편  ·  반복마다 43개 외부 검증 점수로 곡선을 그려 10회 평균  ·  범례 수치는 반복별 지표의 평균')
    ax=fig.add_axes([.09,.185,.387,.563]);bx=fig.add_axes([.57,.185,.387,.563])
    art=[]
    for k,col,style in zip(keys,[SUCCESS,VIOLET,NAVY,FAILURE,'#557734'],['-','--','-.',':','-']):
        x=np.linspace(0,1,301);r=np.arange(1,18)/17
        roc,pr,auc,ap=[],[],[],[]
        for rep,d in rows[rows.model==k].groupby('repeat'):
            assert len(d)==d.episode.nunique()==43 and d.y.sum()==17
            fl,tp,_=roc_curve(d.y,d.score,drop_intermediate=False)
            p,rec,_=precision_recall_curve(d.y,d.score)
            roc.append(np.interp(x,fl,tp))
            # At a given recall level take the most stringent threshold at which it is reached.
            pr.append(p[::-1][np.searchsorted(rec[::-1],r,side='left')])
            auc.append(roc_auc_score(d.y,d.score));ap.append(average_precision_score(d.y,d.score))
        assert len(roc)==10
        assert abs(np.mean(auc)-pm.loc[k,'auc'])<1e-6 and abs(np.mean(ap)-pm.loc[k,'ap'])<1e-6,k
        assert np.allclose(np.mean(pr,axis=1),ap)
        y=np.mean(roc,axis=0);prec=np.mean(pr,axis=0)
        ax.plot(np.r_[0,x],np.r_[0,y],color=col,lw=2.55,linestyle=style,label=f'{k}   {np.mean(auc):.3f}')
        bx.step(np.r_[0,r],np.r_[prec[0],prec],where='pre',color=col,lw=2.55,linestyle=style,label=f'{k}   {np.mean(ap):.3f}')
        for name,a,b in [('ROC',x,y),('PR',r,prec)]:
            art.extend([dict(model=k,curve=name,x=i,y=j) for i,j in zip(a,b)])
    ax.plot([0,1],[0,1],color='#92A2AD',linestyle='--',lw=1.15)
    bx.axhline(17/43,color='#92A2AD',linestyle='--',lw=1.15)
    for q,title,xlabel,ylabel in [(ax,'ROC 곡선  ·  AUC','실패를 성공으로 오판한 비율','성공 재현율'),(bx,'정밀도–재현율 곡선  ·  AP','성공 재현율','성공 정밀도')]:
        q.set_xlim(0,1);q.set_ylim(0,1.02);q.set_xmargin(0)
        q.xaxis.set_major_formatter(PercentFormatter(1));q.yaxis.set_major_formatter(PercentFormatter(1))
        q.set_title(title,fontsize=15,weight='bold',loc='left',pad=14)
        q.set_xlabel(xlabel,labelpad=8);q.set_ylabel(ylabel,labelpad=8)
        q.grid(color=LINE,lw=.8)
        q.legend(loc='lower right' if q is ax else 'lower left',fontsize=10.8,facecolor='white',framealpha=.95,edgecolor='none',ncol=1)
    finish(fig,out,'curves','회색 점선은 무작위 순위의 기준이다. 정밀도 기준은 17/43이다. 순위가 좋아도 특정 임계값에서 성공 재현율이 높다는 보장은 없다.',
           {'':pd.DataFrame(art)},['oof_predictions','legacy_oof','paired_metrics'])

def frontier(out,df):
    fig=figure('성공 재현율을 높일 때 생기는 두 가지 상충 관계',
               '세 특징을 사용한 168개 모델·조건 조합  ·  각 점은 외부 검증 10회 평균  ·  진한 선은 두 지표가 동시에 더 좋은 후보가 없는 점을 연결')
    table=df[['model','recall','specificity','precision']].copy().set_index('model')
    for j,col in enumerate(['specificity','precision']):
        ax=fig.add_axes([.09+j*.48,.19,.392,.58])
        z=table[['recall',col]].to_numpy()
        mask=~((z[:,None,:]>=z[None,:,:]).all(-1)&(z[:,None,:]>z[None,:,:]).any(-1)).any(0)
        table['pareto_'+col]=mask
        a=table[mask].sort_values('recall')
        color=FAILURE if j==0 else SUCCESS
        ax.scatter(z[:,0],z[:,1],color='#92AABC',s=26,alpha=.58,edgecolors='none')
        ax.plot(a.recall,a[col],c=color,lw=2,marker='o',ms=6,mec='white',mew=.8)
        labels=[('lda_C',(-30,12)),('equal_B',(-15,13)),('saturate_B',(8,13)),('rank_A',(10,6)),('rank_F',(-62,-12))]
        for k,(dx,dy) in labels:
            q=a.loc[k]
            ax.annotate(k,(q.recall,q[col]),xytext=(dx,dy),textcoords='offset points',fontsize=11,color=color,weight='bold',
                        bbox=dict(fc='#FFFFFFDF',ec='none',pad=.6))
        ax.set_xlim(.19,.93);ax.set_ylim((.30,.98) if j==0 else (.35,.86))
        ax.set_title(f"{['실패 재현율','성공 정밀도'][j]}과 비교  ·  파레토 후보 {len(a)}개",fontsize=15,weight='bold',loc='left',pad=14)
        ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel('성공 재현율',labelpad=8);ax.set_ylabel(['실패 재현율','성공 정밀도'][j],labelpad=8)
        ax.grid(color=LINE,lw=.8)
    finish(fig,out,'frontier','점은 내부 검증으로 결정한 임계값을 그대로 평가한 결과다. 연결선 위의 중간값은 검증된 성능이 아니다.',
           {'':table.reset_index()},['comparison'])

def complexity(out,run):
    tr=pd.read_csv(run/'train_metrics.csv');cv=pd.read_csv(run/'cv_metrics.csv')
    paired=tr.merge(cv,on=['model','repeat','fold'],validate='1:1',suffixes=('_train','_val'))
    assert len(paired)==10080
    order=['saturate_B','equal_B','rank_B','logit_B','svm_B','select_B','cone_B','rbf_B','kernel_B','oblique_B','tree_B']
    t=paired.groupby('model')[['ba_train','ba_val']].mean().loc[order]*100
    t['gap']=t.ba_train-t.ba_val
    fig=figure('훈련에 맞춘 성능과 보지 않은 에피소드의 차이',
               '조건 B의 같은 60개 외부 분할에서 훈련 BA와 검증 BA를 쌍으로 비교  ·  각 fold를 같은 비중으로 평균')
    ax=fig.add_axes([.156,.175,.724,.57]);y=np.arange(len(t))
    ax.set_ylim(len(t)-.4,-.6);ax.set_xlim(50,85)
    ax.grid(axis='x',color=LINE)
    ax.hlines(y,t.ba_val,t.ba_train,color='#C7D4DF',lw=4)
    ax.scatter(t.ba_train,y,marker='D',s=78,c=VIOLET,label='훈련 BA',zorder=2)
    ax.scatter(t.ba_val,y,s=82,c=SUCCESS,label='검증 BA',zorder=3)
    ax.set_yticks(y,t.index);ax.tick_params(axis='y',pad=11)
    ax.set_xlabel('균형 정확도 (%)',labelpad=9)
    ax.text(85.8,-1.21,'차이 (%p)',ha='center',fontsize=13,weight='bold')
    for h,val in enumerate(t.gap):ax.text(85.8,h,f'{val:+.1f}',ha='center',va='center',fontsize=12.8,weight='bold')
    ax.legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(0,1),borderaxespad=0.)
    finish(fig,out,'complexity','차이가 클수록 훈련 성능이 검증에서 덜 유지됐다. 모델 계열은 복잡도의 간접 비교이며, 차이만으로 원인을 확정할 수 없다.',
           {'':t.reset_index()},['train_metrics','cv_metrics'])

def main(run):
    out=run/'performance';out.mkdir(exist_ok=True)
    pm=pd.read_csv(run/'paired_metrics.csv').set_index('model')
    a=pd.read_csv(run/'comparison.csv')
    b=pd.read_csv(run/'summary.csv')
    ep=pd.read_csv(run/'episode_votes.csv')
    assert len(a)==168 and len(ep)==ep.episode.nunique()==43 and ep.y.sum()==17
    bars(out,pm);scenes(out,b)
    for y in [1,0]:votes(out,ep,y)
    confusion(out,pm);frontier(out,a);complexity(out,run)
    rows=pd.read_csv(run/'oof_predictions.csv',float_precision='round_trip').query("test=='main'")
    legacy=pd.read_csv(run/'legacy_oof.csv',float_precision='round_trip')
    both=pd.concat([rows,legacy],ignore_index=True)
    assert len(both)==174*430 and not both.duplicated(['model','episode','repeat']).any()
    vote=both.groupby(['model','episode']).pred.sum().unstack(0)
    assert vote.shape==(43,174)
    assert np.array_equal(vote.to_numpy(),ep.set_index('episode').loc[vote.index,vote.columns].to_numpy())
    curves(out,pm,both)
    e=both.assign(tp=(both.pred*both.y),tn=(1-both.pred)*(1-both.y))
    t=e.groupby(['model','repeat'])[['tp','tn']].sum().groupby('model').mean()
    assert np.allclose(t.to_numpy(),pm.loc[t.index,['tp','tn']].to_numpy())
    audit=dict(n=43,success=17,failure=26,folds=6,repeats=10,split='main',seed=0,
               features=['tilt_change','lift_turn','unwind'],legacy='M1, F_NEAR in selected panels use other features',
               verified=dict(vote_cells=vote.size,oof_rows=len(both),means=len(t)),figures=META)
    (out/'source.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print('OK',len(META),'plots,',vote.size,'vote cells')
if __name__=='__main__': main(Path(sys.argv[1]).resolve())
