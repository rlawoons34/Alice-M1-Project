"""Scores and slicing grids are evaluated by the saved estimators. Never train a 2D substitute."""
from pathlib import Path
from datetime import datetime
import numpy as np,pandas as pd,sys,joblib,json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'models'))
import sim64_models as M
r=Path(sys.argv[1]); out=r/'boundary'; out.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'svg.fonttype':'path','pdf.fonttype':42,
  'font.size':11,'text.color':'#142e42','axes.labelcolor':'#214155','axes.edgecolor':'#aec5ca','axes.spines.top':False,'axes.spines.right':False,
  'xtick.color':'#375269','ytick.color':'#375269','axes.titleweight':'bold','axes.titlepad':8})
def read(file):return pd.read_csv(r/(file+'.csv'),float_precision='round_trip')
d=read('features');bundle=M.load_bundle(r); cache=joblib.load(r/'outer.joblib')
v=read('oof_predictions').query("test=='main' and model.str.endswith('_B')",engine='python')
X=d[M.NAMES].values;y=d.y.values
colors=['#C4542A','#007C81'];navy='#173853';pink='#8d478d';blue='#376cc7'
labels=['수직축 변화각 (°)','초기 회전량 (°)','풀림 차이 (rad)']
names=dict(equal='동등 가중',saturate='tanh 평균',rank='순위 평균',logit='로지스틱',svm='선형 SVM',rbf='RBF SVM',tree='직교 트리',oblique='사선 트리',anchor='수축 가중',cone='단조 방향거리',blend='평균과 최대',maximum='최댓값')
def title(k):return names.get(k,k)
def save(fig,name):
    for ext in ['png','svg']:fig.savefig(out/(name+'.'+ext),dpi=155,bbox_inches='tight',pad_inches=.13)
    plt.close(fig)
def layout(n,m,h=3.45,w=4.3):return plt.subplots(n,m,figsize=(m*w,n*h),layout='constrained',squeeze=False)
def axis(j):
    v=X[:,j]; t=np.ptp(v)*.065;return np.linspace(max(0,v.min()-t),v.max()+t,161)
def dots(ax,i,j):
    for s,shape in [('A','o'),('B','D')]:
        for h in (1,0):
            which=(d.scene==s)&(y==h)
            ax.scatter(X[which,i],X[which,j],s=33,c=colors[h],marker=shape,edgecolor='white',lw=.6,zorder=3)
    ax.set(xlabel=labels[i],ylabel=labels[j],xlim=axis(i)[[0,-1]],ylim=axis(j)[[0,-1]])
def grid(i,j,k,cut):
    xx,yy=np.meshgrid(axis(i),axis(j))
    xyz=np.empty((xx.size,3));xyz[:,i]=xx.ravel();xyz[:,j]=yy.ravel();xyz[:,k]=cut
    return xx,yy,xyz
def contour(ax,model,t,mesh,shade=False,c=navy,lw=1.6,alpha=1.):
    xx,yy,xyz=mesh
    a=(M.score(model,xyz)-t).reshape(xx.shape)
    if shade:ax.contourf(xx,yy,a,levels=[-2,0,2],colors=['#f8e9df','#dff2ef'])
    if a.min()<0<=a.max():ax.contour(xx,yy,a,levels=[0],colors=[c],linewidths=lw,alpha=alpha)
    return int((a>=0).sum())
def get(n):
    k,t=bundle['policies'][n+'_B']
    return bundle['models'][k],t
def note(fig,txt):fig.supxlabel(txt,fontsize=10,color='#365168')
info=[]
for i,j,k in [(0,1,2),(0,2,1),(1,2,0)]:
    cut=np.median(X[:,k]);mesh=grid(i,j,k,cut)
    for page,group in enumerate([['equal','saturate','rank','logit','svm','rbf'],['tree','oblique','anchor','cone','maximum','blend']]):
        fig,axs=layout(2,3,3.13)
        for ax,name in zip(axs.flat,group):
            m,t=get(name); count=contour(ax,m,t,mesh,True);dots(ax,i,j)
            info.append([i,j,k,cut,name,m['key'],t,count,len(mesh[2])])
            ax.set_title(f'{title(name)}   ·   문턱 {t:.3f}',fontsize=12)
        note(fig,f'전체 재학습 B   /   {labels[k]} = {cut:.4f} 고정     ·     배경은 단면 판정, 점은 43편의 실제 라벨을 투영     ·     청록 성공   주황 실패   ○ A   ◇ B')
        save(fig,f'slice_{i}{j}_{page}')
fig,axs=layout(1,3,3.55)
for j,(ax,z) in enumerate(zip(axs[0],[.25,.5,.75])):
    cut=np.quantile(X[:,2],z);mesh=grid(0,1,2,cut)
    for name,c in zip(['equal','saturate','logit','rbf'],[navy,pink,blue,'#93701a']):contour(ax,*get(name),mesh,c=c)
    dots(ax,0,1);ax.set_title(f'풀림 차이 Q{int(z*100)}   /   {cut:.4f} rad')
note(fig,'전체 재학습 B  ·  남색 동등 가중    보라 tanh    파랑 로지스틱    황토 RBF SVM    /    선이 없는 단면은 모두 같은 판정    ·    점은 실제 라벨의 투영')
save(fig,'quartiles')
mesh=grid(0,1,2,np.median(X[:,2]))
fig,axs=layout(2,3,3.1)
for name,ax in zip(['equal','anchor','saturate','logit','svm','tree'],axs.flat):
    for f,sel in cache:
        idx,t,_=sel[name+'_B']; contour(ax,f[list(f)[idx]],t,mesh,c=blue,lw=.65,alpha=.15)
    contour(ax,*get(name),mesh,c=navy,lw=2);dots(ax,0,1);ax.set_title(title(name))
note(fig,f'옅은 선은 외부 훈련 60개, 진한 선은 전체 재학습 B   /   풀림 차이 {mesh[2][0,2]:.4f} rad 고정   ·   점은 실제 라벨의 투영')
save(fig,'stability')
cc=read('coefficients');cons=read('boundary_consistency').set_index('model')
fig,axs=layout(1,3,3.7,4.45)
seq=['equal','anchor','logit','svm','sign','ridge'];xx=np.arange(len(seq))
for j,c in enumerate([colors[1],blue,colors[0]]):
    a=[cc[cc.model==k+'_B']['w_'+M.NAMES[j]].values for k in seq]
    b=axs[0,0].boxplot(a,positions=xx+(j-1)*.24,widths=.19,patch_artist=True,showfliers=False,medianprops=dict(color='white'))
    for p in b['boxes']: p.set_facecolor(c)
    axs[0,0].scatter([(j-1)*.24],[-2/3],color=c,s=28,marker='s',zorder=6)
axs[0,0].axhline(0,c='#7895a5',lw=1);axs[0,0].set_title('표준화 점수의 계수')
for i,(f,title0) in enumerate([('angle_refit','전체 재학습 법선과 각도 (°)'),('location','공통 원점의 부호 거리 (표준편차)')],1):
    ax=axs[0,i];ax.set_title(title0);ax.boxplot([cc[cc.model==k+'_B'][f].dropna() for k in seq],positions=xx,showfliers=False,medianprops=dict(color=colors[1]))
for ax in axs.flat:ax.set_xticks(xx,['동등','수축','로짓','SVM','부호','릿지'])
note(fig,'청록 수직축 변화각    파랑 초기 회전량    주황 풀림 차이     /     외부 훈련 60개 B   ·   이상점 생략, 전체 수치는 CSV   ·   거리와 각도는 전체 표준화 기준')
save(fig,'weights')
g=read('grid_coefficients');perf=read('grid_summary_B').set_index('key')
fig,axs=layout(2,3,3.15)
for row,name in enumerate(['logit','svm']):
    keys=[name+str(i) for i in range(3)]
    h=g.groupby('key')
    for j,c in enumerate([colors[1],blue,colors[0]]):
        col='w_'+M.NAMES[j]
        axs[row,0].errorbar(range(3),h[col].mean()[keys],yerr=h[col].std()[keys],color=c,marker='o',capsize=3)
    axs[row,0].set_title(title(name)+' 계수 평균과 표준편차')
    for j,key in enumerate(keys):
        # Display one common outer training split, including its own inner threshold.
        contour(axs[row,1],cache[0][0][key],g.query("split==0 and key==@key").threshold.iloc[0],mesh,c=[colors[1],blue,colors[0]][j])
    dots(axs[row,1],0,1);axs[row,1].set_title('첫 반복 1폴드 경계')
    ax=axs[row,2]; z=perf.loc[keys]
    for field,c in zip(['ba','recall','specificity'],[navy,colors[1],colors[0]]):ax.plot(range(3),100*z[field],color=c,marker='o',label={'ba':'BA','recall':'성공 재현','specificity':'실패 재현'}[field])
    ax.set_ylim(37,97);ax.set_title('각 C 고정 후 검증 (%)');ax.legend(ncols=3,fontsize=8,frameon=False,loc='lower left')
    for ax in axs[row,[0,2]]:ax.set_xticks([0,1,2],['0.1','1','10']);ax.set_xlabel('C')
note(fig,f'계수는 축·회전·풀림 순, 경계는 C = 0.1 · 1 · 10 순으로 청록·파랑·주황   /   풀림 {mesh[2][0,2]:.4f} rad 고정, 점은 실제 라벨의 투영   /   B')
save(fig,'regularization')
dist=read('distances');fig,axs=layout(1,2,3.9,6)
for ax,k in zip(axs.flat,['equal','svm']):
    u=dist[(dist.model==k+'_B')&dist.is_oof].groupby('episode').extended_distance.agg(['mean','std'])
    for h,c in enumerate(colors):
        q=u.loc[d.episode[y==h]];ax.errorbar(q.index,q['mean'],yerr=q['std'],fmt='o',ms=5,c=c,capsize=2)
    ax.axhline(0,color=navy,lw=1);ax.set(xlabel='에피소드 번호',ylabel='부호 거리 (표준편차)');ax.set_title(title(k))
    for ep in [3,21,38,49,52]:ax.annotate(str(ep),(ep,u.at[ep,'mean']),xytext=(4,6),textcoords='offset points',fontsize=9)
note(fig,'각 편을 뺀 10개 검증 평면의 평균과 표준편차   /   양수가 성공 쪽   ·   공통 좌표계에서 절단 전 평면을 연장한 값으로 실제 판정은 점수로 확인')
save(fig,'distance')
pd.DataFrame(info,columns='x y fixed median model key threshold positive grid_n'.split()).to_csv(out/'slices.csv',index=False)
if '--figures-only' in sys.argv: sys.exit(0)
# Standard OOF material. One page per B procedure, ring size = errors in ten trials.
p=r/'scatter'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');p.mkdir(parents=True)
v=v.merge(d,on=['episode','scene','y'],validate='many_to_one');v['error']=(v.pred!=v.y).astype(int);v.to_csv(p/'scatter_points.csv',index=False)
pages=[]
def draw(h=None):
    fig,axs=layout(1,3,4.0)
    wrong=0
    for ax,(i,j) in zip(axs.flat,[(0,1),(0,2),(1,2)]):
        dots(ax,i,j)
        if h is not None:
            err=h.groupby('episode').error.sum().reindex(d.episode).values
            assert len(err)==43 and np.isfinite(err).all() and err.sum()==h.error.sum()
            mask=err>0;wrong=int(err.sum())
            ax.scatter(X[mask,i],X[mask,j],facecolors='none',s=66+err[mask]*17,edgecolor=navy,lw=1.1)
    note(fig,('실제 라벨' if h is None else f'{h.model.iloc[0]}   ·   오분류 {wrong}/430   ·   원이 클수록 자주 틀림')+'    /    43편   ·   청록 성공   주황 실패   ○ A   ◇ B')
    return fig,wrong
with PdfPages(p/'pairwise_labels.pdf') as pdf:
    fig,_=draw();pdf.savefig(fig);plt.close(fig)
with PdfPages(p/'pairwise_oof_errors.pdf') as pdf:
    for j,(name,h) in enumerate(v.groupby('model')):
        fig,wrong=draw(h);pdf.savefig(fig);plt.close(fig)
        for a,b in [(0,1),(0,2),(1,2)]: pages.append([j+1,name,M.NAMES[a],M.NAMES[b],43,wrong])
pd.DataFrame(pages,columns=['page','model','x','y','points','errors_total']).to_csv(p/'pair_index.csv',index=False)
(p/'source.json').write_text(json.dumps(dict(csv='../../oof_predictions.csv',features='../../features.csv',split='main OOF repeats 0-9, B',models=sorted(v.model.unique()),axes=M.NAMES),indent=2),encoding='utf8')
print(p)
