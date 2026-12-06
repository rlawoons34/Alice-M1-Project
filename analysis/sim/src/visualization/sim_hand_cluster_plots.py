"""Separate fold projections: fit plot PCA on training only and retain original assignments."""
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.comparison.sim_hand_audit import reconstruction
from src.training.sim_hand_nested import read, write, save_json

COLORS=["#236e99","#dd8b35","#4b9367"]


def panel(ax,coordinates,centers,cl,y,hat,ids,title,axes):
    for k,color in enumerate(COLORS[:len(centers)]):
        for lab,marker in ((0,"X"),(1,"o")):
            mask=(cl==k)&(y==lab)
            if mask.any():
                ax.scatter(*coordinates[mask].T,label=f"C{k} · "+("실패" if lab==0 else "성공"),
                           marker=marker,c=color,s=45,alpha=.88)
        ax.scatter(*centers[k],marker="*",s=155,color=color,edgecolor="#333333",zorder=5)
    bad=y!=hat
    ax.scatter(*coordinates[bad].T,facecolors="none",edgecolors="#1b1b1b",s=110,linewidths=1)
    if len(ids)<=9:
        for xy,eid in zip(coordinates,ids):
            ax.annotate(str(int(eid.split("_")[-1])),xy,xytext=(4,4),textcoords="offset points",fontsize=8)
    ax.set(title=title,xlabel=axes[0],ylabel=axes[1])
    ax.grid(alpha=.18)


def plot_report(out,dev,tx,y,ty,defs):
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"pdf.fonttype":42})
    pages,point_rows=[],[]
    report=out/"report"
    with PdfPages(report/"sim_cluster_plots.pdf") as pdf:
        for stage in ("exp05","exp06","exp07","test"):
            folds=range(1,6) if stage!="test" else [0]
            for fold in folds:
                ev=read(out/(f"fold_{fold}" if fold else "sim_dev_refit")/"sim_fold_evidence.json")
                info=ev["choices"][stage if fold else "selected"]
                a,b=ev["train"],ev["valid"] if fold else tx.index.tolist()
                A,B=dev.loc[a],dev.loc[b] if fold else tx
                ya,yb=y.loc[a].to_numpy(),(y.loc[b] if fold else ty).to_numpy()
                cols=info["feature_order"]
                def data(frame):
                    return frame[cols].fillna(dict(zip(cols,info["median"]))).to_numpy()
                p,q=data(A),data(B)
                centers=np.array(info["centers_raw_units"])
                if len(cols)>2:
                    mean,scale=np.array(info["mean"]),np.array(info["scale"])
                    pca=PCA(n_components=2).fit((p-mean)/scale)
                    p,q,centers=[pca.transform((v-mean)/scale) for v in (p,q,centers)]
                    axes=[f"훈련 주성분 {i+1} ({v:.0%})" for i,v in enumerate(pca.explained_variance_ratio_)]
                else:
                    axes=[defs[c]["definition_ko"]+" ("+defs[c]["unit"]+")" for c in cols]
                    if len(cols)==1:
                        p,q,centers=[np.column_stack((v[:,0],np.zeros(len(v)))) for v in (p,q,centers)]
                        axes+=["표시용 0선"]
                fig,axs=plt.subplots(1,2,figsize=(12,5.4),layout="constrained",sharex=True,sharey=True)
                page=len(pages)+1
                for ax,frame,xy,actual,split in zip(axs,[A,B],[p,q],[ya,yb],["train","valid" if fold else "test"]):
                    cl,hat=reconstruction(info,frame)
                    panel(ax,xy,centers,cl,actual,hat,frame.index,f"{split} · {len(frame)}개",axes)
                    for eid,pos,c,lab,h in zip(frame.index,xy,cl,actual,hat):
                        point_rows.append(dict(pdf_page=page,stage=stage,fold=fold,split=split,episode_id=eid,
                            x=pos[0],y=pos[1],cluster=c,label=lab,prediction=h,error=lab!=h))
                group="보류 시험" if stage=="test" else f"{stage} · 외부 fold {fold}"
                fig.suptitle(f"{group}   |   {len(cols)}개 특징 · {info['k']}개 군집",fontsize=15)
                fig.supxlabel("색은 같은 학습 모델의 군집   ·   × 실제 실패, ● 실제 성공   ·   ★ 중심   ·   검은 테두리 오분류",fontsize=10)
                pdf.savefig(fig)
                if stage=="test":
                    fig.savefig(report/"sim_test_clusters.png",dpi=150)
                plt.close(fig)
                pages.append(dict(page=page,stage=stage,fold=fold,feature_ids="|".join(cols),x_axis=axes[0],y_axis=axes[1]))
    write(pd.DataFrame(pages),report/"sim_cluster_page_index.csv")
    write(pd.DataFrame(point_rows),report/"sim_cluster_plot_points.csv")
    # Raw-unit scatter for the three locked features, on the single untouched-in-this-run holdout.
    pred=pd.read_csv(out/"sim_test_predictions.csv",index_col="episode_id").loc[tx.index]
    cols=read(out/"sim_model_lock.json")["choice"]["feature_order"]
    pairs=list(combinations(cols,2))
    if pairs:
        fig,axs=plt.subplots(1,len(pairs),figsize=(5*len(pairs),4.5),layout="constrained",squeeze=False)
        for ax,(a,b) in zip(axs.flat,pairs):
            for lab,marker,color in [(0,"X","#c44938"),(1,"o","#1976b8")]:
                ix=pred.label.eq(lab)
                ax.scatter(tx.loc[ix,a],tx.loc[ix,b],marker=marker,c=color,label=f"{['실패','성공'][lab]} {ix.sum()}")
            bad=pred.label!=pred.prediction
            ax.scatter(tx.loc[bad,a],tx.loc[bad,b],facecolors="none",edgecolors="black",s=94)
            ax.set(xlabel=defs[a]["definition_ko"]+" ("+defs[a]["unit"]+")",
                   ylabel=defs[b]["definition_ko"]+" ("+defs[b]["unit"]+")")
            ax.grid(alpha=.18)
            ax.legend()
        fig.suptitle("잠근 특징의 원단위 산점도 · 시험 9개 · 검은 테두리는 전체 모델의 오분류")
        fig.savefig(report/"sim_test_raw_pairs.pdf")
        plt.close(fig)
    save_json(report/"sim_plot_source.json",dict(raw="../sim_test_features.csv",predictions="../sim_test_predictions.csv",
              development_oof="../sim_oof_predictions.csv",page_index="sim_cluster_page_index.csv",
              plotted_points="sim_cluster_plot_points.csv",cluster_pdf="sim_cluster_plots.pdf",
              cluster_id_scope="stage and training fold",holdout_feature_pairs=pairs))
