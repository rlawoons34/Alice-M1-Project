"""exp26 plots are based on the saved episode-level OOF counts."""
from itertools import combinations
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import pandas as pd


def plot(out, stamp, d, episodes, cfg):
    dest = out/"scatter"/stamp
    dest.mkdir(parents=True)
    defs = cfg["features"]
    reps = cfg["validation"]["repeats"]
    pts = d[["ep_no","scene","label",*defs]].copy().set_index("ep_no")
    pts = pts.join((reps-episodes.pivot(index="ep_no",columns="model",values="n_correct")).add_prefix("errors_"))
    pts.to_csv(dest/"scatter_points.csv", encoding="utf-8-sig")
    panels = [(m,x,y) for m,names in cfg["models"].items()
              for x,y in (list(combinations(names,2)) or [(names[0],None)])]
    idx = []
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"pdf.fonttype":42})
    for err,file in enumerate(["pairwise_labels.pdf","pairwise_oof_errors.pdf"]):
        with PdfPages(dest/file) as pdf:
            for i in range(0,len(panels),4):
                fig, axes = plt.subplots(2,2,figsize=(10,7.4),layout="constrained")
                fig.suptitle("Sim 개발 34개   /   " + ("검증 10회 중 오분류 횟수" if err else "교수 제공 라벨"))
                for ax in axes.flat:
                    ax.set_visible(False)
                for ax,(m,x,y) in zip(axes.flat, panels[i:i+4]):
                    ax.set_visible(True)
                    yy = y or "label"
                    for lab,marker,color in [(0,"s","#c2583b"),(1,"o","#14776c")]:
                        p = pts[pts.label==lab]
                        style = dict(c=p["errors_"+m],cmap="viridis",vmin=0,vmax=10) if err else dict(color=color)
                        dots = ax.scatter(p[x],p[yy],marker=marker,edgecolors="#142e3b",linewidths=.4,
                                          label=["실패","성공"][lab],s=34,**style)
                    ax.set_title(m)
                    ax.set_xlabel(f"{defs[x][0]} ({defs[x][1]})")
                    if y:
                        ax.set_ylabel(f"{defs[y][0]} ({defs[y][1]})")
                    else:
                        ax.set(yticks=[0,1],yticklabels=["실패","성공"],ylim=(-.25,1.25))
                    if err:
                        fig.colorbar(dots,ax=ax,ticks=[0,5,10])
                    else:
                        ax.legend(fontsize=8)
                    idx.append(dict(pdf=file,page=i//4+1,model=m,x=x,y=yy,n=pts[[x,yy]].dropna().shape[0],
                                    errors=int(pts["errors_"+m].sum())))
                pdf.savefig(fig)
                plt.close(fig)
    pd.DataFrame(idx).to_csv(dest/"pair_index.csv",index=False,encoding="utf-8-sig")
    (dest/"source.json").write_text(json.dumps(dict(predictions="../../oof_predictions.csv",
        data="../../episode_features.csv",split="dev34",models=cfg["models"],points="scatter_points.csv",
        catalog="pair_index.csv"),ensure_ascii=False,indent=2),encoding="utf8")


def write_comparison(out,s,chosen,choices,cfg):
    lines = ["# Sim 개발 34개에서 손동작 특징 비교", "",
             f"시험 예측 전에 개발 데이터로 고정한 모델은 **{chosen}**이다. 6개 검증 분할의 예측을 모은 뒤 10회 평균했다.",
             "NESTED는 각 바깥 훈련 분할 안에서 후보를 다시 골랐을 때의 결과다. 34개를 반복 사용했다.",
             "", "## 후보", ""]
    for m,names in cfg["models"].items():
        lines.append("- "+m+"  "+" + ".join(cfg["features"][n][0] for n in names))
    lines += ["","## 같은 검증 분할에서 얻은 결과","",
              "|대상|모델|균형정확도|AUC|성공 재현율|실패 재현율|","|---|---|---:|---:|---:|---:|"]
    for scope in ("all","A","B"):
        for r in s[s.scope==scope].itertuples():
            lines.append(f"|{scope}|{r.model}|{r.ba_mean:.1%}|{r.auc_mean:.3f}|{r.success_recall_mean:.1%}|{r.fail_recall_mean:.1%}|")
    lines += ["","## 바깥 훈련 60회에서 선택된 횟수",""]
    for m,n in choices.chosen.value_counts().items():
        lines.append(f"- {m}  {n}회")
    lines += ["", cfg["limitations"],"", "[개별 판정](episode_oof.csv) · [특징 진단](feature_diagnostics.csv) · [장면 간 전이](scene_transfer.csv) · [선택 기록](inner_selection.csv)"]
    (out/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf8")
