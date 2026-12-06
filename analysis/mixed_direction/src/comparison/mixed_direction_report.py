"""Summarize paired external predictions and publish the episode-level scatter explorer."""
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D


GROUPS = {"fixed13":"EDA 고정 13개","fixed13_top2":"고정 13개 중 순열 상위 2개",
          "fixed13_top3":"고정 13개 중 순열 상위 3개","strict5":"김세민 Strict5",
          "common27":"공통 27개 전체","train_direction":"훈련에서 방향 일치 재선택",
          "common27_top3":"27개 중 방향 제한 없이 순열 상위 3개",
          "speed_roll":"속도 비율 + 어깨 roll 변화","speed_yaw":"속도 비율 + 어깨 yaw 변화"}
MODELS = {"logreg-l2":"L2 로지스틱","tree":"깊이 2 결정트리"}
AXES = {
    "pre_speed_ratio":"놓기 직전 / 운반 관절 속력 비율 (배)",
    "delta_posture_sh_r":"잡기→놓기 어깨 roll 변화 (rad)",
    "delta_posture_sh_y":"잡기→놓기 어깨 yaw 변화 (rad)",
    "pre_posture_sh_r":"놓기 직전 어깨 roll (rad)",
    "pre_posture_el_p":"놓기 직전 팔꿈치 pitch (rad)",
    "pre_posture_wr_y":"놓기 직전 손목 yaw (rad)",
    "delta_posture_wr_y":"잡기→놓기 손목 yaw 변화 (rad)",
    "pre_posture_wr_r":"놓기 직전 손목 roll (rad)",
    "delta_posture_wr_r":"잡기→놓기 손목 roll 변화 (rad)",
    "transport_speed_med":"운반 관절 속력 중앙값 (rad/s)",
    "transport_jerk_rms":"운반 관절 저크 RMS (rad/s³)",
    "transport_grip_sd":"운반 손가락 닫힘 표준편차 (정규화)",
    "track_err_transport":"운반 중 관절 추종오차 (rad)"}
EP = ["source","file_name"]
METHOD = ["group","model"]


def csv(table, path):
    table.to_csv(path, index=False, encoding="utf-8-sig")


def scoring(pred):
    rows = []
    for key, sub in pred.groupby(METHOD + ["repeat"]):
        row = dict(zip(METHOD + ["repeat"],key))
        for dom, d in sub.groupby("source"):
            failures = d.y_true.eq(0)
            tp = (d.y_pred.eq(1) & ~failures).sum()
            tn = (d.y_pred.eq(0) & failures).sum()
            row.update({f"{dom}_ba":0.5*(tp/(~failures).sum()+tn/failures.sum()),
                        f"{dom}_caught":tn, f"{dom}_missed":failures.sum()-tn,
                        f"{dom}_false_alarm":(~failures).sum()-tp})
        row["domain_macro_ba"] = (row["real_ba"]+row["sim_ba"])/2
        rows.append(row)
    return pd.DataFrame(rows)


def make_pdf(scatter, points, feature_table, pairs):
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,
                         "pdf.fonttype":42, "axes.spines.top":False, "axes.spines.right":False})
    handles = [Line2D([],[],marker="o",color="white",markerfacecolor=c,markersize=9,label=t)
               for c,t in [("#236889","실제 성공"),("#d36a36","실제 실패")]]
    ring = Line2D([],[],marker="o",color="white",markeredgecolor="#202830",markersize=11,
                  label="20회 중 한 번 이상 오분류 · 테두리가 굵을수록 잦음")
    def draw(ax, data, a, b, errors):
        for label, c in [(1,"#236889"),(0,"#d36a36")]:
            part = data[data.label.eq(label)]
            ax.scatter(part[a],part[b],c=c,s=29,alpha=.83,edgecolors="white",linewidths=.45)
        if errors:
            err = data[data.errors.gt(0)]
            ax.scatter(err[a],err[b],s=64,facecolors="none",edgecolors="#202830",
                       linewidths=.4 + 1.9*err.errors/20)
        ax.set_xlabel(AXES[a],fontsize=9)
        ax.set_ylabel(AXES[b],fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.15)
    with PdfPages(scatter/"pairwise_labels.pdf") as labels, PdfPages(scatter/"pairwise_oof_errors.pdf") as errors:
        for group,a,b in pairs:
            fig, axs = plt.subplots(1,2,figsize=(11.2,5.0),sharex=True,sharey=True)
            fig.subplots_adjust(left=.09,right=.98,bottom=.16,top=.77,wspace=.18)
            for ax,dom in zip(axs,["real","sim"]):
                sub = feature_table[feature_table.source.eq(dom)]
                draw(ax,sub,a,b,False)
                ax.set_title(f"{dom.upper()}  ·  {len(sub)}개",loc="left",fontsize=12)
            fig.suptitle(GROUPS[group]+"  |  실제 성공과 실패",x=.06,ha="left",fontsize=16)
            fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.055,.915),ncol=2,frameon=False)
            labels.savefig(fig)
            plt.close(fig)
            fig, axs = plt.subplots(2,2,figsize=(11.2,8.2),sharex=True,sharey=True)
            fig.subplots_adjust(left=.09,right=.98,bottom=.09,top=.85,hspace=.43,wspace=.18)
            for i,(model,title) in enumerate(MODELS.items()):
                for ax,dom in zip(axs[i],["real","sim"]):
                    sub = points[(points.group==group)&(points.model==model)&(points.source==dom)]
                    draw(ax,sub,a,b,True)
                    ax.set_title(f"{title}  ·  {dom.upper()}  ·  {len(sub)}개",loc="left",fontsize=11)
            fig.suptitle(GROUPS[group]+"  |  외부 검증 오분류",x=.06,ha="left",fontsize=16)
            fig.legend(handles=handles+[ring],loc="upper left",bbox_to_anchor=(.055,.938),ncol=3,frameon=False)
            errors.savefig(fig)
            plt.close(fig)


def report(out):
    manifest = next(out.glob("*__run.json"))
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    data = pd.read_csv(out/"development_features.csv")
    pred = pd.read_csv(out/"oof_predictions.csv")
    selection = pd.read_csv(out/"fold_selections.csv")
    folds = pd.read_csv(out/"fold_pfi.csv")
    per_repeat = scoring(pred)
    numeric = per_repeat.columns.difference(METHOD+["repeat"]).tolist()
    summary = per_repeat.groupby(METHOD)[numeric].mean().reset_index()
    variability = per_repeat.groupby(METHOD).domain_macro_ba.agg(["std","min","max"]).reset_index()
    summary = summary.merge(variability,on=METHOD).sort_values("domain_macro_ba",ascending=False)
    csv(summary,out/"summary.csv")
    csv(per_repeat,out/"per_repeat.csv")
    repeat_pfi = folds.groupby(["model","repeat","feature"])[["real_pp","sim_pp"]].sum().reset_index()
    repeat_pfi["macro_pp"] = (repeat_pfi.real_pp + repeat_pfi.sim_pp)/2
    importance = repeat_pfi.groupby(["model","feature"])[["real_pp","sim_pp","macro_pp"]].mean()
    importance["macro_repeat_sd_pp"] = repeat_pfi.groupby(["model","feature"]).macro_pp.std()
    importance["positive_repeats"] = repeat_pfi.assign(pos=repeat_pfi.macro_pp.gt(1e-9)).groupby(["model","feature"]).pos.sum()
    importance = importance.reset_index().sort_values(["model","macro_pp"],ascending=[True,False])
    csv(importance,out/"permutation_importance.csv")
    csv(repeat_pfi,out/"per_repeat_pfi.csv")
    adaptive = selection[selection.group.isin(["train_direction","fixed13_top2","fixed13_top3","common27_top3"])].copy()
    adaptive["features"] = adaptive.features.fillna("").str.split("|",regex=False)
    freqs = adaptive.explode("features").groupby(METHOD+["features"]).size().rename("fold_count").reset_index()
    csv(freqs.sort_values(METHOD+["fold_count"],ascending=[True,True,False]),out/"selection_frequency.csv")
    adaptive["combination"] = adaptive.features.map(lambda v:" + ".join(sorted(v)))
    combos = adaptive.groupby(METHOD+["combination"]).size().rename("fold_count").reset_index()
    csv(combos.sort_values(METHOD+["fold_count"],ascending=[True,True,False]),out/"combination_frequency.csv")
    unfinished = sorted(p for p in (out/"scatter").glob("*") if p.is_dir() and not (p/"source.json").exists())
    scatter = unfinished[-1] if unfinished else out/"scatter"/datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S_%f")
    scatter.mkdir(parents=True,exist_ok=True)
    points = pred.assign(failure_votes=pred.y_pred.eq(0).astype(int),
                         errors=pred.y_pred.ne(pred.y_true).astype(int)).groupby(METHOD+EP).agg(
        failure_votes=("failure_votes","sum"), errors=("errors","sum"),
        n=("repeat","count"),mean_p_success=("p_success","mean")).reset_index()
    points = points.merge(data[EP+["label"]+list(AXES)],on=EP,validate="many_to_one")
    assert len(points)==74*len(GROUPS)*len(MODELS) and points.n.eq(20).all()
    csv(points,scatter/"scatter_points.csv")
    fails = points[points.label==0].pivot(index=EP,columns=METHOD,values="failure_votes")
    fails.columns = ["__".join(c) for c in fails.columns]
    csv(fails.reset_index(),out/"failure_episodes.csv")
    ranks = meta["experiment"]["fixed13"]
    pairs = [("speed_roll","pre_speed_ratio","delta_posture_sh_r"),
             ("speed_yaw","pre_speed_ratio","delta_posture_sh_y")]
    make_pdf(scatter,points,data,pairs)
    csv(pd.DataFrame(pairs,columns=["group","x","y"]).assign(page=[1,2]),scatter/"pair_index.csv")
    template = Path(__file__).with_name("mixed_direction_scatter.html")
    ordered = data.sort_values(EP).reset_index(drop=True)
    payload = dict(axes=AXES,model_labels=MODELS,group_labels=GROUPS,
                   features=ordered[EP+["label"]+ranks].to_dict("records"),votes={})
    for (group,model), sub in points.groupby(METHOD):
        payload["votes"][group+"/"+model] = sub.sort_values(EP).failure_votes.tolist()
    html = template.read_text(encoding="utf-8").replace("__EPISODE_JSON__",json.dumps(payload,ensure_ascii=False,allow_nan=False))
    (scatter/"episodes.html").write_text(html,encoding="utf-8")
    (scatter/"source.json").write_text(json.dumps(dict(predictions="../../oof_predictions.csv",
        features="../../development_features.csv",split="mixed91_v1 development, 20 repeats",
        methods=MODELS, groups=GROUPS,axes=AXES,pdf_pairs=pairs,point_count=74,real=40,sim=34),
        ensure_ascii=False,indent=2),encoding="utf-8")
    link = scatter.relative_to(out).as_posix()
    lines = ["# Real·Sim 방향 일치 특징과 실패 탐지", "",
             f"[에피소드별 비교 산점도]({link}/episodes.html) · [전체 실패 38개의 탐지 횟수](failure_episodes.csv) · [13개 특징의 모델별 순열 중요도](permutation_importance.csv)",
             "", "공유 개발 에피소드 Real 40개(실패 17), Sim 34개(실패 21)의 외부 검증 예측이다. 각 반복에서 도메인별 균형정확도를 구해 두 값을 같은 비중으로 평균했다. 아래 건수는 20회 반복당 평균이다. 고정 13개와 어깨·속도 쌍은 보류를 포함한 선행 EDA에서 정했으므로 탐색 결과로 읽는다. 보류 17개의 예측은 생성하지 않았다.",
             "", "| 특징 조합 | 모델 | 주 지표 | Real BA | Sim BA | Real 실패 탐지 / 17 | Sim 실패 탐지 / 21 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        lines.append(f"| {GROUPS[row.group]} | {MODELS[row.model]} | {100*row.domain_macro_ba:.1f}% | {100*row.real_ba:.1f}% | {100*row.sim_ba:.1f}% | {row.real_caught:.2f} | {row.sim_caught:.2f} |")
    lines += ["", "## 13개 특징의 순열 중요도", "",
              "같은 검증 조각·환경 안에서 특징값을 균등하게 섞었을 때의 평균 균형정확도 하락(%p)이다. 0에 가까우면 해당 모델에서 값을 섞어도 성능이 거의 같았고 음수면 평균적으로 성능이 올랐다. 상위 2·3개 모델을 구성할 때는 각 외부 훈련 부분의 내부 검증 중요도로만 정했다.",
              "", "| 모델 | 특징 | Real 하락(%p) | Sim 하락(%p) | 평균 하락(%p) |",
              "|---|---|---:|---:|---:|"]
    for row in importance.itertuples():
        lines.append(f"| {MODELS[row.model]} | {AXES[row.feature]} (\x60{row.feature}\x60) | {row.real_pp:+.2f} | {row.sim_pp:+.2f} | {row.macro_pp:+.2f} |")
    lines += ["", "## 해석 범위", "",
              "훈련 내 방향 재선택은 공통 27개에서 내부 훈련·외부 재적합마다 처음부터 부호를 계산했다. 전체 27개, Strict5, 방향 제한 없이 고른 3개가 비교 기준이다. 고정 13개는 탐색 질문이다. 두 환경이 훈련에 모두 포함됐으므로 관찰하지 않은 환경으로의 전이는 이 평가로 측정할 수 없다.",
              "", "상위 조합의 구성은 분할과 모델에 따라 달라진다. [조합별 선택 횟수](combination_frequency.csv)와 [특징별 선택 횟수](selection_frequency.csv)는 각 모델의 외부 훈련 100개 기준이다. 검증에 등장하는 에피소드는 매 반복 동일하므로 20회의 반복을 서로 다른 1,480개 에피소드로 해석할 수 없다.",
              "", "규약 v1의 정식 모델은 L2 로지스틱이다. 깊이 2 결정트리는 같은 분할·주 지표를 사용한 추가 비교다. 두 모델 모두 혼합 훈련 공통 표준화 구성을 썼다. Claude 라우터와 전문가 모델의 성능 비교는 이번 실험 범위 밖이다."]
    (out/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    meta["source_sha256"].update({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in [Path(__file__),template]})
    meta.update(status="complete",scores=summary.to_dict("records"),
        output_files=sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p!=manifest))
    manifest.write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(summary[METHOD+["domain_macro_ba","real_ba","sim_ba"]].round(3).to_string(index=False))


if __name__=="__main__":
    report(Path(sys.argv[1]).resolve())
