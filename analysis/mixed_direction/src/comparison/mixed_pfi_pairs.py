"""Refit the two explicitly post-hoc PFI pairs and compare matched development episodes."""
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parent))
from mixed_direction_pfi import ROOT, KEY, balanced_weights, digest, fit, save_json, write_csv
from mixed_direction_report import AXES, GROUPS, MODELS, make_pdf, scoring


def run(path):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    parent = ROOT / cfg["parent_run"]
    original = json.loads(next(parent.glob("*__run.json")).read_text(encoding="utf-8"))
    assert original["status"] == "complete"
    first = original["experiment"]
    split = ROOT / first["repository"] / first["split_folder"]
    data = pd.read_csv(parent/"development_features.csv").sort_values(KEY).reset_index(drop=True)
    order = pd.MultiIndex.from_frame(data[KEY])
    outer = pd.read_csv(split/"outer_folds.csv")
    inner = pd.read_csv(split/"inner_folds.csv")
    def indices(frame):
        rows = order.get_indexer(pd.MultiIndex.from_frame(frame[KEY]))
        assert min(rows)>=0
        return rows
    y = data.label.to_numpy()
    dom = data.source.to_numpy()
    pfi = pd.read_csv(parent/"permutation_importance.csv")
    stamp = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT/first["output_root"]/stamp
    out.mkdir(parents=True)
    print(out,flush=True)
    preds, choices = [], []
    for group, cols in cfg["groups"].items():
        rank_model = "tree" if group.endswith("tree") else "logreg-l2"
        assert pfi[pfi.model==rank_model].nlargest(2,"macro_pp").feature.tolist() == cols
        x = data[cols].to_numpy()
        for (rep, fold), test_rows in outer.groupby(["repeat","fold"]):
            test = indices(test_rows)
            train = np.setdiff1d(np.arange(len(y)),test)
            folds = inner[(inner.repeat==rep)&(inner.outer_fold==fold)]
            assert set(indices(folds))==set(train)
            w = np.zeros(len(y))
            w[train] = balanced_weights(y[train],dom[train])/2
            for model in MODELS:
                params = first["model_parameters"][model].get("C",[None])
                score = np.zeros(len(params))
                if len(params)>1:
                    for _, valid_rows in folds.groupby("inner_fold"):
                        val = indices(valid_rows)
                        tr = np.setdiff1d(train,val)
                        for i,param in enumerate(params):
                            m = fit(model,param,x[tr],y[tr],first)
                            correct = (m.predict_proba(x[val])[:,1]>=0.5)==y[val]
                            score[i] += np.dot(w[val],correct)
                param = params[np.argmax(score.round(12))]
                m = fit(model,param,x[train],y[train],first)
                prob = m.predict_proba(x[test])[:,1]
                preds.append(pd.DataFrame(dict(group=group,model=model,repeat=rep,fold=fold,
                    source=dom[test],file_name=data.file_name.to_numpy()[test],y_true=y[test],
                    p_success=prob,y_pred=(prob>=0.5).astype(int))))
                choices.append(dict(group=group,model=model,repeat=rep,fold=fold,C=param,features="|".join(cols)))
    pred = pd.concat(preds,ignore_index=True)
    assert not pred.duplicated(["group","model","repeat",*KEY]).any()
    assert pred.groupby(["group","model",*KEY]).size().eq(20).all() and len(pred)==5920
    write_csv(pred,out/"oof_predictions.csv")
    write_csv(pd.DataFrame(choices),out/"fold_selections.csv")
    per_repeat = scoring(pred)
    write_csv(per_repeat,out/"per_repeat.csv")
    summary = per_repeat.drop(columns="repeat").groupby(["group","model"]).mean().reset_index()
    write_csv(summary,out/"summary.csv")
    agg = pred.assign(failure_votes=pred.y_pred.eq(0).astype(int),
                      errors=pred.y_pred.ne(pred.y_true).astype(int)).groupby(["group","model",*KEY]).agg(
        failure_votes=("failure_votes","sum"),errors=("errors","sum"),n=("repeat","count"),
        mean_p_success=("p_success","mean")).reset_index()
    points = agg.merge(data[KEY+["label"]+list(AXES)],on=KEY,validate="many_to_one")
    scatter = out/"scatter"/stamp
    scatter.mkdir(parents=True)
    write_csv(points,scatter/"scatter_points.csv")
    original_scatter = next((parent/"scatter").glob("*/episodes.html")).parent
    all_points = pd.concat([pd.read_csv(original_scatter/"scatter_points.csv"),points],ignore_index=True)
    failures = all_points[all_points.label==0].pivot(index=KEY,columns=["group","model"],values="failure_votes")
    failures.columns = ["__".join(v) for v in failures.columns]
    write_csv(failures.reset_index(),out/"failure_episodes.csv")
    GROUPS.update(cfg["group_labels"])
    pairs = [(g,*cols) for g,cols in cfg["groups"].items()]
    make_pdf(scatter,points,data,pairs)
    write_csv(pd.DataFrame(pairs,columns=["group","x","y"]).assign(page=[1,2]),scatter/"pair_index.csv")
    payload = dict(axes=AXES,model_labels=MODELS,group_labels=GROUPS,
                   features=data[KEY+["label"]+list(AXES)].to_dict("records"),votes={})
    for (group,model), sub in all_points.groupby(["group","model"]):
        payload["votes"][group+"/"+model]=sub.sort_values(KEY).failure_votes.tolist()
    template=Path(__file__).with_name("mixed_direction_scatter.html")
    html=template.read_text(encoding="utf-8").replace("__EPISODE_JSON__",json.dumps(payload,ensure_ascii=False,allow_nan=False))
    html=html.replace("'ga',db.group_labels,'fixed13'","'ga',db.group_labels,'pfi_pair_logreg'").replace(
        "'gb',db.group_labels,'fixed13'","'gb',db.group_labels,'pfi_pair_tree'").replace(
        "'x',db.axes,'pre_speed_ratio'","'x',db.axes,'delta_posture_sh_r'").replace(
        "'y',db.axes,'delta_posture_sh_r'","'y',db.axes,'transport_grip_sd'")
    (scatter/"episodes.html").write_text(html,encoding="utf-8")
    def relative(path, anchor):
        return Path(os.path.relpath(path,anchor)).as_posix()
    save_json(scatter/"source.json",dict(predictions="../../oof_predictions.csv",
        other_predictions=relative(parent/"oof_predictions.csv",scatter),features=relative(parent/"development_features.csv",scatter),
        split=first["split_folder"],groups=GROUPS,axes=AXES,pdf_pairs=pairs,point_count=74,real=40,sim=34))
    parent_report=relative(parent/"comparison.md",out)
    link=scatter.relative_to(out).as_posix()
    rows=["# 순열 중요도에서 고른 두 조합", "",
          f"[전체 모델·특징 조합의 에피소드 산점도]({link}/episodes.html) · [실패 38개 탐지표](failure_episodes.csv) · [13개 후보 순위와 훈련 내 조합 비교]({parent_report})",
          "", "어깨 roll 변화는 고정 13개에서 두 모델 모두 순열 중요도 1위였다. 각 모델에서 두 번째로 높았던 특징을 하나씩 붙였다. 두 조합은 74개 개발 에피소드의 검증 결과를 보고 정했으므로 아래 수치는 같은 자료에서 얻은 탐색 결과다. 에피소드별 판정 임계값은 0.5이고 건수는 반복당 평균이다.",
          "", "| 조합 | 모델 | 평균 BA | Real BA | Sim BA | Real 실패 탐지 / 17 | Sim 실패 탐지 / 21 |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for r in summary.itertuples():
        rows.append(f"| {GROUPS[r.group]} | {MODELS[r.model]} | {r.domain_macro_ba:.1%} | {r.real_ba:.1%} | {r.sim_ba:.1%} | {r.real_caught:.2f} | {r.sim_caught:.2f} |")
    (out/"comparison.md").write_text("\n".join(rows)+"\n",encoding="utf-8")
    save_json(out/(cfg["experiment_name"]+"__run.json"),dict(status="complete",run_id=stamp,experiment=cfg,
        parent=relative(next(parent.glob("*__run.json")),out),parent_input_sha256={name:digest(parent/name) for name in
        ["development_features.csv","permutation_importance.csv","oof_predictions.csv"]},
        split_sha256=first["split_sha256"],scoring=first["validation"],preprocessing=first["preprocess"],
        features={c:original["feature_definitions"][c] for v in cfg["groups"].values() for c in v},
        model_parameters=first["model_parameters"],versions=original["versions"],training_count=74,holdout_scored=0,
        source_sha256={p.name:digest(p) for p in [Path(__file__),path,template,Path(__file__).with_name("mixed_direction_pfi.py"),Path(__file__).with_name("mixed_direction_report.py")]},
        command=f".\\.venv-strict5\\Scripts\\python.exe -I -B src/comparison/mixed_pfi_pairs.py experiments/{path.name}",
        scores=summary.to_dict("records"),output_files=sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())))
    print(summary[["group","model","domain_macro_ba","real_ba","sim_ba"]].round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(Path(sys.argv[1]).resolve())
