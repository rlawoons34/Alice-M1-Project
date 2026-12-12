"""Late-window sensitivity analysis. Read only exp26 development artifacts."""
import importlib.util
from pathlib import Path

import pandas as pd

here = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location("held_runner", here.with_name("sim_held_fk.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
import json
from datetime import datetime
import sys
import platform
from importlib.metadata import version

config = next((base.ANALYSIS/"experiments").glob("exp27__*.json"))
cfg = json.loads(config.read_text(encoding="utf8"))
if len(sys.argv)>1:
    cfg["parent"] = "runs/"+sys.argv[1]
src = base.ANALYSIS/cfg["parent"]
parent = json.loads(next(src.glob("exp26*__run.json")).read_text(encoding="utf8"))
assert parent["status"]=="complete" and parent["n_test"]==0
assert parent["source_sha256"]==base.source_hashes()

cfg.update(validation=base.VALID,logistic=base.CFG["logistic"],events=base.CFG["events"],
           held_window=base.CFG["held_window"],window_rule=base.CFG["window_rule"])


def read_dev(file):
    assert base.digest(src/file)==parent["files"][file]
    return pd.read_csv(src/file)


def analyze(out,stamp):
    d = read_dev("episode_features.csv")
    w = read_dev("held_windows.csv")
    s = read_dev("outer_splits.csv")
    assert len(d)==34 and set(d.episode_id)==set(s.episode_id)
    late = w[w.start_s>=w.ep_no.map(d.set_index("ep_no").o_s)-cfg["late_s"]-1e-9]
    d["late_second_close_rad"] = d.ep_no.map(late.groupby("ep_no").held_second_close_rad.max())
    d["n_late"] = d.ep_no.map(late.groupby("ep_no").size()).fillna(0).astype(int)
    base.csv(out/"episode_features.csv",d)
    base.csv(out/"late_windows.csv",late)
    base.csv(out/"outer_splits.csv",s)
    lines = ["# 개방 직전 1.2초만 사용한 보조 분석", "", cfg["status"],"",
             f"34개 중 {int((d.n_late==0).sum())}개는 조건을 만족하는 창이 없어 매 훈련 분할 중앙값으로 대치했다.",
             "산점도에서는 결측점을 제외하며 판정 집계에는 전부 포함한다. L2는 기울기와 늦은 추가 닫힘, L7은 여기에 닫힘 최대를 포함한다.",
             "", "|대상|모델|균형정확도|AUC|성공 재현율|실패 재현율|","|---|---|---:|---:|---:|---:|"]
    tables = {}
    for prefix,sub in [("",d),("without_49_51_",d[~d.ep_no.isin([49,51])])]:
        split = list(base.folds(sub.label.to_numpy(),base.VALID))
        if not prefix:
            for rep,fold,tr,va in split:
                assert set(sub.iloc[va].episode_id)==set(s[(s["repeat"]==rep)&(s.fold==fold)].episode_id)
        p, fits, _ = base.evaluate(sub,split,cfg["logistic"],models=cfg["models"])
        reps, summary = base.summarize(p)
        assert len(p)==len(sub)*20
        tables[prefix+"summary"] = summary.to_dict("records")
        cv = pd.DataFrame([dict(model=m,repeat=r,fold=f,**base.metrics(q))
                           for (m,r,f),q in p.groupby(["model","repeat","fold"])])
        for n,t in dict(oof_predictions=p,oof_metrics=reps,summary=summary,cv_metrics=cv).items():
            base.csv(out/(prefix+n+".csv"),t)
        base.save(out/(prefix+"outer_fits.json"),fits)
        if not prefix:
            ep = p.assign(correct=p.label.eq(p.predicted_label)).groupby(["ep_no","model"]).agg(
                n_correct=("correct","sum")).reset_index()
            base.plot(out,stamp,d,ep,cfg)
        for row in summary.itertuples():
            lines.append(f"|{len(sub)}개 {row.scope}|{row.model}|{row.ba_mean:.1%}|{row.auc_mean:.3f}|{row.success_recall_mean:.1%}|{row.fail_recall_mean:.1%}|")
    (out/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines))
    return tables


if __name__=="__main__":
    stamp = datetime.now(base.KST).strftime("%Y%m%d_%H%M%S_%f")
    out = base.ROOT/stamp
    out.mkdir(parents=True,exist_ok=False)
    print(out)
    record = out/(cfg["name"]+"__run.json")
    run = dict(experiment=cfg, run_id=stamp,status="running",python=platform.python_version(),
               packages={k:version(k) for k in parent["packages"]},n_dev=34,n_test=0,
               source_sha256={**base.source_hashes(),**{f.relative_to(base.TEAM).as_posix():base.digest(f) for f in (here,config)}})
    try:
        run.update(**analyze(out,stamp),status="complete")
    except Exception as e:
        run.update(status="failed",error=repr(e))
        raise
    finally:
        run.update(files={p.relative_to(out).as_posix():base.digest(p) for p in out.rglob("*") if p.is_file() and p!=record})
        base.save(record,run)
