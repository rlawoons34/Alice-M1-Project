"""Create a Korean report for each experiment and verify the frozen research bundle."""
import argparse
from collections import Counter
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from pypdf import PdfReader

from src.comparison.sim_hand_audit import audit
from src.dataset_split.sim_hand_holdout import SPLIT
from src.training.sim_hand_nested import ROOT, ROUNDS, config_paths, read, write, save_json, digest, now
from src.visualization.sim_hand_cluster_plots import plot_report


def table(headers,rows):
    return ["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|",
            *["| "+" | ".join(map(str,r))+" |" for r in rows]]


def md(path,lines):
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")


def scores(rows):
    return table(["조건","실패 탐지","성공 오경보","균형 정확도","macro F1","성공 F1","정확도"],
        [[k,f"{r.fail_as_fail:.0f}/{r.fail_as_fail+r.fail_as_success:.0f}",
          f"{r.success_as_fail:.0f}/{r.success_as_fail+r.success_as_success:.0f}",f"{r.balanced_accuracy:.1%}",
          f"{r.macro_f1:.3f}",f"{r.success_f1:.3f}",f"{r.accuracy:.1%}"] for k,r in rows])


def build(out):
    rec=read(out/"sim_batch_run.json")
    assert rec["status"]=="test_scored"
    checks=audit(out)
    report=out/"report"
    report.mkdir(exist_ok=True)
    cfgs=[read(out/p.name) for p in config_paths()]
    defs=read(out/"sim_feature_dictionary.json")
    dev=pd.read_csv(out/"sim_development_features.csv",index_col="episode_id",float_precision="round_trip")
    tx=pd.read_csv(out/"sim_test_features.csv",index_col="episode_id",float_precision="round_trip")
    y=pd.read_csv(SPLIT/"sim_development.csv",index_col="episode_id").label
    ty=pd.read_csv(SPLIT/"sim_test.csv",index_col="episode_id").label
    summary=pd.read_csv(out/"sim_summary.csv").set_index("variant")
    cv=pd.read_csv(out/"sim_cv_metrics.csv")
    oof=pd.read_csv(out/"sim_oof_predictions.csv")
    test=pd.read_csv(out/"sim_test_predictions.csv")
    metric=pd.Series(read(out/"sim_test_metrics.json"))
    folders=[out/f"fold_{i}" for i in range(1,6)]+[out/"sim_dev_refit"]
    evidence=[read(f/"sim_fold_evidence.json") for f in folders]
    evidence_final=evidence[-1]["choices"]
    chosen=evidence_final["selected"]
    clusters=pd.read_csv(folders[-1]/"sim_feature_clusters.csv")
    retained=int(clusters.feature_cluster.notna().sum())
    ncluster=clusters.feature_cluster.nunique()
    ledgers=[pd.read_csv(f/"sim_inner_candidates.csv") for f in folders]
    final=ledgers[-1]
    n_pair=len(cfgs[1]["pairs"])
    title={"exp05":"어떤 특징군에서 분리가 생기는가","exp06":"어떤 특징 쌍이 함께 작동하는가",
           "exp07":"상위 쌍에서 하나를 더하거나 빼면 어떻게 되는가"}
    reasons={"exp05":"전체 특징은 비슷한 팔 속도·가속도 통계에 거리를 여러 번 줄 수 있다. 전체, 상관군 대표, 오른손 중심, 기존 다섯 특징을 같은 분할에서 비교했다.",
        "exp06":"두 축의 물리적 의미를 읽을 수 있도록 손가락 협응과 손바닥 이동에 관한 가설 8개를 지정했다. 이어 seed 204로 185개 전체를 두 번 섞어 짝지었다. 홀수 개의 마지막 특징은 첫 특징과 연결했다. 중복을 제거했다.",
        "exp07":"각 외부 훈련 집합 안에서 내부 점수가 높은 서로 다른 4쌍을 골랐다. 한 특징만 남긴 경우와, 상위 쌍의 다른 특징 또는 사전 지정 앵커를 하나 더한 경우를 같은 내부 분할에서 다시 평가했다."}
    name_kor=lambda k:defs[k]["definition_ko"]
    def short(info):
        return " + ".join(name_kor(k) for k in info["feature_order"]) if len(info["feature_order"])<=3 else info["tag"]
    common="개발 34개에서 외부 층화 5분할, 각 외부 훈련 내부 층화 3분할을 사용했다. 결측이 40%를 넘는 열과 사실상 상수인 열을 각 훈련 부분에서 거른 뒤 중앙값 대치와 표준화를 적용했다. 검증 에피소드는 해당 학습 모델의 가장 가까운 중심으로 배정했다. 군집별 성공·실패 대응은 훈련 다수표로 정했다. 묶음 선택에는 내부 평균 균형 정확도, macro F1, 작은 차원, 작은 k, 후보 순서를 차례로 사용했다."
    groups=Counter(v["group"] for v in defs.values())
    for cfg,stage in zip(cfgs,ROUNDS):
        rr=summary.loc[stage]
        own=final[final.stage==stage]
        valid=own[own.valid].sort_values(["inner_ba","inner_f1","size","k"],ascending=[False,False,True,True])
        info=evidence_final[stage]
        lines=[f"# {stage} · {title[stage]}","","## 질문과 설계","",reasons[stage],"",common,"",
               "## 개발 결과","",*scores([(stage,rr)]),""]
        g=cv[cv.variant==stage]
        lines.append(f"외부 fold별 단순 평균은 ARI {g.ari.mean():.3f}, NMI {g.nmi.mean():.3f}, 실루엣 {g.silhouette.mean():.3f}였다. 실루엣은 계산 가능한 {g.silhouette.count()}/5개 fold의 평균이다. 군집 번호가 fold마다 달라 ARI·NMI를 OOF 전체에 합쳐 계산하지 않았다.")
        lines+=["","## 외부 fold별 실제 선택","",*table(["fold","특징 또는 그룹","차원","k","내부 균형 정확도","외부 균형 정확도"],
            [[i,short(e["choices"][stage]),len(e["choices"][stage]["feature_order"]),e["choices"][stage]["k"],
              f"{e['choices'][stage]['inner_ba']:.1%}",f"{g.loc[g.fold==i,'balanced_accuracy'].iloc[0]:.1%}"]
             for i,e in enumerate(evidence[:5],1)]),"","## 개발 전체 재적합에서의 선택 근거","",
            f"후보×k {len(own)}개 중 세 내부 fold 모두에서 평가 가능한 후보는 {len(valid)}개였다. "
            f"선택은 {short(info)} (k={info['k']}, 내부 균형 정확도 {info['inner_ba']:.1%})였다. {info['rationale']}.",
            "",*table(["상위 후보","k","내부 균형 정확도","내부 macro F1"],[
                [r.tag,r.k,f"{r.inner_ba:.1%}",f"{r.inner_f1:.3f}"] for r in valid.head(5).itertuples()]),""]
        if stage=="exp05":
            lines+=["## 모든 특징의 군집화","",
                f"185개 열마다 소속 또는 제외 상태를 기록했다. 개발 전체에서 사용 가능한 {retained}개를 "
                f"훈련 Spearman 상관거리 1−|ρ|의 평균연결로 묶어 대표 특징 {ncluster}개를 얻었다. "
                f"나머지 {len(defs)-retained}개는 관측률 또는 변동 조건을 충족하지 못했다. 부호가 반대여도 강하게 연동되는 특징은 같은 군에 들어갈 수 있다.",
                "",*scores([(k,summary.loc[k]) for k in ("all","right_hand","correlation_reps","strict5")]),"",
                "[185개 열의 소속·대표·유효율](../sim_dev_refit/sim_feature_clusters.csv)","",
                "오른손 중심 묶음은 외부 검증에서 성공을 한 번도 예측하지 못했다. 군집 내부 다수표가 실패로 몰리면서 생긴 결과다. 다음 단계에서는 어떤 두 신호가 함께 작동하는지 확인했다."]
        if stage=="exp06":
            cols=info["feature_order"]
            lines+=["## 쌍을 유지할 근거와 불확실성","",
                f"개발 전체에서는 {name_kor(cols[0])}와 {name_kor(cols[1])}가 선택됐다. 두 축으로 파지 이력과 개방 순간의 상태를 비교할 수 있다. "
                f"조사한 {n_pair}쌍 중 세 내부 fold에서 k 하나 이상으로 평가된 쌍은 {valid.tag.nunique()}개였다. "
                "소표본에서 많은 쌍을 검색했으므로 가장 높은 내부 점수는 탐색 지표다. 각 외부 fold의 선택 결과가 같은지 위 표에서 확인할 수 있다."]
        if stage=="exp07":
            cols=chosen["feature_order"]
            parent=evidence_final["exp06"]
            small=own[own.valid & own.feature_ids.map(lambda s:set(s.split("|")).issubset(set(cols)))]
            lines+=["## 특징 추가·제거 판단","",
                f"가장 좋은 원래 쌍의 내부 균형 정확도는 {parent['inner_ba']:.1%}, 최종 후보는 {chosen['inner_ba']:.1%}였다. "
                "같은 개발자료에서 반복 탐색한 수치다. 다음 표는 최종 조합에 포함된 특징만 남긴 후보의 내부 최고값이다.",
                "",*table(["특징","내부 최고 균형 정확도"],[[" + ".join(map(name_kor,k.split("|"))),f"{v:.1%}"]
                    for k,v in small.groupby("feature_ids").inner_ba.max().sort_values(ascending=False).items()]),"",
                f"외부 5개 fold에서 최종 절차가 선택한 서로 다른 조합은 {len({tuple(e['choices']['selected']['feature_order']) for e in evidence[:5]})}개다. "
                "시험을 열기 전에 최종 후보·중심·대치값·라벨 대응을 잠갔다. [보류 시험을 포함한 결론](sim_summary_report.md)"]
        lines+=["","[후보별 판단 근거 · 내부 3개 점수 · 평가 가능 여부](../sim_dev_refit/sim_inner_candidates.csv) · "
                "[외부 OOF 예측](../sim_oof_predictions.csv) · [군집 산점도](sim_cluster_plots.pdf)"]
        md(report/f"{stage}_sim_report.md",lines)
        # Files prefixed 'sim' as requested. Each model stores the actual outer fold choices.
        dest=out/(stage+"_sim")/"kmeans"
        dest.mkdir(parents=True,exist_ok=True)
        write(oof[oof.variant==stage],dest/"sim_oof_predictions.csv")
        write(g,dest/"sim_cv_metrics.csv")
        write(summary.loc[[stage]].reset_index(),dest/"sim_oof_metrics.csv")
        save_json(dest/"sim_model_config.json",dict(parameters=cfg["model"],fold_selection=[e["choices"][stage] for e in evidence[:5]],
            dev_refit=info,shared_fold_evidence="../../fold_N/sim_fold_evidence.json",evidence_template=True))
    plot_report(out,dev,tx,y,ty,defs)
    counts=chosen["cluster_train_counts_fail_success"]
    test_groups=test.groupby(["cluster","label"]).size()
    valid_complete=[dev[chosen["feature_order"]].notna().all(axis=1).sum(),tx[chosen["feature_order"]].notna().all(axis=1).sum()]
    lines=["# Sim 오른손 특징 탐색과 성공·실패 군집 검증","",
        f"개발 OOF에서 최종 선택 절차의 균형 정확도는 {summary.loc['selected','balanced_accuracy']:.1%}였다. "
        f"잠근 모델은 보류 시험 9개 중 실패 {int(metric.fail_as_fail)}/5개, 성공 {int(metric.success_as_success)}/4개를 맞혔다. "
        "현재 조합을 성공·실패 판정 또는 수행 품질 점수로 채택할 근거는 부족하다.","",
        "## 1. 자료와 특징","",
        f"Sim 43개, 개발 실패 {int((y==0).sum())}·성공 {int(y.sum())}, 보류 실패 {int((ty==0).sum())}·성공 {int(ty.sum())}. "
        "CSV의 관절 이름과 실제 timestamp로 오른팔 7축·오른손 6축을 읽었다. 손바닥은 URDF torso_link 기준 FK(m)다. "
        "성공·실패 라벨, 경로, 파일번호를 입력 특징에서 제외했다. 영상과 Real 궤적은 사용하지 않았다.","",
        f"총 {len(defs)}개다. 구성은 기존 5개 {groups['strict5']}, 구간 지속시간 {groups['phase']}, 손바닥 {groups['palm']}, "
        f"팔 {groups['arm']}, 구간별 손 닫힘 {groups['hand']}, 여섯 손가락 채널 상세 {groups['fingers']}, 개방 전후·개방 시점 {groups['release']}개다. "
        "손가락마다 개방 전 평균각·각도 변동·추종오차, 개방 시 각도, 개방 후 평균/최대 각속력·순변위·왕복량을 구했다. "
        "엄지와 보조축은 별도 채널이다. 각속력과 저크는 낮은 표본률에서 관측된 차분값이다.","",
        "김세민의 전체·구간별 운동 통계, 실루엣·ARI·NMI·성공 F1을 참고했다. 염승민의 개방 전후 시간창, "
        "훈련 군집 다수표 및 동일 모델의 훈련·검증 시각화를 적용했다. 두 팀원의 원래 개방 검출 방식은 다르므로 "
        "여기서는 exp04의 오른손 평균 닫힘 55% 이후 25% 재개방을 기준으로 전후 0.40초를 통일했다. "
        "일부 특징은 결측이며 모든 185개가 모든 에피소드에서 관측된 것은 아니다.","",
        "[특징 사전](../sim_feature_dictionary.json) · [개발 관측 수](../sim_feature_coverage.csv) · [43행 특징표](../sim_episode_features.csv)","",
        "## 2. 분할과 선택","",common,"",
        "43개 전체의 exp04 OOF와 산점도를 이전 작업에서 확인했다. 이번 분할은 본 탐색에 대한 보류이고 완전히 새로운 외부 시험은 아니다. "
        "모든 특징 쌍을 전수 탐색하면 17,020쌍이다. 모든 특징에 짝짓기 기회를 주고 탐색 횟수는 제한했다. "
        "군집 중심 추정은 무라벨이지만 조합·k 선택과 군집의 성공/실패 명명에는 훈련 라벨이 쓰였다.","",
        "## 3. 단계별 개발 OOF","",*scores([(k,summary.loc[k]) for k in ("majority","strict5_logreg","all","exp05","exp06","exp07","selected")]),"",
        "exp05는 묶음 네 종류 중 선택, exp06은 두 특징, exp07은 상위 쌍의 추가·제거, selected는 세 단계 전체 중 선택한 절차다. "
        "strict5_logreg는 동일한 개발 분할에서 C=1인 균형 가중 L2 로지스틱 회귀 기준선이다. "
        "각 표의 실패 탐지는 실제 실패 중 실패 예측, 성공 오경보는 실제 성공 중 실패 예측이다.","",
        "[exp05 특징군과 상관 군집](exp05_sim_report.md) · [exp06 물리·무작위 특징 쌍](exp06_sim_report.md) · [exp07 추가·제거](exp07_sim_report.md)","",
        "## 4. 고정 조합과 보류 시험","",
        f"개발 전체로 잠근 구성은 {short(chosen)}, k={chosen['k']}이다. 세 특징이 모두 실제 관측된 표본은 개발 {valid_complete[0]}/34, 시험 {valid_complete[1]}/9다. "
        "소지 추종오차는 개방 직전 명령과 실측 차이, 엄지 각도는 열리는 순간 손의 자세, 손바닥 속력은 그때의 병진 움직임을 나타낸다. "
        "물체의 회전이나 낙하, 접촉력을 직접 관측한 값은 없다.","",*scores([("고정 보류 시험",metric)]),"",
        *table(["군집","훈련 실패","훈련 성공","연결 라벨","시험 실패","시험 성공"],[
            [k,*values,["실패","성공"][chosen["cluster_labels"][k]],int(test_groups.get((k,0),0)),int(test_groups.get((k,1),0))]
            for k,values in enumerate(counts)]),"",
        f"시험 실루엣 {metric.silhouette:.3f}, ARI {metric.ari:.3f}, NMI {metric.nmi:.3f}. "
        "시험 표본은 실패 다수 군집으로만 배정됐다. 점 사이의 거리로 군집이 보이는 것과 그 군집이 성공·실패를 구분하는 것은 별개다. "
        "군집 성공 점수는 그 훈련 군집의 성공 비율이다. 수행 품질에는 별도의 관측 기준과 검증이 필요하다.","",
        "## 5. 결론과 다음 검증","",
        "추가·제거 절차에서 개발 성공 오경보는 줄었지만 놓친 실패는 늘었다. "
        "외부 fold마다 선택 조합이 달랐고 개발 전체 최종 조합은 소수 성공 군집에 의존했다. "
        "현재 특징은 후속 가설로 보관한다. 새 에피소드에서 잠근 조합을 먼저 검증하고, 특히 성공 사례가 어느 군집에 배정되는지 확인하는 편이 좋다. "
        "현재 시험을 본 뒤 고른 새 설정을 평가하려면 별도 신규 자료가 필요하다.","",
        "[훈련·검증·시험 군집도 16쪽](sim_cluster_plots.pdf) · [시험 원단위 특징 쌍](sim_test_raw_pairs.pdf) · "
        "[폴드와 예측 독립 검증](../sim_validation.json) · [시험 에피소드별 실제·예측](../sim_test_predictions.csv)","",
        "## 재현","", "analysis/sim 폴더에서 다음 순서로 실행한다. 첫 명령이 출력한 경로를 뒤 두 명령에 넣는다.","","```powershell",
        *rec["commands"],"```"]
    md(report/"sim_summary_report.md",lines)
    data=pd.concat([dev.assign(split="development",label=y),tx.assign(split="test",label=ty)]).sort_index()
    write(data,out/"sim_episode_features.csv",True)
    relational=[]
    for k,arr in zip(["development","test"],[dev,tx]):
        for c in arr:
            relational.append(dict(split=k,feature=c,observed=arr[c].count(),missing=arr[c].isna().sum()))
    write(pd.DataFrame(relational),out/"sim_all_feature_coverage.csv")
    checks.update(cluster_pdf_pages=len(PdfReader(report/"sim_cluster_plots.pdf").pages),
                  test_raw_pair_pages=len(PdfReader(report/"sim_test_raw_pairs.pdf").pages))
    assert checks["cluster_pdf_pages"]==16 and checks["test_raw_pair_pages"]==1
    points=pd.read_csv(report/"sim_cluster_plot_points.csv")
    for (stage,fold),p in points[points.split!="train"].groupby(["stage","fold"]):
        truth=(test if stage=="test" else oof[(oof.variant==stage)&(oof.fold==fold)]).set_index("episode_id")
        pt=p.set_index("episode_id").loc[truth.index]
        np.testing.assert_array_equal(pt[["cluster","label","prediction"]],truth[["cluster","label","prediction"]])
    save_json(out/"sim_validation.json",checks)
    for cfg,stage in zip(cfgs,ROUNDS):
        save_json(out/(cfg["experiment_name"]+"__run.json"),dict(run_id=out.name,status="completed",
            input=cfg["experiment_name"]+".json",shared_manifest="sim_batch_run.json",question=cfg["question"],
            features=cfg["features"],selection=evidence_final[stage],oof=summary.loc[stage].to_dict(),
            report=f"report/{stage}_sim_report.md",model=f"{stage}_sim/kmeans/sim_model_config.json"))
    for p in (Path(__file__).resolve(),ROOT/"src/comparison/sim_hand_audit.py",ROOT/"src/visualization/sim_hand_cluster_plots.py"):
        rec["code_sha256"][p.relative_to(ROOT).as_posix()]=digest(p)
    rec.update(status="completed",completed_at=now(),validation="sim_validation.json",report="report/sim_summary_report.md",
               files={p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name!="sim_batch_run.json"})
    save_json(out/"sim_batch_run.json",rec)
    assert all(digest(out/p)==h for p,h in read(out/"sim_batch_run.json")["files"].items())
    print(out/"report/sim_summary_report.md")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    build(parser.parse_args().run.resolve())
