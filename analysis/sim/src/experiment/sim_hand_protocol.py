"""Materialize the label-independent search space before fitting any model."""
from pathlib import Path
import numpy as np

from src.features.sim_hand_bank import catalog, FEATURES, SPEC
from src.experiment.sim_common import ROOT, save_json

SEED = 204
PHYSICAL = [
    (FEATURES[4],"release_palm_vnorm","놓는 순간의 손바닥 회전과 병진"),
    ("right_thumb_pre_mean","right_index_pre_mean","개방 전 엄지·검지 자세"),
    ("pre_finger_spread_avg","pre_thumb_gap_avg","네 손가락 내부 및 엄지와의 협응"),
    ("right_thumb_post_rate","right_index_post_rate","개방 후 엄지와 검지 움직임"),
    ("right_thumb_aux_pre_track","right_thumb_pre_track","엄지 두 축의 명령·실측 오차"),
    ("post_wrist_speed_avg","post_palm_speed_avg","개방 후 손목과 손바닥 이동"),
    ("release_palm_vz","release_palm_vy","놓는 순간 수직·좌우 속도"),
    (FEATURES[2],"pre_finger_spread_avg","들기 중 닫힘 변화와 개방 전 굽힘 차이")]
ANCHORS = ["release_palm_vnorm",FEATURES[4],"pre_thumb_gap_avg","post_wrist_speed_avg"]


def inputs():
    defs = catalog()
    keys = list(defs)
    groups = {"strict5":list(FEATURES),"all":keys,
              "right_hand":[k for k,v in defs.items() if v["group"] in ("hand","fingers","release")],
              "correlation_reps":keys}
    pairs = {}
    def include(a,b,why):
        p = tuple(sorted((a,b),key=keys.index))
        pairs.setdefault(p, why)
    for a,b,why in PHYSICAL:
        include(a,b,why)
    rng = np.random.default_rng(SEED)
    for rep in range(2):
        order = rng.permutation(keys).tolist()
        if len(order)%2:
            order.append(order[0])
        for a,b in zip(order[::2], order[1::2]):
            include(a,b,f"무작위 짝짓기 {rep+1}회차, {defs[a]['definition_ko']}와 {defs[b]['definition_ko']} 조합 점검")
    assert set().union(*map(set,pairs)) == set(keys)
    base = dict(dataset="../../dataset/26_2_machinelearning_2nd_data_sim", split="data/splits/sim_hand_holdout42",
        coordinates=SPEC["coordinates"], phase_rules=SPEC["phase_rules"], features=keys,
        label_mapping={"fail":0,"success":1}, outer=5,inner=3,split_seed=42,holdout=9,
        model=dict(name="KMeansClassifier",k=[2,3],n_init=10,random_state=42,max_iter=300,tol=.0001),
        preprocessing="각 훈련 subset에서 관측률 ≥60%, 표준편차 >1e-10. 훈련 중앙값 대치·표준화. 작은 지정 조합은 탈락 열이 있으면 그 후보를 배제.",
        mapping="각 훈련 군집 다수 라벨, 동률은 훈련 전체 다수 → 작은 라벨. 성공 점수는 군집 내 훈련 성공 비율.",
        selection="내부 fold 균형정확도 평균 → macro F1 평균 → 작은 차원 → 작은 k → 고정 후보 순서. 12자리 반올림.",
        metrics="OOF 합산 균형정확도, macro/성공 F1, 정확도, 실패 재현율·성공 오경보, 혼동행렬. ARI/NMI·실루엣은 같은 fold 공간 안에서만.",
        dependencies="상대 경로는 analysis/sim 기준. Sim CSV의 측정값·실제 timestamp. label, path, ID, frame count는 입력에서 제외.",
        augmentation=False, output_root="output_v2/baseline/batch_cv", definitions=defs)
    rounds = [
        ("exp05",f"{len(keys)}feat_sim-right-hand","전체·오른손·기존 5개·훈련 상관군 대표 비교",
         dict(groups=groups, correlation="훈련 표준화 자료의 Spearman 절댓값으로 평균연결, 거리 0.2에서 절단. 각 군 내 평균 |rho|가 최대인 특징 → 유효율·기존 순서")),
        ("exp06","2feat_sim-right-pairs","물리적 특징 쌍과 무작위 쌍의 비교",
         dict(seed=SEED, pairs=[dict(features=list(p),rationale=w) for p,w in pairs.items()])),
        ("exp07","1to3feat_sim-right-refine","내부검증 상위 쌍에 하나를 더하거나 빼서 재평가하고 최종 절차 선택",
         dict(top_distinct_pairs=4,anchors=ANCHORS,refinement="상위 4쌍 각각에서 한 특징 제거 또는 다른 상위 쌍의 특징·사전 지정 앵커 하나 추가. 세 단계 후보 중 내부 지표로 최종 잠금."))]
    configs = []
    for no,tag,question,detail in rounds:
        name = f"{no}__{tag}__kmeans__nested-cv5"
        configs.append(dict(experiment_name=name,question=question,**base,**detail))
    return configs


if __name__ == "__main__":
    import json
    for cfg in inputs():
        path = ROOT / "experiments" / (cfg["experiment_name"]+".json")
        if path.exists():
            assert json.loads(path.read_text(encoding="utf-8")) == cfg
        else:
            save_json(path,cfg)
        print(path.name,len(cfg["features"]),len(cfg.get("pairs",[])))
