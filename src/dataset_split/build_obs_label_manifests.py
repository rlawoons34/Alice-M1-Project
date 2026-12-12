"""영상 관찰표(사람이 채움) → exp08용 sim 라벨 목록 2개 (2026-12-12 재훈 요청).

규칙(팀 판정 규칙 v1의 outcome_state만 쓴다. 관찰표의 다른 열은 쓰지 않는다. 모델 입력 아님):
  agree   : 원래 라벨과 관찰이 일치하는 에피소드만. 평평-안돎 & 성공, (뒤집힘 | 기대어기욺) & 실패. 라벨 = 원래 라벨.
  relabel : 관찰 결과로 라벨을 정함. 평평-안돎 → 성공(1), 뒤집힘 | 기대어기욺 → 실패(0). 평평-돎·모름·빈칸은 제외.
평평-돎을 어느 쪽으로 볼지는 팀이 아직 정하지 않았으므로 두 목록 모두에서 뺀다.
라벨 판정은 사람이 한다. 이 스크립트는 정해진 규칙을 기계적으로 적용만 한다.

사용(저장소 루트에서):
  py -3.13 src/dataset_split/build_obs_label_manifests.py [관찰표.csv] [접미사]
  기본: data/annotations/sim_video_observation_filled_jaehun.csv, 접미사 jaehun
출력: data/manifests/sim_2nd__obs_agree__{접미사}.csv, sim_2nd__obs_relabel__{접미사}.csv (열은 sim_2nd.csv와 같음)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "manifests" / "sim_2nd.csv"
SUCCESS = {"평평-안돎"}
FAIL = {"뒤집힘", "기대어기욺"}


def build(obs, base):
    o = obs[["ep_no", "outcome_state", "label"]].rename(columns={"label": "label_name"})
    m = base.merge(o, on="ep_no", how="inner", validate="one_to_one")
    if len(m) != len(base):
        raise ValueError(f"관찰표와 목록의 에피소드가 맞지 않습니다: 목록 {len(base)}개, 일치 {len(m)}개")
    if not (m.label == (m.label_name == "success").astype(int)).all():
        raise ValueError("관찰표의 label 열과 목록의 원래 라벨이 다릅니다")
    state = m.outcome_state.fillna("").str.strip()
    agree = ((state.isin(SUCCESS)) & (m.label == 1)) | ((state.isin(FAIL)) & (m.label == 0))
    keep = state.isin(SUCCESS | FAIL)
    rel = m[keep].copy()
    rel["label"] = rel.outcome_state.str.strip().isin(SUCCESS).astype(int)
    cols = list(base.columns)
    return m[agree][cols].reset_index(drop=True), rel[cols].reset_index(drop=True), m


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "annotations" / "sim_video_observation_filled_jaehun.csv"
    tag = sys.argv[2] if len(sys.argv) > 2 else "jaehun"
    agree, rel, m = build(pd.read_csv(src, encoding="utf-8-sig"), pd.read_csv(BASE))
    out = ROOT / "data" / "manifests"
    for name, d in (("agree", agree), ("relabel", rel)):
        p = out / f"sim_2nd__obs_{name}__{tag}.csv"
        d.to_csv(p, index=False)
        print(f"{p.name}: {len(d)}개 (성공 {int(d.label.sum())} / 실패 {int((d.label == 0).sum())})")
    flipped = m[m.ep_no.isin(rel.ep_no)].set_index("ep_no").label != rel.set_index("ep_no").label
    print("relabel에서 원래 라벨과 바뀐 에피소드:", sorted(flipped[flipped].index.tolist()))
    print("두 목록 모두에서 빠진 에피소드(평평-돎·모름):", sorted(set(m.ep_no) - set(rel.ep_no)))


if __name__ == "__main__":
    main()
