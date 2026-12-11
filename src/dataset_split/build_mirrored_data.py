"""좌우 반전(거울) 데이터 생성: real(왼손 작업) → 오른손 작업, sim(오른손 작업) → 왼손 작업.
목적: 테스트에 손이 바뀐 입력(real-오른손, sim-왼손)이 들어와도 같은 판정이 나오는지 확인(12/11 교수 답변).

규칙 (12/06 설계안 §1·§9, EDA merge_norm에서 FK로 91/91 확인):
  - 왼쪽 열과 오른쪽 열을 통째로 맞바꾼다(state·action 모두, 팔 7관절 + 손 6관절).
  - 팔의 x·z축 회전 관절 sh_r, sh_y, wr_y, wr_r은 부호를 뒤집는다. y축 회전 sh_p, el_p, wr_p는 그대로.
    (URDF가 XZ 평면 대칭 → 왼팔 각도 q를 오른팔에 거울로 옮기면 위 4개만 부호 반전)
  - 손가락·엄지 각도는 부호를 바꾸지 않는다(굽힘 크기는 좌우 같은 뜻).
  - timestamp·식별자 열은 그대로. 열 순서도 원본 그대로(파일 형식 유지: real은 1차 형식, sim은 2차 형식).
원본 폴더는 읽기만 하고, 결과는 data/mirrored/ 아래에 쓴다. 다시 실행하면 같은 파일을 덮어쓴다(결정적).

실행(저장소 루트에서): py -3.13 src/dataset_split/build_mirrored_data.py
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]                     # 저장소 루트
SOURCES = {
    # 이름: (원본 폴더, 원래 작업 손, 반전 후 작업 손)
    "real_1st_mirrored_right": (ROOT / "dataset" / "26_2_machinelearning_1st_data_real", "left", "right"),
    "sim_2nd_mirrored_left": (ROOT / "dataset" / "26_2_machinelearning_2nd_data_sim", "right", "left"),
}
OUT = ROOT / "data" / "mirrored"
FLIP = ("sh_r", "sh_y", "wr_y", "wr_r")

# (왼쪽 패턴, 오른쪽 패턴). 1차: state.l_*, action.l_*  /  2차: observation.state.l_*, observation.state.left_*, action.left_*
_PAIRS = [(re.compile(r"^(.*\.)l_(.+)$"), r"\1r_\2"), (re.compile(r"^(.*\.)r_(.+)$"), r"\1l_\2"),
          (re.compile(r"^(.*\.)left_(.+)$"), r"\1right_\2"), (re.compile(r"^(.*\.)right_(.+)$"), r"\1left_\2")]


def partner(col):
    """좌우 짝 열 이름. 좌우가 없는 열(timestamp, 식별자)은 None."""
    for pat, rep in _PAIRS:
        if pat.match(col):
            return pat.sub(rep, col)
    return None


def joint_of(col):
    return col.rsplit(".", 1)[-1].split("_", 1)[-1]           # state.l_sh_r → sh_r, observation.state.left_index → index


def mirror_frame(df):
    """반전한 DataFrame과 (바꾼 열 수, 부호 반전 열 목록)."""
    out = df.copy()
    flipped = []
    n_swapped = 0
    for c in df.columns:
        p = partner(c)
        if p is None:
            continue
        if p not in df.columns:
            raise ValueError(f"짝 열이 없음: {c} ↔ {p}")
        v = pd.to_numeric(df[p], errors="coerce")
        if joint_of(c) in FLIP:
            v = -v
            flipped.append(c)
        out[c] = v
        n_swapped += 1
    return out, n_swapped, flipped


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    log = dict(created=datetime.now().isoformat(timespec="seconds"), rule=dict(
        swap="왼쪽 열 ↔ 오른쪽 열 (state·action, 팔 7관절 + 손 6관절)",
        sign_flip=list(FLIP), unchanged="sh_p, el_p, wr_p, 손가락·엄지, timestamp, 식별자 열"), datasets={})
    for name, (src, hand_before, hand_after) in SOURCES.items():
        rows = []
        for lab_dir, label in (("success", 1), ("fail", 0)):
            files = sorted((src / lab_dir).glob("episode_*.csv"))
            (OUT / name / lab_dir).mkdir(parents=True, exist_ok=True)
            for f in files:
                df = pd.read_csv(f)
                mdf, n_sw, flipped = mirror_frame(df)
                # 두 번 반전하면 원본으로 돌아오는지(값 비교) 확인
                back, _, _ = mirror_frame(mdf)
                num = [c for c in df.columns if partner(c) is not None]
                if not np.allclose(back[num].to_numpy(float), df[num].to_numpy(float), equal_nan=True):
                    raise RuntimeError(f"두 번 반전했는데 원본과 다름: {f}")
                dst = OUT / name / lab_dir / f.name
                mdf.to_csv(dst, index=False)
                ep_no = int(re.search(r"(\d+)", f.stem).group(1))
                rows.append(dict(episode_id=f"{lab_dir}/{f.name}", path=str(dst.relative_to(ROOT)).replace("\\", "/"),
                                 label=label, ep_no=ep_no, source=str(f.relative_to(ROOT)).replace("\\", "/"),
                                 n_rows=len(df), n_swapped_cols=n_sw, n_sign_flipped_cols=len(flipped)))
        man = pd.DataFrame(rows).sort_values("ep_no").reset_index(drop=True)
        man.to_csv(OUT / f"{name}__manifest.csv", index=False, encoding="utf-8-sig")
        log["datasets"][name] = dict(source=str(src.relative_to(ROOT)).replace("\\", "/"), hand_before=hand_before,
                                     hand_after=hand_after, n=len(man), n_success=int(man.label.sum()),
                                     n_fail=int((man.label == 0).sum()),
                                     sign_flipped_cols_per_file=int(man.n_sign_flipped_cols.iloc[0]),
                                     swapped_cols_per_file=int(man.n_swapped_cols.iloc[0]))
        print(f"{name}: {len(man)}개 (성공 {int(man.label.sum())} / 실패 {int((man.label == 0).sum())}), "
              f"파일당 좌우 교환 {man.n_swapped_cols.iloc[0]}열, 부호 반전 {man.n_sign_flipped_cols.iloc[0]}열")
    (OUT / "build_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(build())
