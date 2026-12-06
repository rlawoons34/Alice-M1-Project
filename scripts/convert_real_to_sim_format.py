"""REAL CSV(state.*, 식별자 열 앞)를 SIM 열 형식(observation.state.*, 식별자 열 뒤)으로 변환.

값은 문자열 그대로 옮기고(재포맷·리샘플링 없음) 열 이름 변경과 순서 재배열만 한다.
엄지 매핑(thumb_p -> thumb, thumb_y -> thumb_aux)은 추정이다.

사용: python scripts/convert_real_to_sim_format.py [SRC] [DST] [SIM_REF]
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "dataset"
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "26_2_machinelearning_1st_data_real"
DST = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "26_2_machinelearning_1st_data_real2sim_fmt"
SIM_REF = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "26_2_machinelearning_2nd_data_sim"

FINGER = {"index": "index", "middle": "middle", "ring": "ring", "pinky": "pinky",
          "thumb_p": "thumb", "thumb_y": "thumb_aux"}  # thumb 2개는 추정
SIDE = {"l": "left", "r": "right"}


def rename(col: str) -> str:
    if col.startswith("state."):
        prefix, name = "observation.state.", col[len("state."):]
    elif col.startswith("action."):
        prefix, name = "action.", col[len("action."):]
    else:
        return col  # 식별자 열
    side, _, rest = name.partition("_")
    if rest.startswith("hand_"):
        name = f"{SIDE[side]}_{FINGER[rest[len('hand_'):]]}"
    return prefix + name


def read_rows(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def main():
    sim_header = read_rows(next(SIM_REF.glob("*/*.csv")))[0]
    for label in ("fail", "success"):
        (DST / label).mkdir(parents=True, exist_ok=True)
        for src in sorted((SRC / label).glob("*.csv")):
            rows = read_rows(src)
            new_names = [rename(c) for c in rows[0]]
            if sorted(new_names) != sorted(sim_header):
                raise ValueError(f"{src.name}: 열 집합이 SIM과 다름 {set(new_names) ^ set(sim_header)}")
            order = [new_names.index(c) for c in sim_header]
            with open(DST / label / src.name, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, lineterminator="\r\n")  # 원본과 같은 CRLF
                w.writerow(sim_header)
                for r in rows[1:]:
                    w.writerow([r[i] for i in order])
    print("done:", DST)


if __name__ == "__main__":
    main()
