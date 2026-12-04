"""URDF에서 팔 체인(어깨 7관절 + 손바닥 고정 관절)을 뽑아 JSON으로 저장한다.
추출 방법은 12월02일 이전/fk.py(load_left_arm_chain, save_chain_json)와 같다: xml.etree로 joint의 origin(xyz, rpy)과
axis를 그대로 읽고, rpy는 Rz·Ry·Rx로 회전행렬 R0을 만든다. 관절 이름만 인자로 받게 일반화했다.
사용(저장소 루트에서):
  py -3.13 src/robot/build_chain.py            # right_arm_chain.json 생성 + 왼팔을 다시 뽑아 기존 파일과 대조
URDF(..\\urdf_alice_m1)는 읽기만 한다."""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
URDF_PATH = HERE.parents[2] / "urdf_alice_m1" / "alice_m1_urdf" / "alice_m1.urdf"
ARMS = {
    "left": (["l_sh_p", "l_sh_r", "l_sh_y", "l_el_p", "l_wr_y", "l_wr_p", "l_wr_r"], "l_hand", HERE / "left_arm_chain.json"),
    "right": (["r_sh_p", "r_sh_r", "r_sh_y", "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r"], "r_hand", HERE / "right_arm_chain.json"),
}


def _rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def extract_chain(urdf_path, arm_joints, end_joint):
    root = ET.parse(urdf_path).getroot()
    joints = {j.get("name"): j for j in root.iter("joint")}
    chain, prev_child = [], None
    for name in list(arm_joints) + [end_joint]:
        j = joints[name]
        parent, child = j.find("parent").get("link"), j.find("child").get("link")
        if prev_child is not None and parent != prev_child:
            raise ValueError(f"체인이 끊김: {name} parent={parent}, 이전 child={prev_child}")
        o = j.find("origin")
        xyz = [float(v) for v in o.get("xyz", "0 0 0").split()] if o is not None else [0, 0, 0]
        rpy = [float(v) for v in o.get("rpy", "0 0 0").split()] if o is not None else [0, 0, 0]
        ax = j.find("axis")
        axis = [float(v) for v in ax.get("xyz").split()] if ax is not None else None
        chain.append(dict(name=name, type=j.get("type"), xyz=np.array(xyz),
                          R0=_rpy_to_R(*rpy), axis=axis, parent=parent, child=child))
        prev_child = child
    return chain


def chain_to_json(chain):
    out = [dict(name=j["name"], type=j["type"], xyz=j["xyz"].tolist(), R0=j["R0"].tolist(),
                axis=j["axis"], parent=j["parent"], child=j["child"]) for j in chain]
    return json.dumps(out, indent=1)


def main():
    if not URDF_PATH.exists():
        print(f"URDF 없음: {URDF_PATH}")
        return 1
    left_text = chain_to_json(extract_chain(URDF_PATH, *ARMS["left"][:2]))
    existing = ARMS["left"][2].read_text(encoding="utf-8")
    same_text = left_text == existing
    same_values = json.loads(left_text) == json.loads(existing)
    print(f"왼팔 재추출 == left_arm_chain.json: 문자열 {same_text}, 값 {same_values}")
    right_path = ARMS["right"][2]
    right_text = chain_to_json(extract_chain(URDF_PATH, *ARMS["right"][:2]))
    if right_path.exists():
        print(f"right_arm_chain.json 이미 있음 → 재추출과 같은지: {right_path.read_text(encoding='utf-8') == right_text}")
    else:
        right_path.write_text(right_text, encoding="utf-8")
        print(f"저장: {right_path}")
    return 0 if (same_text and same_values) else 1


if __name__ == "__main__":
    sys.exit(main())
