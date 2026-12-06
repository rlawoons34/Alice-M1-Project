"""Alice M1 팔 순기구학. 고정 체인 파일 left_arm_chain.json / right_arm_chain.json(URDF에서 추출,
robot/build_chain.py = 12월02일 이전/fk.py와 같은 방법. 왼팔은 다시 뽑아 기존 파일과 문자열까지 같음을 확인)을 쓴다.
기준 좌표계: torso_link. 허리 관절 값이 CSV에 없으므로 허리 자세는 고정이라고 가정한다(미확인)."""
import json
from pathlib import Path

import numpy as np

CHAIN_PATH = Path(__file__).resolve().parent / "left_arm_chain.json"
CHAIN_PATHS = {"left": CHAIN_PATH, "right": Path(__file__).resolve().parent / "right_arm_chain.json"}


def load_chain(path=None, arm="left"):
    """arm = left | right. path를 주면 그 파일을 쓴다(기존 호출 load_chain()은 왼팔 그대로)."""
    chain = json.loads(Path(path or CHAIN_PATHS[arm]).read_text(encoding="utf-8"))
    for j in chain:
        j["xyz"], j["R0"] = np.array(j["xyz"]), np.array(j["R0"])
    return chain


def _axis_rot(axis, q):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    c, s = np.cos(q)[:, None, None], np.sin(q)[:, None, None]
    return np.eye(3)[None] + s * K[None] + (1 - c) * (K @ K)[None]


def forward_kinematics(chain, q):
    """q: (T,7) 팔 관절각[rad]. 반환: 손바닥(left_base_link / right_base_link) 위치 (T,3)[m], 회전 (T,3,3)."""
    q = np.asarray(q, float)
    pos = np.zeros((q.shape[0], 3))
    R = np.tile(np.eye(3), (q.shape[0], 1, 1))
    qi = 0
    for jt in chain:
        pos = pos + R @ jt["xyz"]
        R = R @ jt["R0"][None]
        if jt["type"] == "revolute":
            R = R @ _axis_rot(jt["axis"], q[:, qi])
            qi += 1
    return pos, R
