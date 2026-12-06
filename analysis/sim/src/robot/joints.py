"""URDF 원문을 기준으로 관절 정보를 읽습니다. 각도 rad, 속도 rad/s, effort N·m.

ALICE_M1_ROBOT_INFO.md는 해석 근거이며 숫자는 반올림된 표 대신 XML에서 읽습니다.
손가락 CSV 별칭은 수집 코드로 확인해야 하는 명시적 대응 후보입니다.
"""
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import math
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import xml.etree.ElementTree as ET

import numpy as np

URDF_PATH = Path(__file__).resolve().parents[2] / "assets" / "alice_m1.urdf"
ARM_SUFFIXES = ('sh_p', 'sh_r', 'sh_y', 'el_p')
WRIST_SUFFIXES = ('wr_y', 'wr_p', 'wr_r')
FINGER_SUFFIXES = ('hand_index', 'hand_middle', 'hand_pinky', 'hand_ring',
                   'hand_thumb_y', 'hand_thumb_p')
JOINT_SUFFIXES = ARM_SUFFIXES + WRIST_SUFFIXES + FINGER_SUFFIXES
FINGER_URDF_SUFFIXES = MappingProxyType({
    'hand_index': 'index_proximal_joint',
    'hand_middle': 'middle_proximal_joint',
    'hand_pinky': 'pinky_proximal_joint',
    'hand_ring': 'ring_proximal_joint',
    'hand_thumb_y': 'thumb_metacarpal_joint',
    'hand_thumb_p': 'thumb_proximal_joint',
})


@dataclass(frozen=True)
class JointInfo:
    name: str
    joint_type: str
    parent_link: str
    child_link: str
    axis: tuple[float, float, float] | None
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    lower: float | None
    upper: float | None
    velocity: float | None
    effort: float | None
    mimic_joint: str | None
    mimic_multiplier: float | None
    mimic_offset: float | None

    @property
    def independent(self) -> bool:
        return self.joint_type != 'fixed' and self.mimic_joint is None

    @property
    def range_rad(self) -> float | None:
        if self.lower is None or self.upper is None:
            return None
        return self.upper - self.lower


def _vector(node, attribute, default):
    values = tuple(float(v) for v in node.get(attribute, default).split()) if node is not None else tuple(float(v) for v in default.split())
    if len(values) != 3 or not all(math.isfinite(v) for v in values):
        raise ValueError(f'잘못된 벡터: {attribute}')
    return values


@lru_cache(maxsize=4)
def load_joint_info(path: Path = URDF_PATH) -> Mapping[str, JointInfo]:
    """고정·연속·mimic을 포함한 모든 관절을 읽고 변경 불가능한 대응표를 반환합니다."""
    root = ET.parse(path).getroot()
    joints = {}
    for node in root.findall('joint'):
        name, kind = node.attrib['name'], node.attrib['type']
        if name in joints:
            raise ValueError(f'중복 관절: {name}')
        limit, mimic = node.find('limit'), node.find('mimic')
        def number(key):
            if limit is None or key not in limit.attrib:
                return None
            value = float(limit.attrib[key])
            if not math.isfinite(value):
                raise ValueError(f'{name}: 비정상 한계값')
            return value
        # fixed에 적힌 limit는 자유도를 의미하지 않습니다.
        lower = number('lower') if kind == 'revolute' else None
        upper = number('upper') if kind == 'revolute' else None
        if kind == 'revolute' and (lower is None or upper is None or lower >= upper):
            raise ValueError(f'{name}: 회전 관절 범위가 잘못되었습니다.')
        parent, child = node.find('parent'), node.find('child')
        if parent is None or child is None:
            raise ValueError(f'{name}: parent 또는 child 요소가 없습니다.')
        parent_link, child_link = parent.get('link'), child.get('link')
        if not parent_link or not child_link:
            raise ValueError(f'{name}: parent 또는 child의 link 속성이 없습니다.')
        origin, axis = node.find('origin'), node.find('axis')
        joints[name] = JointInfo(
            name, kind, parent_link, child_link,
            _vector(axis, 'xyz', '1 0 0') if kind != 'fixed' else None,
            _vector(origin, 'xyz', '0 0 0'), _vector(origin, 'rpy', '0 0 0'),
            lower, upper, number('velocity') if kind != 'fixed' else None,
            number('effort') if kind != 'fixed' else None,
            mimic.get('joint') if mimic is not None else None,
            float(mimic.get('multiplier', '1')) if mimic is not None else None,
            float(mimic.get('offset', '0')) if mimic is not None else None,
        )
    return MappingProxyType(joints)


def csv_joint_name(column: str, *, finger_mapping_confirmed: bool = False) -> str:
    """action/state 접두사를 제거하고 CSV 별칭을 URDF 관절명에 대응합니다."""
    name = column
    if '.' in column:
        source, name = column.split('.', 1)
        if source not in {'action', 'state'}:
            raise ValueError(f'지원하지 않는 입력 컬럼: {column}')
    if name[:2] not in {'l_', 'r_'} or name[2:] not in JOINT_SUFFIXES:
        raise ValueError(f'알 수 없는 관절 컬럼: {column}')
    suffix = name[2:]
    if suffix in FINGER_URDF_SUFFIXES:
        if not finger_mapping_confirmed:
            raise ValueError('손가락 CSV↔URDF 대응 확인 후 finger_mapping_confirmed=True로 설정하세요.')
        side = 'left' if name.startswith('l_') else 'right'
        return f'{side}_{FINGER_URDF_SUFFIXES[suffix]}'
    return name


def validate_joint_positions(positions, columns, *, position_unit,
                             finger_mapping_confirmed=False, tolerance=1e-6):
    """단위가 확인된 데이터만 범위를 검사합니다. 클리핑하거나 값을 수정하지 않습니다."""
    if position_unit != 'rad':
        raise ValueError('URDF 범위 검사는 position_unit="rad"일 때만 가능합니다.')
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('범위 허용 오차는 유한한 0 이상 값이어야 합니다.')
    values = np.asarray(positions, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(columns) or not np.isfinite(values).all():
        raise ValueError('검사할 관절 배열의 모양 또는 값이 잘못되었습니다.')
    joints = load_joint_info()
    for index, column in enumerate(columns):
        joint = joints[csv_joint_name(column, finger_mapping_confirmed=finger_mapping_confirmed)]
        lower, upper = joint.lower, joint.upper
        if lower is None or upper is None:
            raise ValueError(f'{column}: 위치 하한·상한이 없는 관절은 범위를 검사할 수 없습니다.')
        invalid = (values[:, index] < lower - tolerance) | (values[:, index] > upper + tolerance)
        if invalid.any():
            row = int(np.flatnonzero(invalid)[0])
            raise ValueError(f'{column}: 행 {row} 값 {values[row, index]} rad가 URDF 범위 '
                             f'[{lower}, {upper}]를 벗어났습니다.')


def limit_opening_calibration(hand, suffixes, *, closed_at_upper,
                              position_unit, finger_mapping_confirmed=False):
    """확인된 방향에 한해 URDF 끝점을 개방 기준으로 사용합니다. 실제 파지 자세와는 다릅니다."""
    if hand not in {'left', 'right'} or position_unit != 'rad':
        raise ValueError('손 방향과 rad 단위를 확인해야 합니다.')
    if set(closed_at_upper) != set(suffixes) or any(type(v) is not bool for v in closed_at_upper.values()):
        raise ValueError('각 손가락의 closed_at_upper 방향을 bool로 지정해야 합니다.')
    side = 'l' if hand == 'left' else 'r'
    closed, opened = {}, {}
    for suffix in suffixes:
        name = csv_joint_name(f'{side}_{suffix}', finger_mapping_confirmed=finger_mapping_confirmed)
        joint = load_joint_info()[name]
        lower, upper = joint.lower, joint.upper
        if lower is None or upper is None:
            raise ValueError(f'{name}: 위치 하한·상한이 없어 개방 기준을 만들 수 없습니다.')
        closed[suffix], opened[suffix] = ((upper, lower) if closed_at_upper[suffix]
                                         else (lower, upper))
    return closed, opened


def robot_metadata():
    """실험과 함께 저장할 URDF 사양 스냅샷입니다."""
    return {
        'urdf_path': str(URDF_PATH),
        'urdf_sha256': hashlib.sha256(URDF_PATH.read_bytes()).hexdigest(),
        'position_unit': 'rad', 'velocity_unit': 'rad/s', 'effort_unit': 'N*m',
        'finger_csv_mapping_candidates': dict(FINGER_URDF_SUFFIXES),
        'joints': {name: asdict(info) for name, info in load_joint_info().items()},
    }
