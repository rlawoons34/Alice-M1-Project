"""좌우 거울 변환을 URDF 체인에서 자동으로 정한다(관절 이름이 아니라 관절 축 방향으로 부호를 정함).

근거(보고서 카드 6, RoboSTD arXiv 프리프린트의 시상면 미러 공식):
  몸통 좌표의 좌우 반사 S = diag(1, -1, 1) (torso_link 기준, y가 좌우 축).
  반사 S로 회전 Rot(v, q)를 비추면 S·Rot(v, q)·S = Rot(S·v, -q) 이다(반사는 회전 방향을 뒤집는다).
  따라서 반대 팔의 같은 관절 축 a' 에 대해
    a' =  S·v  → 반대 팔 각도 q' = -q  (λ = -1, 부호 반전)
    a' = -S·v  → 반대 팔 각도 q' = +q  (λ = +1, 그대로)
  관절 위치·고정 회전도 거울 짝이어야 한다: xyz' = S·xyz, R0' = S·R0·S. 하나라도 어긋나면 오류.
이 조건이 모두 맞으면 FK에서 p_dst(Λq) = S·p_src(q), R_dst(Λq) = S·R_src(q)·S 가 정확히 성립한다
(src/analysis/mirror_fk_check.py가 무작위 관절각과 실제 91개 에피소드로 수치 확인).
"""
import numpy as np

REFLECT = np.diag([1.0, -1.0, 1.0])     # torso_link 기준 좌우(y) 반사
TOL = 1e-9


def mirror_signs(src_chain, dst_chain, S=REFLECT, tol=TOL):
    """src 팔 관절각 q를 dst 팔로 옮길 부호 λ(길이 = 회전 관절 수)와 관절별 근거 표(list of dict).
    거울 짝이 아닌 체인이면 ValueError."""
    if len(src_chain) != len(dst_chain):
        raise ValueError(f"체인 길이가 다름: {len(src_chain)} vs {len(dst_chain)}")
    signs, rows = [], []
    for js, jd in zip(src_chain, dst_chain):
        if js["type"] != jd["type"]:
            raise ValueError(f"관절 종류가 다름: {js['name']}({js['type']}) vs {jd['name']}({jd['type']})")
        xyz_ok = np.allclose(np.asarray(jd["xyz"], float), S @ np.asarray(js["xyz"], float), atol=tol)
        r0_ok = np.allclose(np.asarray(jd["R0"], float), S @ np.asarray(js["R0"], float) @ S, atol=tol)
        if not (xyz_ok and r0_ok):
            raise ValueError(f"{js['name']}↔{jd['name']}: 위치 거울 {xyz_ok}, 고정 회전 거울 {r0_ok} → 거울 짝 아님")
        row = dict(src=js["name"], dst=jd["name"], type=js["type"], xyz_mirror=xyz_ok, R0_mirror=r0_ok)
        if js["type"] == "revolute":
            v = np.asarray(js["axis"], float)
            v = v / np.linalg.norm(v)
            a = np.asarray(jd["axis"], float)
            a = a / np.linalg.norm(a)
            sv = S @ v
            if np.allclose(a, sv, atol=tol):
                lam, rel = -1, "a' = S·v"
            elif np.allclose(a, -sv, atol=tol):
                lam, rel = 1, "a' = -S·v"
            else:
                raise ValueError(f"{js['name']}↔{jd['name']}: 축 {a}가 ±S·v={sv}와 다름 → 거울 짝 아님")
            signs.append(lam)
            row.update(axis_src=v.round(6).tolist(), axis_dst=a.round(6).tolist(), S_axis_src=sv.round(6).tolist(),
                       relation=rel, sign=lam)
        rows.append(row)
    return np.array(signs, dtype=float), rows


def mirror_q(q, signs):
    """(T, 7) 관절각 → 반대 팔 관절각. 두 번 적용하면 원래 값(λ² = 1)."""
    return np.asarray(q, float) * np.asarray(signs, float)[None, :]


def mirror_pose(p, R, S=REFLECT):
    """FK 결과(위치 (T,3), 회전 (T,3,3))의 좌우 거울: p' = S·p, R' = S·R·S."""
    return np.asarray(p, float) @ S.T, S[None] @ np.asarray(R, float) @ S[None]
