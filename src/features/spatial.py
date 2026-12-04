"""손바닥 위치(torso_link 기준 FK)로 계산하는 특징.
모든 특징은 에피소드 하나만으로 계산되고 학습되는 값이 없다(=fold 밖에서 미리 계산해도 누수 아님).
새 특징을 추가할 때는 FEATURES에 이름·태그·단위·정의를 함께 등록한다."""
import numpy as np

from features.episode import ARM_SL
from robot.kinematics import forward_kinematics


def release_palm_height_rel_m(pos, fps, gd, tr):
    """손 열림 시작 시 손바닥 z − 잡기 완료 시 손바닥 z [m]. 클수록 높은 곳에서 놓음."""
    z = pos[:, 2]
    return float(z[tr] - z[gd])


def transport_palm_vy_mean_m_s(pos, fps, gd, tr):
    """운반 구간 [grasp_done, t_r)에서 손바닥 y좌표 시간미분의 평균 [m/s] (중앙차분, fps 사용)."""
    vy = np.gradient(pos[:, 1]) * fps
    return float(vy[gd:tr].mean())


# 이름: (함수, 태그, 단위, 정의(계산식), 쉬운 설명(보고서용))
# 태그: pre=놓기 전(원인), during=놓는 중, post=놓은 뒤(결과)
FEATURES = {
    "release_palm_height_rel_m": (
        release_palm_height_rel_m, "pre", "m",
        "손 열림 시작(t_r) 손바닥 z − 잡기 완료(grasp_done) 손바닥 z, torso_link 기준 FK",
        "병을 쥐었을 때보다 손이 얼마나 높은 곳에서 손가락을 펴기 시작했는지. 클수록 높은 곳에서 떨어뜨린 것"),
    "transport_palm_vy_mean_m_s": (
        transport_palm_vy_mean_m_s, "pre", "m/s",
        "[grasp_done, t_r) 구간 손바닥 y좌표 속도(np.gradient×fps) 평균, torso_link 기준 FK",
        "병을 쥔 뒤 놓기 직전까지, 손이 몸통 기준 좌우(y축) 방향으로 평균 얼마나 빠르게 움직였는지. "
        "음수 = y의 음의 방향(ROS 관례면 로봇 오른쪽, 좌표 방향은 미확인)"),
}


def compute(block, fps, events, names, chain):
    pos, _ = forward_kinematics(chain, block[:, ARM_SL])
    gd, tr = int(events["grasp_done"]), int(events["t_r"])
    return {n: FEATURES[n][0](pos, fps, gd, tr) for n in names}
