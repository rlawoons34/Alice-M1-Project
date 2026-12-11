"""놓는 순간(release) 특징 5개 — sim 실패 기준("놓은 뒤·낙하 중 물체가 크게 회전·기울어짐")을 겨냥 (2026-12-11 재훈 요청).
모두 '놓기 전·놓는 순간'의 로봇 궤적만 쓴다(놓은 뒤 결과 신호 아님 → 태그 pre/during). 에피소드 하나만으로 계산(학습값 없음).

공통 처리
  - 작업 손 블록(state)의 팔 7관절 → 그 팔의 URDF 체인으로 FK(torso_link 기준). 오른팔이면 손바닥 y 부호 반전(왼손 기준 좌표).
  - 손 닫힘 c(t) = 손 6관절 |각도| 평균(strict5.hand_closure와 같음). 임계값 lo/hi = 에피소드 내 min + 0.25/0.55 × 범위.
  - 잡기-놓기 주기: c ≥ hi가 된 프레임(잡기) → 그 뒤 처음 c ≤ lo(놓기). 주기가 여러 개면(sim 다시 잡기)
    **잡기~놓기 사이 손바닥 이동 거리가 가장 긴 주기**를 실제 운반으로 본다(빈손 잡기는 거의 움직이지 않는다는 가정).
  - t_g = 잡기 시각, t_r = 놓기 시각. 놓기 직전 창 W = [t_r − 0.4 s, t_r] (sim 9.3 Hz에서 약 4프레임, real 30 Hz에서 약 12프레임).
  - 속도·각속도는 timestamp 기준 np.gradient / 회전행렬 차분. 초 단위라 fps가 달라도 같은 단위.

특징 (이름: 계산 · 물리 가설)
  release_palm_height_rel_m     : z(t_r) − z(t_g). 잡은 높이 대비 놓은 높이. 높이 놓을수록 떨어지며 돈다 → 클수록 실패
  release_palm_vz_mean_m_s      : W 구간 손바닥 z속도 평균. 내려가면서(음수) 놓으면 착지 충격 → 음수로 클수록 실패
  release_palm_speed_mean_m_s   : W 구간 손바닥 속력(3축) 평균. 움직이며 놓으면 물체가 밀려 기운다 → 클수록 실패
  release_palm_omega_mean_rad_s : W 구간 손바닥 각속도 크기 평균. 손목을 돌리며 놓으면 물체에 회전이 실린다 → 클수록 실패
  release_tilt_change_deg       : 잡을 때와 놓을 때 '손 좌표에서 본 연직축'의 각도 차 = 물체를 꽉 잡았다면 잡은 뒤 물체가
                                  기울어진 각도(요(yaw) 회전은 제외). 기운 채 놓으면 쓰러진다 → 클수록 실패
거울 불변: 높이·z속도·속력·각속도 크기·두 벡터 사이 각도는 좌우 반사에 불변(반전 데이터로 확인)."""
import numpy as np

from features.episode import ARM_SL
from features.strict5 import angular_velocity, closure_thresholds, estimate_fps, hand_closure
from robot.kinematics import forward_kinematics

HAND_SL = slice(7, 13)
WINDOW_S = 0.4
EZ = np.array([0.0, 0.0, 1.0])

FEATURES = {
    # 이름: (태그, 단위, 정의, 예측 방향: 실패 쪽 = "high"/"low")
    "release_palm_height_rel_m": ("during", "m", "z(t_r) − z(t_g), 작업 팔 FK 손바닥", "high"),
    "release_palm_vz_mean_m_s": ("pre", "m/s", "[t_r−0.4s, t_r] 손바닥 z속도 평균", "low"),
    "release_palm_speed_mean_m_s": ("pre", "m/s", "[t_r−0.4s, t_r] 손바닥 속력 평균", "high"),
    "release_palm_omega_mean_rad_s": ("pre", "rad/s", "[t_r−0.4s, t_r] 손바닥 각속도 크기 평균", "high"),
    "release_tilt_change_deg": ("during", "deg", "∠(R(t_g)ᵀ e_z, R(t_r)ᵀ e_z)", "high"),
}
NAMES = list(FEATURES)


def cycles(closure):
    """(잡기 프레임, 놓기 프레임) 목록. c ≥ hi 진입 → 그 뒤 처음 c ≤ lo."""
    lo, hi = closure_thresholds(closure)
    out, g = [], None
    for i, c in enumerate(closure):
        if g is None and c >= hi:
            g = i
        elif g is not None and c <= lo:
            out.append((g, i))
            g = None
    return out


def prepare(ep, chain):
    """공통 시계열과 사용할 주기. 반환 (k dict 또는 None, 메타, 사유). k = t, palm(작업 팔 기준), R, closure, g, r, v, w."""
    meta = dict(n_cycles=0, cycle_used=None, t_grasp=np.nan, t_release=np.nan, window_frames=0)
    s = ep.get("state")
    if s is None:
        return None, meta, "state 없음"
    t = np.asarray(ep["t"], float)
    if len(t) > 1 and np.any(np.diff(t) <= 0):
        t = np.arange(len(s)) / estimate_fps(t)
    palm, R = forward_kinematics(chain, s[:, ARM_SL])
    if ep.get("arm") == "right":
        palm = palm.copy()
        palm[:, 1] = -palm[:, 1]
    cl = hand_closure(s[:, HAND_SL])
    cyc = cycles(cl)
    meta["n_cycles"] = len(cyc)
    if not cyc:
        return None, meta, "잡기-놓기 주기 없음"
    path = [float(np.sum(np.linalg.norm(np.diff(palm[g:r + 1], axis=0), axis=1))) for g, r in cyc]
    k = int(np.argmax(path))
    g, r = cyc[k]
    meta.update(cycle_used=k + 1, t_grasp=float(t[g] - t[0]), t_release=float(t[r] - t[0]))
    v = np.gradient(palm, t, axis=0)
    w = np.linalg.norm(angular_velocity(R, t), axis=1)
    return dict(t=t, palm=palm, R=R, closure=cl, g=g, r=r, v=v, w=w), meta, ""


def compute(ep, chain):
    """반환: (특징 dict, 메타 dict, 사유 문자열). ep는 load_episode 결과(ep["arm"] = 작업 팔), chain = 그 팔의 체인."""
    vals = {n: np.nan for n in NAMES}
    k, meta, why = prepare(ep, chain)
    if k is None:
        return vals, meta, why
    t, palm, R, g, r, v, w = k["t"], k["palm"], k["R"], k["g"], k["r"], k["v"], k["w"]
    win = (t >= t[r] - WINDOW_S) & (t <= t[r])
    meta["window_frames"] = int(win.sum())
    if win.sum() < 2:
        return vals, meta, f"놓기 직전 창 프레임 부족({int(win.sum())})"
    vals["release_palm_height_rel_m"] = float(palm[r, 2] - palm[g, 2])
    vals["release_palm_vz_mean_m_s"] = float(np.mean(v[win, 2]))
    vals["release_palm_speed_mean_m_s"] = float(np.mean(np.linalg.norm(v[win], axis=1)))
    vals["release_palm_omega_mean_rad_s"] = float(np.mean(w[win]))
    a, b = R[g].T @ EZ, R[r].T @ EZ
    vals["release_tilt_change_deg"] = float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))
    return vals, meta, ""


# ---------------- 원시 궤적 창 (특징을 미리 고르지 않는 입력, 2026-12-11) ----------------
TRAJ_PRE_S = 2.0          # 놓기 전 2초
TRAJ_STEP_S = 0.1         # 0.1초 격자 → 21점 (sim 9.3 Hz보다 촘촘하지 않게)
TRAJ_CHANNELS = ["palm_dx_m", "palm_dy_m", "palm_dz_m", "palm_speed_m_s", "palm_vz_m_s", "palm_omega_rad_s",
                 "closure_norm"]


def trajectory_window(ep, chain):
    """[t_r − 2.0 s, t_r]를 0.1 s 격자(21점)에 선형 보간한 7채널. 위치는 놓는 순간 손바닥 기준 상대값(작업 팔 좌표).
    닫힘은 에피소드 내 [min, max]로 0~1. 창이 녹화 시작보다 앞서면 첫 값으로 채우고 meta["traj_padded_s"]에 기록.
    반환: (길이 147 벡터 또는 None, 메타, 사유). 벡터 순서 = 채널 우선(채널마다 21점)."""
    k, meta, why = prepare(ep, chain)
    if k is None:
        return None, meta, why
    t, palm, r, v, w, cl = k["t"], k["palm"], k["r"], k["v"], k["w"], k["closure"]
    grid = t[r] + np.arange(-TRAJ_PRE_S, 1e-9, TRAJ_STEP_S)
    span = cl.max() - cl.min()
    chans = [palm[:, 0] - palm[r, 0], palm[:, 1] - palm[r, 1], palm[:, 2] - palm[r, 2],
             np.linalg.norm(v, axis=1), v[:, 2], w, (cl - cl.min()) / span if span > 1e-9 else np.zeros_like(cl)]
    meta["traj_padded_s"] = float(max(0.0, t[0] - grid[0]))
    x = np.concatenate([np.interp(grid, t, c) for c in chans])
    return x, meta, ""
