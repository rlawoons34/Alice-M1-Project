"""김세민 Strict5 특징 5개. 정의는 세민님 저장소(diagolden-k/Alice-M1-pick-place-analysis,
커밋 cfde2472cf6ed25186b88eff22c2540b08371680)를 그대로 옮긴 것이다. 정의를 바꾸지 않는다.
  - 구간 분할: viz/phases.py estimate_phases (아래 estimate_phases, 30 fps에서 동작 동일)
  - 손 닫힘: viz/alice_arm_fk.py hand_closure = 손 6관절(손가락 4 + 엄지 2) |각도|의 평균
  - 손바닥 FK: 우리 robot/kinematics.py(left_arm_chain.json / right_arm_chain.json). 왼팔은 세민님 alice_arm_fk.py와
    위치·회전이 같음을 확인(check_strict5_reference.py가 48개 전체 차이를 기록)
  - approach_track_err_std, carry_right_vy_mean: viz/build_phase_features.py
  - novel_*: ml/build_novel_physics_features.py (release_i도 이 파일의 정의)
세민님 코드와 다른 점: 오른팔 열이 없어도 읽는다(값에는 영향 없음), 실패한 에피소드는 NaN+사유.
모든 값은 에피소드 하나만으로 계산된다(학습되는 값 없음 → fold 밖에서 계산해도 누수 아님).

sim(2차, 약 9.3 Hz·오른팔) 이식 (2026-12-03 재훈 승인, 0단계 변경안):
  - 고정 프레임 상수는 '30 fps 기준 프레임 수 n30'으로 두고 frames = max(하한, round(n30 × fps / 30))로 바꾼다.
    fps = 30.0에서는 원래 정수가 그대로 나온다. 평활 창은 가장 가까운 홀수.
  - 길이 비율 상수(t//80, t//20, 0.04·t, 0.55·(t−grasp_i), t//6 등)와 구조 상수(t<12, t−6…t−1 clip)는 그대로 둔다.
  - fps = round(1/median(Δtimestamp), 6), 추정 실패 시 30. real은 1/median이 30.000000000000107이라
    반올림해야 정확히 30.0이 되어 기존 값과 비트까지 같다. 로더의 ep["fps"](exp01·02 특징용)는 건드리지 않는다.
  - lift 기울기는 '30 fps 환산 프레임' x = arange × (30/fps)에 회귀한다(real은 ×1.0, sim은 (t−t0)×30과 같음).
  - 오른팔이면 FK 손바닥 y의 부호를 바꾼 '작업 팔 기준 좌표'로 구간 분할과 vy를 계산한다(좌우 거울).
    회전 R은 바꾸지 않는다(각속도 크기는 거울과 무관). 손가락 값도 무관."""
import numpy as np

from features.episode import ARM_SL
from robot.kinematics import forward_kinematics

HAND_SL = slice(7, 13)        # 블록 열: index, middle, pinky, ring, thumb_y, thumb_p (세민님 HAND_JOINT_NAMES 순서)
FINGER4_SL = slice(7, 11)     # 손가락 4개 (index, middle, pinky, ring)
POST_RELEASE_FRAMES = 12      # 놓은 뒤 약 0.4초 = 30 fps 기준 12프레임. 실제 프레임 수는 post_release_frames(fps)
NOMINAL_FPS = 30.0

# 30 fps 기준 프레임 수(n30)와 하한. 초 = n30 / 30. (0단계 변경안 표)
N30 = dict(smooth_win=7, persist_min=3, release_search_min=8, release_guard=5, grasp_end_min=6,
           retreat_min_a=3, retreat_min_b=3, retreat_min_c=2, post_release=POST_RELEASE_FRAMES, lift_min=3)
FLOOR = dict(smooth_win=1, persist_min=1, release_search_min=1, release_guard=1, grasp_end_min=1,
             retreat_min_a=1, retreat_min_b=1, retreat_min_c=1, post_release=1, lift_min=3)


def estimate_fps(t):
    """timestamp 중앙 간격으로 fps 추정(소수 6자리 반올림). 간격이 없거나 증가하지 않으면 30."""
    t = np.asarray(t, float)
    if len(t) < 2:
        return NOMINAL_FPS
    dt = np.diff(t)
    if not (np.isfinite(dt).all() and (dt > 0).all()):
        return NOMINAL_FPS
    return round(float(1.0 / np.median(dt)), 6)


def frames(name, fps):
    """N30[name]을 fps에 맞춘 프레임 수. fps = 30.0이면 N30 값 그대로."""
    if name == "smooth_win":
        x = N30[name] * fps / NOMINAL_FPS
        return max(FLOOR[name], 2 * int(round((x - 1) / 2)) + 1)
    return max(FLOOR[name], int(round(N30[name] * fps / NOMINAL_FPS)))


def frame_table(fps):
    return {n: frames(n, fps) for n in N30}


def post_release_frames(fps):
    return frames("post_release", fps)


# ---------------- 구간 분할 (viz/phases.py) ----------------
def _smooth(x, win=7):
    if len(x) < win:
        return np.asarray(x, dtype=float).copy()
    return np.convolve(np.asarray(x, dtype=float), np.ones(win) / win, mode="same")


def _rising_edge_info(x, thr, persist=5):
    for i in range(0, len(x) - persist):
        if x[i] < thr and np.all(x[i + 1:i + 1 + persist] >= thr):
            return i + 1, True
    idx = np.where(x >= thr)[0]
    return (int(idx[0]) if len(idx) else len(x) // 3), False


def _falling_edge_info(x, thr, start, persist=5):
    for i in range(start, len(x) - persist):
        if x[i] >= thr and np.all(x[i + 1:i + 1 + persist] < thr):
            return i + 1, True
    idx = np.where(x[start:] < thr)[0]
    return (int(start + idx[0]) if len(idx) else len(x) - 1), False


def _rising_edge(x, thr, persist=5):
    return _rising_edge_info(x, thr, persist)[0]


def _falling_edge(x, thr, start, persist=5):
    return _falling_edge_info(x, thr, start, persist)[0]


def _phase_list(t, bounds, names):
    phases = []
    for i in range(t):
        for k in range(len(names)):
            if bounds[k] <= i < bounds[k + 1]:
                phases.append(names[k])
                break
    return phases


def estimate_phases(palm, closure, timestamps, fps=None, return_info=False):
    """approach → grasp → lift → carry_right → place → retreat. torso 기준(+X 앞, +Y 왼쪽, +Z 위).
    palm은 작업 팔 기준 좌표(오른팔이면 y 부호를 바꾼 값)를 받는다.
    fps가 None이면 30(세민님 원래 동작). return_info=True면 (phases, info): 이벤트를 규칙대로 찾았는지/대체 규칙을 썼는지."""
    fps = NOMINAL_FPS if fps is None else float(fps)
    t = len(palm)
    info = dict(n=t, fps=fps, frames=frame_table(fps), too_short=False, span_degenerate=False)
    if t < 12:
        info["too_short"] = True
        phases = ["other"] * t
        return (phases, info) if return_info else phases
    win = frames("smooth_win", fps)
    py, pz, cl = _smooth(palm[:, 1], win), _smooth(palm[:, 2], win), _smooth(closure, win)
    ts = np.asarray(timestamps, dtype=float)
    if len(ts) != t or np.any(np.diff(ts) <= 0):
        ts = np.arange(t, dtype=float) / fps
    vy, vz = np.gradient(py, ts), np.gradient(pz, ts)

    cl_min, cl_max = float(np.min(cl)), float(np.max(cl))
    span = cl_max - cl_min
    if span < 1e-3:   # 잡기 신호가 거의 없으면 높이만으로 나눈다
        info["span_degenerate"] = True
        z_peak = int(np.argmax(pz))
        cuts = [int(np.clip(c, 1, t - 1)) for c in [t // 6, t // 3, z_peak, (z_peak + t) // 2, int(t * 0.85)]]
        for i in range(1, len(cuts)):
            cuts[i] = max(cuts[i], cuts[i - 1] + 1)
        names = ["approach", "grasp", "lift", "carry_right", "place", "retreat"]
        phases = _phase_list(t, [0, *cuts, t], names)
        return (phases, info) if return_info else phases

    hi, lo = cl_min + 0.55 * span, cl_min + 0.25 * span
    persist = max(frames("persist_min", fps), t // 80)
    grasp_i, grasp_found = _rising_edge_info(cl, hi, persist=persist)
    rel_start = min(t - 2, grasp_i + max(frames("release_search_min", fps), t // 20))
    release_i, release_found = _falling_edge_info(cl, lo, start=rel_start, persist=persist)
    release_guard_used = False
    if release_i <= grasp_i + frames("release_guard", fps):
        release_i = min(t - 1, int(grasp_i + 0.55 * (t - grasp_i)))
        release_guard_used = True

    grasp_window = slice(grasp_i, max(grasp_i + 1, release_i))
    z_peak_i = grasp_i + int(np.argmax(pz[grasp_window]))
    z_peak_i = int(np.clip(z_peak_i, grasp_i + 1, release_i))
    lift_h = float(pz[z_peak_i] - pz[grasp_i])
    drop_thr = pz[z_peak_i] - max(0.02, 0.20 * abs(lift_h))

    descent_i = release_i
    descent_found = False
    for i in range(z_peak_i, release_i + 1):
        if pz[i] <= drop_thr and vz[i] < 0:
            descent_i = i
            descent_found = True
            break
    place_i = int(np.clip(int(min(descent_i, release_i)), z_peak_i, release_i))
    grasp_end = int(np.clip(grasp_i + max(frames("grasp_end_min", fps), int(0.04 * t)), grasp_i + 1, z_peak_i))

    retreat_i = release_i
    retreat_rule = "vy"
    for i in range(release_i, t - 1):
        if cl[i] <= hi and vy[i] > 0.01:
            retreat_i = i
            break
    else:
        retreat_i = min(t - 1, release_i + max(frames("retreat_min_a", fps), (t - release_i) // 3))
        retreat_rule = "fallback_after_release"
    if retreat_i <= place_i:
        retreat_i = min(t - 1, place_i + max(frames("retreat_min_b", fps), (t - place_i) // 4))
        retreat_rule += "+after_place"
    if retreat_i <= release_i and release_i < t - 1:
        retreat_i = max(retreat_i, min(t - 1, release_i + max(frames("retreat_min_c", fps), (t - release_i) // 5)))
        retreat_rule += "+after_release_min"

    grasp_i = int(np.clip(grasp_i, 1, t - 6))
    grasp_end = int(np.clip(grasp_end, grasp_i + 1, t - 5))
    z_peak_i = int(np.clip(z_peak_i, grasp_end + 1, t - 4))
    place_i = int(np.clip(place_i, z_peak_i, t - 3))
    retreat_i = int(np.clip(retreat_i, place_i + 1, t - 1))
    if place_i == z_peak_i and place_i < t - 3:
        place_i = min(place_i + 1, retreat_i - 1)

    phases = []
    for i in range(t):
        if i < grasp_i:
            phases.append("approach")
        elif i < grasp_end:
            phases.append("grasp")
        elif i < z_peak_i:
            phases.append("lift")
        elif i < place_i:
            phases.append("carry_right")
        elif i < retreat_i:
            phases.append("place")
        else:
            phases.append("retreat")
    if return_info:
        info.update(persist=persist, grasp_edge_found=grasp_found, release_edge_found=release_found,
                    release_guard_used=release_guard_used, descent_found=descent_found, retreat_rule=retreat_rule,
                    lift_h_m=lift_h, idx=dict(grasp_i=grasp_i, grasp_end=grasp_end, z_peak_i=z_peak_i,
                                              place_i=place_i, retreat_i=retreat_i))
        return phases, info
    return phases


# ---------------- 보조 계산 (ml/build_novel_physics_features.py) ----------------
def hand_closure(hand):
    """(T,6) → (T,) 손 6관절 |각도| 평균."""
    return np.array([float(np.mean(np.abs(h))) for h in np.asarray(hand, float)], float)


def angular_velocity(R, t):
    """회전행렬 (T,3,3) → 각속도 (T,3) [rad/s]. dR = R_i R_{i-1}^T의 반대칭 부분/dt."""
    T = len(t)
    w = np.zeros((T, 3), dtype=float)
    for i in range(1, T):
        dt = float(t[i] - t[i - 1])
        if dt <= 1e-9:
            continue
        dR = R[i] @ R[i - 1].T
        skew = 0.5 * (dR - dR.T)
        w[i] = np.array([skew[2, 1], skew[0, 2], skew[1, 0]]) / dt
    if T > 1:
        w[0] = w[1]
    return w


def closure_thresholds(cl):
    lo, hi = float(np.min(cl)), float(np.max(cl))
    span = hi - lo
    if span < 1e-6:
        return lo, hi
    return lo + 0.25 * span, lo + 0.55 * span


def release_index(closure):
    """닫힘이 hi 이상을 한 번 본 뒤 처음 lo 이하가 되는 프레임. 없으면 마지막 프레임."""
    thr_lo, thr_hi = closure_thresholds(closure)
    closed_seen = False
    for i in range(len(closure)):
        if closure[i] >= thr_hi:
            closed_seen = True
        if closed_seen and closure[i] <= thr_lo:
            return i
    return len(closure) - 1


def kinematics(ep):
    """state 블록에서 세 특징 계산에 공통으로 쓰는 시계열을 만든다.
    ep["chain"]은 ep["arm"]에 맞는 체인이어야 한다(extractor가 고른다). 오른팔이면 palm y 부호를 바꾼다(작업 팔 기준 좌표).
    palm_raw = 거울 적용 전 torso 기준 위치."""
    s = ep["state"]
    t = np.asarray(ep["t"], float)
    fps = estimate_fps(t)
    if len(t) > 1 and np.any(np.diff(t) <= 0):
        t = np.arange(len(s), dtype=float) / fps
    palm_raw, R = forward_kinematics(ep["chain"], s[:, ARM_SL])
    mirrored = ep.get("arm", "left") == "right"
    if mirrored:
        palm = palm_raw.copy()
        palm[:, 1] = -palm[:, 1]
    else:
        palm = palm_raw
    hand = s[:, HAND_SL]
    closure = hand_closure(hand)
    v_p = np.gradient(palm, t, axis=0)
    phases, info = estimate_phases(palm, closure, t, fps=fps, return_info=True)
    return dict(t=t, fps=fps, palm=palm, palm_raw=palm_raw, mirrored=mirrored, R=R, hand=hand, closure=closure,
                v_p=v_p, phases=np.asarray(phases), phase_info=info)


# ---------------- 특징 5개 ----------------
def approach_track_err_std(ep, k):
    a = ep["action"]
    if a is None:
        return np.nan, "action 없음(명령−측정 오차 계산 불가)"
    err = np.linalg.norm(a[:, ARM_SL] - ep["state"][:, ARM_SL], axis=1)
    x = err[k["phases"] == "approach"]
    x = x[np.isfinite(x)]
    return (float(np.std(x)), "") if x.size else (np.nan, "approach 구간 없음")


def novel_finger_sync_at_grasplift_mean(ep, k):
    m = (k["phases"] == "grasp") | (k["phases"] == "lift")
    if not m.any():
        return np.nan, "grasp+lift 구간 없음"
    finger_std = np.std(np.abs(k["hand"][:, :4]), axis=1)
    return float(np.mean(finger_std[m])), ""


def novel_lift_closure_slope(ep, k):
    m = k["phases"] == "lift"
    n_min = frames("lift_min", k["fps"])
    if not (m.any() and np.sum(m) >= n_min):
        return np.nan, f"lift 구간 {int(np.sum(m))}프레임(<{n_min})"
    cl = k["closure"][m]
    x = np.arange(len(cl)) * (NOMINAL_FPS / k["fps"])     # 30 fps 환산 프레임(30 fps에서는 ×1.0 = 프레임 번호 그대로)
    return float(np.polyfit(x, cl, 1)[0]), ""


def carry_right_vy_mean(ep, k):
    m = k["phases"] == "carry_right"
    if not m.any():
        return np.nan, "carry_right 구간 없음"
    return float(np.mean(k["v_p"][m, 1])), ""


def novel_post_release_omega_max(ep, k):
    wmag = np.linalg.norm(angular_velocity(k["R"], k["t"]), axis=1)
    r = release_index(k["closure"])
    return float(np.max(wmag[r:min(len(wmag), r + post_release_frames(k["fps"]))])), ""


# 이름: (함수, 태그, 단위, 정의(계산식), 쉬운 설명(보고서용)) — spatial.FEATURES와 같은 형식
FEATURES = {
    "approach_track_err_std": (
        approach_track_err_std, "pre", "rad",
        "approach 구간(세민님 구간 분할) 매 프레임 ‖action 팔 7관절 − state 팔 7관절‖₂의 표준편차(ddof=0)",
        "병을 잡으러 다가가는 동안 명령한 팔 각도와 실제 팔 각도의 차이가 얼마나 들쭉날쭉했는지. "
        "클수록 다가가는 동작이 고르지 못했음"),
    "novel_finger_sync_at_grasplift_mean": (
        novel_finger_sync_at_grasplift_mean, "pre", "rad",
        "grasp+lift 구간 매 프레임 손가락 4개(index·middle·pinky·ring) |각도|의 표준편차를 평균",
        "병을 쥐고 들어 올리는 동안 네 손가락이 얼마나 서로 다르게 굽혀졌는지. 클수록 손가락이 고르지 않게 쥠"),
    "novel_lift_closure_slope": (
        novel_lift_closure_slope, "pre", "rad/(1/30 s)",
        "lift 구간(30 fps 기준 3프레임 이상, 다른 fps에서도 최소 3프레임) 손 닫힘(손 6관절 |각도| 평균)을 "
        "'30 fps 환산 프레임' x = 프레임 번호 × 30/fps에 1차 회귀한 기울기. 30 fps에서는 rad/프레임과 같고, "
        "fps가 달라도 같은 단위(1/30초당 rad)가 된다",
        "들어 올리는 동안 손이 점점 더 쥐는지(양수) 풀리는지(음수). 음수면 들면서 쥔 힘이 빠진 것"),
    "carry_right_vy_mean": (
        carry_right_vy_mean, "pre", "m/s",
        "carry_right 구간 손바닥 y속도(np.gradient(y, timestamp))의 평균, torso_link 기준 FK. "
        "오른팔(sim)은 y 부호를 바꾼 작업 팔 기준 좌표라서 음수 = 몸 가운데 쪽으로 옮김(real 왼팔과 같은 뜻)",
        "병을 들고 상자 쪽(오른쪽)으로 옮기는 동안 손이 좌우로 평균 얼마나 빨리 움직였는지. "
        "음수 = 몸통 기준 오른쪽(-Y)으로 이동"),
    "novel_post_release_omega_max": (
        novel_post_release_omega_max, "post", "rad/s",
        "release_i(닫힘이 hi=min+0.55·범위 이상을 본 뒤 처음 lo=min+0.25·범위 이하) 부터 약 0.4초 "
        "(30 fps 기준 12프레임, frames = max(1, round(12 × fps/30)), 9.3 Hz면 4프레임) 동안 "
        "손바닥 각속도 크기(회전행렬 차분)의 최댓값",
        "손을 펴서 병을 놓은 직후 약 0.4초 동안 손바닥이 가장 빠르게 돈 정도. 놓은 뒤의 값이라 결과(post) 특징"),
}


def pick_chain(chain, ep):
    """chain이 {"left": ..., "right": ...}이면 ep["arm"](없으면 left)에 맞는 체인을 고른다."""
    if isinstance(chain, dict):
        return chain[ep.get("arm") or "left"]
    return chain


def phase_meta(k):
    """구간별 프레임 수·초와 이벤트 검출 정보(진단·보고용)."""
    ph, info = k["phases"], k["phase_info"]
    out = dict(fps_strict5=k["fps"], mirrored=k["mirrored"], span_degenerate=info["span_degenerate"],
               grasp_edge_found=info.get("grasp_edge_found"), release_edge_found=info.get("release_edge_found"),
               release_guard_used=info.get("release_guard_used"), descent_found=info.get("descent_found"),
               retreat_rule=info.get("retreat_rule"), release_i_closure=release_index(k["closure"]),
               post_release_frames=post_release_frames(k["fps"]))
    for name in ("approach", "grasp", "lift", "carry_right", "place", "retreat"):
        n = int(np.sum(ph == name))
        out[f"frames_{name}"] = n
        out[f"sec_{name}"] = n / k["fps"]
    return out


def compute(ep, names, chain, return_kin=False):
    """요청한 Strict5 특징을 계산한다. 반환: ({이름: 값}, 사유 문자열[, kinematics]). state가 없으면 전부 NaN.
    chain = 체인 하나 또는 {"left", "right"} 사전(ep["arm"]으로 고름)."""
    vals = {n: np.nan for n in names}
    if ep.get("state") is None:
        why = "state 없음(Strict5는 state 기준, action으로 대체하지 않음)"
        return (vals, why, None) if return_kin else (vals, why)
    k = kinematics({**ep, "chain": pick_chain(chain, ep)})
    reasons = []
    for n in names:
        v, why = FEATURES[n][0](ep, k)
        vals[n] = v
        if why:
            reasons.append(f"{n}: {why}")
    return (vals, "; ".join(reasons), k) if return_kin else (vals, "; ".join(reasons))
