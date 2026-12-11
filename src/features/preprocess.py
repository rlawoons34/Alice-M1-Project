"""real(30 Hz)·sim(약 9.3 Hz) 공통 전처리: 같은 Hz·초 단위 설정으로 두 도메인의 미분 특징을 공정하게 만든다.
(2026-12-11, 논문 조사 보고서 D 로드맵 2번 · 카드 8·9)

순서 (한 CSV = 한 에피소드, 라벨·파일 위치는 보지 않는다)
  0. 판별: routing.detect → 환경(timestamp 간격 중앙값 < 0.07 s면 real), 작업 손(손가락 4개 std 평균이 큰 손)
  1. 작업 손 정규화: 오른손이면 팔 7관절을 왼팔 관절로 거울(robot/mirror.py, URDF 축으로 정한 λ). 이후 모든 계산은 왼팔 체인·왼손 좌표
  2. 저역통과: 관절각(팔 7 + 손 6)에 0위상 Butterworth 2차, fc = 3 Hz. 각 도메인의 원래 기록 주기에서 건다
     (sim 나이퀴스트 4.65 Hz보다 낮고, 기본값 10 Hz를 쓰면 real에만 4.65~10 Hz 성분이 남아 도메인이 갈린다)
  3. 공통 격자: 10 Hz(0.1 s 간격)로 선형 보간. sim(9.3 Hz)보다 조금만 촘촘하게 하고 30 Hz로 올리지는 않는다
     (보간 곡선이 jerk에 섞이면 도메인이 드러난다)
  4. FK: 왼팔 체인으로 손바닥 위치 p, 자세 R (torso_link 기준)
  5. 미분: Savitzky-Golay 3차, 창 0.7 s(10 Hz에서 7점)로 속도·가속도·jerk·닫힘 속도. 각속도는 Ṙ·Rᵀ의 반대칭 부분
  6. 잡기·놓기: 손 닫힘 c = 6관절 |각도| 평균, release.cycles 규칙(c ≥ hi → 처음 c ≤ lo). 주기가 여럿이면 손바닥 이동이 가장 긴 주기
설정을 바꾼 비교(필터 없음, 원래 주기, np.gradient)는 Settings로 만든다 — analysis/preprocess_domain_leakage_check.py가 쓴다.
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, savgol_filter

from features.episode import column_names, timestamps
from features.release import cycles
from pipeline.routing import detect
from robot.kinematics import forward_kinematics, load_chain
from robot.mirror import mirror_q, mirror_signs


@dataclass(frozen=True)
class Settings:
    fc_hz: float | None = 3.0          # None = 필터 없음
    butter_order: int = 2
    grid_hz: float | None = 10.0       # None = 원래 timestamp 그대로
    sg_window_s: float | None = 0.7    # None = np.gradient 반복(원래 방식)
    sg_order: int = 3


COMMON = Settings()
NATIVE = Settings(fc_hz=None, grid_hz=None, sg_window_s=None)

_CHAIN = {}


def _left_chain_and_signs():
    if not _CHAIN:
        left, right = load_chain(arm="left"), load_chain(arm="right")
        _CHAIN["left"] = left
        _CHAIN["signs"] = mirror_signs(right, left)[0]     # 오른팔 q → 왼팔 q
    return _CHAIN["left"], _CHAIN["signs"]


def lowpass(x, fs, fc, order=2):
    """0위상 Butterworth. x (T, k), fs = 기록 주기 [Hz]."""
    if fc >= fs / 2:
        raise ValueError(f"차단주파수 {fc} Hz ≥ 나이퀴스트 {fs / 2:.2f} Hz")
    b, a = butter(order, fc / (fs / 2))
    return filtfilt(b, a, x, axis=0)


def to_grid(t, x, hz):
    """t (T,) 초, x (T, k) → 0초부터 1/hz 간격 격자로 선형 보간. 반환 (격자 시각, 값)."""
    t = np.asarray(t, float) - t[0]
    tg = np.arange(0.0, t[-1] + 1e-9, 1.0 / hz)
    return tg, np.column_stack([np.interp(tg, t, x[:, j]) for j in range(x.shape[1])])


def derivative(x, t, n, s):
    """n차 시간 미분. SG면 격자 간격 delta로, 아니면 np.gradient를 n번."""
    if s.sg_window_s is None:
        d = np.asarray(x, float)
        for _ in range(n):
            d = np.gradient(d, t, axis=0)
        return d
    dt = float(np.median(np.diff(t)))
    w = max(int(round(s.sg_window_s / dt)), s.sg_order + 2)
    w = w + 1 if w % 2 == 0 else w                   # 홀수 창(0.7 s × 10 Hz = 7점)
    if len(x) < w:
        raise ValueError(f"샘플 {len(x)}개 < SG 창 {w}")
    return savgol_filter(x, w, s.sg_order, deriv=n, delta=dt, axis=0, mode="interp")


def angular_velocity(R, t, s):
    """ω (T,3) [rad/s]: Ṙ·Rᵀ의 반대칭 부분(공간 각속도). Ṙ은 행렬 원소별로 derivative."""
    Rd = derivative(R.reshape(len(R), 9), t, 1, s).reshape(-1, 3, 3)
    W = Rd @ np.transpose(R, (0, 2, 1))
    W = 0.5 * (W - np.transpose(W, (0, 2, 1)))
    return np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], axis=1)


def preprocess_frame(df, settings=COMMON, block="state"):
    """DataFrame(1차·2차 형식) 하나 → 공통 시계열 dict. 실패하면 dict(ok=False, reason=...).
    반환 키: ok, reason, domain, hand, dt_median, format, settings, t, q(왼팔 기준 7), hand_q(6), palm, R, v, a, j, w,
            closure, closure_rate, g, r(잡기·놓기 격자 인덱스), t_grasp, t_release, n_cycles."""
    s = settings
    det = detect(df)
    out = dict(ok=False, reason="", domain=det["domain"], hand=det["hand"], dt_median=det["dt_median"],
               format=det["format"], settings=asdict(s))
    if det["hand"] is None or det["domain"] is None:          # timestamp가 없으면 초 단위 계산이 틀리므로 멈춘다
        out["reason"] = det["reason"] or "작업 손 판별 불가"
        return out
    cols = column_names(det["format"], det["hand"], block)
    if not all(c in df.columns for c in cols):
        out["reason"] = f"{block} 열 누락"
        return out
    X = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(X).all():
        out["reason"] = f"{block} 비수치/NaN 포함"
        return out
    t = timestamps(df)
    chain, signs = _left_chain_and_signs()
    q, hand = X[:, :7], X[:, 7:13]
    if det["hand"] == "right":
        q = mirror_q(q, signs)
    Y = np.hstack([q, hand])
    try:
        if s.fc_hz is not None:
            Y = lowpass(Y, 1.0 / float(np.median(np.diff(t))), s.fc_hz, s.butter_order)
        if s.grid_hz is not None:
            t, Y = to_grid(t, Y, s.grid_hz)
        else:
            t = t - t[0]
        q, hand = Y[:, :7], Y[:, 7:13]
        palm, R = forward_kinematics(chain, q)
        v, a, j = (derivative(palm, t, n, s) for n in (1, 2, 3))
        w = angular_velocity(R, t, s)
        closure = np.mean(np.abs(hand), axis=1)
        closure_rate = derivative(closure[:, None], t, 1, s)[:, 0]
    except ValueError as e:
        out["reason"] = str(e)
        return out
    cyc = cycles(closure)
    out.update(t=t, q=q, hand_q=hand, palm=palm, R=R, v=v, a=a, j=j, w=w, closure=closure,
               closure_rate=closure_rate, n_cycles=len(cyc))
    if not cyc:
        out["reason"] = "잡기-놓기 주기 없음"
        return out
    path = [float(np.sum(np.linalg.norm(np.diff(palm[g:r + 1], axis=0), axis=1))) for g, r in cyc]
    g, r = cyc[int(np.argmax(path))]
    out.update(ok=True, g=g, r=r, t_grasp=float(t[g]), t_release=float(t[r]))
    return out


def preprocess_file(path, settings=COMMON, block="state"):
    try:
        df = pd.read_csv(path)
    except Exception as e:  # 깨진 CSV
        return dict(ok=False, reason=f"읽기 실패: {type(e).__name__}: {e}"[:200])
    return preprocess_frame(df, settings, block)
