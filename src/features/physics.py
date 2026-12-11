"""무차원 물리 특징: 놓는 순간 손이 물체에 준 초기조건을 '물체가 넘어지기까지의 여유'로 나눈다.
(2026-12-11, 논문 조사 보고서 D 로드맵 3번 · 카드 1: Housner 1963, Charalampakis 외 2021 arXiv 강체 로킹 전도 기준)

이론 [논문]: 폭 2b·높이 2h 블록, α = atan(b/h)(세장각), R = √(b²+h²), p = √(3g/4R).
  기울기 θ₀·각속도 θ̇₀로 시작하면 q₀ = 4p²·sin²((α−|θ₀|)/2) − θ̇₀² ≥ 0 일 때 넘어지지 않는다.
  똑바로 선 블록이 견디는 최대 각속도 θ̇_max = 2p·sin(α/2).
우리 대리 변수 [추론, 신뢰도 중간 — 손에 쥔 물체가 손바닥과 함께 강체로 움직인다는 가정]
  - 잡기 직전 물체는 바닥에 똑바로 서 있었다 → 놓는 순간 물체 기울기 θ₀ ≈ 잡은 뒤 손바닥이 기운 각
    = ∠(ΔR·e_z, e_z), ΔR = R(t_o)·R(t_g)ᵀ (연직축 둘레 회전은 기울기가 아니므로 빠진다)
  - θ̇₀ ≈ 놓기 직전 손바닥 각속도의 수평 성분 |ω_xy| (수평축 둘레 회전만 물체를 기울인다)
  - 낙하: 놓은 높이 H = z(t_o) − z(t_g)(잡을 때 바닥 높이 기준), 착지 속도 v = √(max(−v_z,0)² + 2g·max(H,0))
  - 손가락 개방 비동기: 손가락 4개(검지·중지·소지·약지)가 각각 '개방 시작 때 값'의 절반까지 열린 시각의 표준편차
    (엄지는 뺀다: sim에서 엄지 굽힘(thumb)은 0.1 rad 안팎만 움직이고 엄지 회전(thumb_aux)은 굽힘이 아니다, 12/11 확인)
시각: t_g = 잡기(닫힘 c ≥ hi 진입, preprocess), t_o = 개방 시작 = [t_g, t_r]에서 c가 (바닥 + 0.9 × (꼭대기 − 바닥)) 이상인 마지막 격자
  (꼭대기 = [t_g, t_r] 최대 닫힘, 바닥 = [t_r, t_r+1.5 s] 최소 닫힘). t_o에는 물체가 아직 손에 있다 → θ₀·ω·H·v는 pre(원인).
  비동기는 개방 동작 자체라 during.
물체 상수는 data/reference/object_dimensions.json(현재 **가정값**). 환경은 preprocess가 timestamp 간격으로 판별(real→텀블러, sim→큐브).
같은 도메인 안에서는 상수로 나눠도 순위가 같아 AUC가 변하지 않는다. 상수는 여유도 S와 두 도메인을 함께 볼 때만 영향을 준다.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features.preprocess import COMMON, preprocess_frame

G = 9.81
DIM_PATH = Path(__file__).resolve().parents[2] / "data" / "reference" / "object_dimensions.json"
FLEX = [0, 1, 2, 3]               # hand_q 열: index, middle, pinky, ring (엄지 2개 제외)
OPEN_START = 0.9                  # 개방 시작 = 닫힘이 꼭대기 대비 90% 아래로 내려가기 직전
POST_S = 1.5                      # 놓은 뒤 바닥 닫힘을 찾는 구간
OMEGA_WIN_S = 0.3                 # 놓기 직전 각속도 창
MIN_SPAN_RAD = 0.2                # 개방 시작~놓은 뒤 이보다 덜 열린 손가락은 비동기 계산에서 뺀다
S_FLOOR = -1.0                    # 여유도 하한(|θ₀| ≥ α 이거나 크게 음수면 −1로 자른다)

# 이름: (None, 태그, 단위, 정의, 쉬운 설명, 실패 쪽 방향 'high'|'low') — extractor 등록부와 같은 앞 5칸
FEATURES = {
    "release_object_tilt_deg": (None, "pre", "deg", "∠(R(t_o)R(t_g)ᵀ e_z, e_z)",
                                "잡은 뒤 놓기 시작할 때까지 손이 기운 각도 = 쥔 물체가 기운 각도의 대리값", "high"),
    "release_palm_omegaxy_mean_rad_s": (None, "pre", "rad/s", "[t_o−0.3 s, t_o] 손바닥 각속도 수평 성분 크기 평균",
                                        "놓기 직전 손이 물체를 넘어뜨리는 방향(수평축 둘레)으로 돈 빠르기", "high"),
    "release_drop_height_m": (None, "pre", "m", "z(t_o) − z(t_g), 손바닥 FK",
                              "잡을 때보다 얼마나 높은 곳에서 놓기 시작했나", "high"),
    "release_impact_speed_m_s": (None, "pre", "m/s", "√(max(−v_z(t_o),0)² + 2g·max(H,0))",
                                 "그 높이에서 떨어지며 내려가던 속도까지 더한 예상 착지 속도", "high"),
    "release_finger_async_s": (None, "during", "s", "손가락 4개가 t_o 값의 절반까지 열린 시각의 표준편차",
                               "손가락들이 얼마나 따로따로 펴졌나(비대칭으로 펴지면 물체에 회전이 실린다)", "high"),
    "release_object_tilt_ratio": (None, "pre", "-", "θ₀ / α",
                                  "기운 각도 ÷ 그 물체가 저절로 넘어지는 각도(1 이상이면 이미 넘어가는 자세)", "high"),
    "release_palm_omegaxy_ratio": (None, "pre", "-", "|ω_xy| / θ̇_max, θ̇_max = 2p·sin(α/2)",
                                   "놓기 직전 회전 빠르기 ÷ 똑바로 선 물체가 견디는 최대 회전 빠르기", "high"),
    "release_impact_speed_ratio": (None, "pre", "-", "v / (pR) = v / √(3gR/4)",
                                   "착지 속도 ÷ 물체 크기로 정해지는 기준 속도(작은 물체일수록 같은 낙하가 더 위험)", "high"),
    "release_finger_async_ratio": (None, "during", "-", "p · σ_t",
                                   "손가락 시간차 ÷ 물체가 흔들리는 고유 시간(1/p)", "high"),
    "release_topple_margin_S": (None, "pre", "-",
                                "S = 1 − |ω_xy| / (2p·sin((α−θ₀)/2)), θ₀ ≥ α면 −1, 하한 −1",
                                "넘어지기까지 남은 여유. 1 = 아주 안전, 0 = 경계, 음수 = 이론상 넘어짐", "low"),
}
NAMES = list(FEATURES)


def object_constants(width_m, height_m):
    b, h = width_m / 2.0, height_m / 2.0
    alpha = float(np.arctan2(b, h))
    R = float(np.hypot(b, h))
    p = float(np.sqrt(3 * G / (4 * R)))
    return dict(width_m=width_m, height_m=height_m, alpha_rad=alpha, alpha_deg=float(np.degrees(alpha)), R_m=R, p_rad_s=p,
                theta_dot_max_rad_s=float(2 * p * np.sin(alpha / 2)), housner_r=float((1 - 1.5 * np.sin(alpha) ** 2) ** 2))


def load_objects(path=DIM_PATH):
    """{도메인: 물체 상수} (real→텀블러, sim→큐브)."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    return {dom: dict(name=obj, **object_constants(cfg["objects"][obj]["width_m"], cfg["objects"][obj]["height_m"]))
            for dom, obj in cfg["domain_to_object"].items()}


def opening_start(k):
    """개방 시작 격자 인덱스 t_o와 (꼭대기, 바닥) 닫힘."""
    t, c, g, r = k["t"], k["closure"], k["g"], k["r"]
    top = float(c[g:r + 1].max())
    post = (t >= t[r]) & (t <= t[r] + POST_S)
    bottom = float(c[post].min())
    level = bottom + OPEN_START * (top - bottom)
    above = np.nonzero(c[g:r + 1] >= level)[0]
    return g + int(above[-1]), top, bottom


def finger_async(k, o):
    """손가락별로 '개방 시작 t_o 값 → 놓은 뒤 최소값'의 절반을 지나는 시각(선형 보간)의 표준편차[s]와 사용한 손가락 수."""
    t, H, r = k["t"], k["hand_q"], k["r"]
    post = (t >= t[r]) & (t <= t[r] + POST_S)
    times = []
    for j in FLEX:
        h = H[:, j]
        hi, lo = float(h[o]), float(h[post].min())
        if hi - lo < MIN_SPAN_RAD:
            continue
        level = 0.5 * (hi + lo)
        below = np.nonzero(h[o:] <= level)[0]
        if not len(below) or below[0] == 0:
            continue
        i = o + int(below[0])
        frac = (h[i - 1] - level) / (h[i - 1] - h[i]) if h[i - 1] != h[i] else 1.0
        times.append(float(t[i - 1] + frac * (t[i] - t[i - 1])))
    return (float(np.std(times)) if len(times) >= 3 else np.nan), len(times)


def topple_margin(theta, omega, obj):
    a, p = obj["alpha_rad"], obj["p_rad_s"]
    if theta >= a:
        return S_FLOOR
    return float(max(S_FLOOR, 1.0 - omega / (2 * p * np.sin((a - theta) / 2))))


def compute(k, obj):
    """preprocess_frame 결과 k와 물체 상수 obj → (특징 dict, 메타 dict, 사유)."""
    vals = {n: np.nan for n in NAMES}
    meta = dict(object=obj.get("name"), t_open=np.nan, n_async_joints=0)
    if not k.get("ok"):
        return vals, meta, k.get("reason", "전처리 실패")
    t, g = k["t"], k["g"]
    o, top, bottom = opening_start(k)
    meta.update(t_grasp=float(t[g]), t_open=float(t[o]), t_release=float(k["t_release"]), closure_top=top, closure_bottom=bottom)
    dR = k["R"][o] @ k["R"][g].T
    theta = float(np.arccos(np.clip(dR[2, 2], -1.0, 1.0)))          # (ΔR e_z)·e_z = ΔR[2,2]
    win = (t >= t[o] - OMEGA_WIN_S) & (t <= t[o])
    omega = float(np.linalg.norm(k["w"][win, :2], axis=1).mean())
    H = float(k["palm"][o, 2] - k["palm"][g, 2])
    v = float(np.sqrt(max(-k["v"][o, 2], 0.0) ** 2 + 2 * G * max(H, 0.0)))
    sig, n_j = finger_async(k, o)
    meta["n_async_joints"] = n_j
    a, R, p = obj["alpha_rad"], obj["R_m"], obj["p_rad_s"]
    vals.update(release_object_tilt_deg=float(np.degrees(theta)), release_palm_omegaxy_mean_rad_s=omega,
                release_drop_height_m=H, release_impact_speed_m_s=v, release_finger_async_s=sig,
                release_object_tilt_ratio=theta / a, release_palm_omegaxy_ratio=omega / obj["theta_dot_max_rad_s"],
                release_impact_speed_ratio=v / (p * R), release_finger_async_ratio=p * sig if np.isfinite(sig) else np.nan,
                release_topple_margin_S=topple_margin(theta, omega, obj))
    return vals, meta, "" if np.isfinite(sig) else f"비동기 계산 관절 부족({n_j}개)"


def compute_frame(df, objects=None, settings=COMMON):
    """DataFrame 하나 → (특징 dict, 메타 dict, 사유). 환경은 preprocess 판별값으로 물체 상수를 고른다."""
    objects = objects or load_objects()
    k = preprocess_frame(df, settings)
    obj = objects.get(k.get("domain"))
    if obj is None:
        return {n: np.nan for n in NAMES}, dict(object=None), k.get("reason") or "환경 판별 불가"
    vals, meta, why = compute(k, obj)
    meta.update(domain=k["domain"], hand=k["hand"])
    return vals, meta, why


def compute_file(path, objects=None, settings=COMMON):
    try:
        df = pd.read_csv(path)
    except Exception as e:  # 깨진 CSV
        return {n: np.nan for n in NAMES}, dict(object=None), f"읽기 실패: {type(e).__name__}: {e}"[:200]
    return compute_frame(df, objects, settings)
