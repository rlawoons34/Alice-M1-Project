"""real 분기: Strict5 중 놓기 전(pre) 4특징(strict4_pre) → L2 로지스틱(C=1, class_weight=balanced) → 판정 + 이유.
exp03(run_20261203_015726_137654)의 판정 규칙상 선택 모델 logistic_regression_l2__strict4_pre와 같은 모델.
  점수 = 100 × P(성공) (로지스틱 확률). sim 분기의 품질 점수(성공 분포 이탈)와 의미가 다르다.
  판정 = model.predict (P(성공) ≥ 0.5 → 성공). 결과를 보고 바꾸지 않는다.
작업 손: routing.detect(손가락 4개 std 평균). 오른손이면 오른팔 체인으로 FK 후 손바닥 y 부호를 바꿔 왼손 기준 좌표로 계산
  (strict5.kinematics의 거울, mirror_hand_swap_check.features_for(mirror=True)와 같은 경로).
이유: 표준화값 z_i(학습 48개 평균·표준편차 기준) × 계수 β_i = 로그 오즈 기여 c_i. 판정 쪽으로 가장 크게 민 특징 2개를 문장으로."""
from pathlib import Path

import numpy as np
import pandas as pd

from features import strict5
from features.episode import load_episode
from pipeline.routing import detect
from robot.kinematics import load_chain

FEATURES = ["approach_track_err_std", "novel_finger_sync_at_grasplift_mean", "novel_lift_closure_slope",
            "carry_right_vy_mean"]
FEATURE_KO = {
    "approach_track_err_std": "다가갈 때 팔 명령-실측 차이의 흔들림",
    "novel_finger_sync_at_grasplift_mean": "쥐고 들 때 손가락 4개 굽힘 차이",
    "novel_lift_closure_slope": "들어 올리는 동안 손 쥠 변화",
    "carry_right_vy_mean": "상자 쪽으로 옮길 때 좌우 속도(음수 = 상자 쪽)",
}
# (z > 0 일 때, z < 0 일 때) — 학습 48개 평균과 비교한 사실만 적는다. 성공/실패 쪽은 기여 부호로 따로 붙인다.
FEATURE_PHRASE = {
    "approach_track_err_std": ("다가가는 동안 팔이 명령을 고르지 않게 따라감", "다가가는 동안 팔이 명령을 고르게 따라감"),
    "novel_finger_sync_at_grasplift_mean": ("쥐고 들 때 손가락마다 굽힘이 많이 다름", "쥐고 들 때 손가락이 비슷하게 굽음"),
    "novel_lift_closure_slope": ("들어 올리면서 손을 더 쥠", "들어 올리면서 쥔 손이 풀림"),
    "carry_right_vy_mean": ("상자 쪽으로 옮기는 좌우 속도가 느림", "상자 쪽으로 옮기는 좌우 속도가 빠름"),
}
SCORE_KIND = "100×P(성공) (real 로지스틱 확률)"
_CHAINS = None


def chains():
    global _CHAINS
    if _CHAINS is None:
        _CHAINS = {"left": load_chain(arm="left"), "right": load_chain(arm="right")}
    return _CHAINS


def episode_features(path, df=None):
    """CSV 하나 → dict(ok, reason, domain, hand, features{}, meta{}). 죽지 않는다. df를 주면 다시 읽지 않고 판별에 쓴다."""
    path = Path(path)
    out = dict(file=path.name, path=str(path), ok=False, reason="", domain=None, hand=None,
               features={n: np.nan for n in FEATURES}, meta={})
    try:
        if df is None:
            df = pd.read_csv(path)
        d = detect(df)
    except Exception as e:  # 깨진 CSV
        out["reason"] = f"읽기 실패: {type(e).__name__}: {e}"[:200]
        return out
    out.update(domain=d["domain"], hand=d["hand"],
               meta=dict(dt_median=d["dt_median"], finger_std_left=d["finger_std_left"],
                         finger_std_right=d["finger_std_right"]))
    if d["hand"] is None:
        out["reason"] = d["reason"]
        return out
    ep = load_episode(path, None, arm=d["hand"])
    if not ep["ok"]:
        out["reason"] = ep["reason"]
        return out
    try:
        vals, why = strict5.compute(ep, FEATURES, chains())
    except Exception as e:  # 구간 분할 실패 등
        out["reason"] = f"특징 계산 실패: {type(e).__name__}: {e}"[:200]
        return out
    out["features"] = vals
    if why or not all(np.isfinite(v) for v in vals.values()):
        out["reason"] = why or "특징 NaN"
        return out
    out["ok"] = True
    return out


def contributions(model, x):
    """표준화값 z와 로그 오즈 기여 c = β·z (합 + 절편 = 로그 오즈)."""
    sc, lr = model.named_steps["scaler"], model.named_steps["model"]
    z = (np.asarray(x, float) - sc.mean_) / sc.scale_
    return z, lr.coef_[0] * z


def judge(model, x):
    """한 에피소드 판정. 반환 dict(score, p_success, judgment, reasons[...], z{}, contrib{})."""
    x = np.asarray(x, float).reshape(1, -1)
    p = float(model.predict_proba(x)[0, 1])
    pred = int(model.predict(x)[0])
    z, c = contributions(model, x[0])
    sign = 1 if pred == 1 else -1                       # 판정 쪽으로 민 기여가 양수가 되게
    reasons = []
    for i in np.argsort(-sign * c)[:2]:
        if sign * c[i] <= 0:                            # 판정 반대 쪽 특징은 이유로 쓰지 않는다
            continue
        hi, lo = FEATURE_PHRASE[FEATURES[i]]
        side = "성공 쪽" if c[i] > 0 else "실패 쪽"
        reasons.append(f"{hi if z[i] > 0 else lo} → {side} ({FEATURE_KO[FEATURES[i]]} {z[i]:+.1f}σ, 기여 {c[i]:+.2f})")
    return dict(score=100.0 * p, p_success=p, judgment="성공" if pred == 1 else "실패",
                reasons=reasons or ["특징 기여가 모두 작음(절편으로 판정)"],
                z={n: float(v) for n, v in zip(FEATURES, z)}, contrib={n: float(v) for n, v in zip(FEATURES, c)})


def predict_file(path, artifact, df=None):
    """CSV 하나 → 결과 dict. real이 아니면 판정하지 않고 사유를 남긴다."""
    f = episode_features(path, df)
    res = dict(file=f["file"], domain=f["domain"], hand=f["hand"], score=np.nan, judgment="판정 불가",
               reasons=[], reason=f["reason"], **{n: f["features"][n] for n in FEATURES})
    if f["domain"] != "real":
        res["reason"] = res["reason"] or f"환경 = {f['domain']} → real 분기 대상 아님"
        return res
    if not f["ok"]:
        return res
    j = judge(artifact["model"], [f["features"][n] for n in FEATURES])
    res.update(score=j["score"], p_success=j["p_success"], judgment=j["judgment"], reasons=j["reasons"],
               **{f"z__{n}": v for n, v in j["z"].items()}, **{f"contrib__{n}": v for n, v in j["contrib"].items()})
    return res
