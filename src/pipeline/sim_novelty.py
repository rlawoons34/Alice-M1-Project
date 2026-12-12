"""sim 분기: 놓는 순간 특징 5개(features/release.py) → 성공 분포 novelty 점수(models/novelty.py) → 판정 + 이유.
품질 점수 (나)안 (2026-12-11 재훈 결정): '같은 환경의 성공 동작에서 얼마나 벗어났나' 0~100. 점수 < 20 → 실패.
검증 근거: output_v2/quality_score_novelty_check (sim 43개 반복 6-fold×10 AUC 0.656, 균형 정확도 0.627).

이유(설명): 마할라노비스 d² = z_cᵀ P z_c 를 특징별 기여 z_c,i·(P z_c)_i 로 나눈다(합 = d²).
  기여가 큰 특징 = 점수를 깎은 특징. 방향은 '성공 평균보다 높음/낮음'과 z값으로 표시한다."""
from pathlib import Path

import numpy as np
import pandas as pd

from features import release
from features.episode import load_episode
from models.novelty import NoveltyScorer
from pipeline.routing import detect
from robot.kinematics import load_chain

THRESHOLD = 20.0
FEATURES = release.NAMES
FEATURE_KO = {
    "release_palm_height_rel_m": "놓은 높이(잡은 높이 대비)",
    "release_palm_vz_mean_m_s": "놓기 직전 0.4초 z속도(음수 = 하강)",
    "release_palm_speed_mean_m_s": "놓기 직전 0.4초 손 속력",
    "release_palm_omega_mean_rad_s": "놓기 직전 0.4초 손목 회전 속도",
    "release_tilt_change_deg": "잡은 뒤 손 기울기 변화",
}
# 이유 문장: (성공 평균보다 클 때, 작을 때). z속도는 음수가 하강이라 '작음' = 더 빨리 내려감
FEATURE_PHRASE = {
    "release_palm_height_rel_m": ("성공 동작보다 더 높은 곳에서 놓음", "성공 동작보다 더 낮은 곳에서 놓음"),
    "release_palm_vz_mean_m_s": ("성공 동작보다 덜 내려가며 놓음", "성공 동작보다 더 빠르게 내려가며 놓음"),
    "release_palm_speed_mean_m_s": ("성공 동작보다 손이 더 빠르게 움직이며 놓음", "성공 동작보다 손이 더 느리게 움직이며 놓음"),
    "release_palm_omega_mean_rad_s": ("성공 동작보다 손목을 더 빨리 돌리며 놓음", "성공 동작보다 손목을 덜 돌리며 놓음"),
    "release_tilt_change_deg": ("잡은 뒤 손이 성공 동작보다 더 많이 기울어짐", "잡은 뒤 손이 성공 동작보다 덜 기울어짐"),
}
_CHAINS = None


def chains():
    global _CHAINS
    if _CHAINS is None:
        _CHAINS = {"left": load_chain(arm="left"), "right": load_chain(arm="right")}
    return _CHAINS


def episode_features(path):
    """CSV 하나 → dict(ok, reason, domain, hand, features{}, meta{}). 죽지 않는다."""
    path = Path(path)
    out = dict(file=path.name, path=str(path), ok=False, reason="", domain=None, hand=None,
               features={n: np.nan for n in FEATURES}, meta={})
    try:
        df = pd.read_csv(path)
    except Exception as e:  # 깨진 CSV
        out["reason"] = f"읽기 실패: {type(e).__name__}: {e}"[:200]
        return out
    d = detect(df)
    out.update(domain=d["domain"], hand=d["hand"], meta=dict(dt_median=d["dt_median"],
                                                             finger_std_left=d["finger_std_left"],
                                                             finger_std_right=d["finger_std_right"]))
    if d["hand"] is None:
        out["reason"] = d["reason"]
        return out
    ep = load_episode(path, None, arm=d["hand"])
    if not ep["ok"]:
        out["reason"] = ep["reason"]
        return out
    vals, meta, why = release.compute(ep, chains()[d["hand"]])
    out["features"], out["meta"] = vals, {**out["meta"], **meta}
    if why or not all(np.isfinite(v) for v in vals.values()):
        out["reason"] = why or "특징 NaN"
        return out
    out["ok"] = True
    return out


def fit(X_success):
    return NoveltyScorer(k=None).fit(np.asarray(X_success, float))


def contributions(scorer, x):
    """특징별 d² 기여와 z. scorer는 PCA 없는 NoveltyScorer."""
    z = (np.asarray(x, float) - scorer.mu) / scorer.sd
    zc = z - scorer.cov.location_
    c = zc * (scorer.cov.precision_ @ zc)
    return z, c


def judge(scorer, x, success_mean=None):
    """한 에피소드 판정. 반환 dict(score, d2, judgment, reasons[...], z{}, contrib{})."""
    x = np.asarray(x, float).reshape(1, -1)
    score = float(scorer.score(x)[0])
    d2 = float(scorer.d2(x)[0])
    z, c = contributions(scorer, x[0])
    order = np.argsort(-c)
    reasons = []
    for i in order[:2]:
        if c[i] <= 0.5:          # d²에 거의 기여하지 않으면 이유로 쓰지 않는다
            continue
        hi, lo = FEATURE_PHRASE[FEATURES[i]]
        reasons.append(f"{hi if z[i] > 0 else lo} ({FEATURE_KO[FEATURES[i]]} {z[i]:+.1f}σ)")
    return dict(score=score, d2=d2, judgment="성공" if score >= THRESHOLD else "실패",
                reasons=reasons or ["성공 동작들과 비슷함"],
                z={n: float(v) for n, v in zip(FEATURES, z)}, contrib={n: float(v) for n, v in zip(FEATURES, c)})


def predict_file(path, artifact):
    """CSV 하나 → 결과 dict. sim이 아니면 판정하지 않고 사유를 남긴다(real 분기는 별도)."""
    f = episode_features(path)
    res = dict(file=f["file"], domain=f["domain"], hand=f["hand"], score=np.nan, judgment="판정 불가",
               reasons=[], reason=f["reason"], **{n: f["features"][n] for n in FEATURES})
    if f["domain"] != "sim":
        res["reason"] = res["reason"] or f"환경 = {f['domain']} → sim 분기 대상 아님"
        return res
    if not f["ok"]:
        return res
    j = judge(artifact["scorer"], [f["features"][n] for n in FEATURES])
    res.update(score=j["score"], judgment=j["judgment"], reasons=j["reasons"], d2=j["d2"],
               **{f"z__{n}": v for n, v in j["z"].items()}, **{f"contrib__{n}": v for n, v in j["contrib"].items()})
    return res
