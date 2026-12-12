"""sim 분기(2026-12-12 교체): 놓기 전(pre) 2특징 = 잡은 뒤 기울기 + 잡기 닫힘 최대 → L2 로지스틱 → 판정 + 이유.
exp09a(원래 라벨 43개)의 logistic_regression_l2__tilt_closure와 같은 모델. exp09 사전 등록 규칙 ②로 선택.
  판정 = model.predict (P ≥ 0.5 → 성공).
  점수 = 순위 점수 0~100 (2026-12-12 재훈 결정). 학습 43개의 로그 오즈 사이에서 몇 번째 자리인가를 편 값, 판정 경계 = 50.
    실패로 판정된 학습 에피소드들을 0~50에, 성공으로 판정된 것들을 50~100에 같은 간격으로 놓고 그 사이는 직선으로 잇는다(score_knots).
    P(성공)과 순서가 같으므로 판정·AUC는 바뀌지 않는다. 확률이 아닌 상대 점수이고 real 점수(100×P)와 의미가 다르다. 원래 확률은 p_success.
한계(출력에도 적는다):
  - 교차검증 AUC 0.794(원래 라벨)·0.765(관찰 일치 23개)는 특징을 같은 데이터로 골라 낙관적이다. 짝 고르기까지 fold 안에서 하면 0.660·0.576.
  - 닫힘 최대는 수집 순서와 겹친다(번호 상관 0.59). 장면 B에서 약하다(장면 안 AUC 0.647).
  - 규제가 세서(C = 0.01) P(성공)은 0.455~0.545에 몰린다. 순위 점수는 이 작은 차이를 편 것이라 점수 차이가 커도 확신이 크다는 뜻은 아니다.
특징 계산: features/preprocess.py(오른손이면 왼팔 기준 거울) → physics(기울기)·cause(닫힘 최대). exp09와 같은 함수를 부른다."""
from pathlib import Path

import numpy as np
import pandas as pd

from features import cause, physics
from features.preprocess import preprocess_frame
from pipeline.real_logreg import contributions

KIND = "sim_logreg"
FEATURES = ["release_object_tilt_deg", "grasp_hand_closure_max_rad"]
FEATURE_KO = {"release_object_tilt_deg": "잡은 뒤 손 기울기", "grasp_hand_closure_max_rad": "잡는 동안 손 닫힘 최대"}
UNIT = {"release_object_tilt_deg": "°", "grasp_hand_closure_max_rad": " rad"}
DIGITS = {"release_object_tilt_deg": 1, "grasp_hand_closure_max_rad": 2}
# (z > 0 일 때, z < 0 일 때) — 학습 43개 평균과 비교한 사실만 적는다. '잡기 불량' 같은 원인은 가설이라 적지 않는다.
FEATURE_PHRASE = {
    "release_object_tilt_deg": ("잡은 뒤 놓을 때까지 손이 많이 기울어짐", "잡은 뒤 놓을 때까지 손이 덜 기울어짐"),
    "grasp_hand_closure_max_rad": ("잡는 동안 손이 더 깊이 닫힘", "잡는 동안 손이 덜 닫힘"),
}
SCORE_KIND = "순위 점수 0~100 (sim 학습 43개 중 상대 위치, 50 이상 성공, 확률 아님)"
LIMITS = ("sim 한계: 교차검증 AUC 0.794는 특징을 같은 데이터로 골라 낙관적(고르기까지 fold 안에서 하면 0.660), "
          "닫힘 최대는 수집 순서와 겹침, 순위 점수는 확률이 아님(확률은 p_success 열, 0.5 근처에 몰림)")


def score_knots(model, X_train):
    """순위 점수 눈금 (로그 오즈, 점수). 실패 쪽 최솟값 = 0, 경계(로그 오즈 0) = 50, 성공 쪽 최댓값 = 100."""
    d = np.sort(model.decision_function(np.asarray(X_train, float)))
    neg, pos = d[d <= 0], d[d > 0]
    if not len(neg) or not len(pos):
        raise ValueError("학습 에피소드가 모두 한쪽으로 판정되어 순위 점수를 만들 수 없음")
    xs = np.concatenate([neg, [0.0], pos])
    ys = np.concatenate([50 * np.arange(len(neg)) / len(neg), [50.0], 50 + 50 * np.arange(1, len(pos) + 1) / len(pos)])
    return xs, ys


def rank_score(knots, d, pred):
    """로그 오즈 d → 순위 점수. 학습 범위 밖은 0 또는 100. 실패인데 화면에 50.0으로 반올림되지 않게 49.9로 막는다."""
    s = float(np.interp(d, *knots))
    return s if pred == 1 else min(s, 49.9)


def episode_features(path, df=None):
    """CSV 하나 → dict(ok, reason, domain, hand, features{}, meta{}). 죽지 않는다."""
    path = Path(path)
    out = dict(file=path.name, path=str(path), ok=False, reason="", domain=None, hand=None,
               features={n: np.nan for n in FEATURES}, meta={})
    try:
        if df is None:
            df = pd.read_csv(path)
        k = preprocess_frame(df)
    except Exception as e:  # 깨진 CSV
        out["reason"] = f"읽기 실패: {type(e).__name__}: {e}"[:200]
        return out
    out.update(domain=k["domain"], hand=k["hand"])
    if not k["ok"]:
        out["reason"] = k["reason"]
        return out
    try:
        # 기울기는 물체 치수와 무관하다. physics의 사유(손가락 비동기 계산 불가)는 이 두 특징과 상관없어 쓰지 않는다.
        pv, meta, _ = physics.compute(k, physics.load_objects()[k["domain"]])
        cv, _ = cause.compute(k)
    except Exception as e:
        out["reason"] = f"특징 계산 실패: {type(e).__name__}: {e}"[:200]
        return out
    out["features"] = {n: float({**pv, **cv}[n]) for n in FEATURES}
    out["meta"] = {n: meta[n] for n in ("t_grasp", "t_open", "t_release")}
    if not all(np.isfinite(v) for v in out["features"].values()):
        out["reason"] = "특징 NaN"
        return out
    out["ok"] = True
    return out


def judge(model, x, knots):
    """한 에피소드 판정. 기여 c_i = 표준화 계수 × z_i(로그 오즈). 판정 쪽으로 민 특징만 이유로 쓴다."""
    x = np.asarray(x, float)
    p = float(model.predict_proba(x.reshape(1, -1))[0, 1])
    pred = int(model.predict(x.reshape(1, -1))[0])
    z, c = contributions(model, x)
    sign = 1 if pred == 1 else -1
    reasons = []
    for i in np.argsort(-sign * c):
        if sign * c[i] <= 0:
            continue
        n = FEATURES[i]
        hi, lo = FEATURE_PHRASE[n]
        side = "성공 쪽" if c[i] > 0 else "실패 쪽"
        reasons.append(f"{hi if z[i] > 0 else lo} → {side} ({FEATURE_KO[n]} {x[i]:.{DIGITS[n]}f}{UNIT[n]}, "
                       f"평균 대비 {z[i]:+.1f}σ, 기여 {c[i]:+.3f})")
    s = rank_score(knots, float(model.decision_function(x.reshape(1, -1))[0]), pred)
    return dict(score=s, p_success=p, judgment="성공" if pred == 1 else "실패",
                reasons=reasons or ["특징 기여가 모두 작음(절편으로 판정)"],
                z=dict(zip(FEATURES, map(float, z))), contrib=dict(zip(FEATURES, map(float, c))))


def predict_file(path, artifact, df=None):
    """CSV 하나 → 결과 dict. sim이 아니면 판정하지 않고 사유를 남긴다."""
    f = episode_features(path, df)
    res = dict(file=f["file"], domain=f["domain"], hand=f["hand"], score=np.nan, judgment="판정 불가",
               reasons=[], reason=f["reason"], **f["features"])
    if f["domain"] != "sim":
        res["reason"] = res["reason"] or f"환경 = {f['domain']} → sim 분기 대상 아님"
        return res
    if not f["ok"]:
        return res
    j = judge(artifact["model"], [f["features"][n] for n in FEATURES], artifact["score_knots"])
    res.update(score=j["score"], p_success=j["p_success"], judgment=j["judgment"], reasons=j["reasons"],
               **{f"z__{n}": v for n, v in j["z"].items()}, **{f"contrib__{n}": v for n, v in j["contrib"].items()})
    return res
