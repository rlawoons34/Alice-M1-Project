"""학습된 Sim 결정을 그대로 복원한다. 규칙 점수는 확률로 내보내지 않는다."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from scipy.special import expit


class SimDecision(ClassifierMixin, BaseEstimator):
    def __init__(self, variant):
        self.variant = variant

    def fit(self, X, y=None):
        raise RuntimeError("학습은 별도 연구 작업공간에서만 수행합니다.")

    def predict(self, X):
        check_is_fitted(self)
        z = np.asarray(X, float)
        if z.ndim != 2 or z.shape[1] != self.n_features_in_ or not np.isfinite(z).all():
            raise ValueError("Sim 특징 벡터 오류")
        par = self.params_
        if self.variant in {"EqualSec", "EqualB", "TanhB", "64-knn"}:
            z = np.clip(z, -3., 3.)
            if self.variant == "64-knn":
                ref, y, k = np.array(par["z"]), np.array(par["y"]), int(par["a"])
                d = np.linalg.norm(z[:, None, :] - ref, axis=2)
                take = d <= np.partition(d, k-1, axis=1)[:, k-1, None]
                score = (take @ y)/take.sum(axis=1)
            else:
                score = expit(-2.*(np.tanh(z) if self.variant == "TanhB" else z).mean(axis=1))
            return (score >= self.cut_).astype(int)
        logit = z[:, :len(par["coef"])] @ np.asarray(par["coef"]) + par["bias"]
        if self.variant in {"Quiet", "GateCV", "F_NEAR"}:
            # 마지막 여섯 열은 첫 Pipeline 단계에서 원단위를 유지한다.
            hits = np.zeros((len(z), 3), bool)
            for i, sign, threshold, _ in par["rules"]:
                hits[:, i-2] |= sign * (z[:, i]-threshold) > 0
            calm = ((z[:, 5:8]-par["med"])*[1, 1, -1] <= 0).all(axis=1)
            if self.variant != "Quiet":
                calm &= logit >= -.5 * par["spread"]
            return ((hits.sum(axis=1) < 2) & (calm | (logit > 0))).astype(int)
        if self.variant in {"M1", "plus_A"}:
            return (logit > 0).astype(int)
        raise ValueError("알 수 없는 Sim 모델")
