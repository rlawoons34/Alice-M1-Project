"""Fold-local fitting and JSON-only inference. Label 1 is success."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler


def folds(y, validation):
    n = validation["folds"]
    cv = RepeatedStratifiedKFold(n_splits=n, n_repeats=validation["repeats"],
                                random_state=validation["seed"])
    for k, (tr, va) in enumerate(cv.split(np.zeros(len(y)), 1-y)):
        yield k//n+1, k%n+1, tr, va


def normalize(train, valid):
    median = np.nanmedian(train, axis=0)
    if not np.isfinite(median).all():
        raise ValueError("훈련 분할에 전부 결측인 특징이 있음")
    a, b = [np.where(np.isnan(x), median, x) for x in (train, valid)]
    scaler = StandardScaler().fit(a)
    return scaler.transform(a), scaler.transform(b), median, scaler


def make_fit(names, train, y, params):
    z, _, median, scaler = normalize(train, train)
    lr = LogisticRegression(**params).fit(z, y)
    assert lr.n_iter_[0] < params["max_iter"]
    d = np.sort(lr.decision_function(z))
    lo, hi = d[d < 0], d[d > 0]
    if not (len(lo) and len(hi)):
        raise ValueError("학습 표본의 순위 기준을 만들 수 없음")
    return dict(features=names, median=median.tolist(), mean=scaler.mean_.tolist(),
                sd=scaler.scale_.tolist(), coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]),
                knots_x=np.r_[lo, 0., hi].tolist(),
                knots_y=np.r_[np.arange(len(lo))*50/len(lo), 50., 50+50*np.arange(1,len(hi)+1)/len(hi)].tolist())


def predict(fit, x):
    """Return both favorable and unfavorable logit contributions."""
    a = np.where(np.isnan(x), fit["median"], x)
    z = (a-fit["mean"])/fit["sd"]
    terms = z * fit["coef"]
    d = terms.sum(axis=1) + fit["intercept"]
    score = np.interp(d, fit["knots_x"], fit["knots_y"])
    return dict(score_success=d, predicted_label=(d > 0).astype(int), p_success=1/(1+np.exp(-d)),
                rank_score=np.where(d > 0, score, np.minimum(score, 49.9)),
                **{"z__"+n: z[:,j] for j,n in enumerate(fit["features"])},
                **{"contrib__"+n: terms[:,j] for j,n in enumerate(fit["features"])})


def choose(ba, cfg):
    cutoff = max(ba.values()) - cfg["validation"]["simplicity_margin"]
    return min((m for m,v in ba.items() if v >= cutoff-1e-12),
               key=lambda m: (len(cfg["models"][m]), -round(ba[m],12), m))


def select_inside(x, y, cfg):
    """Select on training rows only. Scaling all columns separately before slicing is equivalent."""
    cols = list(cfg["features"])
    groups = {m: [cols.index(n) for n in names] for m,names in cfg["models"].items()}
    validation = cfg["validation"]
    nrep = validation["repeats"]
    results = {m: np.zeros((nrep, len(y)), dtype=np.int8) for m in groups}
    for rep, _, tr, va in folds(y, validation):
        a, b, _, _ = normalize(x[tr], x[va])
        for m, idx in groups.items():
            lr = LogisticRegression(**cfg["logistic"]).fit(a[:, idx], y[tr])
            results[m][rep-1, va] = lr.predict(b[:, idx])
    ba = {m: float((p[:,y==1].mean() + (1-p[:,y==0]).mean()) / 2) for m,p in results.items()}
    return choose(ba, cfg), ba
