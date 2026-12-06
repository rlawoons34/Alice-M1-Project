"""Within-domain L2 fits and exact held-out permutation importance for balanced accuracy."""

from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.comparison.real_sim_inputs import verify, write
from src.experiment.sim_common import metrics, save_json
from src.features.sim_hand_bank import catalog


def fit(x, y, c, cfg):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=c, **cfg["params"])
    ).fit(x, y)


def search(x, y, cfg):
    splitter = StratifiedKFold(cfg["inner_folds"], shuffle=True, random_state=cfg["seed"])
    splits = list(splitter.split(x, y))
    scores = []
    for c in cfg["candidates"]:
        sub = []
        for a, b in splits:
            model = fit(x.iloc[a], y.iloc[a], c, cfg)
            pred = model.predict_proba(x.iloc[b])[:, 1] >= cfg["threshold"]
            truth = y.iloc[b].to_numpy()
            sub.append(
                sum(
                    Fraction(int(np.sum(pred[truth == v] == v)), int(np.sum(truth == v)))
                    for v in (0, 1)
                )
                / 2
            )
        scores.append(sum(sub) / len(sub))
    c = cfg["candidates"][max(range(len(scores)), key=scores.__getitem__)]
    return fit(x, y, c, cfg), dict(
        C=c,
        inner_mean_BA=[float(v) for v in scores],
        inner=[dict(train=x.index[a].tolist(), valid=x.index[b].tolist()) for a, b in splits],
    )


def params(model, x):
    imp, scale, lr = [s for _, s in model.steps]
    ids = imp.get_feature_names_out().tolist()
    verify(
        ids == list(x.columns[~x.isna().all()]) and lr.classes_.tolist() == [0, 1],
        "Unexpected model inputs",
    )
    return dict(
        kept=ids,
        dropped=list(x.columns[x.isna().all()]),
        beta=lr.coef_[0].tolist(),
        intercept=float(lr.intercept_[0]),
        median=imp.statistics_[np.isfinite(imp.statistics_)].tolist(),
        mean=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
    )


def permutation(model, x, y, all_y, sets, threshold):
    # A validation episode receives each donor in its own fold with probability 1/n.
    # Expected class-balanced score is additive over recipients (no Monte Carlo error).
    imp, scale, lr = [s for _, s in model.steps]
    used = imp.get_feature_names_out()
    z = scale.transform(imp.transform(x))
    terms = pd.DataFrame(z * lr.coef_[0], columns=used).reindex(columns=x.columns, fill_value=0)
    eta = terms.sum(axis=1).to_numpy() + lr.intercept_[0]
    p = model.predict_proba(x)[:, 1]
    np.testing.assert_allclose(expit(eta), p, atol=1e-13)
    correct = (p >= threshold) == y.to_numpy()
    w = np.array([0.5 / (all_y == v).sum() for v in y])
    loss = {}
    for key, cols in sets.items():
        contribution = terms[cols].sum(axis=1).to_numpy()
        swapped = eta[:, None] - contribution[:, None] + contribution[None, :]
        hits = (expit(swapped) >= threshold) == y.to_numpy()[:, None]
        np.testing.assert_array_equal(hits.diagonal(), correct)
        loss[key] = 100 * float(w @ (correct - hits.mean(axis=1)))
    # Independent prediction check: explicitly swap one raw validation column for all donors.
    k = "right_thumb_aux_pre_track"
    check = 0.0
    for value in x[k]:
        other = x.copy()
        other[k] = value
        hit = (model.predict_proba(other)[:, 1] >= threshold) == y.to_numpy()
        check += 100 * float(w @ (correct.astype(float) - hit)) / len(x)
    np.testing.assert_allclose(check, loss[k], atol=1e-11)
    return p, loss


def model_domain(x, y, folds, cfg, folder):
    definitions = catalog()
    blocks = {
        g: [k for k in x if definitions[k]["group"] == g] for g in ("strict5", "fingers", "release")
    }
    sets = {**{k: [k] for k in x}, **blocks}
    totals = pd.Series(0.0, index=list(sets))
    evidence = {}
    predictions = []
    cv = []
    for i, (a, b) in enumerate(folds, 1):
        model, selection = search(x.loc[a], y.loc[a], cfg)
        info = params(model, x.loc[a])
        p, drop = permutation(model, x.loc[b], y.loc[b], y, sets, cfg["threshold"])
        totals += pd.Series(drop)
        pred = (p >= cfg["threshold"]).astype(int)
        predictions.append(
            pd.DataFrame(
                dict(
                    episode_id=b,
                    fold=i,
                    label=y.loc[b].to_numpy(),
                    prediction=pred,
                    success_probability=p,
                )
            )
        )
        cv.append(dict(fold=i, C=selection["C"], **metrics(y.loc[b], pred, p)))
        evidence[str(i)] = dict(
            train=a, valid=b, selection=selection, model=info, pooled_BA_drop_pp=drop
        )
    oof = pd.concat(predictions).set_index("episode_id", verify_integrity=True).loc[x.index]
    np.testing.assert_array_equal(oof.label, y)
    write(oof.reset_index(), folder / "oof_predictions.csv")
    write(pd.DataFrame(cv), folder / "cv_metrics.csv")
    model, selection = search(x, y, cfg)
    info = params(model, x)
    beta = dict(zip(info["kept"], info["beta"]))
    save_json(
        folder / "models.json",
        dict(outer=evidence, final=dict(selection=selection, model=info, train=x.index.tolist())),
    )
    rows = []
    for k in x:
        f = x.loc[y == 0, k].dropna()
        s = x.loc[y == 1, k].dropna()
        denom = len(f) + len(s) - 2
        pooled = (
            np.sqrt(((len(f) - 1) * f.var() + (len(s) - 1) * s.var()) / denom)
            if min(len(f), len(s)) >= 2
            else np.nan
        )
        d = (s.mean() - f.mean()) / pooled if pooled > 0 else np.nan
        weights = [
            dict(zip(v["model"]["kept"], v["model"]["beta"])).get(k, np.nan)
            for v in evidence.values()
        ]
        rows.append(
            dict(
                feature_id=k,
                n_fail=len(f),
                n_success=len(s),
                fail_mean=f.mean(),
                success_mean=s.mean(),
                pooled_sd=pooled,
                d=d,
                beta=beta.get(k, np.nan),
                pfi_pp=totals[k],
                beta_fold_same_sign=sum(
                    np.sign(w) == np.sign(beta.get(k, np.nan)) for w in weights
                ),
                beta_fold_n=int(np.isfinite(weights).sum()),
            )
        )
    score = metrics(y, oof.prediction, oof.success_probability)
    return pd.DataFrame(rows), dict(
        **score,
        final_C=selection["C"],
        classes=y.value_counts().sort_index().tolist(),
        complete=int(x.notna().all(axis=1).sum()),
        group_pfi_pp={k: totals[k] for k in blocks},
        folds_C=[r["C"] for r in cv],
    )
