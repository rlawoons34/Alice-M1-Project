"""7~10번용 모델 4개(reg_qda, gaussian_nb, random_forest, extra_trees)와 순열 중요도 점검.
python -m unittest discover -s tests -v  (저장소 루트에서)"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold  # noqa: E402

from models.registry import chosen_params, score  # noqa: E402
from training.nested import evaluate_entry, permutation_drop, permutation_summary  # noqa: E402
from training.runner import fit_predict  # noqa: E402

FEATS = ["a", "b", "c"]
FOREST = {"n_estimators": 300, "max_features": "sqrt", "class_weight": "balanced_subsample", "random_state": 0, "n_jobs": 2}
SPECS = {
    "reg_qda": {"key": "reg_qda", "name": "reg_qda", "parameters": {"priors": [0.5, 0.5]},
                "grid": {"reg_param": [0.1, 0.3, 0.5, 0.7, 0.9]}, "inner_cv": 5},
    "gaussian_nb": {"key": "gaussian_nb", "name": "gaussian_nb", "parameters": {"priors": [0.5, 0.5]}},
    "random_forest": {"key": "random_forest", "name": "random_forest", "parameters": FOREST},
    "extra_trees": {"key": "extra_trees", "name": "extra_trees", "parameters": FOREST},
}


def toy48(seed=0):
    """실패 21 / 성공 27. a는 라벨과 관련, b·c는 잡음."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(21, int), np.ones(27, int)]
    df = pd.DataFrame(dict(episode_id=[f"e{i:02d}" for i in range(48)], ep_no=np.arange(1, 49), label=y,
                           failure_type=np.where(y == 1, "success", "unlabeled_failure"),
                           a=rng.normal(0, 1, 48) + 1.5 * y, b=rng.normal(0, 1, 48), c=rng.normal(0, 1, 48)))
    return df


def first_outer_split(df):
    rskf = RepeatedStratifiedKFold(n_splits=6, n_repeats=1, random_state=0)
    return next(iter(rskf.split(df[FEATS].to_numpy(), df.label.to_numpy())))


class TestNewModelsOneOuterFold(unittest.TestCase):
    def test_fit_predict_score_threshold(self):
        df = toy48()
        tr_idx, te_idx = first_outer_split(df)
        tr, te = df.iloc[tr_idx], df.iloc[te_idx]
        for name, spec in SPECS.items():
            with self.subTest(name):
                e = dict(key=name, kind="model", features=FEATS, spec=spec)
                model, pred, s = fit_predict(e, tr, te, seed=0)
                self.assertEqual(len(pred), 8)
                self.assertTrue(np.all(np.isfinite(s)))
                X = te[FEATS].to_numpy(float)
                if name == "reg_qda":       # decision_function 경로, 임계값 = decision 0
                    self.assertTrue(hasattr(model, "decision_function"))
                    self.assertTrue(np.allclose(s, model.decision_function(X)))
                    self.assertTrue(np.array_equal(pred, (s > 0).astype(int)))
                else:                       # decision_function 없음 → predict_proba[:,1], 임계값 = 0.5
                    self.assertFalse(hasattr(model, "decision_function"))
                    self.assertTrue(np.allclose(s, model.predict_proba(X)[:, 1]))
                    self.assertTrue(np.array_equal(pred, (s > 0.5).astype(int)))
                self.assertTrue(np.array_equal(score(model, X), s))

    def test_reg_qda_inner_grid(self):
        df = toy48()
        tr_idx, te_idx = first_outer_split(df)
        e = dict(key="reg_qda", kind="model", features=FEATS, spec=SPECS["reg_qda"])
        model, _, _ = fit_predict(e, df.iloc[tr_idx], df.iloc[te_idx], seed=0)
        self.assertIsInstance(model, GridSearchCV)
        self.assertEqual(model.cv.n_splits, 5)
        self.assertIn(chosen_params(model)["reg_param"], SPECS["reg_qda"]["grid"]["reg_param"])
        self.assertEqual(list(model.best_estimator_.named_steps["model"].priors), [0.5, 0.5])

    def test_forest_settings(self):
        from models.registry import build_model
        for name in ("random_forest", "extra_trees"):
            m = build_model({"name": name, "parameters": {}}).named_steps["model"]   # registry 기본값
            self.assertEqual((m.n_estimators, m.max_features, m.class_weight, m.random_state, m.n_jobs),
                             (300, "sqrt", "balanced_subsample", 0, 2))


class TestPermutationImportance(unittest.TestCase):
    def test_informative_feature_drops_more(self):
        df = toy48()
        tr_idx, te_idx = first_outer_split(df)
        e = dict(key="nb", kind="model", features=FEATS, spec=SPECS["gaussian_nb"])
        model, _, _ = fit_predict(e, df.iloc[tr_idx], df, seed=0)        # 48개 전체에서 섞어 잡음을 줄인다
        base, drops = permutation_drop(model, df[FEATS].to_numpy(float), df.label.to_numpy(), np.random.default_rng(0))
        self.assertGreater(drops[0], max(drops[1], drops[2]))
        self.assertGreater(drops[0], 0.05)
        # 같은 난수면 같은 결과
        _, again = permutation_drop(model, df[FEATS].to_numpy(float), df.label.to_numpy(), np.random.default_rng(0))
        self.assertEqual(drops, again)

    def test_flag_on_off_in_evaluate_entry(self):
        df = toy48()
        rskf = RepeatedStratifiedKFold(n_splits=6, n_repeats=1, random_state=0)
        splits = list(rskf.split(df[FEATS].to_numpy(), df.label.to_numpy()))
        off = dict(key="nb", kind="model", features=FEATS, spec=SPECS["gaussian_nb"])
        on = dict(off, spec={**SPECS["gaussian_nb"], "permutation_importance": True})
        self.assertEqual(len(evaluate_entry(off, df, splits, 6, 0)[-1]), 0)
        perm = evaluate_entry(on, df, splits, 6, 0)[-1]
        self.assertEqual(len(perm), 6 * len(FEATS))
        summ = permutation_summary(perm, "nb")
        self.assertEqual(list(summ.feature), FEATS)
        self.assertTrue((summ.n_outer == 6).all())
        self.assertTrue((summ.n_drop_positive + summ.n_drop_zero + summ.n_drop_negative == 6).all())


if __name__ == "__main__":
    unittest.main()
