"""Run contract tests, or write a named synthetic comparison with --smoke NAME."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

import compare


def fixtures(root):
    """GPT is random (seed 20261206); Claude predicts perfectly but always misroutes."""
    rng = np.random.default_rng(20261206)
    options = []
    for method in ("gpt", "claude"):
        folder = root / method
        folder.mkdir()
        fits = {}
        for stage in ("oof", "holdout"):
            df, _, version, signature = compare.reference(stage)
            for r, k in df[["repeat", "fold"]].drop_duplicates().itertuples(index=False):
                fit_id = f"r{r:02d}_f{k:02d}" if stage == "oof" else "final"
                hp = {"C": 1} if method == "gpt" else {"real_C": 1, "sim_C": 1}
                fits[fit_id] = dict(**hp, threshold=0.5)
            if stage == "holdout":
                df["repeat"] = ""
                df["fold"] = ""
            prob = rng.random(len(df)) if method == "gpt" else np.where(df.y_true, 0.5, np.nextafter(.5, 0))
            pred = df.assign(run_id=method+"_synthetic", method=method, split_version=version,
                             p_success=prob, y_pred=(prob >= .5).astype(int), route_pred="", fallback_used="")
            if method == "claude":
                pred["route_pred"] = pred.source.map({"real": "sim", "sim": "real"})
                pred["fallback_used"] = "false"
            path = folder / (stage+".csv")
            pred[compare.SUBMISSION].sample(frac=1, random_state=321).to_csv(path, index=False)
            options.extend(["--"+method+("-dev" if stage == "oof" else "-holdout"), str(path)])
        meta = dict(purpose="synthetic_validation", method=method, run_id=method+"_synthetic",
                    code_commit="synthetic-fixture", feature_ids=["synthetic"], feature_spec_id="smoke",
                    split_version=version, split_sha256=signature, fits=fits, imputation="median",
                    model=compare.MODEL, c_grid=[0.1, 1, 10], scaler="StandardScaler",
                    scaler_scope="common" if method == "gpt" else "per_domain", inner_metric="domain_macro_ba",
                    decision_threshold=0.5, router_version="synthetic-reversed" if method=="claude" else None)
        compare.dump_json(folder / "run_meta.json", meta)
    return options


def run_fixture(root, name):
    args = fixtures(root)
    with patch.object(sys, "argv", ["compare", "--comparison-id", name, *args]):
        compare.main()
    out = compare.RESULTS / name
    per = pd.read_csv(out / "per_repeat.csv")
    values = per.groupby("method").domain_macro_ba.mean()
    print(f"Synthetic development macro BA: random={values['gpt']:.6f}, perfect={values['claude']:.6f}")
    return out


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_membership(self):
        outer, dev, _, _ = compare.reference("oof")
        hold, _, _, _ = compare.reference("holdout")
        dev_keys = pd.MultiIndex.from_frame(dev[compare.ID])
        self.assertEqual((len(dev_keys),len(hold),len(outer)), (74,17,1480))
        self.assertTrue(dev_keys.intersection(pd.MultiIndex.from_frame(hold[compare.ID])).empty)
        self.assertEqual(dev_keys.union(pd.MultiIndex.from_frame(hold[compare.ID])).nunique(), 91)
        inner = pd.read_csv(compare.SPLITS / "inner_folds.csv").merge(dev, on=compare.ID, validate="many_to_one")
        self.assertEqual(len(inner), 5920)
        self.assertEqual(set(outer.repeat), set(range(20)))
        for (r,k), validation in outer.groupby(["repeat","fold"]):
            section = inner[(inner.repeat==r) & (inner.outer_fold==k)]
            actual = pd.MultiIndex.from_frame(section[compare.ID])
            expected = dev_keys.difference(pd.MultiIndex.from_frame(validation[compare.ID]))
            self.assertTrue(actual.is_unique and actual.sort_values().equals(expected.sort_values()))
            counts = pd.crosstab([section.source,section.label], section.inner_fold)
            self.assertEqual(list(counts), [0,1,2])
            self.assertEqual(len(counts), 4)
            self.assertTrue((counts.max(axis=1)-counts.min(axis=1) <= 1).all())
        for _, group in outer.groupby("repeat"):
            self.assertTrue(pd.MultiIndex.from_frame(group[compare.ID]).sort_values().equals(dev_keys.sort_values()))
            counts = pd.crosstab([group.source,group.y_true], group.fold)
            self.assertEqual(list(counts), [0,1,2,3,4])
            self.assertEqual(len(counts),4)
            self.assertTrue((counts.max(axis=1)-counts.min(axis=1) <= 1).all())

    def test_end_to_end(self):
        with patch.object(compare,"RESULTS",self.root / "results"):
            out = run_fixture(self.root, "synthetic")
        paired = pd.read_csv(out / "paired_episodes.csv")
        held = pd.read_csv(out / "holdout_table.csv")
        self.assertEqual((len(paired),len(held)),(1480,17))
        self.assertTrue(held[["repeat","fold"]].isna().all().all())
        self.assertTrue((paired.source != paired.claude_route_pred).all())
        summary = pd.read_csv(out / "summary.csv").set_index(["stage","method","metric"])["mean"]
        self.assertAlmostEqual(summary["oof","gpt","domain_macro_ba"], .5, delta=.05)
        self.assertEqual(summary["oof","claude","domain_macro_ba"], 1)
        self.assertEqual(summary["holdout","claude","domain_macro_ba"], 1)
        self.assertAlmostEqual(summary["oof","oracle_source_majority","domain_macro_ba"],.5)
        c = int((held.correct_pair=="claude_only").sum())
        self.assertEqual(summary["holdout","paired","gpt_only"], 0)
        self.assertEqual(summary["holdout","paired","claude_only"], c)
        self.assertAlmostEqual(summary["holdout","paired","exact_mcnemar_p"],min(1,2*.5**c))
        fold_scores = paired.groupby(["repeat","fold","source","y_true"]).gpt_correct.mean().groupby(level=[0,1]).mean()
        diff = (1-fold_scores)*100
        n_test = paired.groupby(["repeat","fold"]).size()
        se = np.sqrt(diff.var()*(1/100+(n_test/(74-n_test)).mean()))
        expected_p = 2 * student_t.sf(abs(diff.mean()/se),99)
        self.assertAlmostEqual(summary["oof","claude_minus_gpt","nb_se_pp"],se)
        self.assertTrue(np.isclose(summary["oof","claude_minus_gpt","nb_p"], expected_p, atol=0))
        self.assertEqual(summary["oof","claude_minus_gpt","nb_df"],99)
        self.assertEqual(len(pd.read_csv(out / "baseline_predictions.csv")), (1480+17)*3)
        self.assertIn("가상 예측", (out/"report.md").read_text(encoding="utf-8"))
        counts = pd.read_csv(out / "per_repeat.csv")[["cm_00","cm_01","cm_10","cm_11"]]
        self.assertTrue(counts.sum(axis=1).eq(74).all())

    def test_reject_invalid_submissions(self):
        fixtures(self.root)
        folder = self.root/"claude"
        expected, _, version, sig = compare.reference("oof")
        meta = compare.read_json(folder/"run_meta.json")
        path = folder/"oof.csv"
        pred = pd.read_csv(path,dtype=str,keep_default_na=False)
        cases = {"duplicate":pd.concat([pred,pred.iloc[:1]]), "missing":pred.iloc[1:]}
        for key, value in [("fold","9"),("y_true",str(1-int(pred.loc[0,"y_true"]))),
                           ("p_success","nan"),("route_pred","unknown")]:
            frame = pred.copy()
            frame.loc[0,key] = value
            cases[key] = frame
        for name, frame in cases.items():
            with self.subTest(name=name):
                frame.to_csv(path,index=False)
                with self.assertRaises(ValueError):
                    compare.read_submission(path,meta,"claude","oof",expected,version,sig)
        pred.to_csv(path,index=False)
        with self.assertRaisesRegex(ValueError,"split_sha256"):
            compare.read_submission(path,meta,"claude","oof",expected,version,"wrong")
        hold, _, _, _ = compare.reference("holdout")
        held = pd.read_csv(folder/"holdout.csv",dtype=str,keep_default_na=False)
        held["fold"] = "0"
        held.to_csv(path,index=False)
        with self.assertRaisesRegex(ValueError,"must be empty"):
            compare.read_submission(path,meta,"claude","holdout",hold,version,sig)

    def test_no_variance(self):
        df, _, _, _ = compare.reference("oof")
        df = df.assign(gpt_y_pred=df.y_true, claude_y_pred=df.y_true)
        stats = compare.corrected_test(df)
        self.assertEqual(stats["mean_pp"], 0)
        self.assertIsNone(stats["p"])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke":
        with tempfile.TemporaryDirectory() as tmp:
            run_fixture(Path(tmp), sys.argv[2])
    else:
        unittest.main()
