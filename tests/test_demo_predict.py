"""데모 실행 파일(src/predict.py) 점검.
1) real 1차 CSV를 2차 열 이름으로 바꾼 사본 → 원본과 같은 점수·판정 (48개)
2) 좌우 반전본(data/mirrored: real 오른손·sim 왼손) 91쌍 = 182개에서 판정 불변
3) real 판정 = exp03 저장 모델 model.predict 48/48, sim 판정 = exp09a 저장 모델 model.predict 43/43,
   이전 sim 모델(release5)로 되돌리면 predict_sim.py와 43/43 같음
4) real + sim + 깨진 CSV를 섞은 폴더를 predict.py 한 번으로 끝까지 실행, 파일당 시간 보고
5) sim 모델 파일만 바꿔 끼워도(--sim-model) 같은 결과
6) 2특징에 필요한 값이 없는 sim 파일(상태 열 누락·NaN)도 죽지 않고 사유를 남김
주의: 학습 데이터를 다시 예측한 것이라 성능 수치가 아니다. 성능은 반복 CV(real 0.916, sim 0.794 = 특징 선택 때문에 낙관적, 짝 고르기까지 fold 안이면 0.660)로 보고한다.
"""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import predict as P                                            # noqa: E402
from features.episode import column_names                      # noqa: E402

REAL = ROOT / "dataset" / "26_2_machinelearning_1st_data_real"
SIM = ROOT / "dataset" / "26_2_machinelearning_2nd_data_sim"
MIR = {"real": ROOT / "data" / "mirrored" / "real_1st_mirrored_right",
       "sim": ROOT / "data" / "mirrored" / "sim_2nd_mirrored_left"}
EXP03_DIR = ROOT / "output_v2" / "exp03__5feat_strict5__shrink-lda_vs_logreg-l2__repeated-nested-cv"
EXP03 = max(EXP03_DIR.glob("run_*"), key=lambda p: p.name, default=EXP03_DIR / "run_none")
EXP09A_DIR = ROOT / "output_v2" / "exp09a__2feat_tilt-closure-sim-orig-labels__decision-tree-d2_vs_logreg-l2_vs_tree-d1"
EXP09A = max(EXP09A_DIR.glob("run_*"), key=lambda p: p.name, default=EXP09A_DIR / "run_none")   # 저장소에서 exp09a를 실행한 최신 결과
RELEASE5 = ROOT / "artifacts" / "sim_novelty_release5.joblib"      # 이전 sim 모델(되돌리기용)
NEEDED = [REAL, SIM, P.DEFAULT_REAL, P.DEFAULT_SIM, RELEASE5]      # 반전본·exp03·exp09a 실행 결과가 없으면 해당 점검만 건너뛴다


def episodes(root):
    return [f for lab in ("success", "fail") for f in sorted((root / lab).glob("episode_*.csv"))]


def rename_1st_to_2nd(df):
    """1차 열 이름(state.l_*, action.l_hand_*)을 2차 이름(observation.state.*, *.left_*)으로. 값·순서는 그대로."""
    m = {}
    for arm in ("left", "right"):
        for prefix in ("state", "action"):
            m.update(zip(column_names("1st", arm, prefix), column_names("2nd", arm, prefix)))
    return df.rename(columns=m)


def same(a, b, tol=1e-9):
    return (np.isnan(a) and np.isnan(b)) or abs(a - b) <= tol


@unittest.skipUnless(all(p.exists() for p in NEEDED), "데이터·저장 모델 중 없는 것이 있음")
class DemoPredictTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = P.load_models()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.orig = {}
        for dom, root in (("real", REAL), ("sim", SIM)):
            for f in episodes(root):
                cls.orig[(dom, f.parent.name, f.name)] = P.predict_file(f, cls.models)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_1_real_2nd_format_same_score(self):
        d = Path(self.tmp.name) / "real_as_2nd"
        d.mkdir()
        n = 0
        for f in episodes(REAL):
            df = pd.read_csv(f)
            df2 = rename_1st_to_2nd(df)
            self.assertFalse(any(c.startswith("state.") for c in df2.columns), f.name)
            g = d / f"{f.parent.name}_{f.name}"
            df2.to_csv(g, index=False)
            a, b = self.orig[("real", f.parent.name, f.name)], P.predict_file(g, self.models)
            self.assertEqual((b["domain"], b["hand"]), (a["domain"], a["hand"]), f.name)
            self.assertEqual(b["judgment"], a["judgment"], f.name)
            self.assertTrue(same(a["score"], b["score"]), (f.name, a["score"], b["score"]))
            n += 1
        self.assertEqual(n, 48)
        print(f"\n[1] real 1차→2차 열 이름 사본 {n}/48 점수·판정 같음")

    @unittest.skipUnless(MIR["real"].exists() and MIR["sim"].exists(), "반전본 없음: src/dataset_split/build_mirrored_data.py 먼저 실행")
    def test_2_mirrored_182_invariant(self):
        n, max_diff = 0, 0.0
        for (dom, lab, name), a in self.orig.items():
            m = MIR[dom] / lab / name
            self.assertTrue(m.exists(), m)
            b = P.predict_file(m, self.models)
            self.assertEqual(b["domain"], a["domain"], m)
            self.assertEqual({a["hand"], b["hand"]}, {"left", "right"}, m)
            self.assertEqual(b["judgment"], a["judgment"], m)
            self.assertTrue(same(a["score"], b["score"], 1e-6), (m, a["score"], b["score"]))
            if np.isfinite(a["score"]):
                max_diff = max(max_diff, abs(a["score"] - b["score"]))
            n += 1
        self.assertEqual(n, 91)
        print(f"\n[2] 원본 91 + 반전본 91 = {2 * n}개, 판정 불변 {n}/91쌍, 점수 최대 차이 {max_diff:.2e}")

    @unittest.skipUnless((EXP03 / "logistic_regression_l2__strict4_pre" / "model.joblib").exists(), "exp03 실행 결과(모델 포함) 없음")
    def test_3a_real_matches_exp03_predict(self):
        ref = joblib.load(EXP03 / "logistic_regression_l2__strict4_pre" / "model.joblib")
        feats = pd.read_csv(EXP03 / "features" / "all_features.csv", encoding="utf-8-sig")
        X = feats[self.models["real"]["features"]].to_numpy(float)
        pred, prob = ref.predict(X), ref.predict_proba(X)[:, 1]
        agree = 0
        for eid, p, q in zip(feats.episode_id, pred, prob):
            lab, name = eid.split("/")
            r = self.orig[("real", lab, name)]
            self.assertEqual(r["judgment"], "성공" if p == 1 else "실패", eid)
            self.assertAlmostEqual(r["score"], 100 * q, places=6, msg=eid)
            agree += 1
        self.assertEqual(agree, 48)
        print(f"\n[3a] real 판정 = exp03 model.predict {agree}/48, 점수 = 100×predict_proba")

    @unittest.skipUnless(EXP09A.exists(), "exp09a 실행 결과 없음")
    def test_3b_sim_matches_exp09a_predict(self):
        ref = joblib.load(EXP09A / "logistic_regression_l2__tilt_closure" / "model.joblib")
        feats = pd.read_csv(EXP09A / "features" / "all_features.csv", encoding="utf-8-sig")
        X = feats[self.models["sim"]["features"]].to_numpy(float)
        agree, rows = 0, []
        for eid, p, q in zip(feats.episode_id, ref.predict(X), ref.predict_proba(X)[:, 1]):
            r = self.orig[("sim", *eid.split("/"))]
            self.assertEqual(r["judgment"], "성공" if p == 1 else "실패", eid)
            self.assertAlmostEqual(r["p_success"], q, places=9, msg=eid)
            self.assertEqual(round(r["score"], 1) >= 50, p == 1, eid)          # 화면 점수와 판정이 어긋나지 않는다
            self.assertTrue(0 <= r["score"] <= 100, eid)
            self.assertTrue(r["reason1"], eid)
            rows.append((r["p_success"], r["score"]))
            agree += 1
        self.assertEqual(agree, 43)
        s = [b for _, b in sorted(rows)]
        self.assertEqual(s, sorted(s))                                         # 순위 점수는 확률과 순서가 같다
        self.assertEqual((s[0], s[-1]), (0.0, 100.0))
        print(f"\n[3b] sim 판정 = exp09a model.predict {agree}/43, 순위 점수 = 확률과 같은 순서, 경계 50")

    def test_3c_release5_rollback_matches_predict_sim(self):
        old = P.load_models(sim_path=RELEASE5)
        out = Path(self.tmp.name) / "predict_sim.csv"
        subprocess.run([sys.executable, str(ROOT / "src" / "pipeline" / "predict_sim.py"), str(SIM), "--out", str(out)],
                       cwd=ROOT, check=True, capture_output=True)
        ref = pd.read_csv(out, encoding="utf-8-sig")
        agree = 0
        for _, s in ref.iterrows():
            p = Path(s["path"])
            r = P.predict_file(p, old)
            self.assertEqual(r["judgment"], s["judgment"], p)
            self.assertTrue(same(r["score"], float(s["score"])), (p, r["score"], s["score"]))
            agree += 1
        self.assertEqual(agree, 43)
        print(f"\n[3c] release5로 되돌린 sim 결과 = predict_sim.py {agree}/43 (판정·점수)")

    def test_4_mixed_folder_end_to_end(self):
        d = Path(self.tmp.name) / "mixed"
        for dom, root in (("real", REAL), ("sim", SIM)):
            for f in episodes(root):
                g = d / dom / f.parent.name / f.name
                g.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, g)
        (d / "broken").mkdir()
        (d / "broken" / "empty.csv").write_text("", encoding="utf-8")
        (d / "broken" / "no_columns.csv").write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
        (d / "broken" / "garbage.csv").write_bytes(b"\x00\xff\xfe binary \x00\n\x01\x02")
        sim_ok = pd.read_csv(SIM / "success" / "episode_000004.csv")
        sim_ok.drop(columns=["timestamp"]).to_csv(d / "broken" / "no_timestamp.csv", index=False)
        sim_ok.head(5).to_csv(d / "broken" / "too_short.csv", index=False)
        out = Path(self.tmp.name) / "mixed_out" / "predictions.csv"
        proc = subprocess.run([sys.executable, str(ROOT / "src" / "predict.py"), str(d), "--out", str(out)],
                              cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        self.assertEqual(proc.returncode, 0, proc.stdout[-2000:] + proc.stderr[-2000:])
        df = pd.read_csv(out, encoding="utf-8-sig")
        self.assertEqual(len(df), 48 + 43 + 5)
        bad = df[df.path.str.contains("broken")]
        self.assertTrue((bad.judgment == "판정 불가").all(), bad[["file", "judgment"]])
        self.assertTrue(bad.fail_reason.notna().all() and (bad.fail_reason.str.len() > 0).all())
        good = df[~df.path.str.contains("broken")]
        self.assertEqual(int((good.judgment != "판정 불가").sum()), 48 + 43)
        for c in ("score_kind", "model", "reason1", "approach_track_err_std", "release_object_tilt_deg", "grasp_hand_closure_max_rad"):
            self.assertIn(c, df.columns)
        self.assertTrue((out.parent / "run_info.json").exists())
        t = df.seconds * 1000
        by = df.assign(grp=np.where(df.path.str.contains("broken"), "broken", df.domain)).groupby("grp").seconds
        print(f"\n[4] 섞은 폴더 {len(df)}개 끝까지 실행(종료 코드 0). 파일당 {t.mean():.0f} ms (중앙 {t.median():.0f}, 최대 {t.max():.0f}); "
              + ", ".join(f"{k} {v * 1000:.0f} ms" for k, v in by.mean().items()))
        print("    깨진 입력 사유:", "; ".join(f"{r.file}: {r.fail_reason}" for r in bad.itertuples()))

    def test_5_swap_sim_model_file(self):
        alt = Path(self.tmp.name) / "sim_model_swapped.joblib"
        shutil.copy(P.DEFAULT_SIM, alt)
        models = P.load_models(sim_path=alt)
        f = SIM / "fail" / "episode_000025.csv"
        r = P.predict_file(f, models)
        self.assertIn("sim_model_swapped", r["model"])
        a = self.orig[("sim", "fail", f.name)]
        self.assertEqual((r["judgment"], r["score"]), (a["judgment"], a["score"]))

    def test_6_sim_missing_values_do_not_crash(self):
        df = pd.read_csv(SIM / "success" / "episode_000004.csv")
        hand = self.orig[("sim", "success", "episode_000004.csv")]["hand"]
        nan = df.copy()
        nan.loc[10:12, f"observation.state.{hand}_thumb"] = np.nan
        cases = {"nan.csv": nan, "no_thumb.csv": df.drop(columns=[f"observation.state.{hand}_thumb"])}
        for name, d in cases.items():
            f = Path(self.tmp.name) / name
            d.to_csv(f, index=False)
            r = P.predict_file(f, self.models)
            self.assertEqual(r["judgment"], "판정 불가", name)
            self.assertTrue(r["fail_reason"], name)


if __name__ == "__main__":
    unittest.main()
