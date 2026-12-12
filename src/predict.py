"""데모용 실행 파일: CSV 파일 또는 폴더(하위 폴더 포함) → 파일마다 환경·작업 손 판별 → 환경별 모델로 판정·점수·이유.
  환경·손 판별 : src/pipeline/routing.py (기록 간격 중앙값 < 0.07 s → real, 손가락 4개 std 평균이 큰 손 = 작업 손)
  real 분기    : src/pipeline/real_logreg.py + artifacts/real_logreg_strict4_pre.joblib
                 점수 = 100×P(성공) (로지스틱 확률), 판정 = model.predict
  sim 분기     : src/pipeline/sim_logreg.py + artifacts/sim_logreg_tilt_closure.joblib (2026-12-12 교체, exp09)
                 기울기 + 잡기 닫힘 최대 L2 로지스틱. 판정 = model.predict, 점수 = 순위 점수(학습 43개 중 상대 위치,
                 경계 50. 확률 아님, 확률은 p_success 열). 한계는 sim_logreg.LIMITS
                 이전 모델(품질 점수, 점수 < 20 → 실패)로 되돌리기: --sim-model artifacts/sim_novelty_release5.joblib
  sim 모델 종류는 저장 파일 내용(kind)으로 고른다. 점수의 의미는 CSV의 score_kind 열에 적는다.
  깨진 CSV·열 없음·특징 계산 실패는 죽지 않고 '판정 불가' + 사유.
모델 교체: --sim-model / --real-model 로 다른 joblib을 지정한다(같은 학습 스크립트가 만든 형식이면 코드 수정 없이 동작).

실행(저장소 루트에서): py -3.13 src/predict.py <CSV|폴더> [...] [--out 결과.csv] [--sim-model 경로] [--real-model 경로]
  --out을 주지 않으면 output_v2/demo_predict/run_<시각>/predictions.csv 에 저장한다.
  --ask: 경로 인자가 없을 때 입력을 받는다(run_demo.bat 더블클릭용).
"""
import json
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline import real_logreg as RL                                   # noqa: E402
from pipeline import sim_logreg as SL                                    # noqa: E402
from pipeline import sim_novelty as SN                                   # noqa: E402
from pipeline.routing import detect                                      # noqa: E402

DEFAULT_REAL = ROOT / "artifacts" / "real_logreg_strict4_pre.joblib"
DEFAULT_SIM = ROOT / "artifacts" / "sim_logreg_tilt_closure.joblib"
NOVELTY_SCORE_KIND = "품질 점수 0~100 (sim 성공 동작 분포 이탈, <20 실패)"


def is_sim_logreg(artifact):
    return artifact.get("kind") == SL.KIND


def score_note(sim_artifact):
    """화면·run_info에 적는 점수 의미와 한계(sim 모델 종류에 따라 다르다)."""
    real = "점수 의미: real: 100×P(성공) (로지스틱 확률, 50 이상 성공) | "
    if is_sim_logreg(sim_artifact):
        return real + "sim: 순위 점수 (학습 43개 중 상대 위치, 50 이상 성공). 두 점수는 의미가 다르다.\n" + SL.LIMITS
    return real + "sim: 품질 점수 (성공 동작들과 얼마나 비슷한가, 20 미만 실패). 두 점수는 의미가 다르다."


def load_models(real_path=None, sim_path=None):
    rp, sp = Path(real_path or DEFAULT_REAL), Path(sim_path or DEFAULT_SIM)
    return dict(real=joblib.load(rp), sim=joblib.load(sp), real_name=rp.stem, sim_name=sp.stem,
                real_path=str(rp), sim_path=str(sp))


def collect(args):
    files = []
    for a in args:
        p = Path(a)
        files += sorted(p.rglob("*.csv")) if p.is_dir() else [p]
    return files


def predict_file(path, models):
    """CSV 하나 → 결과 한 줄(dict). 어떤 입력에서도 예외를 밖으로 내지 않는다."""
    t0 = time.perf_counter()
    path = Path(path)
    row = dict(file=path.name, path=str(path), domain=None, hand=None, judgment="판정 불가", score=np.nan,
               score_kind="", model="", reason1="", reason2="", fail_reason="", dt_median=np.nan,
               finger_std_left=np.nan, finger_std_right=np.nan)
    try:
        df = pd.read_csv(path)
        d = detect(df)
        row.update(domain=d["domain"], hand=d["hand"], dt_median=d["dt_median"],
                   finger_std_left=d["finger_std_left"], finger_std_right=d["finger_std_right"])
        if d["domain"] is None or d["hand"] is None:
            row["fail_reason"] = d["reason"] or "환경·손 판별 불가"
        elif d["domain"] == "real":
            r = RL.predict_file(path, models["real"], df=df)
            row.update(model=f"real: {models['real_name']} (L2 로지스틱, strict4_pre)", score_kind=RL.SCORE_KIND,
                       **{k: v for k, v in r.items() if k not in ("file", "domain", "hand", "reasons", "reason")})
            row["fail_reason"] = r["reason"] if r["judgment"] == "판정 불가" else ""
            reasons = r["reasons"]
        else:
            if is_sim_logreg(models["sim"]):
                r = SL.predict_file(path, models["sim"], df=df)
                desc, kind = "L2 로지스틱, 기울기 + 닫힘 최대", SL.SCORE_KIND
            else:
                r = SN.predict_file(path, models["sim"])
                desc, kind = "성공 분포 novelty, release 5특징", NOVELTY_SCORE_KIND
            row.update(model=f"sim: {models['sim_name']} ({desc})", score_kind=kind,
                       **{k: v for k, v in r.items() if k not in ("file", "domain", "hand", "reasons", "reason")})
            row["fail_reason"] = r["reason"] if r["judgment"] == "판정 불가" else ""
            reasons = r["reasons"]
        if row["judgment"] != "판정 불가":
            row["reason1"] = reasons[0] if len(reasons) > 0 else ""
            row["reason2"] = reasons[1] if len(reasons) > 1 else ""
    except Exception as e:  # 깨진 CSV, 예상 못 한 오류
        row["judgment"], row["score"] = "판정 불가", np.nan
        row["fail_reason"] = f"{type(e).__name__}: {e}"[:200]
    row["seconds"] = time.perf_counter() - t0
    return row


# ---------------- 화면 표 ----------------
def _width(s):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def _fit(s, w):
    s = str(s)
    while _width(s) > w:
        s = s[:-2] + "…"
    return s + " " * (w - _width(s))


def _short(reason):
    """화면용: 괄호 속 수치와 '→ 성공/실패 쪽'을 뺀 문장(전체 문장은 CSV에 있다)."""
    return reason.split(" → ")[0].split(" (")[0]


def print_table(rows):
    """파일 | 환경 | 손 | 판정 | 점수 | 이유. 이유 2는 다음 줄 같은 칸에 적는다(좁은 콘솔에서도 한 줄에 들어가게)."""
    cols = [("파일", 20), ("환경", 4), ("손", 5), ("판정", 9), ("점수", 6), ("이유 (위 = 1, 아래 = 2)", 58)]
    print(" | ".join(_fit(n, w) for n, w in cols))
    print("-+-".join("-" * w for _, w in cols))
    for r in rows:
        score = f"{r['score']:6.1f}" if np.isfinite(r["score"]) else "   -  "
        if r["judgment"] == "판정 불가":
            why = [f"사유: {r['fail_reason']}"]
        else:
            why = [f"1) {_short(r['reason1'])}"] + ([f"2) {_short(r['reason2'])}"] if r["reason2"] else [])
        vals = [r["file"], r["domain"] or "-", r["hand"] or "-", r["judgment"], score, why[0]]
        print(" | ".join(_fit(v, w) for v, (_, w) in zip(vals, cols)))
        for w2 in why[1:]:
            print(" | ".join(_fit(v, w) for v, (_, w) in zip([""] * 5 + [w2], cols)))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    opts = {}
    for flag in ("--out", "--sim-model", "--real-model"):
        if flag in argv:
            i = argv.index(flag)
            opts[flag] = argv[i + 1]
            del argv[i:i + 2]
    ask = "--ask" in argv
    argv = [a for a in argv if a != "--ask"]
    if not argv and ask:
        s = input("CSV 파일 또는 폴더 경로를 입력하세요(창에 끌어다 놓아도 됨): ").strip().lstrip("﻿").strip().strip('"')
        argv = [s] if s else []
    if not argv:
        print(__doc__)
        return 2
    missing = [a for a in argv if not Path(a).exists()]
    if missing:
        print("경로가 없습니다:", *missing, sep="\n  ")
        return 2
    t_all = time.perf_counter()
    models = load_models(opts.get("--real-model"), opts.get("--sim-model"))
    files = collect(argv)
    if not files:
        print("CSV 파일을 찾지 못했습니다:", *argv)
        return 2
    print(f"파일 {len(files)}개 | real 모델 {models['real_name']} | sim 모델 {models['sim_name']}\n")
    rows = [predict_file(f, models) for f in files]
    print_table(rows)
    total = time.perf_counter() - t_all

    out = Path(opts["--out"]) if "--out" in opts else (
        ROOT / "output_v2" / "demo_predict" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}" / "predictions.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    front = ["file", "domain", "hand", "judgment", "score", "score_kind", "reason1", "reason2", "fail_reason", "model",
             "dt_median", "finger_std_left", "finger_std_right"]
    feat = [c for c in RL.FEATURES + SL.FEATURES + SN.FEATURES if c in df.columns]
    df = df[front + feat + [c for c in df.columns if c not in front + feat]]
    df.to_csv(out, index=False, encoding="utf-8-sig")
    note = score_note(models["sim"])
    counts = df.assign(domain=df.domain.fillna("판별불가")).groupby(["domain", "judgment"]).size()
    info = dict(created=datetime.now().isoformat(timespec="seconds"), command=" ".join(sys.argv),
                inputs=argv, n_files=len(rows), real_model=models["real_path"], sim_model=models["sim_path"],
                counts={f"{k[0]}|{k[1]}": int(v) for k, v in counts.items()},
                seconds_total=total, seconds_per_file_mean=float(df.seconds.mean()),
                score_note=note)
    (out.parent / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{note}")
    print("판정: " + ", ".join(f"{k[0]} {k[1]} {v}" for k, v in counts.items()))
    print(f"시간: 전체 {total:.1f} s, 파일당 평균 {df.seconds.mean() * 1000:.0f} ms (최대 {df.seconds.max() * 1000:.0f} ms)")
    print("저장:", out)
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    sys.exit(main())
