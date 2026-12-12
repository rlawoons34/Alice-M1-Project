"""sim 분기 예측: CSV 파일 또는 폴더(하위 폴더 포함) → 에피소드마다 환경·손·품질 점수·판정·이유.
real로 판별된 파일은 판정하지 않고 'sim 분기 대상 아님'으로 남긴다(real 분기는 별도 구현).
실행(저장소 루트에서): py -3.13 src/pipeline/predict_sim.py <CSV 또는 폴더> [...] [--out 결과.csv] [--artifact 경로]
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pipeline import sim_novelty as S                                    # noqa: E402

DEFAULT_ARTIFACT = ROOT / "artifacts" / "sim_novelty_release5.joblib"


def collect(args):
    files = []
    for a in args:
        p = Path(a)
        files += sorted(p.rglob("*.csv")) if p.is_dir() else [p]
    return files


def main():
    argv = sys.argv[1:]
    out = artifact = None
    for flag in ("--out", "--artifact"):
        if flag in argv:
            i = argv.index(flag)
            val = argv[i + 1]
            del argv[i:i + 2]
            out, artifact = (val, artifact) if flag == "--out" else (out, val)
    if not argv:
        raise SystemExit(__doc__)
    art = joblib.load(artifact or DEFAULT_ARTIFACT)
    rows = []
    for f in collect(argv):
        r = S.predict_file(f, art)
        r["path"] = str(f)
        rows.append(r)
        score = f"{r['score']:5.1f}" if r["score"] == r["score"] else "  -  "
        why = " / ".join(r["reasons"]) if r["reasons"] else r["reason"]
        print(f"{f.name:28s} {str(r['domain']):5s} {str(r['hand']):5s} 점수 {score}  {r['judgment']:5s} | {why}")
    if out:
        df = pd.DataFrame(rows)
        df["reasons"] = df["reasons"].map(lambda x: " / ".join(x) if isinstance(x, list) else x)
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print("저장:", out)


if __name__ == "__main__":
    main()
