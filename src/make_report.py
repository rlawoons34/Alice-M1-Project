"""실험 결과(run 폴더) → PDF 보고서(report/<실험이름>__<run>.pdf).
사용(저장소 루트에서):
  python src/make_report.py output_v2/<실험이름>/run_<시각>
  python src/make_report.py --latest          # 가장 최근 run 폴더
해석은 run 폴더의 interpretation.md에서 가져온다(먼저 작성)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment.paths import OUTPUT_ROOT, PROJECT_ROOT  # noqa: E402


def latest_run():
    records = {record.parent for root in (OUTPUT_ROOT,)
               for pattern in ("*/run_*/experiment_config.json", "*/run_*/*__run.json")
               for record in root.glob(pattern)}
    latest = max(records, key=lambda path: path.name, default=None)
    if latest is None:
        sys.exit(f"{OUTPUT_ROOT.name} 아래에 완료된 실행이 없습니다.")
    return latest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--latest", action="store_true")
    a = ap.parse_args()
    from reporting.pdf_report import build

    run = latest_run() if (a.latest or not a.run_dir) else Path(a.run_dir)
    if not run.is_absolute():
        run = PROJECT_ROOT / run
    if not (run / "interpretation.md").exists():
        print("[주의] interpretation.md가 없어 해석 부분이 '미작성'으로 나옵니다.")
    print(f"보고서: {build(run)}")


if __name__ == "__main__":
    main()
