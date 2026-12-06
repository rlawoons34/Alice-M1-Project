"""실험 실행 진입점.
사용(저장소 루트에서):  python src/run_experiment.py experiments/<실험이름>.json [--no-figures]
결과: output_v2/<실험이름>/run_<실행시각>/  (comparison.md부터 읽는다)"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment.settings import load_experiment  # noqa: E402
from training.runner import run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="실험 설정 JSON 하나를 끝까지 실행한다.")
    ap.add_argument("config", help="experiments/ 아래 실험 설정 JSON 경로")
    ap.add_argument("--no-figures", action="store_true", help="그림 생성 생략")
    a = ap.parse_args()
    cfg, path = load_experiment(a.config)
    print(f"실험: {cfg['experiment_name']}")
    run(cfg, path, make_figures=not a.no_figures)


if __name__ == "__main__":
    main()
