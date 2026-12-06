"""Rebuild both batches from repository CSVs and compare to the frozen runs."""
from threadpoolctl import threadpool_limits

from src.comparison.sim_hand_report import build
from src.comparison.sim_reproduction import compare
from src.experiment.sim_common import ROOT, digest, save_json
from src.experiment.sim_hand_protocol import inputs
from src.features.sim_right_time5 import CONFIG
from src.training import sim_hand_nested
from src.training.sim_right_time5_cv import run
from src.visualization.sim_feature_pairs import run as draw_raw_pairs


def main():
    configs = [sim_hand_nested.read(p) for p in sim_hand_nested.config_paths()]
    if inputs() != configs:
        raise ValueError("The generated search protocol differs from the committed experiment inputs")
    with threadpool_limits(1):
        strict = run(CONFIG)
        chart = draw_raw_pairs(strict)
        manifest = next(strict.glob("*__run.json"))
        record = sim_hand_nested.read(manifest)
        record["raw_feature_scatter"] = chart.relative_to(strict).as_posix()
        for path in chart.iterdir():
            if path.is_file():
                record["files"][path.relative_to(strict).as_posix()] = digest(path)
        save_json(manifest, record)
        hand = sim_hand_nested.develop(strict / "episode_features.csv")
        sim_hand_nested.test(hand)
        build(hand)
    evidence = compare(strict, hand)
    output = hand.parent / ("sim_reproduction_" + hand.name + ".json")
    save_json(output, evidence)
    print("Independent reproduction passed:", output.relative_to(ROOT))


if __name__ == "__main__":
    main()
