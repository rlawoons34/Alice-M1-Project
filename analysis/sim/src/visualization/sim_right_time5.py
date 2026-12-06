"""Draw the ten frozen Sim feature pairs using only saved outer-fold predictions."""
import pandas as pd

from src.features.sim_right_time5 import FEATURES, SPEC
from src.training.relative_height_cv import save_json
from visualization.pairwise import save_pairwise_reports


def scatter(folder, model, stamp):
    raw = pd.read_csv(folder / "oof_predictions.csv")
    points = raw.loc[raw.status == "판정"].copy().reset_index(drop=True)
    points["point_id"] = points.episode_index.map(lambda x: f"E{x:02d}")
    points["misclassified"] = points.label != points.prediction
    display = {f: f"{s['axis']} ({s['unit']})" for f, s in SPEC["feature_definitions"].items()}
    dest = folder / "scatter" / stamp
    dest.mkdir(parents=True)
    title = (f"Sim | {model} | outer OOF | scored {len(points)} of {len(raw)} episodes\n"
             "Black rings on error plots mark OOF errors from the full five-feature model.")
    info = save_pairwise_reports(points.rename(columns=display), list(display.values()), dest, title, {},
                                 annotate="none")
    index = pd.read_csv(dest / "pair_index.csv")
    reverse = {v: k for k, v in display.items()}
    for key in ("x_feature", "y_feature"):
        index[key] = index[key].map(reverse)
    index.to_csv(dest / "pair_index.csv", index=False)
    points.to_csv(dest / "scatter_points.csv", index=False)
    save_json(dest / "source.json", dict(input_csv="../../oof_predictions.csv", split="Sim outer OOF",
              model=model, selected_features=FEATURES, axis_labels=display, point_count=len(points),
              oof_error_count=int(points.misclassified.sum()), abstained=int(len(raw) - len(points)),
              black_rings="Misclassification by the full five-feature OOF model", **info))
    return dest
