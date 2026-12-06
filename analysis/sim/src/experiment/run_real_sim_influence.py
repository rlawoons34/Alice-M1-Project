"""Reproduce the three active-hand influence measures in each domain and matched figures."""

import argparse
import hashlib
from importlib.metadata import version
import platform
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from src.comparison.real_sim_inputs import (
    CONFIG,
    REPO,
    ROOT,
    extract_domain,
    feature_label,
    read,
    verify,
    write,
)
from src.comparison.real_sim_report import report
from src.comparison.sim_fixed_evidence import TEST_FEATURES, fixed_evidence, evidence_text
from src.experiment.sim_common import digest, now, save_json, stamp
from src.features import sim_hand_bank as bank
from src.features.sim_right_time5 import ARM, URDF
from src.training.real_sim_influence import model_domain
from src.visualization.real_sim_influence import overview_ids, plot, setup_font


def feature_dictionary(cfg):
    catalog = bank.catalog()
    rows = []
    for k in cfg["source_feature_ids"]:
        d = catalog[k]
        designation = feature_label(k, d)
        src = {}
        for dom in ("real", "sim"):
            names = cfg[dom]["hand"]
            arm = ARM if dom == "sim" else [j.replace("r_", "l_", 1) for j in ARM]
            channels = arm
            if d["group"] == "fingers":
                idx = next(
                    i for i in reversed(range(len(bank.HAND))) if k.startswith(bank.HAND[i] + "_")
                )
                channels = [names[idx]]
            elif "four_finger" in k or "finger_spread" in k:
                channels = names[:4]
            elif "closure_slope" in k or "thumb_gap" in k:
                channels = names
            elif "wrist_speed" in k:
                channels = arm[-3:]
            prefix = "state." if dom == "real" else "observation.state."
            cols = [prefix + j for j in channels]
            if "pre_track" in k or k == cfg["source_feature_ids"][0]:
                cols += ["action." + j for j in channels]
            src[dom + "_signal"] = ", ".join(cols)
        rows.append(
            dict(
                feature_id=k,
                name_ko=designation,
                group=d["group"],
                unit=d["unit"],
                formula=d["formula"],
                window=d["window"],
                **src,
                event_inputs="실측 작업손 6채널 (개방), 작업팔 FK + 손 닫힘 (단계)",
                thumb_pair_assumed="†" in designation,
            )
        )
    return pd.DataFrame(rows)


def check_tables(out, cfg, wide, scores):
    for dom in ("Real", "Sim"):
        folder = out / dom
        oof = pd.read_csv(folder / "oof_predictions.csv").set_index(
            "episode_id", verify_integrity=True
        )
        features = pd.read_csv(folder / "features.csv", float_precision="round_trip").set_index(
            "episode_id", verify_integrity=True
        )
        pd.testing.assert_index_equal(oof.index, features.index)
        np.testing.assert_array_equal(oof.label, features.label)
        np.testing.assert_array_equal(oof.prediction, oof.success_probability >= cfg["threshold"])
        np.testing.assert_allclose(
            balanced_accuracy_score(oof.label, oof.prediction), scores[dom]["balanced_accuracy"]
        )
        models = read(folder / "models.json")
        for fold, rec in models["outer"].items():
            verify(
                set(oof.index[oof.fold == int(fold)]) == set(rec["valid"]), "Wrong OOF membership"
            )
            for inner in rec["selection"]["inner"]:
                verify(
                    set(inner["train"]).isdisjoint(inner["valid"])
                    and set(inner["train"] + inner["valid"]) == set(rec["train"]),
                    "Inner leakage",
                )
        tr = features.drop(columns="label")
        labels = features.label
        s = tr.loc[labels == 1]
        f = tr.loc[labels == 0]
        pooled = (
            ((s.count() - 1) * s.var() + (f.count() - 1) * f.var()) / (s.count() + f.count() - 2)
        ) ** 0.5
        np.testing.assert_allclose(
            (s.mean() - f.mean()) / pooled.replace(0, np.nan), wide[dom + "_d"], equal_nan=True
        )
        final = models["final"]["model"]
        np.testing.assert_allclose(
            pd.Series(final["beta"], index=final["kept"]).reindex(wide.index),
            wide[dom + "_beta"],
            equal_nan=True,
        )
        checksum = pd.DataFrame([v["pooled_BA_drop_pp"] for v in models["outer"].values()]).sum()
        np.testing.assert_allclose(checksum[wide.index], wide[dom + "_pfi_pp"])
    return dict(
        features=65,
        development_only=True,
        outer_validated=True,
        inner_validated=True,
        original_raw_sha256_checked=True,
        real_left_pose_verified_each_frame=True,
        sim_65_features_match_archived_bank=True,
        d_beta_oof_pfi_verified=True,
    )


def source_digest(path):
    # Source files are text. Git checkouts can materialize different line endings.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_manifest(out):
    cfg = read(out / "batch_config.json")
    manifest = read(out / (cfg["experiment_name"] + "__run.json"))
    verify(manifest["status"] == "completed", "Run incomplete")
    for name, h in manifest["files"].items():
        verify(digest(out / name) == h, f"Changed artifact {name}")
    for name, h in manifest["sources"].items():
        verify(source_digest(REPO / name) == h, f"Changed source {name}")
    for dom in ("Real", "Sim"):
        for row in pd.read_csv(out / dom / "episodes.csv").itertuples():
            verify(digest(REPO / row.path) == row.sha256, f"Changed raw input {row.episode_id}")
    wide = pd.read_csv(
        out / "feature_comparison.csv", index_col="feature_id", float_precision="round_trip"
    )
    check_tables(out, cfg, wide, manifest["scores"])
    print("Verified", out, flush=True)


def run():
    cfg = read(CONFIG)
    out = ROOT / cfg["output_root"] / stamp()
    out.mkdir(parents=True)
    log = out / (cfg["experiment_name"] + "__run.json")
    source = [
        Path(__file__),
        CONFIG,
        URDF,
        bank.__file__,
        ROOT / "src/features/sim_right_time5.py",
        ROOT / "src/features/strict5.py",
        ROOT / "src/features/real_phases.py",
        ROOT / "src/robot/alice_arm_fk.py",
        ROOT / "src/robot/joints.py",
        ROOT / "src/experiment/sim_common.py",
        ROOT / "requirements-sim.txt",
        ROOT / "src/comparison/real_sim_inputs.py",
        ROOT / "src/comparison/real_sim_report.py",
        ROOT / "src/training/real_sim_influence.py",
        ROOT / "src/visualization/real_sim_influence.py",
        ROOT / "runs/20261204_181235_344010/sim_development_features.csv",
        REPO / "scripts/convert_real_to_sim_format.py",
    ]
    source += list((ROOT / "experiments").glob("exp04__*.json"))
    source.extend([ROOT / "src/comparison/sim_fixed_evidence.py", TEST_FEATURES])
    for dom in ("real", "sim"):
        source.extend(p for p in (ROOT / cfg[dom]["split"]).rglob("*") if p.is_file())
    rec = dict(
        run_id=out.name,
        started=now().isoformat(),
        status="running",
        command="cd analysis/sim && python -E -s -B -X utf8 -m src.experiment.run_real_sim_influence",
        source_hash_method="SHA-256 after CRLF to LF normalization; artifacts and raw inputs use exact bytes",
        sources={
            p.resolve().relative_to(REPO).as_posix(): source_digest(p) for p in map(Path, source)
        },
        versions={
            "python": platform.python_version(),
            **{
                k: version(k)
                for k in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "threadpoolctl")
            },
        },
        completed=[],
    )
    save_json(log, rec)
    try:
        rec["font"] = setup_font()
        shutil.copyfile(CONFIG, out / CONFIG.name)
        save_json(out / "batch_config.json", cfg)
        dictionary = feature_dictionary(cfg)
        write(dictionary, out / "feature_dictionary.csv")
        wide = dictionary.set_index("feature_id")[["name_ko", "group", "unit"]].copy()
        scores, diagnostics = {}, {}
        with threadpool_limits(limits=1):
            for domain in ("Real", "Sim"):
                folder = out / domain
                folder.mkdir()
                x, y, folds = extract_domain(domain, cfg, folder)
                table, scores[domain] = model_domain(x, y, folds, cfg, folder)
                write(table, folder / "influence.csv")
                wide = wide.join(
                    table.set_index("feature_id")[["d", "beta", "pfi_pp"]].add_prefix(domain + "_")
                )
                diagnostics[domain] = pd.read_csv(folder / "episodes.csv")
                rec["completed"].append(domain)
                save_json(log, rec)
        write(wide.reset_index(), out / "feature_comparison.csv")
        write(
            pd.DataFrame(
                [
                    dict(domain=k, **{m: v for m, v in s.items() if np.isscalar(v)})
                    for k, s in scores.items()
                ]
            ),
            out / "summary.csv",
        )
        for dom in scores:
            plot(
                wide,
                [dom],
                out / (dom.lower() + "_features.png"),
                dom + " 작업 손의 65개 특징",
                "기본 5개 · 손가락 48개 · 개방 전후 12개     /     실제 성공 = 1, 실패 = 0",
            )
        plot(
            wide,
            list(scores),
            out / "real_sim_all_features.png",
            "Real과 Sim의 작업 손 특징 비교",
            "65개 특징 전체     /     한 행에서 동일한 특징의 Real과 Sim 값을 비교",
        )
        plot(
            wide,
            list(scores),
            out / "real_sim_overview.png",
            "Real과 Sim에서 검증 성능을 움직인 특징",
            "환경별 순열 중요도 상위 4개의 합집합     /     전체 65개 그림과 동일한 눈금",
            overview_ids(wide),
        )
        test, shifts = fixed_evidence(out, cfg, wide["name_ko"])
        report(out, wide, scores, diagnostics, cfg, evidence_text(test, shifts, wide["name_ko"]))
        rec.update(
            scores=scores,
            checks=check_tables(out, cfg, wide, scores),
            status="completed",
            finished=now().isoformat(),
            overview_features=overview_ids(wide),
            report="real_sim_report.md",
        )
        rec["files"] = {
            p.relative_to(out).as_posix(): digest(p)
            for p in sorted(out.rglob("*"))
            if p.is_file() and p != log
        }
        save_json(log, rec)
        check_manifest(out)
    except Exception as exc:
        rec.update(status="failed", error=repr(exc))
        save_json(log, rec)
        raise
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        check_manifest(args.verify.resolve())
    else:
        run()
