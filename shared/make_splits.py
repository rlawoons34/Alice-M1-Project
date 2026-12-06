"""Freeze or verify the mixed91_v1 episode-level comparison splits."""

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import sklearn
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
VERSION = "mixed91_v1"
DEST = ROOT / "shared" / "splits" / VERSION
SOURCES = {
    "real": ("26_2_machinelearning_1st_data_real2sim_fmt", "data/splits", ""),
    "sim": ("26_2_machinelearning_2nd_data_sim", "analysis/sim/data/splits/sim_hand_holdout42", "sim_"),
}
EXPECTED = {
    ("real", "dev"): {0: 17, 1: 23}, ("real", "holdout"): {0: 4, 1: 4},
    ("sim", "dev"): {0: 21, 1: 13}, ("sim", "holdout"): {0: 5, 1: 4},
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def episodes():
    records = {}
    provenance = {}
    for source, (directory, split_dir, prefix) in SOURCES.items():
        raw = ROOT / "dataset" / directory
        catalog = set()
        for part, legacy in [("dev", "development"), ("holdout", "test")]:
            manifest = ROOT / split_dir / f"{prefix}{legacy}.csv"
            provenance[f"{source}_{part}"] = manifest.relative_to(ROOT).as_posix()
            counts = Counter()
            with manifest.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    legacy_path = Path(row["path"])
                    name, folder = legacy_path.name, legacy_path.parent.name
                    label = int(row["label"])
                    if {"fail": 0, "success": 1}.get(folder) != label or (source, name) in records:
                        raise ValueError(f"Invalid label or duplicate episode in {manifest}: {name}")
                    path = raw / folder / name
                    digest = sha256(path)
                    if source == "sim" and digest != row["sha256"]:
                        raise ValueError(f"Legacy Sim digest mismatch: {path}")
                    catalog.add(path)
                    records[source, name] = dict(source=source, file_name=name, label=label,
                        split_role=part, csv_sha256=digest)
                    counts[label] += 1
            if counts != EXPECTED[source, part]:
                raise ValueError(f"Unexpected counts in {manifest}: {counts}")
        if catalog != set(raw.rglob("*.csv")):
            raise ValueError(f"Legacy manifests do not cover all CSVs in {raw}")
    return [records[key] for key in sorted(records)], provenance


def folds(records, count, seed):
    strata = [(row["source"] + str(row["label"])) for row in records]
    cv = StratifiedKFold(count, shuffle=True, random_state=seed)
    for fold, (train, valid) in enumerate(cv.split(records, strata)):
        yield fold, [records[i] for i in train], [records[i] for i in valid]


def members(rows, **assignment):
    return [dict(**assignment, source=r["source"], file_name=r["file_name"]) for r in rows]


def generate_tables(directory):
    all_rows, sources = episodes()
    dev = [row for row in all_rows if row["split_role"] == "dev"]
    write_csv(directory / "episodes.csv", list(all_rows[0]), all_rows)
    outer, inner = [], []
    for repeat in range(20):
        for fold, train, valid in folds(dev, 5, 42 + repeat):
            outer.extend(members(valid, repeat=repeat, fold=fold))
            for inner_fold, _, inner_valid in folds(train, 3, 1000 * repeat + fold):
                inner.extend(members(inner_valid, repeat=repeat, outer_fold=fold, inner_fold=inner_fold))
    for name, rows in [("outer_folds", outer), ("inner_folds", inner)]:
        write_csv(directory / f"{name}.csv", list(rows[0]), rows)
    return dict(split_version=VERSION, label_version="v1", labels_modified=False,
        unit="episode", key=["source", "file_name"],
        labels={"success": 1, "fail": 0}, inherited_manifests=sources,
        counts=dict(dev=len(dev), holdout=len(all_rows)-len(dev)),
        outer_folds=5, repeats=20, inner_folds=3, indexing="zero-based",
        stratify=["source", "label"], sort_by=["source", "file_name"],
        base_seed=42, outer_seed="42 + repeat", inner_seed="1000 * repeat + outer_fold",
        sklearn_version=sklearn.__version__,
        sha256={p.name: sha256(p) for p in sorted(directory.glob("*.csv"))})


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def provenance():
    head = git("rev-parse", "HEAD").decode().strip()
    name = "shared/make_splits.py"
    code_hash = sha256(ROOT / name)
    tracked = git("ls-tree", "--name-only", head, "--", name).strip()
    identical = bool(tracked) and hashlib.sha256(git("show", f"{head}:{name}")).hexdigest() == code_hash
    return dict(generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                base_commit=head, generator_commit=head if identical else None, generator_sha256=code_hash)


def split_hash(tables):
    # Stable across checkout location, generation time and later Git approval.
    fields = {k: tables[k] for k in ("split_version", "label_version", "sha256")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_metadata(path, metadata):
    path.write_bytes((json.dumps(metadata, indent=2) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="regenerate in a temporary directory and verify")
    modes.add_argument("--record-generator-commit", action="store_true",
                       help="after approval, record the committed generator after replaying all tables")
    args = parser.parse_args()
    verify = args.check or args.record_generator_commit
    if not verify:
        DEST.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=None if args.check else DEST.parent) as temp:
        stage = Path(temp) / VERSION
        stage.mkdir()
        tables = generate_tables(stage)
        tables["split_sha256"] = split_hash(tables)
        if verify:
            frozen = json.loads((DEST / "metadata.json").read_text(encoding="utf-8"))
            for k, v in tables.items():
                if frozen.get(k) != v:
                    raise ValueError(f"Regeneration disagrees with metadata: {k}")
            for name, expected in tables["sha256"].items():
                if sha256(DEST / name) != expected:
                    raise ValueError(f"Frozen table disagrees with regeneration: {name}")
            if frozen["generator_sha256"] != sha256(Path(__file__)):
                raise ValueError("Generator hash changed since publication")
            if args.record_generator_commit:
                commit = provenance()["generator_commit"]
                if not commit:
                    parser.error("HEAD does not contain these exact generator bytes")
                if frozen["generator_commit"] is None:
                    frozen["generator_commit"] = commit
                    staged_meta = stage / "metadata.json"
                    write_metadata(staged_meta, frozen)
                    staged_meta.replace(DEST / "metadata.json")
        else:
            if DEST.exists():
                parser.error(f"Frozen split already exists: {DEST}. Use --check.")
            write_metadata(stage / "metadata.json", {**tables, **provenance()})
            stage.rename(DEST)
    print(f"{VERSION}  split SHA-256 {tables['split_sha256']}")


if __name__ == "__main__":
    main()
