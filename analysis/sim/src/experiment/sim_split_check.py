"""Verify generated partitions against the committed manifests across OS line endings."""
import csv
import json


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix == ".json":
            return json.load(stream)
        return list(csv.reader(stream))


def verify_split(staged, frozen):
    def names(root):
        return {p.relative_to(root) for p in root.rglob("*") if p.is_file()}

    files = names(frozen)
    if files != names(staged):
        raise ValueError(f"Split file inventory differs: {frozen}")
    for name in sorted(files):
        if records(staged / name) != records(frozen / name):
            raise ValueError(f"Split membership, labels, hashes or metadata differ: {frozen / name}")
