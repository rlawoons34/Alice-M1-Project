"""Pair the active left Real arm with the active right Sim arm, using the exp05 bank."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from src.experiment.sim_common import ROOT, digest
from src.features import sim_hand_bank as bank
from src.features import sim_right_time5 as time5
from src.features.strict5 import palm_chain
from src.robot.joints import load_joint_info

CONFIG = ROOT / "experiments/exp09__65feat_real-sim-active-hand__logreg-l2__nested-cv5.json"
REPO = ROOT.parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def write(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")


def real_geometry():
    """Verify the exact URDF equivalence used by the frozen Sim bank.

    Only the base translation and terminal fixed-link orientation differ. The 65
    features use position differences/derivatives and relative rotations. Neither
    the constant displacement nor a constant right factor on R changes them.
    """
    joints = load_joint_info(time5.URDF)
    left = [joints[j.replace("r_", "l_", 1)] for j in [*time5.ARM, "r_hand"]]
    right = time5.right_chain()
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        verify(a.joint_type == b.joint_type and a.axis == b.axis, "Left/right joint axis changed")
        if i:
            np.testing.assert_array_equal(a.origin_xyz, b.origin_xyz)
        if i < len(left) - 1:
            np.testing.assert_array_equal(a.origin_rpy, b.origin_rpy)
    # Independently check the left chain, including its actual fixed palm transform.
    return palm_chain(time5.URDF)


def left_pose(arm, chain):
    position = np.zeros((len(arm), 3))
    rotation = np.broadcast_to(np.eye(3), (len(arm), 3, 3)).copy()
    for i, joint in enumerate(chain):
        position += rotation @ np.asarray(joint.xyz)
        rotation = rotation @ Rotation.from_euler("xyz", joint.rpy).as_matrix()
        if not joint.fixed:
            rotation = rotation @ Rotation.from_rotvec(arm[:, i, None] * joint.axis).as_matrix()
    return position, rotation


def partitions(domain, setup):
    sp = ROOT / setup["split"]
    sim = domain == "Sim"

    def part(path):
        return pd.read_csv(sp / path, index_col="episode_id").rename_axis("episode_id")

    pre = "sim_" if sim else ""
    dev, test = [part(pre + n + ".csv") for n in ("development", "test")]
    verify(
        dev.index.is_unique and test.index.is_unique and set(dev.index).isdisjoint(test.index),
        "Overlapping split",
    )
    if sim:
        expected = dev.sha256.to_dict()
    else:
        expected = {
            v["episode_id"]: v["sha256"] for v in read(sp / "metadata.json")["source_files"]
        }
    n, n0, nt = (34, 21, 9) if sim else (40, 17, 8)
    verify(
        len(test) == nt
        and len(dev) == n
        and dev.label.value_counts().to_dict() == {0: n0, 1: n - n0},
        "Wrong cohort",
    )
    folds, union = [], []
    for i in range(1, 6):
        train, valid = [part(f"fold_{i}/{pre}{s}.csv") for s in ("train", "valid")]
        for frame in (train, valid):
            pd.testing.assert_frame_equal(frame, dev.loc[frame.index])
        tr, va = train.index.tolist(), valid.index.tolist()
        verify(set(tr).isdisjoint(va) and set(tr + va) == set(dev.index), "Invalid outer fold")
        folds.append((tr, va))
        union.extend(va)
    verify(sorted(union) == sorted(dev.index), "Repeated or missing validation episode")
    return dev, folds, expected


def feature_label(k, definition):
    short = {
        time5.FEATURES[0]: "접근 · 팔 추종오차 변동",
        time5.FEATURES[1]: "잡기·들기 · 네 손가락 굽힘 차이",
        time5.FEATURES[2]: "들기 · 평균 닫힘 기울기",
        time5.FEATURES[3]: "운반 · 손바닥 Y속도",
        time5.FEATURES[4]: "개방 후 · 손바닥 최대 각속력",
    }
    if k in short:
        return short[k]
    fingers = ["검지", "중지", "약지", "소지", "엄지†", "엄지 보조†"]
    for joint, ko in reversed(list(zip(time5.HAND, fingers))):
        if k.startswith(joint + "_"):
            return definition["definition_ko"].replace(joint + " ", ko + " · ")
    return (
        definition["definition_ko"]
        .replace("병진속도 norm", "병진속력")
        .replace("병진속도 x", "X속도")
        .replace("병진속도 y", "Y속도")
        .replace("병진속도 z", "Z속도")
    )


def extract_domain(domain, cfg, folder):
    setup = cfg[domain.lower()]
    sim = domain == "Sim"
    dev, folds, expected = partitions(domain, setup)
    arm = time5.ARM if sim else [s.replace("r_", "l_", 1) for s in time5.ARM]
    hand = setup["hand"]
    prefix = "observation.state." if sim else "state."
    blocks = [
        [p + s for s in names]
        for p, names in [(prefix, arm), ("action.", arm), (prefix, hand), ("action.", hand)]
    ]
    ids = cfg["source_feature_ids"]
    definitions = bank.catalog()
    verify(
        ids
        == [k for k, d in definitions.items() if d["group"] in ("strict5", "fingers", "release")]
        and len(set(ids)) == 65,
        "Feature bank changed",
    )
    left = None if sim else real_geometry()
    data, diagnostics = [], []
    for eid, row in dev.iterrows():
        rel = row.path.removeprefix("data/raw/")
        path = REPO / setup["root"] / rel
        verify(
            digest(path) == expected[eid]
            and row.label == {"success": 1, "fail": 0}[path.parent.name],
            f"Raw source changed: {eid}",
        )
        frame = pd.read_csv(
            path, usecols=["timestamp", *sum(blocks, [])], float_precision="round_trip"
        )
        t = frame.timestamp.to_numpy()
        verify(
            len(t) >= 4 and np.isfinite(frame).all().all() and (np.diff(t) > 0).all(),
            f"Invalid timestamps or measurements: {eid}",
        )
        q, cmd, h, hcmd = [frame[b].to_numpy() for b in blocks]
        v, _, diag = bank.compute(t, q, cmd, h, hcmd)
        if not sim:
            pos, rot = left_pose(q, left)
            ref_pos, ref_rot = time5.palm_pose(q)
            # Compare every frame, including the signed +Y torso direction.
            np.testing.assert_allclose(
                pos - ref_pos, np.broadcast_to([0, 0.48, 0], pos.shape), atol=1e-12
            )
            relative = ref_rot.transpose(0, 2, 1) @ rot
            np.testing.assert_allclose(
                relative, np.broadcast_to(relative[0], relative.shape), atol=1e-12
            )
            left_vals, left_diag = time5.measure(t, q, cmd, h, pos, rot)
            np.testing.assert_allclose(
                list(left_vals.values()), [v[k] for k in time5.FEATURES], atol=1e-11, equal_nan=True
            )
            verify(diag["release_index"] == left_diag["release_index"], "Left release mismatch")
        data.append([v[k] for k in ids])
        diagnostics.append(
            dict(
                episode_id=eid,
                path=path.relative_to(REPO).as_posix(),
                sha256=expected[eid],
                frames=len(t),
                median_dt=float(np.median(np.diff(t))),
                release_s=diag["release_s"],
                phase_issue=diag["phase_issue"],
                missing_ids=" ".join(k for k in ids if pd.isna(v[k])),
            )
        )
    x = pd.DataFrame(data, index=dev.index, columns=ids)
    if sim:
        ref = ROOT / "runs/20261204_181235_344010/sim_development_features.csv"
        archived = pd.read_csv(ref, index_col="episode_id", float_precision="round_trip")
        np.testing.assert_allclose(
            archived.loc[x.index, ids], x, rtol=1e-10, atol=1e-10, equal_nan=True
        )
    write(pd.DataFrame(diagnostics), folder / "episodes.csv")
    write(dev[["label"]].join(x).reset_index(), folder / "features.csv")
    return x, dev.label, folds
