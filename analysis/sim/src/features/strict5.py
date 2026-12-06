"""Extract Semin Kim's five frozen features from one original Alice M1 CSV."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
TEAM_SRC = PROJECT / "염승민/alice-action-project/src"
SEMIN_VIZ = PROJECT / "김세민/viz"
sys.path[:0] = [str(TEAM_SRC), str(SEMIN_VIZ)]

from alice_arm_fk import ARM_JOINT_NAMES, HAND_JOINT_NAMES, JointSpec, joint_transform
from phases import estimate_phases
from robot.joints import load_joint_info

FEATURES = (
    "approach_track_err_std",
    "novel_finger_sync_at_grasplift_mean",
    "novel_lift_closure_slope",
    "carry_right_vy_mean",
    "novel_post_release_omega_max",
)
ARM = tuple("l_" + name for name in ARM_JOINT_NAMES)
HAND = tuple("l_" + name for name in HAND_JOINT_NAMES)


def palm_chain(urdf_path):
    joints = load_joint_info(urdf_path)
    chain = []
    link = "torso_link"
    for name in (*ARM, "l_hand"):
        joint = joints[name]
        if joint.parent_link != link:
            raise ValueError(f"Disconnected palm chain at {name}")
        chain.append(JointSpec(joint.origin_xyz, joint.origin_rpy, joint.axis or (1, 0, 0),
                               fixed=joint.joint_type == "fixed"))
        link = joint.child_link
    if link != "left_base_link":
        raise ValueError(f"Unexpected palm link {link}")
    return chain


def extract(csv_path, chain):
    state_arm = ["state." + name for name in ARM]
    action_arm = ["action." + name for name in ARM]
    state_hand = ["state." + name for name in HAND]
    df = pd.read_csv(csv_path, usecols=["timestamp", *state_arm, *action_arm, *state_hand])
    if len(df) < 12 or not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"Short or non-finite trajectory: {csv_path}")
    t = df.timestamp.to_numpy()
    if np.any(np.diff(t) <= 0):
        t = np.arange(len(df)) / 30.0  # Same fallback as the source extractor.
    arm = df[state_arm].to_numpy()
    hand = np.abs(df[state_hand].to_numpy())
    closure = hand.mean(axis=1)

    poses = np.broadcast_to(np.eye(4), (len(df), 4, 4)).copy()
    for i, joint in enumerate(chain):
        if joint.fixed:
            poses = poses @ joint_transform(joint, 0.0)
        else:
            poses = poses @ np.stack([joint_transform(joint, q) for q in arm[:, i]])
    palm = poses[:, :3, 3]
    phase = np.asarray(estimate_phases(palm, closure, t))
    lift = phase == "lift"
    carry = phase == "carry_right"
    approach = phase == "approach"
    if lift.sum() < 3 or not carry.any() or not approach.any():
        raise ValueError(f"Cannot calculate all five features from phases: {csv_path}")

    low, high = closure.min(), closure.max()
    span = high - low
    open_level, closed_level = (low, high) if span < 1e-6 else (low + .25 * span, low + .55 * span)
    opened = (closure <= open_level) & np.maximum.accumulate(closure >= closed_level)
    release = int(np.flatnonzero(opened)[0]) if opened.any() else len(df) - 1

    rotation = poses[:, :3, :3]
    delta = rotation[1:] @ rotation[:-1].transpose(0, 2, 1)
    skew = (delta - delta.transpose(0, 2, 1)) / 2
    dt = np.diff(t)
    omega = np.zeros((len(t), 3))
    np.divide(skew[:, [2, 0, 1], [1, 2, 0]], dt[:, None],
              out=omega[1:], where=dt[:, None] > 1e-9)
    omega[0] = omega[1]
    tracking_error = np.linalg.norm(df[action_arm].to_numpy() - arm, axis=1)
    return {
        FEATURES[0]: float(tracking_error[approach].std()),
        FEATURES[1]: float(hand[(phase == "grasp") | lift, :4].std(axis=1).mean()),
        FEATURES[2]: float(np.polyfit(np.arange(lift.sum()), closure[lift], 1)[0]),
        FEATURES[3]: float(np.gradient(palm[:, 1], t)[carry].mean()),
        FEATURES[4]: float(np.linalg.norm(omega[release:release + 12], axis=1).max()),
    }
