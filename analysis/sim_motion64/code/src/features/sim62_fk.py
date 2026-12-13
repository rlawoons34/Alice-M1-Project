"""ALICE M1 torso_link → {left,right}_base_link. NumPy only, no URDF read at inference."""

import numpy as np


# Values transcribed from urdf_alice_m1/alice_m1_urdf/alice_m1.urdf.
# The fixed mount's rounded RPY values are intentional.
URDF_SHA256 = "b8be8a2d6a554ad5545b483d71a21338c74c7ffbd844aa8d7aaa8d17eaeb7837"
ARM_ORDER = ("sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r")
MIRROR_Q = np.array([1, -1, -1, 1, -1, 1, -1])


def _rot(axis, angle):
    """Right-handed rotation of column vectors. Axis 0, 1, 2 = x, y, z."""
    i, j = (axis + 1) % 3, (axis + 2) % 3
    c, s = np.cos(angle), np.sin(angle)
    r = np.zeros(np.shape(angle) + (3, 3))
    r[..., axis, axis] = 1
    r[..., i, i] = r[..., j, j] = c
    r[..., i, j] = -s
    r[..., j, i] = s
    return r


def fk(q, hand):
    """Return (p[N,3] metres, R[N,3,3]) in the shoulder midpoint frame.

    q[N,7] uses raw radian angles in ARM_ORDER for the selected hand.
    R columns describe the palm base axes. +x approximates the grasp normal
    and +z points towards the finger roots. No left-right mirroring here.
    """
    if hand not in ("left", "right"):
        raise ValueError("hand must be 'left' or 'right'")
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[1] != 7 or not np.isfinite(q).all():
        raise ValueError("q must be a finite (N,7) array in radians")

    side = 1 if hand == "left" else -1
    a, b, c, d, e, f, g = q.T
    upper = _rot(1, a) @ _rot(0, b) @ _rot(2, c)
    fore = upper @ _rot(1, d)
    wrist = fore @ _rot(2, e) @ _rot(1, f) @ _rot(0, g)
    p = (np.array([0.0, side * 0.240, 0.0]) - 0.260 * upper[..., 2]
         - 0.255 * fore[..., 2] - 0.077 * wrist[..., 2])
    mount = _rot(2, side * 1.5708) @ _rot(1, 3.1416)
    return p, wrist @ mount
