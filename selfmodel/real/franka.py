"""Published Franka (Panda / FR3) kinematics, used only to score what was identified from video.

Modified (Craig) DH from Franka's documentation: a, d, alpha per joint, flange 0.107 m past joint 7.
"""

from __future__ import annotations

import numpy as np

A = [0, 0, 0, 0.0825, -0.0825, 0, 0.088]
D = [0.333, 0, 0.316, 0, 0.384, 0, 0]
ALPHA = [0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2]
FLANGE = 0.107


def _mdh(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])


def joint_frames(q):
    """Base-frame pose of each joint's frame (its z axis is the joint axis) and of the flange."""
    T = np.eye(4)
    out = []
    for i in range(7):
        T = T @ _mdh(A[i], D[i], ALPHA[i], q[i])
        out.append(T.copy())
    flange = T @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, FLANGE], [0, 0, 0, 1]])
    return out, flange


def screws(q, R_cw=np.eye(3), t_cw=np.zeros(3)):
    """Joint axes (unit w) and a point on each, at configuration q, in a camera frame (X_c = R X + t)."""
    frames, _ = joint_frames(q)
    w = np.array([R_cw @ T[:3, 2] for T in frames])
    p = np.array([R_cw @ T[:3, 3] + t_cw for T in frames])
    return w, p
