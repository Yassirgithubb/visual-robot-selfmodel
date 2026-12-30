"""Product-of-Exponentials (PoE) kinematics in the camera frame, written in torch.

Every joint is a screw: a revolute joint is a unit axis w through a point p; a
prismatic joint is a unit direction w. At command u the joint moves by
theta = gain * u. A point X on a link whose chain (root to leaf) is [k1..km] moves to

    X' = T_k1(theta_k1) o ... o T_km(theta_km) (X)

All geometry lives in the camera frame, so camera extrinsics are not needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def skew(w: torch.Tensor) -> torch.Tensor:
    z = torch.zeros((), dtype=w.dtype)
    return torch.stack([
        torch.stack([z, -w[2], w[1]]),
        torch.stack([w[2], z, -w[0]]),
        torch.stack([-w[1], w[0], z]),
    ])


def joint_transform(kind: str, w: torch.Tensor, p: torch.Tensor, theta: torch.Tensor):
    """Return (R [T,3,3], t [T,3]) so that X' = R X + t, for joint angles/displacements theta [T]."""
    T = theta.shape[0]
    eye = torch.eye(3, dtype=w.dtype).expand(T, 3, 3)
    if kind == "slide":
        return eye, theta[:, None] * w[None, :]
    K = skew(w)
    s = torch.sin(theta)[:, None, None]
    c = torch.cos(theta)[:, None, None]
    R = eye + s * K + (1 - c) * (K @ K)
    t = p[None, :] - torch.einsum("tij,j->ti", R, p)
    return R, t


def link_transforms(types, w, p, g, chains, u):
    """Composite transform per link. u [T, n] commands. Returns list of (R, t) per link."""
    T = u.shape[0]
    per_joint = {}
    out = []
    for chain in chains:
        R = torch.eye(3, dtype=w.dtype).expand(T, 3, 3)
        t = torch.zeros((T, 3), dtype=w.dtype)
        for k in chain:
            if k not in per_joint:
                per_joint[k] = joint_transform(types[k], w[k], p[k], g[k] * u[:, k])
            Rk, tk = per_joint[k]
            t = torch.einsum("tij,tj->ti", R, tk) + t
            R = R @ Rk
        out.append((R, t))
    return out


def move_points(types, w, p, g, chains, point_link, X0, u):
    """Positions [T, P, 3] of home points X0 [P, 3] under commands u [T, n]."""
    # Built with cat + gather (no in-place writes) so torch.func.jacfwd can differentiate it.
    parts, order = [], []
    for li, (R, t) in enumerate(link_transforms(types, w, p, g, chains, u)):
        idx = np.flatnonzero(point_link == li)
        if len(idx) == 0:
            continue
        parts.append(torch.einsum("tij,pj->tpi", R, X0[idx]) + t[:, None, :])
        order.append(idx)
    order = np.concatenate(order)
    inv = torch.as_tensor(np.argsort(order))
    return torch.cat(parts, dim=1)[:, inv]


def project(X: torch.Tensor, f: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return f * X[..., :2] / X[..., 2:3] + c


@dataclass
class KinematicModel:
    """An identified robot, all in the camera frame (up to one global scale)."""

    types: list  # per channel: "hinge" or "slide"
    w: np.ndarray  # [n, 3] unit axes
    p: np.ndarray  # [n, 3] point on each revolute axis
    g: np.ndarray  # [n] command gain (rad or length per command unit)
    f: float  # focal length in pixels
    c: np.ndarray  # principal point
    X0: np.ndarray  # [P, 3] home positions of tracked points (NaN for static base points)
    point_link: np.ndarray
    chains: list
    channel_parent: np.ndarray
    rig: list | None = None  # several cameras: per camera K, R, t relative to camera 0 (None = one camera)
    metric: bool = False  # True when a calibrated stereo rig fixed the scale (units are metres)
    well_seen: np.ndarray | None = None  # [P] points good enough to stand for the arm's tip (None = all)

    def predict_points(self, u: np.ndarray) -> np.ndarray:
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=float))
        X = move_points(self.types, t(self.w), t(self.p), t(self.g), self.chains, np.maximum(self.point_link, 0),
                        t(np.nan_to_num(self.X0)), t(np.atleast_2d(u)))
        return X.numpy()

    def predict_pixels(self, u: np.ndarray, cam: int = 0) -> np.ndarray:
        X = self.predict_points(u)
        if cam == 0:
            return self.f * X[..., :2] / X[..., 2:3] + self.c
        c = self.rig[cam]
        Xc = X @ c["R"].T + c["t"]
        return c["K"][0, 0] * Xc[..., :2] / Xc[..., 2:3] + c["K"][:2, 2]

    def scaled(self, s: float) -> "KinematicModel":
        g = self.g.copy()
        for k, ty in enumerate(self.types):
            if ty == "slide":
                g[k] *= s
        rig = None if self.rig is None else [dict(c, t=c["t"] * s) for c in self.rig]
        return KinematicModel(self.types, self.w.copy(), self.p * s, g, self.f, self.c.copy(), self.X0 * s,
                              self.point_link, self.chains, self.channel_parent, rig, self.metric and s == 1)
