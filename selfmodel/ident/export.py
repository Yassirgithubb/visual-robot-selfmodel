"""Export an identified model as Denavit-Hartenberg parameters and a URDF.

Internally the model is a set of screw axes in the camera frame. Export picks a base
frame on the root joint axis, then:
- DH: standard (distal) DH along the longest chain, built from the common normals
  between consecutive joint axes, plus a tool frame at the farthest tracked point.
- URDF: one link per joint, link frames parallel to the base frame, joint origins
  at points on each axis, joint axes as identified. Joint value 0 = command 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kinematics import KinematicModel

EPS = 1e-6


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > EPS else v * 0


def closest_points(p1, d1, p2, d2):
    """Closest points between lines p1 + s d1 and p2 + t d2 (d unit). None if parallel."""
    r = p1 - p2
    b = d1 @ d2
    denom = 1 - b * b
    if denom < 1e-8:
        return None
    s = (b * (d2 @ r) - (d1 @ r)) / denom
    t = ((d2 @ r) - b * (d1 @ r)) / denom
    return p1 + s * d1, p2 + t * d2


def longest_chain(model: KinematicModel) -> list:
    return max(model.chains, key=len)


def tip_point_index(model: KinematicModel, chain: list) -> int:
    """Tracked point on the leaf link farthest from the leaf joint axis. Only among model.well_seen, if any:
    the farthest point is otherwise easily a stray one."""
    leaf = chain[-1]
    ok = np.array([l > 0 and not np.isnan(model.X0[i, 0]) for i, l in enumerate(model.point_link)])
    if model.well_seen is not None and (ok & model.well_seen).any():
        ok = ok & model.well_seen
    # Points on the leaf link; if it has none (e.g. a joint spinning a link about its own
    # long axis barely moves its surface), fall back to the closest link up the chain.
    for j in chain[::-1]:
        idx = np.flatnonzero(ok & np.array([model.chains[max(l, 0)][-1:] == [j] for l in model.point_link]))
        if len(idx):
            break
    else:
        idx = np.flatnonzero(ok)
    w, p = model.w[leaf], model.p[leaf]
    X = model.X0[idx]
    if model.types[leaf] == "hinge":
        v = X - p
        dist = np.linalg.norm(v - (v @ w)[:, None] * w, axis=1)
    else:
        dist = np.linalg.norm(X - X.mean(0), axis=1)
    return int(idx[np.argmax(dist)])


@dataclass
class BaseFrame:
    R: np.ndarray  # rows = base axes in camera coords
    o: np.ndarray  # origin in camera coords

    def point(self, X):
        return (np.asarray(X) - self.o) @ self.R.T

    def vec(self, v):
        return np.asarray(v) @ self.R.T


def base_frame(model: KinematicModel, chain: list) -> BaseFrame:
    r = chain[0]
    z = model.w[r]
    o = model.p[r] if model.types[r] == "hinge" else model.X0[model.point_link > 0].mean(0)
    if len(chain) > 1:
        nxt = chain[1]
        cp = closest_points(o, z, model.p[nxt], model.w[nxt])
        if cp is not None:
            o = cp[0]
    ref = np.array([0.0, -1.0, 0.0])  # camera "up"
    x = _unit(np.cross(ref, z)) if np.linalg.norm(np.cross(ref, z)) > 0.1 else _unit(np.cross([1.0, 0, 0], z))
    y = np.cross(z, x)
    return BaseFrame(np.stack([x, y, z]), o)


def dh_parameters(model: KinematicModel, scale: float = 1.0):
    """Standard DH table for the longest chain. Returns (rows, base_frame, tip_index).

    Each row: dict(channel, type, theta, d, a, alpha) with lengths times `scale`.
    The joint variable adds to theta (revolute) or d (prismatic); q = gain * command.
    """
    chain = longest_chain(model)
    bf = base_frame(model, chain)
    tip = tip_point_index(model, chain)
    zs = [bf.vec(model.w[k]) for k in chain]
    ps = [bf.point(model.p[k]) if model.types[k] == "hinge" else bf.point(model.X0[tip]) for k in chain]
    o_prev, x_prev, z_prev = np.zeros(3), np.array([1.0, 0, 0]), zs[0]
    origins, xs, zfr = [o_prev], [x_prev], [z_prev]
    n = len(chain)
    for i in range(1, n + 1):
        if i < n:
            z_i, p_i = zs[i], ps[i]
            cp = closest_points(o_prev, z_prev, p_i, z_i)
            if cp is None:  # parallel axes
                # foot of the perpendicular from o_prev onto line i
                o_i = p_i + ((o_prev - p_i) @ z_i) * z_i
                x_i = _unit(o_i - o_prev - ((o_i - o_prev) @ z_prev) * z_prev)
                if not x_i.any():
                    x_i = x_prev
            else:
                cA, cB = cp
                o_i = cB
                if np.linalg.norm(cB - cA) < 1e-6:
                    x_i = _unit(np.cross(z_prev, z_i))
                else:
                    x_i = _unit(cB - cA)
        else:  # tool frame
            z_i = z_prev
            tipb = bf.point(model.X0[tip])
            v = tipb - o_prev
            perp = v - (v @ z_prev) * z_prev
            x_i = _unit(perp) if np.linalg.norm(perp) > 1e-6 else x_prev
            o_i = tipb
        origins.append(o_i)
        xs.append(x_i)
        zfr.append(z_i)
        o_prev, x_prev, z_prev = o_i, x_i, z_i
    rows = []
    for i in range(1, n + 1):
        zp, xp, x, z = zfr[i - 1], xs[i - 1], xs[i], zfr[i]
        do = origins[i] - origins[i - 1]
        rows.append(dict(
            channel=int(chain[i - 1]), type=model.types[chain[i - 1]],
            theta=float(np.arctan2(np.cross(xp, x) @ zp, xp @ x)),
            d=float(do @ zp) * scale, a=float(do @ x) * scale,
            alpha=float(np.arctan2(np.cross(zp, z) @ x, zp @ z)),
        ))
    return rows, bf, tip


def dh_forward(rows, q):
    """Pose (4x4) of the tool frame in the base frame for joint values q (per row)."""
    T = np.eye(4)
    for r, qi in zip(rows, q):
        th = r["theta"] + (qi if r["type"] == "hinge" else 0.0)
        d = r["d"] + (qi if r["type"] == "slide" else 0.0)
        ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(r["alpha"]), np.sin(r["alpha"])
        A = np.array([[ct, -st * ca, st * sa, r["a"] * ct],
                      [st, ct * ca, -ct * sa, r["a"] * st],
                      [0, sa, ca, d],
                      [0, 0, 0, 1]])
        T = T @ A
    return T


def _rpy_from_z(direction):
    """Roll-pitch-yaw that turns +z into `direction` (for cylinder visuals)."""
    d = _unit(direction)
    pitch = np.arccos(np.clip(d[2], -1, 1))
    yaw = np.arctan2(d[1], d[0])
    return 0.0, pitch, yaw


def to_urdf(model: KinematicModel, scale: float = 1.0, name: str = "identified_robot",
            limit: float = 1.0) -> str:
    chain = longest_chain(model)
    bf = base_frame(model, chain)
    n = len(model.types)
    anchors = {}
    def depth(k):
        d = 0
        while model.channel_parent[k] >= 0:
            k, d = model.channel_parent[k], d + 1
        return d
    order = sorted(range(n), key=depth)  # parents before children
    for k in order:
        par = model.channel_parent[k]
        ref = anchors[par] if par >= 0 else np.zeros(3)
        w = bf.vec(model.w[k])
        if model.types[k] == "hinge":
            p = bf.point(model.p[k])
            anchors[k] = p + ((ref - p) @ w) * w  # point on the axis closest to the parent anchor
        else:
            links = [li for li, c in enumerate(model.chains) if c and c[-1] == k]
            pts = model.X0[np.isin(model.point_link, links)]
            anchors[k] = bf.point(pts.mean(0)) if len(pts) else ref
    L = []
    L.append(f'<?xml version="1.0"?>\n<robot name="{name}">')
    L.append("  <!-- Identified from video + commands. Units: metres if scale was set from a known length,")
    L.append("       otherwise relative units (mean camera distance = 1). Joint value = gain * command. -->")
    L.append('  <link name="base_link"><visual><geometry><sphere radius="%.4f"/></geometry></visual></link>' % (0.03 * scale))
    for k in order:
        par = model.channel_parent[k]
        parent = "base_link" if par < 0 else f"link_ch{par}"
        ref = anchors[par] if par >= 0 else np.zeros(3)
        xyz = (anchors[k] - ref) * scale
        axis = bf.vec(model.w[k])
        kind = "revolute" if model.types[k] == "hinge" else "prismatic"
        g = model.g[k] * (scale if kind == "prismatic" else 1.0)
        children = [c for c in range(n) if model.channel_parent[c] == k]
        visual = ""
        if children:
            seg = (anchors[children[0]] - anchors[k]) * scale
            if np.linalg.norm(seg) > 1e-6:
                r, pch, y = _rpy_from_z(seg)
                visual = (f'<visual><origin xyz="{" ".join(f"{v:.5f}" for v in seg / 2)}" rpy="{r:.5f} {pch:.5f} {y:.5f}"/>'
                          f'<geometry><cylinder radius="{0.02 * scale:.4f}" length="{np.linalg.norm(seg):.5f}"/></geometry></visual>')
        L.append(f'  <link name="link_ch{k}">{visual}</link>')
        L.append(f'  <joint name="joint_ch{k}" type="{kind}">')
        L.append(f'    <!-- command channel {k}; gain {g:.5f} {"rad" if kind == "revolute" else "length"} per command unit -->')
        L.append(f'    <parent link="{parent}"/><child link="link_ch{k}"/>')
        L.append(f'    <origin xyz="{xyz[0]:.5f} {xyz[1]:.5f} {xyz[2]:.5f}" rpy="0 0 0"/>')
        L.append(f'    <axis xyz="{axis[0]:.6f} {axis[1]:.6f} {axis[2]:.6f}"/>')
        L.append(f'    <limit lower="{-limit * g:.5f}" upper="{limit * g:.5f}" effort="10" velocity="2"/>')
        L.append("  </joint>")
    tip = tip_point_index(model, chain)
    leaf = chain[-1]
    tipxyz = (bf.point(model.X0[tip]) - anchors[leaf]) * scale
    L.append('  <link name="tool"/>')
    L.append(f'  <joint name="tool_fixed" type="fixed"><parent link="link_ch{leaf}"/><child link="tool"/>'
             f'<origin xyz="{tipxyz[0]:.5f} {tipxyz[1]:.5f} {tipxyz[2]:.5f}" rpy="0 0 0"/></joint>')
    L.append("</robot>")
    return "\n".join(L)
