"""Fit PoE screw axes, command gains, focal length and point depths to 2D tracks.

Stage A: one small fit per command channel, using only that channel's sweep. It
picks the joint type (revolute or prismatic) and gives a starting point.
Stage B: one bundle adjustment over every frame and every parameter.

Gauges fixed by construction:
- World frame = camera frame, so no extrinsics.
- Home point i lies on its observed ray: X_i = d_i * K^-1 [x_i, y_i, 1].
- Global scale: the mean log depth of moving points is 0 (monocular video has no scale).
- Axis point p is kept perpendicular to w (any point on the axis is equivalent).
- Gains are positive; the axis sign carries the direction.
Assumes square pixels and the principal point at the image centre.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import least_squares

from .kinematics import KinematicModel, move_points, project
from .structure import Structure

torch.set_default_dtype(torch.float64)
NJ = 7  # params per joint: a(3) p(3) log-gain(1)


@dataclass
class Problem:
    obs: np.ndarray  # [T, P, 2]
    u: np.ndarray  # [T, n]
    home: np.ndarray  # [P, 2]
    types: list
    chains: list
    point_link: np.ndarray
    c: np.ndarray
    fix_f: float | None = None
    mask: np.ndarray | None = None  # [T, P] weight of each squared residual; 0 = occluded or lost

    def visible(self):
        return np.ones(self.obs.shape[:2]) if self.mask is None else self.mask.astype(float)


def _unpack(x, n, P, fix_f):
    i = 0
    if fix_f is None:
        f = torch.exp(x[0])
        i = 1
    else:
        f = torch.as_tensor(fix_f)
    J = x[i:i + NJ * n].reshape(n, NJ)
    logd = x[i + NJ * n:i + NJ * n + P]
    w = J[:, 0:3] / torch.linalg.norm(J[:, 0:3], dim=1, keepdim=True)
    p = J[:, 3:6] - (J[:, 3:6] * w).sum(1, keepdim=True) * w
    g = torch.exp(J[:, 6])
    d = torch.exp(logd - logd.mean())
    return f, w, p, g, d, J


def _home_points(home, f, c, d):
    rays = torch.cat([(home - c) / f, torch.ones((home.shape[0], 1), dtype=home.dtype)], dim=1)
    return rays * d[:, None]


def make_residual(pb: Problem):
    obs = torch.as_tensor(np.nan_to_num(pb.obs))
    root_w = torch.as_tensor(np.sqrt(pb.visible()))[..., None]
    u = torch.as_tensor(pb.u)
    home = torch.as_tensor(pb.home)
    c = torch.as_tensor(pb.c)
    n, P = pb.u.shape[1], pb.home.shape[0]

    def resid(x):
        f, w, p, g, d, J = _unpack(x, n, P, pb.fix_f)
        X0 = _home_points(home, f, c, d)
        X = move_points(pb.types, w, p, g, pb.chains, pb.point_link, X0, u)
        r = ((project(X, f, c) - obs) * root_w).reshape(-1)
        # weak priors: keep the unused axis-point of slides and the axis norm well defined
        prior = torch.cat([1e-3 * J[:, 3:6].reshape(-1), 1e-2 * (torch.linalg.norm(J[:, 0:3], dim=1) - 1)])
        return torch.cat([r, prior])

    return resid


def solve(pb: Problem, x0: np.ndarray, max_nfev: int = 200, loss: str = "linear", f_scale: float = 2.0):
    resid = make_residual(pb)
    jac = torch.func.jacfwd(resid)
    fun = lambda x: resid(torch.as_tensor(x)).detach().numpy()
    J = lambda x: jac(torch.as_tensor(x)).detach().numpy()
    sol = least_squares(fun, x0, jac=J, method="trf", max_nfev=max_nfev, loss=loss, f_scale=f_scale, x_scale="jac")
    n_obs = pb.obs.size
    rms = float(np.sqrt(np.sum(sol.fun[:n_obs] ** 2) / (2 * pb.visible().sum())))
    return sol.x, rms


def point_rms(pb: Problem, x: np.ndarray) -> np.ndarray:
    """RMS reprojection error per point over the frames where it is visible."""
    r = make_residual(pb)(torch.as_tensor(x)).detach().numpy()[:pb.obs.size].reshape(pb.obs.shape)
    vis = pb.visible()
    return np.sqrt((r ** 2).sum(-1).sum(0) / np.maximum(vis.sum(0), 1))


def _random_unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _fit_single_channel(k, tracks, commands, frames, pts, chains_pt, rng, c, f_init, fix_f, n_starts,
                        slide_margin: float = 1.15, visible=None):
    """Stage A for one channel. Returns dict with type, params, rms, logd."""
    obs = tracks[frames][:, pts]
    mask = None if visible is None else visible[frames][:, pts]
    u = commands[frames][:, [k]]
    home = tracks[0][pts]
    point_link = np.zeros(len(pts), dtype=int)
    # depth initialisation and axis point guess: centroid of the points this joint drives directly
    sel = home[chains_pt] if np.any(chains_pt) else home
    centroid = np.concatenate([(sel.mean(0) - c) / f_init, [1.0]])
    n = len(home)
    best = {}
    for kind, starts, g0 in (("hinge", n_starts, 0.8), ("slide", max(2, n_starts // 2), 0.08)):
        pb = Problem(obs, u, home, [kind], [[0]], point_link, c, fix_f=fix_f, mask=mask)
        for _ in range(starts):
            joint = np.concatenate([_random_unit(rng), centroid, [np.log(g0)]])
            x0 = np.concatenate([np.array([np.log(f_init)] if fix_f is None else []), joint, np.zeros(n)])
            x, rms = solve(pb, x0, max_nfev=60, loss="soft_l1")
            if kind not in best or rms < best[kind]["rms"]:
                best[kind] = dict(kind=kind, x=x, rms=rms, fix_f=fix_f, n=n)
    # A revolute joint with a far-away axis can mimic a translation. Its 3 extra
    # parameters always fit noise a little better, so prefer the simpler prismatic
    # model unless the revolute one is clearly better.
    best = best["slide"] if best["slide"]["rms"] < slide_margin * best["hinge"]["rms"] else best["hinge"]
    x = torch.as_tensor(best["x"])
    f, w, p, g, d, _ = _unpack(x, 1, n, best["fix_f"])
    logd = x[-n:].numpy()
    return dict(type=best["kind"], f=float(f), w=w[0].numpy(), p=p[0].numpy(), g=float(g[0]),
                logd=logd - logd.mean(), rms=best["rms"])


def identify(tracks: np.ndarray, commands: np.ndarray, sweeps: dict, st: Structure, image_size,
             rng: np.random.Generator, n_starts: int = 6, verbose: bool = True, visible: np.ndarray | None = None,
             outlier_px: float = 2.0, loss: str = "soft_l1", f_scale: float = 2.0,
             focal: float | None = None) -> KinematicModel:
    """focal: known focal length in pixels (calibrated camera); None = estimate it.
    visible [T, P]: tracker visibility, boolean or a 0-1 confidence weight (None = all visible). Points whose own RMS error after
    stage B exceeds max(outlier_px, 3 x median) are treated as bad tracks, dropped, and the fit is rerun."""
    T, P, _ = tracks.shape
    n = commands.shape[1]
    c = np.array(image_size, dtype=float) / 2
    f_init = float(max(image_size))
    moving = np.flatnonzero(st.point_link > 0)  # -1 = point the structure step could not place

    # ---- Stage A: per-channel fits, channels that move the most points first ----
    downstream = {k: np.array([i for i in moving if k in st.chains[st.point_link[i]]]) for k in range(n)}
    order = sorted(range(n), key=lambda k: -len(downstream[k]))
    # The focal length is estimated freely until the first revolute joint: a pure
    # translation (prismatic joint) says little about focal length. Channels fitted
    # before that are refitted once the focal length is fixed.
    stageA, f_est, refit = {}, focal, []

    def fit_channel(k, f_fixed):
        pts = downstream[k]
        direct = np.array([st.link_joint[st.point_link[i]] == k for i in pts])
        frames = [0] + list(sweeps[k])
        res = _fit_single_channel(k, tracks, commands, frames, pts, direct, rng, c,
                                  f_init if f_fixed is None else f_fixed, f_fixed, n_starts, visible=visible)
        if verbose:
            print(f"  stage A channel {k}: {res['type']:5s} rms {res['rms']:.2f} px  f {res['f']:.0f}")
        return res

    for k in order:
        if len(downstream[k]) < 3:
            continue
        stageA[k] = fit_channel(k, f_est)
        if f_est is None:
            if stageA[k]["type"] == "hinge":
                f_est = stageA[k]["f"]
                for j in refit:
                    stageA[j] = fit_channel(j, f_est)
            else:
                refit.append(k)
    if f_est is None and stageA:  # no revolute joint at all
        f_est = stageA[order[0]]["f"]

    # ---- Stage B: joint bundle adjustment over all frames ----
    root = order[0]
    if root not in stageA:
        raise ValueError("too few usable tracked points to identify the robot")
    logd0 = np.zeros(len(moving))
    pos = {i: j for j, i in enumerate(moving)}
    for j, i in enumerate(downstream[root]):
        logd0[pos[i]] = stageA[root]["logd"][j]
    joints, types = [], []
    for k in range(n):
        if k not in stageA:
            joints.append(np.concatenate([_random_unit(rng), np.zeros(3), [np.log(0.5)]]))
            types.append("hinge")
            continue
        a = stageA[k]
        idx = [pos[i] for i in downstream[k]]
        s = np.exp(np.mean(logd0[idx]) - np.mean(a["logd"]))  # stage-A scale -> global scale
        g = a["g"] * s if a["type"] == "slide" else a["g"]
        joints.append(np.concatenate([a["w"], a["p"] * s, [np.log(g)]]))
        types.append(a["type"])
    head = [] if focal is not None else [np.log(f_est)]
    x0 = np.concatenate([np.array(head), np.concatenate(joints), logd0])
    vis = None if visible is None else visible[:, moving]
    pb = Problem(tracks[:, moving], commands, tracks[0][moving], types, st.chains, st.point_link[moving], c, mask=vis,
                 fix_f=focal)
    x, rms = solve(pb, x0, max_nfev=300, loss=loss, f_scale=f_scale)
    if verbose:
        print(f"  stage B: rms {rms:.2f} px over {T} frames, {len(moving)} points")
    pr = point_rms(pb, x)
    good = pr <= max(outlier_px, 3 * np.median(pr))
    point_link = st.point_link.copy()
    if not good.all():
        point_link[moving[~good]] = -1
        nh = len(head) + NJ * n
        x = np.concatenate([x[:nh], x[nh:][good]])
        moving = moving[good]
        vis = None if visible is None else visible[:, moving]
        pb = Problem(tracks[:, moving], commands, tracks[0][moving], types, st.chains, point_link[moving], c, mask=vis,
                     fix_f=focal)
        x, rms = solve(pb, x, max_nfev=300, loss=loss, f_scale=f_scale)
        if verbose:
            print(f"  stage B after dropping {int((~good).sum())} bad tracks: rms {rms:.2f} px, {len(moving)} points")

    xt = torch.as_tensor(x)
    f, w, p, g, d, _ = _unpack(xt, n, len(moving), focal)
    X0m = _home_points(torch.as_tensor(tracks[0][moving]), f, torch.as_tensor(c), d).detach().numpy()
    X0 = np.full((P, 3), np.nan)
    X0[moving] = X0m
    return KinematicModel(types, w.detach().numpy(), p.detach().numpy(), g.detach().numpy(), float(f), c, X0,
                          point_link, st.chains, st.channel_parent)
