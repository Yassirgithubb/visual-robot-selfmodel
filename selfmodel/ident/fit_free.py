"""Identify a serial arm from free motion: every joint moves at once, no one-joint-at-a-time sweeps.

Used for real recordings such as DROID, where the commands are the measured joint angles of a
teleoperated arm. Assumes a serial chain with one joint per command channel, in order from the base,
and a calibrated camera rig (cameras need not see the same points: each point can be seen by one camera).

1. Commands are taken relative to a reference frame r (u_t = q_t - q_r); the model's home pose is frame r.
2. Continuation: fit a short time window around r, then grow it (x1.6 each stage) until it covers the
   whole recording, starting each stage from the previous answer. Over a short window the motion is
   small and nearly linear, so the fit cannot go far wrong; growing the window then adds the large
   motions that pin every joint down. Starts from random axes and points on their camera rays.
3. At every stage each point is assigned to the link that explains its track best (the shortest chain
   within a tolerance of the best), or dropped when no link fits: cables, held objects, people.
"""

from __future__ import annotations

import numpy as np
import torch

from .fit_multiview import MVProblem, NJ, solve, _unpack, _link_RT, _setup
from .kinematics import KinematicModel

torch.set_default_dtype(torch.float64)


def _project(rig, c, X):
    cam = rig[c]
    Xc = X @ cam["R"].T + cam["t"]
    K = cam["K"]
    return np.stack([K[0, 0] * Xc[..., 0] / Xc[..., 2] + K[0, 2], K[1, 1] * Xc[..., 1] / Xc[..., 2] + K[1, 2]], -1), Xc


def best_points(obs, wgt, Rl, tl, rig, X0, iters: int = 6):
    """Given link motions (Rl [T, 3, 3], tl [T, 3]) per hypothesis, refit each point's home position by
    Gauss-Newton. obs [C, T, P, 2], wgt [C, T, P]. Returns X [P, 3] and RMS pixel error [P]."""
    X = X0.copy()
    C = len(rig)
    for _ in range(iters):
        H = np.zeros((len(X), 3, 3))
        g = np.zeros((len(X), 3))
        for c in range(C):
            Xw = np.einsum("tij,pj->tpi", Rl, X) + tl[:, None]
            uv, Xc = _project(rig, c, Xw)
            K = rig[c]["K"]
            iz = 1 / Xc[..., 2]
            D = np.zeros(Xc.shape[:2] + (2, 3))
            D[..., 0, 0] = K[0, 0] * iz
            D[..., 0, 2] = -K[0, 0] * Xc[..., 0] * iz ** 2
            D[..., 1, 1] = K[1, 1] * iz
            D[..., 1, 2] = -K[1, 1] * Xc[..., 1] * iz ** 2
            J = np.einsum("tpij,jk,tkl->tpil", D, rig[c]["R"], Rl)
            r = np.nan_to_num(uv - obs[c]) * wgt[c][..., None]
            Jw = J * wgt[c][..., None, None]
            H += np.einsum("tpia,tpib->pab", Jw, J)
            g += np.einsum("tpia,tpi->pa", Jw, r)
        H, g = np.nan_to_num(H), np.nan_to_num(g)
        lam = 1e-6 + 1e-3 * np.trace(H, axis1=1, axis2=2) / 3
        step = np.linalg.solve(H + lam[:, None, None] * np.eye(3), g[..., None])[..., 0]
        X = X - np.clip(step, -0.5, 0.5)
    e2, n = np.zeros(len(X)), np.zeros(len(X))
    for c in range(C):
        Xw = np.einsum("tij,pj->tpi", Rl, X) + tl[:, None]
        uv, _ = _project(rig, c, Xw)
        e2 += np.nan_to_num(((uv - obs[c]) ** 2).sum(-1) * wgt[c], nan=1e6).sum(0)
        n += wgt[c].sum(0)
    return X, np.sqrt(e2 / np.maximum(n, 1e-9) / 2)


def assign_links(obs, wgt, u, xj, rig, X0, n, tol: float = 1.3, max_px: float = 6.0):
    """Link (chain length 1..n) for each point, its refitted home position, and its RMS error.
    The shortest chain whose error is within tol x the best wins; link -1 when even the best is above
    max(max_px, 3 x median)."""
    pb = MVProblem(obs, wgt, u, ["hinge"] * n, [list(range(L)) for L in range(n + 1)], np.zeros(obs.shape[2], int), rig)
    S = _setup(pb)
    with torch.no_grad():
        w, p, g, _, _ = _unpack(pb, torch.as_tensor(xj))
        from .kinematics import link_transforms

        lt = link_transforms(pb.types, w, p, g, pb.chains, S["u"])
    cand = []
    for L in range(1, n + 1):
        R, t = lt[L][0].numpy(), lt[L][1].numpy()
        cand.append(best_points(obs, wgt, R, t, rig, X0))
    rms = np.stack([e for _, e in cand])  # [n, P]
    best = rms.min(0)
    link = np.array([1 + int(np.flatnonzero(rms[:, i] <= tol * best[i] + 1e-9)[-1]) for i in range(rms.shape[1])])
    X = np.stack([cand[L - 1][0][i] for i, L in enumerate(link)])
    seen = wgt.sum((0, 1)) > 0
    bad = best > max(max_px, 3 * np.median(best[seen])) if seen.any() else np.zeros_like(seen)
    link[bad | ~seen] = -1
    return link, X, best


def identify_free(tracks, weight, q, rig, ref: int, rng, start: int = 8, grow: float = 1.6, nfev: int = 60,
                  assign: bool = True, assign_from: int = 40, unit_gain: bool = False, verbose: bool = True, link0=None, depth0=None, truth=None):
    """tracks [C, T, P, 2], weight [C, T, P], q [T, n] measured joint angles (the commands).
    depth0: per camera, a rough depth for starting points on their rays (for DROID: the distance to the
    robot base, known from the camera calibration). link0: starting link per point (default: the last
    link). truth: optional fn(xj) -> str, printed each stage (scoring only)."""
    C, T, P, _ = tracks.shape
    n = q.shape[1]
    u = q - q[ref]
    chains = [list(range(L)) for L in range(n + 1)]
    link = np.full(P, n) if link0 is None else np.array(link0)
    X0 = np.zeros((P, 3))
    for i in range(P):
        c = int(np.argmax(weight[:, ref, i] > 0)) if (weight[:, ref, i] > 0).any() else int(np.argmax(weight[:, :, i].sum(1)))
        f = ref if weight[c, ref, i] > 0 else int(np.argmax(weight[c, :, i]))
        K = rig[c]["K"]
        px = tracks[c, f, i]
        ray = np.array([(px[0] - K[0, 2]) / K[0, 0], (px[1] - K[1, 2]) / K[1, 1], 1.0])
        X0[i] = rig[c]["R"].T @ (ray * (depth0[c] if depth0 is not None else 1.0) - rig[c]["t"])
    xj = np.concatenate([np.concatenate([rng.normal(size=3), X0.mean(0), [0.0]]) for _ in range(n)])
    W = start
    history = []
    while True:
        fr = np.arange(max(0, ref - W), min(T, ref + W + 1))
        obs, wgt = tracks[:, fr], weight[:, fr]
        if assign and W >= assign_from:
            # Only once the window is long enough for the joints to be roughly right: early on, a short
            # chain explains small motions too, and reassigning then pulls the fit apart.
            link_new, X_new, err = assign_links(obs, wgt, u[fr], xj, rig, X0, n)
            X0 = np.where((link_new > 0)[:, None], X_new, X0)
            link = link_new
        elif W > start:  # meanwhile every point stays on the last link; drop the ones that fit nothing
            last = assign_links(obs, wgt, u[fr], xj, rig, X0, n, tol=1e9)
            link = np.where(last[0] > 0, n, -1)
        use = np.flatnonzero((link > 0) & (wgt.sum((0, 1)) > 0))
        pb = MVProblem(obs[:, :, use], wgt[:, :, use], u[fr], ["hinge"] * n, chains, link[use], rig, unit_gain=unit_gain)
        xj, Xu, r = solve(pb, xj, X0[use], max_iter=nfev, loss="soft_l1", f_scale=2.0)
        X0[use] = Xu
        rms = float(np.sqrt((r ** 2).sum() / max(1, 2 * (wgt[:, :, use] > 0).sum())))
        msg = f"  window ±{W}: {len(use)} points, rms {rms:.2f} px, links {np.bincount(link[link > 0], minlength=n + 1)[1:].tolist()}"
        if truth is not None:
            msg += " | " + truth(xj)
        if verbose:
            print(msg, flush=True)
        history.append(dict(window=int(W), points=len(use), rms_px=rms))
        if len(fr) >= T:
            break
        W = int(W * grow)
    for _ in range(2 if assign else 0):  # final assignments and refits over everything
        link, X_new, _ = assign_links(tracks, weight, u, xj, rig, X0, n)
        X0 = np.where((link > 0)[:, None], X_new, X0)
        use = np.flatnonzero(link > 0)
        pb = MVProblem(tracks[:, :, use], weight[:, :, use], u, ["hinge"] * n, chains, link[use], rig, unit_gain=unit_gain)
        xj, Xu, r = solve(pb, xj, X0[use], max_iter=2 * nfev, loss="soft_l1", f_scale=2.0)
        X0[use] = Xu
        if verbose:
            msg = f"  final: {len(use)} points, rms {float(np.sqrt((r ** 2).sum() / max(1, 2 * (weight[:, :, use] > 0).sum()))):.2f} px"
            print(msg + (" | " + truth(xj) if truth else ""), flush=True)
    w, p, g, _, _ = _unpack(pb, torch.as_tensor(xj))
    X0[link <= 0] = np.nan
    K0 = rig[0]["K"]
    model = KinematicModel(["hinge"] * n, w.numpy(), p.numpy(), g.numpy(), float(K0[0, 0]), K0[:2, 2].copy(), X0, link,
                           chains, np.arange(n) - 1, rig=rig, metric=True)
    model.history = history
    return model
