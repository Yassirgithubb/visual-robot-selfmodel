"""Fit the kinematics to tracks from several calibrated cameras (a stereo rig).

A second camera removes the two weak spots of one camera:
- Depth. Points seen by two cameras are triangulated, so motion along one camera's line of
  sight is measured directly instead of being inferred from perspective.
- Scale. With a calibrated rig (intrinsics plus the pose of each camera relative to camera 0,
  as one checkerboard session gives) the geometry comes out in metres. With an uncalibrated rig
  (estimate_rig=True) the relative pose is estimated and the scale is the camera spacing.

Stage A (robust, closed form): triangulate every tracked point at every settled frame. For
each channel's sweep, fit the rigid motion of its downstream points with RANSAC, so bad tracks
are voted out instead of pulling the fit. The rotations and translations give each joint's
type, axis, axis point and gain directly.
Stage B: bundle adjustment of reprojection error in every camera over every frame, solved by
Levenberg-Marquardt with the points eliminated exactly. The point blocks of the Jacobian are
written analytically, the few joint (and rig) columns come from torch forward-mode autodiff.

All geometry lives in camera 0's frame.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .kinematics import KinematicModel, link_transforms, skew
from .structure import Structure

torch.set_default_dtype(torch.float64)
NJ = 7  # params per joint: a(3) p(3) log-gain(1)
# rad per unit command. Sweeps use commands in steps of 1/3, where a gain of g + 6 pi looks the same as g and
# 6 pi - g looks like g about the reversed axis: beyond 3 pi a gain can only be such a copy.
MAX_GAIN = 3 * np.pi
NR = 6  # params per estimated camera: rotation vector(3), translation(3)


# ----------------------------------------------------------------------------- geometry helpers
def project_np(X: np.ndarray, cam: dict) -> np.ndarray:
    Xc = X @ cam["R"].T + cam["t"]
    K = cam["K"]
    return np.stack([K[0, 0] * Xc[..., 0] / Xc[..., 2] + K[0, 2], K[1, 1] * Xc[..., 1] / Xc[..., 2] + K[1, 2]], -1)


def triangulate(obs: np.ndarray, vis: np.ndarray, rig: list, max_err_px: float = 8.0):
    """obs [C, P, 2], vis [C, P]. Linear (DLT) triangulation of every point seen by at least two
    cameras. Returns X [P, 3] (NaN where it fails) and the worst reprojection error [P]."""
    C, P, _ = obs.shape
    A = np.zeros((P, 2 * C, 4))
    for c, cam in enumerate(rig):
        M = cam["K"] @ np.hstack([cam["R"], cam["t"][:, None]])
        v = vis[c][:, None]
        A[:, 2 * c] = np.where(v, obs[c, :, :1] * M[2] - M[0], 0.0)
        A[:, 2 * c + 1] = np.where(v, obs[c, :, 1:] * M[2] - M[1], 0.0)
    ok = vis.sum(0) >= 2
    X = np.full((P, 3), np.nan)
    if ok.any():
        _, _, Vt = np.linalg.svd(A[ok])
        h = Vt[:, -1]
        X[ok] = h[:, :3] / h[:, 3:]
    err = np.zeros(P)
    for c, cam in enumerate(rig):
        Xc = X @ cam["R"].T + cam["t"]
        e = np.linalg.norm(project_np(X, cam) - obs[c], axis=-1)
        bad = vis[c] & ~(Xc[:, 2] > 0)
        err = np.where(vis[c], np.maximum(err, np.where(np.isnan(e), np.inf, e)), err)
        err[bad] = np.inf
    X[~(err <= max_err_px)] = np.nan
    return X, err


def kabsch(A: np.ndarray, B: np.ndarray):
    """R, t minimising |R A + t - B|."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def ransac_rigid(A, B, tol, rng, iters: int = 200):
    """Rigid motion A -> B with RANSAC. tol [m]: per-point inlier distance. Returns R, t, inliers."""
    m = len(A)
    best = None
    for _ in range(iters):
        s = rng.choice(m, 3, replace=False)
        R, t = kabsch(A[s], B[s])
        inl = np.linalg.norm(A @ R.T + t - B, axis=1) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    for _ in range(3):  # refine on the inliers, then re-classify
        R, t = kabsch(A[best], B[best])
        new = np.linalg.norm(A @ R.T + t - B, axis=1) < tol
        if new.sum() < 3:
            break
        best = new
    return R, t, best


def _hinge_from_motions(u, Rs, ts):
    rv = Rotation.from_matrix(Rs).as_rotvec()
    w = (rv * np.sign(u)[:, None]).sum(0)
    w /= np.linalg.norm(w)
    g = float((rv @ w) @ u / (u @ u))
    if g < 0:
        w, g = -w, -g
    A = np.concatenate([np.eye(3) - R for R in Rs])
    p = np.linalg.lstsq(A, np.concatenate(ts), rcond=None)[0]
    p -= (p @ w) * w
    return w, p, g


def _apply_joint(kind, w, p, theta, X):
    if kind == "slide":
        return X + theta * w
    R = Rotation.from_rotvec(theta * w).as_matrix()
    return (X - p) @ R.T + p


def screw_from_motions(u, Rs, ts, pairs, slide_margin: float = 1.3):
    """Joint type, axis w, axis point p and gain g from the rigid motions (R_f, t_f) at commands u_f.
    pairs: per motion, the inlier points (home [m, 3], moved [m, 3]) used to compare the two joint
    types. A revolute joint fits noise a little better (3 more parameters) and one with a far-away
    axis mimics a translation, so the prismatic model wins unless the revolute one is clearly better."""
    fits = {"hinge": (*_hinge_from_motions(u, Rs, ts),)}
    v = (ts * u[:, None]).sum(0) / (u @ u)
    fits["slide"] = (v / np.linalg.norm(v), np.zeros(3), float(np.linalg.norm(v)))
    rms = {}
    for kind, (w, p, g) in fits.items():
        e = [np.linalg.norm(_apply_joint(kind, w, p, g * uf, A) - B, axis=1) for uf, (A, B) in zip(u, pairs)]
        rms[kind] = float(np.sqrt(np.mean(np.concatenate(e) ** 2)))
    kind = "slide" if rms["slide"] < slide_margin * rms["hinge"] else "hinge"
    return (kind, *fits[kind])


def estimate_rig_pose(tracks: np.ndarray, vis: np.ndarray, rig: list) -> list:
    """Relative pose of each camera from point matches, with known intrinsics (essential matrix).
    The translation of camera 1 has unit length: an uncalibrated rig fixes scale only up to the
    camera spacing."""
    import cv2

    rig = deepcopy(rig)
    K0 = rig[0]["K"]
    for c in range(1, len(rig)):
        both = vis[0] & vis[c]
        p0 = tracks[0][both]
        pc = tracks[c][both]
        n0 = (p0 - K0[:2, 2]) / K0[0, 0]
        nc = (pc - rig[c]["K"][:2, 2]) / rig[c]["K"][0, 0]
        E, inl = cv2.findEssentialMat(n0, nc, np.eye(3), method=cv2.RANSAC, prob=0.9999, threshold=1.5 / K0[0, 0])
        _, R, t, _ = cv2.recoverPose(E, n0, nc, np.eye(3), mask=inl)
        rig[c]["R"], rig[c]["t"] = R, t.ravel() / np.linalg.norm(t)
    return rig


# ----------------------------------------------------------------------------- bundle adjustment
def rodrigues(rv: torch.Tensor) -> torch.Tensor:
    th2 = (rv ** 2).sum()
    small = th2 < 1e-8
    safe = torch.where(small, torch.ones_like(th2), th2)
    th = torch.sqrt(safe)
    A = torch.where(small, 1 - th2 / 6, torch.sin(th) / th)
    B = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(th)) / safe)
    K = skew(rv)
    return torch.eye(3, dtype=rv.dtype) + A * K + B * (K @ K)


@dataclass
class MVProblem:
    obs: np.ndarray  # [C, T, P, 2]
    weight: np.ndarray  # [C, T, P] weight of each squared residual (0 = not seen)
    u: np.ndarray  # [T, n]
    types: list
    chains: list
    point_link: np.ndarray  # [P] index into chains
    rig: list  # per camera: K, R, t (camera 0 has R = I, t = 0)
    estimate_rig: bool = False
    unit_gain: bool = False  # commands are joint angles in radians: hold every gain at 1


def _unpack(pb: MVProblem, xj: torch.Tensor):
    n = len(pb.types)
    J = xj[:NJ * n].reshape(n, NJ)
    w = J[:, 0:3] / torch.linalg.norm(J[:, 0:3], dim=1, keepdim=True)
    p = J[:, 3:6] - (J[:, 3:6] * w).sum(1, keepdim=True) * w
    g = torch.exp(J[:, 6])
    cams = []
    for c, cam in enumerate(pb.rig):
        R0, t0 = torch.as_tensor(cam["R"]), torch.as_tensor(cam["t"])
        if pb.estimate_rig and c > 0:
            o = NJ * n + NR * (c - 1)
            R = rodrigues(xj[o:o + 3]) @ R0
            t = t0 + xj[o + 3:o + 6]
            if c == 1:  # gauge: camera 1's distance from camera 0 stays as initialised
                t = t / torch.linalg.norm(t) * torch.linalg.norm(t0)
        else:
            R, t = R0, t0
        cams.append((R, t))
    return w, p, g, J, cams


def _link_RT(pb, w, p, g, u):
    """Per point, its link's rotation [T, P, 3, 3] and translation [T, P, 3]."""
    lt = link_transforms(pb.types, w, p, g, pb.chains, u)
    R = torch.stack([r for r, _ in lt], 1)  # [T, L, 3, 3]
    t = torch.stack([t for _, t in lt], 1)
    idx = torch.as_tensor(pb.point_link)
    return R[:, idx], t[:, idx]


def _setup(pb: MVProblem):
    return dict(obs=torch.as_tensor(np.nan_to_num(pb.obs)), sw=torch.as_tensor(np.sqrt(pb.weight)),
                u=torch.as_tensor(pb.u), K=[torch.as_tensor(c["K"]) for c in pb.rig])


def _residual(pb, S, xj, X0):
    w, p, g, J, cams = _unpack(pb, xj)
    Rl, tl = _link_RT(pb, w, p, g, S["u"])
    X = torch.einsum("tpij,pj->tpi", Rl, X0) + tl  # [T, P, 3] in camera 0's frame
    out = []
    for c, (R, t) in enumerate(cams):
        Xc = X @ R.T + t
        K = S["K"][c]
        uv = torch.stack([K[0, 0] * Xc[..., 0] / Xc[..., 2] + K[0, 2], K[1, 1] * Xc[..., 1] / Xc[..., 2] + K[1, 2]], -1)
        out.append(((uv - S["obs"][c]) * S["sw"][c][..., None]).reshape(-1))
    prior = torch.cat([1e-3 * J[:, 3:6].reshape(-1), 1e-2 * (torch.linalg.norm(J[:, 0:3], dim=1) - 1)]
                      + ([1e3 * J[:, 6]] if pb.unit_gain else []))
    return torch.cat(out + [prior])


def _point_blocks(pb, S, xj, X0):
    """[C, T, P, 2, 3]: d residual / d X0, analytically: block (c, t, p) = sw * dproj/dXc * R_c * R_link(t, p)."""
    with torch.no_grad():
        w, p, g, J, cams = _unpack(pb, xj)
        Rl, tl = _link_RT(pb, w, p, g, S["u"])
        X = torch.einsum("tpij,pj->tpi", Rl, X0) + tl
        C, T, P = pb.weight.shape
        blocks = []
        for c, (R, t) in enumerate(cams):
            Xc = X @ R.T + t
            K = S["K"][c]
            iz = 1 / Xc[..., 2]
            zero = torch.zeros_like(iz)
            D = torch.stack([torch.stack([K[0, 0] * iz, zero, -K[0, 0] * Xc[..., 0] * iz ** 2], -1),
                             torch.stack([zero, K[1, 1] * iz, -K[1, 1] * Xc[..., 1] * iz ** 2], -1)], -2)  # [T,P,2,3]
            blk = torch.einsum("tpij,jk,tpkl->tpil", D, R, Rl) * S["sw"][c][..., None, None]
            blocks.append(blk)
        return torch.stack(blocks).numpy()


def _robust(s: np.ndarray, loss: str, f_scale: float):
    """Robust cost and weight for squared pixel errors s."""
    q = s / f_scale ** 2
    if loss == "cauchy":
        return f_scale ** 2 * np.log1p(q), 1 / (1 + q)
    if loss == "soft_l1":
        return 2 * f_scale ** 2 * (np.sqrt(1 + q) - 1), 1 / np.sqrt(1 + q)
    if loss == "linear":
        return s, np.ones_like(s)
    raise ValueError(loss)


def solve(pb: MVProblem, xj0: np.ndarray, X00: np.ndarray, max_iter: int = 100, loss: str = "soft_l1",
          f_scale: float = 2.0, tol: float = 1e-7):
    """Levenberg-Marquardt with the points eliminated exactly (Schur complement), as in photogrammetry.

    Joint axes near the tip are weakly tied to the points: turning such an axis a lot while shifting its
    points a little hardly changes the error. An iterative least-squares step stalls in that long flat
    valley, tens of degrees from the minimum. The exact step walks down it in 10 to 30 iterations.
    The loss applies to each point's pixel distance. Returns (joint parameters, points, residuals)."""
    S = _setup(pb)
    nj, P = len(xj0), len(X00)
    C, T, _ = pb.weight.shape
    m = C * T * P * 2
    xj, X0 = np.array(xj0, float), np.array(X00, float)

    hinges = [NJ * k + 6 for k, ty in enumerate(pb.types) if ty == "hinge"]

    def evaluate(xj, X0):
        if len(hinges) and xj[hinges].max() > np.log(MAX_GAIN):
            return None, None, np.inf
        r = _residual(pb, S, torch.as_tensor(xj), torch.as_tensor(X0)).numpy()
        c, w = _robust((r[:m].reshape(-1, 2) ** 2).sum(1), loss, f_scale)
        return r, w, c.sum() + (r[m:] ** 2).sum()

    r, w, cost = evaluate(xj, X0)
    lam = 1e-3
    for _ in range(max_iter):
        x, X = torch.as_tensor(xj), torch.as_tensor(X0)
        Jj = torch.func.jacfwd(lambda a: _residual(pb, S, a, X))(x).numpy()
        A, Jprior = Jj[:m].reshape(C * T, P, 2, nj), Jj[m:]
        B = _point_blocks(pb, S, x, X).reshape(C * T, P, 2, 3)
        e = r[:m].reshape(C * T, P, 2)
        W = w.reshape(C * T, P)[..., None, None]
        WA, WB = A * W, B * W
        Hjj = WA.reshape(-1, nj).T @ A.reshape(-1, nj) + Jprior.T @ Jprior
        gj = WA.reshape(-1, nj).T @ e.reshape(-1) + Jprior.T @ r[m:]
        Hpp = np.einsum("kpia,kpib->pab", WB, B)
        gp = np.einsum("kpia,kpi->pa", WB, e)
        Hpj = np.stack([WB[:, p].reshape(-1, 3).T @ A[:, p].reshape(-1, nj) for p in range(P)])
        diag_p = np.einsum("pii->pi", Hpp)[:, :, None] * np.eye(3)
        for _ in range(12):
            Y = np.linalg.solve(Hpp + lam * diag_p + 1e-9 * np.eye(3), np.concatenate([Hpj, gp[:, :, None]], 2))
            schur = Hjj + np.diag(lam * np.diag(Hjj) + 1e-12) - np.einsum("pai,paj->ij", Hpj, Y[:, :, :-1])
            dj = -np.linalg.solve(schur, gj - np.einsum("pai,pa->i", Hpj, Y[:, :, -1]))
            dp = -(Y[:, :, -1] + Y[:, :, :-1] @ dj)
            r_new, w_new, cost_new = evaluate(xj + dj, X0 + dp)
            if cost_new < cost:
                break
            lam *= 4
        else:
            break  # no step helps: converged
        gain = (cost - cost_new) / cost
        xj, X0, r, w, cost = xj + dj, X0 + dp, r_new, w_new, cost_new
        lam = max(lam / 5, 1e-9)
        if gain < tol:
            break
    return xj, X0, r[:m].reshape(C, T, P, 2)


def solve_graduated(pb: MVProblem, xj: np.ndarray, X0: np.ndarray, loss: str, f_scale: float, widest: float = 16.0, **kw):
    """solve() with the robust scale brought down to f_scale in steps. Started far from the answer, a tight
    scale ignores most of the good tracks and can settle on a wrong joint; a wide one is pulled by bad tracks."""
    for f in (16.0, 8.0, 4.0, 2.0, 1.0):
        if 1.5 * f_scale < f <= widest:
            xj, X0, _ = solve(pb, xj, X0, loss=loss, f_scale=f, max_iter=30, tol=1e-4)
    return solve(pb, xj, X0, loss=loss, f_scale=f_scale, **kw)


def rms_of(r: np.ndarray, weight: np.ndarray) -> float:
    return float(np.sqrt((r ** 2).sum() / max(1.0, 2 * (weight > 0).sum())))


# ----------------------------------------------------------------------------- better starts
def _joints_of(xj, n):
    J = xj[:NJ * n].reshape(n, NJ)
    w = J[:, :3] / np.linalg.norm(J[:, :3], axis=1, keepdims=True)
    return w, J[:, 3:6] - (J[:, 3:6] * w).sum(1, keepdims=True) * w, np.exp(J[:, 6])


def points_under_links(obs, weight, u, types, joints, chains, rig, loss, f_scale, center, rounds: int = 6):
    """For every point and every link: where the point sits if it is on that link, and how well that explains
    its tracks in all cameras and frames. The joints are held fixed, so each case is a small linear problem
    (triangulation over time), reweighted a few times to shut out bad observations. A still point seen by one
    camera has no measurable depth: it is put on its ray as near as possible to center, the middle of the arm.
    Returns X [L, P, 3] and the robust cost [L, P] per unit of weight (inf where it cannot be placed)."""
    C, T, P, _ = obs.shape
    w, p, g = (torch.as_tensor(a) for a in joints)
    lt = link_transforms(types, w, p, g, chains, torch.as_tensor(u))
    y = np.stack([(np.nan_to_num(obs[c]) - rig[c]["K"][:2, 2]) / rig[c]["K"][[0, 1], [0, 1]] for c in range(C)])
    f = np.array([rig[c]["K"][0, 0] for c in range(C)])
    seen = weight > 0
    min_depth = 0.3 * float(center[2])
    enough = (seen.sum((0, 1)) >= 4)
    Xs, costs = [], []
    for R, t in lt:
        R, t = R.numpy(), t.numpy()
        Rc = np.stack([cam["R"] @ R for cam in rig])  # [C, T, 3, 3]
        tc = np.stack([t @ cam["R"].T + cam["t"] for cam in rig])  # [C, T, 3]
        # y_i * (r_3 X + t_3) - (r_i X + t_i) = 0, divided by the depth to be in pixels
        A = y[..., None] * Rc[:, :, None, None, 2, :] - Rc[:, :, None, :2, :]  # [C, T, P, 2, 3]
        b = tc[:, :, None, :2] - y * tc[:, :, None, 2:3]  # [C, T, P, 2]
        wt = weight.astype(float).copy()
        for _ in range(rounds):
            AtA = np.einsum("ctp,ctpia,ctpib->pab", wt, A, A)
            tr = np.trace(AtA, axis1=1, axis2=2)[:, None, None]
            ridge = 1e-6 * tr + 1e-12
            Atb = np.einsum("ctp,ctpia,ctpi->pa", wt, A, b) + ridge[..., 0] * center
            X = np.linalg.solve(AtA + ridge * np.eye(3), Atb[..., None])[..., 0]
            z = np.einsum("ctj,pj->ctp", Rc[:, :, 2], X) + tc[:, :, None, 2]
            r = (np.einsum("ctpia,pa->ctpi", A, X) - b) / np.maximum(z, min_depth)[..., None]
            c, rw = _robust((r ** 2).sum(-1) * (f[:, None, None] ** 2), loss, f_scale)
            wt = weight * rw / np.maximum(z, min_depth) ** 2
        c = np.where(z > min_depth, c, 1e6)  # a point at the camera itself would fit any track
        cost = (c * weight).sum((0, 1)) / np.maximum(weight.sum((0, 1)), 1e-9)
        ok = enough & np.isfinite(cost) & (cost < 1e5)
        Xs.append(X)
        costs.append(np.where(ok, cost, np.inf))
    return np.array(Xs), np.array(costs)


def start_one_joint(obs, weight, u, joint, X0, kind, rig, loss, f_scale):
    """Fit one joint to its own sweep, from its closed-form start (None if there is none) and, if that is
    missing or leaves a large error, from axes in 14 directions. obs [C, F, P, 2] of the points it moves,
    u [F] its commands. Works from one-camera tracks too, where nothing can be triangulated."""
    seen = weight > 0

    def fit(kind, x):
        pb = MVProblem(obs, weight, u[:, None], [kind], [[], [0]], np.ones(len(X0), int), rig)
        x, X, r = solve(pb, x, X0, max_iter=25, loss=loss, f_scale=4 * f_scale, tol=1e-3)
        x, X, r = solve(pb, x, X, max_iter=25, loss=loss, f_scale=f_scale, tol=1e-3)
        s = (r ** 2).sum(-1)
        return float(_robust(s, loss, f_scale)[0][seen].mean()), kind, x

    best = None
    if joint is not None:
        best = fit(kind, joint)
        if best[0] < f_scale ** 2:  # about what tracking noise alone gives
            return best
    center = X0.mean(0)
    dirs = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                     if abs(a) + abs(b) + abs(c) in (1, 3)], float)
    for d in dirs:
        new = fit("hinge", np.concatenate([d / np.linalg.norm(d), center, [np.log(0.8)]]))
        if best is None or new[0] < 0.8 * best[0]:
            best = new
    return best


# ----------------------------------------------------------------------------- identification
def _ray_point(px, cam, depth):
    """Point on camera cam's ray through pixel px at that camera's depth, in camera 0's frame."""
    K = cam["K"]
    Xc = np.array([(px[0] - K[0, 2]) / K[0, 0], (px[1] - K[1, 2]) / K[1, 1], 1.0]) * depth
    return cam["R"].T @ (Xc - cam["t"])


def _all_chains(st: Structure, n: int) -> list:
    """The links of st, then one for every joint whose link got no points."""
    chains = [list(c) for c in st.chains]
    for k in range(n):
        if not any(c and c[-1] == k for c in chains):
            c, j = [], k
            while j >= 0:
                c.append(j)
                j = int(st.channel_parent[j])
            chains.append(c[::-1])
    return chains


def identify_multiview(tracks: np.ndarray, commands: np.ndarray, sweeps: dict, st: Structure, rig: list,
                       rng: np.random.Generator, visible: np.ndarray | None = None, estimate_rig: bool = False,
                       loss: str = "soft_l1", f_scale: float = 2.0, outlier_px: float = 2.0, ransac_px: float = 6.0,
                       verbose: bool = True, init: KinematicModel | None = None) -> KinematicModel:
    """tracks [C, T, P, 2] of the same P points in C cameras; visible [C, T, P] (bool or 0-1 weight).
    rig: per camera dict(K, R, t), pose relative to camera 0 (X_c = R X_0 + t). With estimate_rig
    only the intrinsics are used and the poses are estimated (the scale is then the camera spacing).
    init: an earlier fit of the same points (from less accurate tracks) to start from, instead of starting over.
    Only for a calibrated rig."""
    C, T, P, _ = tracks.shape
    n = commands.shape[1]
    weight = np.ones((C, T, P)) if visible is None else np.asarray(visible, float)
    vis = weight > 0
    rig = deepcopy(rig)
    if estimate_rig:
        rig = estimate_rig_pose(tracks.reshape(C, T * P, 2), vis.reshape(C, T * P), rig)
    f0 = rig[0]["K"][0, 0]
    moving = np.flatnonzero(st.point_link > 0)

    # ---- Stage A: triangulate, then a robust rigid motion per sweep frame ----
    X = np.stack([triangulate(tracks[:, t], vis[:, t], rig)[0] for t in range(T)])  # [T, P, 3]
    if verbose:
        print(f"  triangulated {np.isfinite(X[0, moving, 0]).mean():.0%} of moving points at home")
    if init is not None:
        types, chains = list(init.types), _all_chains(init, n)
        xj = np.concatenate([np.concatenate([init.w[k], init.p[k], [np.log(init.g[k])]]) for k in range(n)])
        return _fit_all(tracks, commands, st, rig, weight, types, chains, xj, init.point_link.copy(),
                        np.nanmedian(init.X0[init.point_link > 0], axis=0), False, loss, f_scale, outlier_px,
                        verbose, [np.arange(T)], widest=4.0)
    downstream = {k: np.array([i for i in moving if k in st.chains[st.point_link[i]]], int) for k in range(n)}
    votes, bad_votes = np.zeros(P), np.zeros(P)
    stageA = {}
    for k in range(n):
        D = downstream[k]
        us, Rs, ts, pairs = [], [], [], []
        for f in sweeps[k]:
            ok = D[np.isfinite(X[0, D, 0]) & np.isfinite(X[f, D, 0])]
            if len(ok) < 4:
                continue
            tol = ransac_px * np.abs(X[0, ok, 2]) / f0
            R, t, inl = ransac_rigid(X[0, ok], X[f, ok], tol, rng)
            votes[ok] += 1
            bad_votes[ok[~inl]] += 1
            us.append(commands[f, k])
            Rs.append(R)
            ts.append(t)
            pairs.append((X[0, ok[inl]], X[f, ok[inl]]))
        if len(us) >= 2:
            kind, w, p, g = screw_from_motions(np.array(us), np.array(Rs), np.array(ts), pairs)
            stageA[k] = (kind, w, p, g)
            if verbose:
                print(f"  stage A channel {k}: {kind:5s} from {len(us)} rigid motions of {len(D)} points")
    suspect = (votes > 0) & (bad_votes > 0.5 * votes)
    if verbose and suspect.any():
        print(f"  stage A voted out {int(suspect[moving].sum())} bad tracks")
    point_link = st.point_link.copy()
    point_link[suspect] = -1
    moving = np.flatnonzero(point_link > 0)

    # home positions: triangulated, else on the ray of a camera that saw it, at its link's typical depth
    X0 = np.zeros((len(moving), 3))
    for j, i in enumerate(moving):
        if np.isfinite(X[0, i, 0]):
            X0[j] = X[0, i]
            continue
        c = int(np.argmax(vis[:, 0, i]))
        same = [m for m in moving if point_link[m] == point_link[i] and np.isfinite(X[0, m, 0])]
        ref = X[0, same] if same else X[0, moving][np.isfinite(X[0, moving, 0])]
        depth = np.median((ref @ rig[c]["R"].T + rig[c]["t"])[:, 2]) if len(ref) else 1.0
        X0[j] = _ray_point(tracks[c, 0, i], rig[c], depth)

    types, joints = [], []
    for k in range(n):
        if k in stageA:
            kind, w, p, g = stageA[k]
        else:  # too few points seen in two cameras: start from a guess and let stage B sort it out
            kind, w, p, g = "hinge", rng.normal(size=3), np.zeros(3), 0.5
            if len(downstream[k]):
                p = X0[np.isin(moving, downstream[k])].mean(0)
            if verbose:
                print(f"  stage A channel {k}: too few triangulated points, starting from a guess")
        types.append(kind)
        joints.append(np.concatenate([w, p, [np.log(g)]]))
    xj = np.concatenate(joints + ([np.zeros(NR * (C - 1))] if estimate_rig else []))

    # ---- Stage B: bundle adjustment in every camera ----
    wgt = weight[:, :, moving]
    # each joint on its own sweep first: needs no order, and finds joints that stage A could not
    for k in range(n):
        d = np.isin(moving, downstream[k])
        if d.sum() < 3:
            continue
        fr = np.concatenate([[0], np.asarray(sweeps[k], int)])
        o = slice(NJ * k, NJ * (k + 1))
        cost, kind, x = start_one_joint(tracks[:, fr][:, :, moving[d]], wgt[:, fr][:, :, d], commands[fr, k],
                                        xj[o] if k in stageA else None, X0[d], types[k], rig, loss, f_scale)
        types[k], xj[o] = kind, x
        if verbose and k not in stageA:
            print(f"  channel {k}: {kind} found from its own sweep")

    single = np.unique(np.concatenate([[0], *[np.asarray(f, int) for f in sweeps.values()]])).astype(int)
    return _fit_all(tracks, commands, st, rig, weight, types, _all_chains(st, n), xj, point_link,
                    np.median(X0, axis=0) if len(X0) else np.array([0.0, 0.0, 1.0]), estimate_rig, loss, f_scale,
                    outlier_px, verbose, ([single] if len(single) < T else []) + [np.arange(T)])


def _fit_all(tracks, commands, st, rig, weight, types, chains, xj, point_link, center, estimate_rig, loss, f_scale,
             outlier_px, verbose, stages, widest: float = 16.0) -> KinematicModel:
    """Fit all joints and points together from a start xj, on each set of frames in stages. widest: where the
    robust scale starts; smaller = stay closer to the start."""
    C, T, P, _ = tracks.shape
    n = commands.shape[1]

    # Then all joints on the single-joint commands (an error at the base is not carried on through the joints
    # after it), then on all commands. In between, each point goes to the link that explains its tracks best:
    # the structure step can only judge a point by the sweeps in which it was seen.
    wgt_all = weight.copy()

    def _rig_of(xj):
        pb = MVProblem(None, None, None, types, chains, None, rig, estimate_rig)
        return [dict(rig[c], R=R.numpy(), t=t.numpy()) for c, (R, t) in enumerate(_unpack(pb, torch.as_tensor(xj))[4])]

    def place(xj, frames, link):
        Xl, cost = points_under_links(tracks[:, frames], wgt_all[:, frames], commands[frames], types,
                                      _joints_of(xj, n), chains, _rig_of(xj), loss, f_scale, center)
        best = cost.argmin(0)
        now = np.where(link >= 0, cost[np.maximum(link, 0), np.arange(P)], np.inf)
        low = cost.min(0)
        new = np.where(np.isfinite(low) & (low < 0.7 * now) & (now - low > 0.25), best, link)
        # 0.25 px^2: a smaller gain is tracking noise, and would move still points of the base onto the first link
        new[(link < 0) & (low > 4 * f_scale ** 2)] = -1  # fits nowhere
        return new, Xl[np.maximum(new, 0), np.arange(P)]

    for frames in stages:
        for it in range(6):
            new, Xp = place(xj, frames, point_link)
            changed = int((new != point_link).sum())
            if it and not changed:
                break
            point_link = new
            moving = np.flatnonzero((point_link > 0) & (wgt_all[:, frames].sum((0, 1)) > 0))
            X0, wgt = Xp[moving], wgt_all[:, :, moving]
            pb = MVProblem(tracks[:, frames][:, :, moving], wgt[:, frames], commands[frames], types, chains,
                           point_link[moving], rig, estimate_rig)
            xj, X0, r = solve_graduated(pb, xj, X0, loss, f_scale, widest)
            if verbose:
                what = "all commands" if len(frames) == T else "single-joint commands"
                print(f"  stage B, {what}: rms {rms_of(r, wgt[:, frames]):.2f} px, {len(moving)} points, {changed} moved to another link")
    # bad tracks: drop a point's track in one camera if its error there is far above the rest
    seen = (wgt > 0).sum(1)  # [C, P]
    prc = np.sqrt((r ** 2).sum(-1).sum(1) / np.maximum(seen, 1))
    med = np.median(prc[seen > 0])
    bad = (prc > max(outlier_px, 3 * med)) & (seen > 0)
    if bad.any():
        wgt = wgt * ~bad[:, None, :]
        alive = (wgt > 0).any(1).any(0)
        point_link[moving[~alive]] = -1
        moving, X0, wgt = moving[alive], X0[alive], wgt[:, :, alive]
        pb = MVProblem(tracks[:, :, moving], wgt, commands, types, chains, point_link[moving], rig, estimate_rig)
        xj, X0, r = solve(pb, xj, X0, loss=loss, f_scale=f_scale)
        if verbose:
            print(f"  stage B after dropping {int(bad.sum())} bad camera tracks: rms {rms_of(r, wgt):.2f} px, "
                  f"{len(moving)} points")

    w, p, g, _, cams = _unpack(pb, torch.as_tensor(xj))
    out_rig = [dict(rig[c], R=R.detach().numpy(), t=t.detach().numpy()) for c, (R, t) in enumerate(cams)]
    X0full = np.full((P, 3), np.nan)
    X0full[moving] = X0
    K0 = rig[0]["K"]
    used = [li for li in range(len(chains)) if li < len(st.chains) or (point_link == li).any()]
    renum = {li: i for i, li in enumerate(used)}
    point_link, chains = np.array([renum.get(int(li), -1) for li in point_link]), [chains[li] for li in used]
    return KinematicModel(types, w.detach().numpy(), p.detach().numpy(), g.detach().numpy(), float(K0[0, 0]),
                          K0[:2, 2].copy(), X0full, point_link, chains, st.channel_parent,
                          rig=out_rig, metric=not estimate_rig)
