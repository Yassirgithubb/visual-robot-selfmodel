"""Discover links and the kinematic tree from one-channel sweeps.

Idea: when command channel k moves, every point downstream of the joint it drives
moves. So joint j sits above joint k in the tree when the points that k moves are also
moved by j, while some points that j moves stay still under k. Each point then belongs to
the link whose chain of joints best matches the set of channels that move it.

"Moves" is judged against the tracking noise, with three answers: yes, no and unsure. On real
arms a roll joint often points straight at the wrist, so everything past it moves only a pixel
or two when it turns. A single yes/no threshold then splits such links at random and can swap
the order of two joints; unsure points are not allowed to vote or to be placed on a doubtful link.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Structure:
    point_link: np.ndarray  # link index per point (0 = static base, -1 = could not be placed)
    link_signature: list  # frozenset of channels per link
    link_joint: list  # channel that drives each link (-1 for base)
    channel_parent: np.ndarray  # parent channel per channel (-1 = attached to base)
    chains: list  # per link: channels from root to leaf
    inactive: list  # channels that moved nothing


def sweep_motion(tracks: np.ndarray, commands: np.ndarray, sweeps: dict, vis: np.ndarray, home: int):
    """One camera. Per channel and point: linear image motion over the sweep (px at full command, [n, P]),
    whether it could be measured [n, P], and the standard error of that number for a typical point (px).

    Fitting a line over the whole sweep averages the tracking noise and does not lean on the home frame."""
    n, P = len(sweeps), tracks.shape[1]
    amp, known, res2, dof = np.zeros((n, P)), np.zeros((n, P), bool), np.zeros(P), np.zeros(P)
    Suu = []
    for k, frames in sweeps.items():
        fr = [home] + list(frames)
        u = commands[fr, k]
        y = np.nan_to_num(tracks[fr])
        A = np.stack([np.ones_like(u), u, u ** 2], axis=1)
        w = vis[fr].astype(float)
        G = np.einsum("tp,ta,tb->pab", w, A, A)
        ok = (w.sum(0) >= 4) & (np.linalg.cond(G) < 1e4)
        X = np.zeros((P, 3, 2))
        X[ok] = np.linalg.solve(G[ok], np.einsum("tp,ta,tpc->pac", w, A, y)[ok])
        amp[k], known[k] = np.linalg.norm(X[:, 1], axis=-1), ok
        r = y - np.einsum("ta,pac->tpc", A, X)
        res2 += np.where(ok, (w[..., None] * r ** 2).sum((0, 2)), 0.0)
        dof += np.where(ok, 2 * (w.sum(0) - 3), 0.0)
        Suu.append((u ** 2).sum())
    good = dof > 0
    sigma = np.sqrt(np.median(res2[good] / dof[good])) if good.any() else 0.0
    return amp, known, float(sigma / np.sqrt(np.mean(Suu)))


def discover(tracks: np.ndarray, sweeps: dict, home: int = 0, thresh_px: float = 3.0,
             visible: np.ndarray | None = None, commands: np.ndarray | None = None,
             min_points: int = 2, serial: bool = False,
             order: list | None = None) -> Structure:
    """tracks [T, P, 2], or [C, T, P, 2] for C cameras watching the same points.
    visible [T, P] (or [C, T, P]): tracker visibility. A point not seen in some channel's sweep cannot be
    placed and gets link -1 (left out of the fit). commands [T, n]: the commands sent; if left out,
    each sweep is taken to have evenly spaced levels, as excite.schedule makes them.

    A point moves with a channel if, in any camera, it is displaced by more than thresh_px in some frame or
    its linear motion over the sweep is well above the noise: a motion along one camera's line of sight is
    plain to see in another. It stays still if no camera that saw it comes close to that.

    serial: the robot is known to be one chain with a joint per channel (a 6 DOF arm has 6). Every channel
    then gets a place in that chain, even if few or no visible points show its motion: a joint that moves
    nothing visible must be the last one. order: that chain, base to tip, when it is already known
    (see ident/order.py); only the points are then placed."""
    if tracks.ndim == 3:
        tracks = tracks[None]
        visible = None if visible is None else visible[None]
    n = len(sweeps)
    C, T, P, _ = tracks.shape
    vis = np.ones(tracks.shape[:3], bool) if visible is None else visible.astype(bool)
    if commands is None:
        commands = np.zeros((T, n))
        for k, fr in sweeps.items():
            lv = np.linspace(-1, 1, len(fr) + 1 if len(fr) % 2 == 0 else len(fr))
            commands[fr, k] = lv[np.abs(lv) > 1e-9][:len(fr)]
    moved, near, seen_in = np.zeros((n, P), bool), np.zeros((n, P), bool), np.zeros((n, P), bool)
    z = np.zeros((n, P))  # linear motion in units of its standard error, worst camera
    for c in range(C):
        amp, known, se = sweep_motion(tracks[c], commands, sweeps, vis[c], home)
        lo = max(3.5 * se, 0.1)  # a still point exceeds this about once in 500
        z = np.maximum(z, np.where(known, amp / max(se, 1e-9), 0.0))
        for k, frames in sweeps.items():
            d = np.linalg.norm(np.nan_to_num(tracks[c, frames] - tracks[c, home][None]), axis=-1)
            d = np.where(vis[c, frames] & vis[c, home], d, 0.0).max(axis=0)
            seen_k = vis[c, frames].any(axis=0) & vis[c, home]
            seen_in[k] |= seen_k
            moved[k] |= seen_k & ((d > thresh_px) | (known[k] & (amp[k] > 2 * lo)))
            # too few frames for a line: call it still only if it hardly left its home position
            near[k] |= seen_k & np.where(known[k], amp[k] >= lo, d > 0.5 * thresh_px)
    seen = seen_in.all(axis=0)
    still = seen & ~moved & ~near
    moved &= seen

    active = [k for k in range(n) if moved[k].sum() >= min_points]
    count = moved.sum(axis=1)
    # only[j, k]: evidence that j moves something k does not, i.e. a vote from each point that moves with
    # j and stays still under k. The vote fades with the point's motion under k: points on a link beyond
    # k but near k's axis move a little, points on a link before k do not move at all.
    only = moved.astype(float) @ (still * np.exp(-z ** 2 / 4)).T

    def above(j, k):
        """Is joint j an ancestor of joint k?"""
        if (~still[j] & moved[k]).sum() <= 0.3 * count[k]:
            return False  # k moves mostly points that j does not: separate branches (or j is below k)
        return (only[j, k], count[j], -j) > (only[k, j], count[k], -k)

    anc = {k: [j for j in active if j != k and above(j, k)] for k in active}
    channel_parent = -np.ones(n, dtype=int)
    for k in active:
        up = [j for j in anc[k] if len(anc[j]) < len(anc[k])]
        if up:
            channel_parent[k] = max(up, key=lambda j: (len(anc[j]), -count[j]))
    if serial or order is not None:
        def first(j, k):
            return (only[j, k], count[j], -j) > (only[k, j], count[k], -k)

        wins = {j: sum(first(j, k) for k in range(n) if k != j) for j in range(n)}
        if order is None:
            order = sorted(range(n), key=lambda j: (j not in active, -wins[j], -count[j]))
        order = [int(k) for k in order]
        channel_parent[order] = [-1] + order[:-1]
        anc = {k: order[:i] for i, k in enumerate(order)}
    chains = [[]]
    for k in sorted(active, key=lambda k: (len(anc[k]), k)):
        chain, j = [], k
        while j >= 0:
            chain.append(j)
            j = channel_parent[j]
        chains.append(chain[::-1])

    # Place each point on the link whose chain explains its motion best. Moving with a joint outside the
    # chain counts most; staying still under a joint in the chain can just mean the point is near that axis.
    inside = np.array([[k in c for k in range(n)] for c in chains])
    cost = 3.0 * (~inside[:, :, None] & moved[None]).sum(1) + 1.0 * (inside[:, :, None] & still[None]).sum(1)
    cost += 1e-3 * np.array([len(c) for c in chains])[:, None]
    point_link = cost.argmin(axis=0)
    # Unsure whether the point also moves with a joint further out: it may belong to that link.
    unsure = ~moved & ~still
    doubtful = np.zeros(P, bool)
    for li, c in enumerate(chains):
        below = [k for k in active if k not in c and channel_parent[k] == (c[-1] if c else -1)]
        on = point_link == li
        bad = on & unsure[below].any(axis=0) if below else np.zeros(P, bool)
        if (on & ~bad & seen).sum() >= 3:
            doubtful |= bad
    point_link[~seen | doubtful] = -1

    # Links that own no point are left out; their joints stay in the chains of the links beyond them.
    keep = [li for li in range(len(chains)) if li == 0 or (point_link == li).any()]
    renum = {li: i for i, li in enumerate(keep)}
    point_link = np.array([renum.get(li, -1) for li in point_link])
    chains = [chains[li] for li in keep]
    inactive = [k for k in range(n) if k not in active]
    return Structure(point_link, [frozenset(c) for c in chains], [c[-1] if c else -1 for c in chains],
                     channel_parent, chains, inactive)
