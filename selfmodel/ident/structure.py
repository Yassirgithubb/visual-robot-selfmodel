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
    """Per channel and point: linear image motion over the sweep (px at full command, [n, P]), and the
    standard error of that number for a typical point (px).

    Fitting a line over the whole sweep averages the tracking noise and does not lean on the home frame."""
    n, P = len(sweeps), tracks.shape[1]
    amp, res2, dof = np.zeros((n, P)), np.zeros(P), np.zeros(P)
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
        amp[k] = np.linalg.norm(X[:, 1], axis=-1)
        r = y - np.einsum("ta,pac->tpc", A, X)
        res2 += np.where(ok, (w[..., None] * r ** 2).sum((0, 2)), 0.0)
        dof += np.where(ok, 2 * (w.sum(0) - 3), 0.0)
        Suu.append((u ** 2).sum())
    good = dof > 0
    sigma = np.sqrt(np.median(res2[good] / dof[good])) if good.any() else 0.0
    return amp, float(sigma / np.sqrt(np.mean(Suu)))


def discover(tracks: np.ndarray, sweeps: dict, home: int = 0, thresh_px: float = 3.0,
             visible: np.ndarray | None = None, commands: np.ndarray | None = None,
             min_points: int = 2) -> Structure:
    """visible [T, P]: tracker visibility. A point not seen in some channel's sweep cannot be
    placed and gets link -1 (left out of the fit). commands [T, n]: the commands sent; if left out,
    each sweep is taken to have evenly spaced levels, as excite.schedule makes them.

    A point moves with a channel if it is displaced by more than thresh_px in some frame, or if its
    linear motion over the sweep is well above the noise. It stays still if neither comes close."""
    n = len(sweeps)
    P = tracks.shape[1]
    vis = np.ones(tracks.shape[:2], bool) if visible is None else visible.astype(bool)
    if commands is None:
        commands = np.zeros((len(tracks), n))
        for k, fr in sweeps.items():
            lv = np.linspace(-1, 1, len(fr) + 1 if len(fr) % 2 == 0 else len(fr))
            commands[fr, k] = lv[np.abs(lv) > 1e-9][:len(fr)]
    disp = np.zeros((n, P))
    seen = np.ones(P, bool)
    for k, frames in sweeps.items():
        d = np.linalg.norm(np.nan_to_num(tracks[frames] - tracks[home][None]), axis=-1)
        d = np.where(vis[frames], d, 0.0)
        disp[k] = d.max(axis=0)
        seen &= vis[frames].any(axis=0) & vis[home]
    amp, se = sweep_motion(tracks, commands, sweeps, vis, home)
    lo = max(3.5 * se, 0.1)  # a still point exceeds this about once in 500
    still = (amp < lo) & (disp < thresh_px)
    moved = (disp > thresh_px) | (amp > 2 * lo)
    moved, still = moved & seen, still & seen

    active = [k for k in range(n) if moved[k].sum() >= min_points]
    count = moved.sum(axis=1)
    # only[j, k]: points that clearly move with j and clearly stay still under k
    only = (moved.astype(int) @ still.T.astype(int))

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
