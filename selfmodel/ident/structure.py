"""Discover links and the kinematic tree from one-channel sweeps.

Idea: when command channel k moves, every point downstream of the joint it drives
moves. Each point's set of "channels that move it" is its signature; points with the
same signature form one rigid link. The channel in a signature that moves the fewest
points is the joint that drives that link; removing it gives the parent link.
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


def discover(tracks: np.ndarray, sweeps: dict, home: int = 0, thresh_px: float = 3.0,
             min_frac: float = 0.03, visible: np.ndarray | None = None) -> Structure:
    """tracks [T, P, 2], or [C, T, P, 2] for C cameras watching the same points.
    visible [T, P] (or [C, T, P]): tracker visibility. A point not seen in some channel's sweep
    cannot be placed and gets link -1 (left out of the fit). With several cameras a point counts
    as moved when it moved in any camera that saw it: a motion along one camera's line of sight
    is plain to see in another."""
    if tracks.ndim == 3:
        tracks = tracks[None]
        visible = None if visible is None else visible[None]
    n = len(sweeps)
    C, _, P, _ = tracks.shape
    vis = np.ones(tracks.shape[:3], bool) if visible is None else visible.astype(bool)
    disp = np.zeros((n, P))
    seen = np.ones(P, bool)
    for k, frames in sweeps.items():
        seen_k = np.zeros(P, bool)
        for c in range(C):
            d = np.linalg.norm(np.nan_to_num(tracks[c, frames] - tracks[c, home][None]), axis=-1)
            d = np.where(vis[c, frames] & vis[c, home], d, 0.0)
            disp[k] = np.maximum(disp[k], d.max(axis=0))
            seen_k |= vis[c, frames].any(axis=0) & vis[c, home]
        seen &= seen_k
    moved = disp > thresh_px

    sigs = [frozenset(np.flatnonzero(moved[:, i]).tolist()) for i in range(P)]
    counts = {}
    for s in sigs:
        counts[s] = counts.get(s, 0) + 1
    keep = [s for s, c in counts.items() if c >= max(2, min_frac * P)]
    # Points near a joint axis barely move; snap rare signatures to the closest kept one.
    def nearest(s):
        return min(keep, key=lambda k: (len(s ^ k), -counts[k]))
    sigs = [s if s in keep else nearest(s) for s in sigs]
    keep = sorted(set(sigs), key=len)
    if frozenset() not in keep:
        keep = [frozenset()] + keep
    link_index = {s: i for i, s in enumerate(keep)}
    point_link = np.array([link_index[s] for s in sigs])
    point_link[~seen] = -1

    n_moved = moved[:, seen].sum(axis=1)
    link_joint = [-1]
    for s in keep[1:]:
        link_joint.append(min(s, key=lambda k: n_moved[k]))
    # parent channel: the driving joint of the parent link (signature minus driver)
    channel_parent = -np.ones(n, dtype=int)
    for s, j in zip(keep[1:], link_joint[1:]):
        parent_sig = s - {j}
        if parent_sig and parent_sig in link_index:
            channel_parent[j] = link_joint[link_index[parent_sig]]
        elif parent_sig:
            # parent link had no points of its own; use the most distal channel in it
            channel_parent[j] = min(parent_sig, key=lambda k: n_moved[k])
    chains = []
    for li, s in enumerate(keep):
        chain = []
        j = link_joint[li]
        while j >= 0:
            chain.append(j)
            j = channel_parent[j]
        chains.append(chain[::-1])
    inactive = [k for k in range(n) if n_moved[k] == 0]
    return Structure(point_link, keep, link_joint, channel_parent, chains, inactive)
