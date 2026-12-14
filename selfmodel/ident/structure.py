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
    point_link: np.ndarray  # link index per point (0 = static base)
    link_signature: list  # frozenset of channels per link
    link_joint: list  # channel that drives each link (-1 for base)
    channel_parent: np.ndarray  # parent channel per channel (-1 = attached to base)
    chains: list  # per link: channels from root to leaf
    inactive: list  # channels that moved nothing


def discover(tracks: np.ndarray, sweeps: dict, home: int = 0, thresh_px: float = 3.0,
             min_frac: float = 0.03) -> Structure:
    n = len(sweeps)
    P = tracks.shape[1]
    disp = np.zeros((n, P))
    for k, frames in sweeps.items():
        disp[k] = np.linalg.norm(tracks[frames] - tracks[home][None], axis=-1).max(axis=0)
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

    n_moved = moved.sum(axis=1)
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
