"""Check the joint order of a serial arm against the commands that move several joints at once.

The structure step orders joints by which points move with which channel. With a real tracker
that evidence can be thin: on a UR arm the first link is a smooth cylinder turning about its own
axis, so its points hardly seem to move, and the base and shoulder joints can come out swapped.

The random commands settle it. A joint's axis and gain can be fitted from its own sweep without
knowing the order, but when two joints move together the order changes where everything beyond them
ends up. So: fit on the sweeps only, then keep the order that best predicts the random commands.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .kinematics import KinematicModel
from .structure import Structure


def _chain(st: Structure) -> list:
    """Channels base to tip."""
    parent = st.channel_parent.tolist()
    order, k = [], -1
    while k in parent:
        k = parent.index(k)
        order.append(k)
    return order


def refine_order(model: KinematicModel, st: Structure, tracks: np.ndarray, visible: np.ndarray | None,
                 commands: np.ndarray, sweeps: dict, frames, min_gain: float = 0.1, thresh_px: float = 3.0,
                 verbose: bool = True) -> list:
    """model: fitted on the sweeps only. frames: the multi-joint commands to test on. tracks [C, T, P, 2].
    Swaps neighbouring joints while that lowers the median pixel error by more than min_gain (a share).
    Two joints are compared on points that moved more than thresh_px in both of their sweeps. Returns the channels, base to tip."""
    order = _chain(st)
    frames = np.asarray(frames)
    if len(frames) == 0:
        return order
    vis = np.ones(tracks.shape[:3], bool) if visible is None else np.asarray(visible) > 0
    placed = np.isfinite(model.X0[:, 0]) & (model.point_link > 0)
    depth = np.array([len(model.chains[max(li, 0)]) for li in model.point_link])

    moved = {}
    for k, fr in sweeps.items():
        d = np.linalg.norm(np.nan_to_num(tracks[:, fr] - tracks[:, :1]), axis=-1)
        moved[k] = np.where(vis[:, fr] & vis[:, :1], d, 0.0).max(axis=(0, 1)) > thresh_px

    def error(ch, pts):
        chains = [ch[:i] for i in range(len(ch) + 1)]
        m = replace(model, chains=chains, point_link=np.where(placed, depth, 0))
        e = []
        for c in range(len(tracks)):
            ok = vis[c][frames][:, pts]
            pred = m.predict_pixels(commands[frames], cam=c)[:, pts]
            e.append(np.linalg.norm(pred - tracks[c][frames][:, pts], axis=-1)[ok])
        e = np.concatenate(e)
        return float(np.median(e)) if len(e) else np.inf

    for _ in range(len(order)):
        best = None
        for i in range(len(order) - 1):
            pts = np.flatnonzero(placed & (depth >= i + 2) & moved[order[i]] & moved[order[i + 1]])
            if len(pts) < 3:
                continue
            swapped = order[:i] + [order[i + 1], order[i]] + order[i + 2:]
            now, new = error(order, pts), error(swapped, pts)
            if new < (1 - min_gain) * now and (best is None or new / now < best[0]):
                best = (new / now, swapped, now, new, i)
        if best is None:
            break
        if verbose:
            print(f"  joint order: swapped joints {best[4] + 1} and {best[4] + 2}, error on multi-joint commands "
                  f"{best[2]:.1f} -> {best[3]:.1f} px")
        order = best[1]
    return order
