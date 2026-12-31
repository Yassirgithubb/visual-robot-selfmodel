"""Last checks on a fitted two-camera model, once the tracks are as exact as they get.

Both use tracks and commands only:
- the joint order is checked again. The first check runs on the first tracking pass, where few points may move
  clearly with both joints of a pair;
- links whose points pull their joint aside are left out. A link that is a smooth cylinder turning about its own axis
  (the iiwa's first and fifth, the Panda's fifth) looks almost still: the tracker follows 10 to 60 % of its motion,
  always short. The links after it show the same joint properly. So the model is refitted without one link at a time;
  the best refit is kept if it predicts the held-out commands clearly better, and then the rest are tried again.
  The last link always stays: nothing after it could show its joint.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

import numpy as np

from .kinematics import KinematicModel
from .order import refine_order, _chain
from .structure import Structure


def held_out_error(model: KinematicModel, tracks, visible, commands, n_fit: int, points=None) -> float:
    """Median pixel error on the commands from n_fit on, over the placed points (or only those in points)."""
    ok_p = np.isfinite(model.X0[:, 0]) & (model.point_link > 0)
    if points is not None:
        ok_p &= points
    e = []
    for c in range(len(tracks)):
        ok = (np.asarray(visible[c, n_fit:]) > 0) & ok_p[None]
        e.append(np.linalg.norm(model.predict_pixels(commands[n_fit:], cam=c) - tracks[c, n_fit:], axis=-1)[ok])
    e = np.concatenate(e)
    return float(np.median(e)) if len(e) else np.inf


def reorder(model: KinematicModel, order: list) -> KinematicModel:
    """The same joints in another order along the arm. A point keeps its place in the chain (after how many joints)."""
    depth = np.array([len(c) for c in model.chains])
    parent = -np.ones(len(order), int)
    parent[order[1:]] = order[:-1]
    link = np.where(model.point_link > 0, depth[np.maximum(model.point_link, 0)], model.point_link)
    return replace(model, chains=[order[:i] for i in range(len(order) + 1)], point_link=link, channel_parent=parent)


def finish(model: KinematicModel, st: Structure, tracks: np.ndarray, visible: np.ndarray, weight: np.ndarray,
           commands: np.ndarray, sweeps: dict, n_fit: int, fit: Callable, find_structure: Callable,
           min_drop: float = 0.03, verbose: bool = True):
    """tracks, visible, weight [C, T, P(, 2)]: the final ones. The commands from n_fit on are held out.
    fit(st, weight, init) refits from a model; find_structure(order) places the points for a known joint order.
    Returns the model, its structure and what was done."""
    sharp = weight > 0.5
    if not sharp[:, n_fit:].any():
        sharp = visible
    n_sweep = 1 + sum(len(v) for v in sweeps.values())
    done = dict(reordered=False, links_left_out=[])
    now = _chain(st)
    order = refine_order(model, st, tracks, visible, commands, sweeps, range(n_sweep, n_fit), verbose=verbose)
    if order != now:
        st = find_structure(order)
        model = fit(st, weight, reorder(model, order))
        done["reordered"] = True

    done["heldout_px"] = []
    weight = weight.copy()
    while n_fit < len(commands):
        depth = np.array([len(c) for c in model.chains])[np.maximum(model.point_link, 0)]
        placed = (model.point_link > 0) & np.isfinite(model.X0[:, 0])
        best = None
        for d in range(1, len(order)):
            out = placed & (depth == d)
            if not out.any() or not (placed & (depth > d)).any():
                continue
            w = np.where(out, 0.0, weight)
            m2 = fit(st, w, model)
            m2.point_link[out] = -1
            both = placed & ~out & (m2.point_link > 0) & np.isfinite(m2.X0[:, 0])  # compared on the same points
            a, b = (held_out_error(m, tracks, sharp, commands, n_fit, both) for m in (model, m2))
            if verbose:
                print(f"  without the {int(out.sum())} points on link {d}: held-out {a:.2f} -> {b:.2f} px")
            if b < (1 - min_drop) * a and (best is None or b / a < best[0]):
                best = (b / a, d, m2, w, a, b)
        if best is None:
            break
        _, d, model, weight, a, b = best
        done["links_left_out"].append(d)
        done["heldout_px"].append([a, b])
        if verbose:
            print(f"  link {d} left out")
    return model, st, done


def well_seen(visible: np.ndarray, weight: np.ndarray, share: float = 0.1) -> np.ndarray:
    """[P] which points every camera sees clearly in at least this share of the commands."""
    return ((visible > 0) & (weight > 0.5)).mean(1).min(0) >= share
