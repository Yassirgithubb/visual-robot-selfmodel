"""Last checks on a fitted two-camera model, once the tracks are as exact as they get.

Both use tracks and commands only:
- the joint order is checked again. The first check runs on the first tracking pass, where few points may move
  clearly with both joints of a pair;
- the model is refitted without the points on the first link. That link is often a smooth cylinder turning about its
  own axis: the tracker then follows only part of its motion, always short in the same direction, which pulls the first
  joint aside. The refit is kept only if it predicts the held-out commands better.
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
    done = dict(reordered=False, first_link_left_out=False)
    now = _chain(st)
    order = refine_order(model, st, tracks, visible, commands, sweeps, range(n_sweep, n_fit), verbose=verbose)
    if order != now:
        st = find_structure(order)
        model = fit(st, weight, reorder(model, order))
        done["reordered"] = True

    depth = np.array([len(c) for c in model.chains])
    first = (model.point_link > 0) & (depth[np.maximum(model.point_link, 0)] == 1)
    rest = (model.point_link > 0) & ~first
    if first.any() and rest.any() and n_fit < len(commands):
        m2 = fit(st, np.where(first, 0.0, weight), model)
        m2.point_link[first] = -1
        both = rest & (m2.point_link > 0) & np.isfinite(model.X0[:, 0]) & np.isfinite(m2.X0[:, 0])
        a, b = (held_out_error(m, tracks, sharp, commands, n_fit, both) for m in (model, m2))
        done.update(heldout_px=a, heldout_px_without_first_link=b)
        if b < (1 - min_drop) * a:
            model = m2
            done["first_link_left_out"] = True
        if verbose:
            print(f"  without the {int(first.sum())} points on the first link: held-out {a:.2f} -> {b:.2f} px, "
                  f"{'kept' if done['first_link_left_out'] else 'not kept'}")
    return model, st, done


def well_seen(visible: np.ndarray, weight: np.ndarray, share: float = 0.1) -> np.ndarray:
    """[P] which points every camera sees clearly in at least this share of the commands."""
    return ((visible > 0) & (weight > 0.5)).mean(1).min(0) >= share
