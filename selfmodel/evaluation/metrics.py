"""Score an identified model against the simulator's ground truth.

Monocular video gives geometry only up to one global scale, so the estimate is
first scaled to best match the true home positions of the tracked points. On a
real robot one known length plays this role.
"""

from __future__ import annotations

import numpy as np

from ..control.reach import open_loop_ik, visual_servo
from ..ident.export import dh_forward, dh_parameters, longest_chain, tip_point_index


def best_scale(model, gt) -> float:
    m = ~np.isnan(model.X0[:, 0])
    a, b = model.X0[m], gt["points_cam"][m]
    return float((a * b).sum() / (a * a).sum())


def geometry_errors(model, gt, structure) -> dict:
    """A metric model (calibrated stereo rig) is scored as it is, with no help from the true scale;
    scale_err_pct then says how far its own scale is off."""
    s_fit = best_scale(model, gt)
    s = 1.0 if model.metric else s_fit
    n = len(model.types)
    rows = []
    for k in range(n):
        w_true, a_true = gt["axes"][k], gt["anchors"][k]
        ang = float(np.degrees(np.arccos(np.clip(model.w[k] @ w_true, -1, 1))))
        if gt["types"][k] == "hinge":
            v = a_true - model.p[k] * s
            pos = float(np.linalg.norm(v - (v @ model.w[k]) * model.w[k]))
        else:
            pos = float("nan")
        g_est = model.g[k] * (s if model.types[k] == "slide" else 1.0)
        rows.append(dict(
            channel=k, type_true=gt["types"][k], type_est=model.types[k],
            axis_err_deg=ang, axis_pos_err_pct=100 * pos / gt["arm_length"],
            gain_err_pct=100 * abs(g_est - gt["gains"][k]) / gt["gains"][k],
        ))
    return dict(
        scale=s, metric=bool(model.metric), scale_err_pct=100 * abs(s_fit - 1) if model.metric else float("nan"),
        joints=rows,
        tree_correct=bool(np.array_equal(structure.channel_parent, gt["channel_parent"])),
        types_correct=all(r["type_true"] == r["type_est"] for r in rows),
        focal_err_pct=100 * abs(model.f - gt["K"][0, 0]) / gt["K"][0, 0],
        max_axis_err_deg=max(r["axis_err_deg"] for r in rows),
        max_axis_pos_err_pct=float(np.nanmax([r["axis_pos_err_pct"] for r in rows] + [0.0])),
    )


def holdout_prediction(model, robot, rng, n: int = 20) -> tuple:
    """RMS and median pixel error of predicted vs actual points on commands not used for fitting."""
    m = model.point_link > 0
    errs = []
    for _ in range(n):
        u = rng.uniform(-1, 1, len(model.types))
        robot.command(u)
        obs = robot.observe(noise=False)
        pred = model.predict_pixels(u)[0]
        errs.append(((pred[m] - obs[m]) ** 2).sum(-1))
    e2 = np.concatenate(errs)
    return float(np.sqrt(np.mean(e2))), float(np.sqrt(np.median(e2)))


def dh_consistency(model, rng, n: int = 20) -> float:
    """Max distance (relative units) between DH and PoE tool positions over random commands."""
    rows, bf, tip = dh_parameters(model)
    chain = longest_chain(model)
    worst = 0.0
    for _ in range(n):
        u = rng.uniform(-1, 1, len(model.types))
        q = [model.g[k] * u[k] for k in chain]
        p_dh = dh_forward(rows, q)[:3, 3]
        p_poe = bf.point(model.predict_points(u)[0, tip])
        worst = max(worst, float(np.linalg.norm(p_dh - p_poe)))
    return worst


def reaching(model, robot, rng, n: int = 20, servo_steps: int = 4) -> dict:
    chain = longest_chain(model)
    tip = tip_point_index(model, chain)
    open_errs, closed_errs = [], []
    for _ in range(n):
        u_true = rng.uniform(-0.9, 0.9, len(model.types))
        robot.command(u_true)
        target = robot.observe(noise=False)[tip]
        u = open_loop_ik(model, tip, target, rng)
        robot.command(u)
        open_errs.append(float(np.linalg.norm(robot.observe(noise=False)[tip] - target)))
        _, errs = visual_servo(robot, model, tip, target, u, steps=servo_steps)
        closed_errs.append(errs[-1])
    return dict(open_loop_px_median=float(np.median(open_errs)), open_loop_px_max=float(np.max(open_errs)),
                closed_loop_px_median=float(np.median(closed_errs)), closed_loop_px_max=float(np.max(closed_errs)))
