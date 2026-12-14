"""Reach a pixel target with the identified model.

open_loop_ik: solve for commands with the model only, then send them once.
visual_servo: start from the open-loop answer, then correct with the observed
error and the model's image Jacobian (a few steps).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from ..ident.kinematics import KinematicModel


def tip_pixel(model: KinematicModel, tip: int, u: np.ndarray) -> np.ndarray:
    return model.predict_pixels(np.atleast_2d(u))[0, tip]


def image_jacobian(model: KinematicModel, tip: int, u: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    base = tip_pixel(model, tip, u)
    J = np.zeros((2, len(u)))
    for k in range(len(u)):
        du = np.zeros(len(u))
        du[k] = eps
        J[:, k] = (tip_pixel(model, tip, u + du) - base) / eps
    return J


def open_loop_ik(model: KinematicModel, tip: int, target: np.ndarray, rng: np.random.Generator,
                 n_starts: int = 6, bound: float = 1.0, reg: float = 0.5) -> np.ndarray:
    """Commands whose predicted tip pixel hits `target`. reg (px per command unit) picks
    the smallest-command answer among the many a redundant arm has."""
    n = len(model.types)
    best = None
    for s in range(n_starts):
        u0 = np.zeros(n) if s == 0 else rng.uniform(-bound, bound, n)
        fun = lambda u: np.concatenate([tip_pixel(model, tip, u) - target, reg * u])
        sol = least_squares(fun, u0, bounds=(-bound, bound), max_nfev=100)
        err = np.linalg.norm(sol.fun[:2])
        if best is None or err < best[0] - 1e-6:
            best = (err, sol.x)
    return best[1]


def visual_servo(robot, model: KinematicModel, tip: int, target: np.ndarray, u: np.ndarray,
                 steps: int = 4, gain: float = 0.8, damping: float = 1.0, bound: float = 1.0,
                 deadband_px: float = 1.5):
    """Closed loop: observe the tip, step the commands by a damped least-squares Jacobian update.
    Errors inside the deadband are left alone so tracking noise is not chased."""
    errs = []
    for _ in range(steps):
        robot.command(u)
        e = target - robot.observe()[tip]
        errs.append(float(np.linalg.norm(e)))
        if errs[-1] < deadband_px:
            break
        J = image_jacobian(model, tip, u)
        du = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(2), e)
        u = np.clip(u + gain * du, -bound, bound)
    robot.command(u)
    errs.append(float(np.linalg.norm(target - robot.observe(noise=False)[tip])))
    return u, errs
