"""Drop impossible poses from a command schedule: the arm going through the floor or through itself.

A real arm can't be commanded there (it would hit the table or itself and stop), so the simulated
video shouldn't show it either. Each command and the straight joint-space path to it from the
previous kept command are checked with MuJoCo's collision detection, switched on only for the check
(rendering and the rest of the simulation keep contacts off). Contacts that already exist at the
home pose (a link resting on its neighbour's joint ball, the base on the floor) are allowed up to the
depth they have at home.

On a real setup the same filter is a safety limit the user sets (keep the gripper above the table)
or simply the robot stopping on contact; it uses no knowledge the fit gets to see.
"""
from __future__ import annotations

import mujoco
import numpy as np


class Feasibility:
    def __init__(self, robot, tol: float = 0.003, path_checks: int = 6):
        self.robot, self.tol, self.path_checks = robot, tol, path_checks
        m = robot.model
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.data = mujoco.MjData(m)
        self.home = {}
        self.home = self._pairs(robot.joint_targets(np.zeros(robot.n)))

    def _pairs(self, q) -> dict:
        m, d = self.robot.model, self.data
        saved = [a.copy() for a in (m.geom_contype, m.geom_conaffinity, m.body_contype, m.body_conaffinity)]
        try:
            for a in (m.geom_contype, m.geom_conaffinity, m.body_contype, m.body_conaffinity):
                a[:] = 1
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            out = {}
            for c in d.contact[:d.ncon]:
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                key = (min(c.geom1, c.geom2), max(c.geom1, c.geom2)) if b1 != b2 else None
                if key is None:
                    continue
                out[key] = min(out.get(key, 0.0), float(c.dist))
            return out
        finally:
            for a, b in zip((m.geom_contype, m.geom_conaffinity, m.body_contype, m.body_conaffinity), saved):
                a[:] = b

    def ok_pose(self, q) -> bool:
        for key, dist in self._pairs(q).items():
            if dist < self.home.get(key, 0.0) - self.tol:
                return False
        return True

    def ok_move(self, u_from, u_to) -> bool:
        qa, qb = self.robot.joint_targets(u_from), self.robot.joint_targets(u_to)
        return all(self.ok_pose(qa + s * (qb - qa)) for s in np.linspace(0, 1, self.path_checks + 1)[1:])


def make_feasible(robot, commands: np.ndarray, rng: np.random.Generator, first_random: int,
                  tries: int = 50) -> tuple[np.ndarray, dict]:
    """Return a copy of commands where every pose and every move to it is possible.

    Sweep commands (index < first_random) keep their joint and sign and are pulled toward zero until
    possible. Random commands are drawn again (same range) up to `tries` times, then pulled toward
    zero. Stats: how many of each were changed."""
    f = Feasibility(robot)
    cmds = np.array(commands, float)
    stats = dict(sweep_shrunk=0, random_redrawn=0, random_shrunk=0)
    amp = float(np.abs(cmds).max()) or 1.0
    prev = cmds[0]
    for i in range(1, len(cmds)):
        u = cmds[i]
        if not f.ok_move(prev, u):
            fixed = None
            if i >= first_random:
                for _ in range(tries):
                    v = rng.uniform(-amp, amp, size=u.shape)
                    if f.ok_move(prev, v):
                        fixed = v
                        stats["random_redrawn"] += 1
                        break
            if fixed is None:
                for s in (0.75, 0.5, 0.3, 0.15, 0.0):
                    if f.ok_move(prev, s * u):
                        fixed = s * u
                        break
                stats["sweep_shrunk" if i < first_random else "random_shrunk"] += 1
                if fixed is None:
                    fixed = np.zeros_like(u)
            cmds[i] = fixed
        prev = cmds[i]
    robot.reset()
    return cmds, stats
