"""Excitation schedules: which commands to send to learn the most about the robot."""

from __future__ import annotations

import numpy as np


def schedule(n_channels: int, rng: np.random.Generator, sweep_steps: int = 7, n_random: int = 40,
             amplitude: float = 1.0):
    """Home, then one-channel-at-a-time sweeps, then random combinations.

    Returns (commands [T, n], sweep_frames {channel: [frame indices]}, home_index).
    """
    cmds = [np.zeros(n_channels)]
    sweeps = {}
    levels = [v for v in np.linspace(-amplitude, amplitude, sweep_steps) if abs(v) > 1e-9]
    for k in range(n_channels):
        sweeps[k] = []
        for v in levels:
            u = np.zeros(n_channels)
            u[k] = v
            sweeps[k].append(len(cmds))
            cmds.append(u)
    for _ in range(n_random):
        cmds.append(rng.uniform(-amplitude, amplitude, size=n_channels))
    return np.array(cmds), sweeps, 0


def collect(robot, commands: np.ndarray) -> np.ndarray:
    """Run commands on a robot and return tracks [T, P, 2]."""
    robot.reset()
    tracks = []
    for u in commands:
        robot.command(u)
        tracks.append(robot.observe())
    return np.array(tracks)


def collect_all(robot, commands: np.ndarray) -> np.ndarray:
    """Like collect, for every camera of the robot: tracks [C, T, P, 2]."""
    robot.reset()
    tracks = []
    for u in commands:
        robot.command(u)
        tracks.append(robot.observe_all())
    return np.array(tracks).transpose(1, 0, 2, 3)


def _lowest_point(robot, q) -> float:
    """Height of the lowest point of any moving link at joint positions q (from each geom's bounding box)."""
    import mujoco

    m, d = robot.model, robot.data
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    base = robot.body_ids[0]
    low = np.inf
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        if b == 0 or b == base:
            continue
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        pts = (c + corners * h) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        low = min(low, pts[:, 2].min())
    return low


def feasible(robot, u_from, u_to, floor: float = 0.0, margin: float = 0.01, steps: int = 6) -> bool:
    """True if the move from command u_from to u_to keeps every moving link above the floor, at the
    target and along the way (joint targets are interpolated, as the video does). A real arm can't go
    through its table, so such commands are impossible and are never sent."""
    q0, q1 = robot.joint_targets(np.asarray(u_from, float)), robot.joint_targets(np.asarray(u_to, float))
    ok = all(_lowest_point(robot, q0 + s * (q1 - q0)) >= floor + margin for s in np.linspace(0, 1, steps))
    robot.reset()
    return ok


def drop_impossible(robot, cmds: np.ndarray, sweeps: dict, seed: int = 0, tries: int = 50):
    """Remove commands that would put the arm below the floor. A sweep step that is impossible is dropped;
    a random command is redrawn (own random generator, so the arm and cameras stay the same).
    Returns (commands, sweeps, number dropped, number redrawn)."""
    rng = np.random.default_rng(seed + 7919)
    sweep_of = {i: k for k, idx in sweeps.items() for i in idx}
    amp = np.abs(cmds).max() if len(cmds) else 1.0
    out, new_sweeps, dropped, redrawn = [cmds[0]], {k: [] for k in sweeps}, 0, 0
    for i in range(1, len(cmds)):
        u = cmds[i]
        if feasible(robot, out[-1], u):
            pass
        elif i in sweep_of:
            dropped += 1
            continue
        else:
            for _ in range(tries):
                u = rng.uniform(-amp, amp, size=len(u))
                if feasible(robot, out[-1], u):
                    redrawn += 1
                    break
            else:
                dropped += 1
                continue
        if i in sweep_of:
            new_sweeps[sweep_of[i]].append(len(out))
        out.append(u)
    return np.array(out), new_sweeps, dropped, redrawn
