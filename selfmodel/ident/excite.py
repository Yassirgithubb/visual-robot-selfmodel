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
