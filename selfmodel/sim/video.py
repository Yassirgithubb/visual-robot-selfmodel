"""Drive the simulated robot through a command list and stream rendered video.

Between commands the joint targets follow a smooth minimum-jerk path, then hold, so
the video is continuous (what a point tracker needs). One frame per command, taken at
the end of its hold, is the "settled" frame used for identification.
"""

from __future__ import annotations

import mujoco
import numpy as np


def min_jerk(s: float) -> float:
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def run_video(robot, commands: np.ndarray, on_frame, fps: int = 20, move_s: float = 0.8, hold_s: float = 0.3):
    """Calls on_frame(index, rgb) for every frame. Returns the frame index of each settled frame."""
    dt = robot.model.opt.timestep
    steps_per_frame = int(round(1.0 / fps / dt))
    n_move, n_hold = int(round(move_s * fps)), int(round(hold_s * fps))
    robot.reset()
    q_prev = robot.joint_targets(np.zeros(robot.n))
    frame = 0
    settled = []
    on_frame(frame, robot.render())
    settled.append(frame)  # first command must be home
    for u in commands[1:]:
        q_next = robot.joint_targets(u)
        for i in range(n_move + n_hold):
            s = min(1.0, (i + 1) / n_move)
            robot.data.ctrl[:] = q_prev + min_jerk(s) * (q_next - q_prev)
            for _ in range(steps_per_frame):
                mujoco.mj_step(robot.model, robot.data)
            frame += 1
            on_frame(frame, robot.render())
        settled.append(frame)
        q_prev = q_next
    return np.array(settled)
