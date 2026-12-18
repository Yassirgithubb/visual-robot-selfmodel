import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest

from selfmodel.sim.record import SimRobot, random_camera
from selfmodel.sim.robot_gen import random_arm


def _robot(seed=0):
    rng = np.random.default_rng(seed)
    spec = random_arm(rng, 3)
    cam = random_camera(rng, spec)
    robot = SimRobot(spec, cam, rng)
    try:
        robot.render()
    except Exception as e:  # no OpenGL in this environment
        pytest.skip(f"rendering unavailable: {e}")
    return rng, robot


def test_selected_points_lie_on_the_robot():
    from selfmodel.perception.pipeline import select_points

    rng, robot = _robot()
    robot.reset()
    px, local, link = select_points(robot, robot.render())
    robot.set_points(local, link)
    assert len(px) > 20
    assert np.abs(robot.observe(noise=False) - px).max() < 1e-6  # depth back-projection is consistent


def test_lk_tracks_short_video():
    from selfmodel.perception.pipeline import collect_video_tracks

    rng, robot = _robot(1)
    cmds = np.array([[0, 0, 0], [0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3]], dtype=float)
    tracks, visible, weight, stats = collect_video_tracks(robot, cmds, "lk")
    assert tracks.shape[:2] == visible.shape and visible[0].all()
    assert np.array_equal(weight > 0, visible) and weight.max() <= 1
    assert stats["err_median_px"] < 3.0


def test_spread_keeps_distance_and_count():
    from selfmodel.perception.pipeline import _spread

    kept = np.array([[10.0, 10.0]])
    cand = np.stack(np.meshgrid(np.arange(30.0), np.arange(30.0)), -1).reshape(-1, 2)
    new = _spread(cand, kept, 40, 3)
    assert len(new) == 40
    pts = np.concatenate([kept, new])
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1) + np.eye(len(pts)) * 99
    assert d.min() >= 3
