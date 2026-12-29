import numpy as np

from selfmodel.ident.excite import schedule
from selfmodel.sim.feasible import Feasibility, make_feasible
from selfmodel.sim.record import SimRobot, random_camera
from selfmodel.sim.robot_gen import random_arm


def test_no_pose_through_floor_or_arm():
    rng = np.random.default_rng(0)
    spec = random_arm(rng, 4)
    robot = SimRobot(spec, random_camera(rng, spec), rng)
    cmds, sweeps, _ = schedule(4, rng, n_random=40)
    first_random = 1 + sum(len(v) for v in sweeps.values())
    f = Feasibility(robot)
    assert any(not f.ok_pose(robot.joint_targets(u)) for u in cmds)  # seed 0 has some
    fixed, stats = make_feasible(robot, cmds, np.random.default_rng(1), first_random)
    assert fixed.shape == cmds.shape and np.allclose(fixed[0], 0)
    assert all(f.ok_move(a, b) for a, b in zip(fixed[:-1], fixed[1:]))
    for k, idx in sweeps.items():  # sweeps keep their joint and sign
        for i in idx:
            assert np.count_nonzero(fixed[i]) <= 1 and fixed[i][k] * cmds[i][k] >= 0
