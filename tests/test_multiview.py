import numpy as np
import pytest

from selfmodel.evaluation.metrics import geometry_errors
from selfmodel.ident.excite import collect_all, schedule
from selfmodel.ident.fit_multiview import identify_multiview, triangulate
from selfmodel.ident.structure import discover
from selfmodel.sim.record import SimRobot, random_camera, rig_from, second_camera
from selfmodel.sim.robot_gen import random_arm


def make(seed, noise=0.5, p_slide=0.3):
    rng = np.random.default_rng(seed)
    spec = random_arm(rng, 4, p_slide=p_slide)
    cam = random_camera(rng, spec)
    cams = [cam, second_camera(spec, cam, 45)]
    return rng, cams, SimRobot(spec, cams, rng, noise_px=noise)


def test_triangulation_recovers_points():
    rng, cams, robot = make(0, noise=0.0)
    robot.reset()
    obs = robot.observe_all(noise=False)
    X, err = triangulate(obs, np.ones(obs.shape[:2], bool), rig_from(cams))
    assert np.abs(X - robot.ground_truth()["points_cam"]).max() < 1e-6


@pytest.mark.parametrize("seed,estimate", [(0, False), (1, False), (2, True)])
def test_stereo_fit_is_accurate_and_metric(seed, estimate):
    rng, cams, robot = make(seed)
    cmds, sweeps, home = schedule(robot.n, rng, n_random=20)
    tracks = collect_all(robot, cmds)
    st = discover(tracks, sweeps, home)
    model = identify_multiview(tracks, cmds, sweeps, st, rig_from(cams), rng, estimate_rig=estimate, verbose=False)
    geo = geometry_errors(model, robot.ground_truth(), st)
    assert geo["tree_correct"] and geo["types_correct"]
    assert geo["max_axis_err_deg"] < 0.5 and geo["max_axis_pos_err_pct"] < 0.2
    assert model.metric == (not estimate)
    if not estimate:
        assert geo["scale_err_pct"] < 0.5
