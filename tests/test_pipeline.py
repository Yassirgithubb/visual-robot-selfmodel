import xml.etree.ElementTree as ET

import numpy as np
import pytest

from selfmodel.ident.excite import collect, schedule
from selfmodel.ident.export import dh_parameters, to_urdf
from selfmodel.ident.kinematics import KinematicModel
from selfmodel.ident.structure import discover
from selfmodel.evaluation.metrics import dh_consistency, geometry_errors
from selfmodel.sim.record import SimRobot, random_camera
from selfmodel.sim.robot_gen import random_arm


def make(seed=0, joints=4, p_slide=0.0, noise=0.0):
    rng = np.random.default_rng(seed)
    spec = random_arm(rng, joints, p_slide=p_slide)
    cam = random_camera(rng, spec)
    return rng, spec, cam, SimRobot(spec, cam, rng, noise_px=noise)


def oracle_model(robot, st):
    """A KinematicModel built from ground truth, to test everything downstream of the fit."""
    gt = robot.ground_truth()
    # use the true link of every point (structure discovery may give a near-axis point to the parent link)
    link_map = {b: np.bincount(st.point_link[(robot.true_link == b) & (st.point_link >= 0)]).argmax() for b in range(robot.n + 1)}
    point_link = np.array([link_map[b] for b in robot.true_link])
    return KinematicModel(gt["types"], gt["axes"], gt["anchors"], gt["gains"], float(gt["K"][0, 0]),
                          gt["K"][:2, 2], np.where((point_link != 0)[:, None], gt["points_cam"], np.nan),
                          point_link, st.chains, st.channel_parent), gt


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_structure_matches_ground_truth(seed):
    rng, spec, cam, robot = make(seed, p_slide=0.3)
    cmds, sweeps, home = schedule(robot.n, rng, n_random=0)
    st = discover(collect(robot, cmds), sweeps, home)
    assert np.array_equal(st.channel_parent, robot.ground_truth()["channel_parent"])
    assert len(st.link_signature) == robot.n + 1


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_oracle_model_reproduces_simulator(seed):
    rng, spec, cam, robot = make(seed, p_slide=0.3)
    cmds, sweeps, home = schedule(robot.n, rng, n_random=5)
    tracks = collect(robot, cmds)
    st = discover(tracks, sweeps, home)
    model, gt = oracle_model(robot, st)
    pred = model.predict_pixels(cmds)
    m = model.point_link != 0
    assert np.abs(pred[:, m] - tracks[:, m]).max() < 0.05  # settling error only


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dh_and_urdf_export(seed):
    rng, spec, cam, robot = make(seed, p_slide=0.3)
    cmds, sweeps, home = schedule(robot.n, rng, n_random=0)
    st = discover(collect(robot, cmds), sweeps, home)
    model, gt = oracle_model(robot, st)
    assert dh_consistency(model, rng) < 1e-9
    rows, _, _ = dh_parameters(model)
    assert len(rows) == robot.n
    root = ET.fromstring(to_urdf(model))
    assert len(root.findall("joint")) == robot.n + 1  # plus the fixed tool joint
    geo = geometry_errors(model, gt, st)
    assert geo["max_axis_err_deg"] < 1e-3 and abs(geo["scale"] - 1) < 1e-9


def test_fit_recovers_two_joint_arm():
    from selfmodel.ident.fit import identify

    rng, spec, cam, robot = make(5, joints=2, noise=0.3)
    cmds, sweeps, home = schedule(robot.n, rng, n_random=15)
    tracks = collect(robot, cmds)
    st = discover(tracks, sweeps, home)
    model = identify(tracks, cmds, sweeps, st, (cam["width"], cam["height"]), rng, n_starts=3, verbose=False)
    geo = geometry_errors(model, robot.ground_truth(), st)
    assert geo["tree_correct"] and geo["types_correct"]
    assert geo["max_axis_err_deg"] < 2 and geo["max_axis_pos_err_pct"] < 1
