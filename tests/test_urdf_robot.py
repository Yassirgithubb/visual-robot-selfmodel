import mujoco
import numpy as np
import pytest

from selfmodel.ident.excite import collect, schedule
from selfmodel.ident.structure import discover
from selfmodel.sim.record import random_camera
from selfmodel.sim.urdf_robot import UrdfArm, UrdfRobot, make_spec

URDF = """<robot name="toy">
<material name="red"><color rgba="1 0 0 1"/></material>
<link name="base"><visual><geometry><cylinder radius="0.05" length="0.2"/></geometry></visual></link>
<link name="a"><visual><origin xyz="0 0 0.1"/><geometry><box size="0.05 0.05 0.2"/></geometry><material name="red"/></visual></link>
<link name="bracket"><visual><geometry><box size="0.1 0.1 0.02"/></geometry></visual></link>
<link name="b"><visual><origin xyz="0.1 0 0"/><geometry><box size="0.2 0.05 0.05"/></geometry></visual></link>
<link name="finger"><visual><geometry><sphere radius="0.02"/></geometry></visual></link>
<joint name="j1" type="revolute"><parent link="base"/><child link="a"/><origin xyz="0 0 0.1" rpy="0.3 0 0.2"/>
  <axis xyz="0 0 1"/><limit lower="-0.3" upper="2"/></joint>
<joint name="weld" type="fixed"><parent link="a"/><child link="bracket"/><origin xyz="0 0 0.2" rpy="0 0.5 0"/></joint>
<joint name="j2" type="revolute"><parent link="bracket"/><child link="b"/><origin xyz="0 0 0.02"/>
  <axis xyz="0 1 0"/><limit lower="-2" upper="2"/></joint>
<joint name="grip" type="prismatic"><parent link="b"/><child link="finger"/><origin xyz="0.2 0 0"/>
  <axis xyz="1 0 0"/><limit lower="0" upper="0.1"/></joint>
</robot>"""


@pytest.fixture
def toy(tmp_path):
    p = tmp_path / "toy.urdf"
    p.write_text(URDF)
    arm = UrdfArm(p, ["j1", "j2"], {"grip": 0.05})
    rng = np.random.default_rng(0)
    spec = make_spec("toy", arm, [0.0, 0.2], rng)
    return arm, spec, UrdfRobot(arm, spec, random_camera(rng, spec), rng, noise_px=0.0), rng


def test_fixed_and_locked_joints_are_merged(toy):
    arm, _, robot, _ = toy
    assert robot.n == 2 and [len(m) for m in arm.meshes] == [1, 2, 2]
    # finger: 0.2 to the joint + 0.05 locked opening + 0.02 radius
    assert np.isclose(np.concatenate([m.vertices for m, _ in arm.meshes[2]])[:, 0].max(), 0.27)


def test_simulated_pose_matches_urdf(toy):
    arm, _, robot, _ = toy
    q = robot.command(np.array([0.7, -0.4]))
    for b, T in enumerate(arm.fk(q)):
        assert np.allclose(robot.data.xpos[robot.body_ids[b]], T[:3, 3], atol=1e-6)
        assert np.allclose(robot.data.xmat[robot.body_ids[b]].reshape(3, 3), T[:3, :3], atol=1e-6)


def test_links_are_drawn_where_the_urdf_puts_them(toy):
    arm, _, robot, _ = toy
    robot.check_shapes(arm)
    g = np.flatnonzero(robot.model.geom_bodyid == robot.body_ids[2])[0]
    robot.model.geom_pos[g] += [0.01, 0, 0]
    robot.reset()
    with pytest.raises(RuntimeError, match="link 2"):
        robot.check_shapes(arm)


def test_commands_stay_inside_joint_limits(toy):
    arm, spec, _, _ = toy
    for js, (lo, hi) in zip(spec.joints, arm.limits[1:]):
        assert lo - 1e-9 <= js.offset - js.gain and js.offset + js.gain <= hi + 1e-9


def test_true_axes_and_structure(toy):
    _, _, robot, rng = toy
    gt = robot.ground_truth()
    k = int(np.flatnonzero(gt["channel_parent"] == -1)[0])
    # j1 is the z axis of a frame tilted by rpy (0.3, 0, 0.2): Rz(0.2) Rx(0.3) z
    axis = np.array([np.sin(0.2) * np.sin(0.3), -np.cos(0.2) * np.sin(0.3), np.cos(0.3)])
    assert np.allclose(gt["axes"][k], robot.cam["R_cw"] @ axis, atol=1e-6)
    cmds, sweeps, home = schedule(robot.n, rng, n_random=0)
    st = discover(collect(robot, cmds), sweeps, home)
    assert np.array_equal(st.channel_parent, gt["channel_parent"])


def test_tool_cube_sits_past_the_tip(toy):
    arm, _, _, _ = toy
    y0 = np.abs(np.concatenate([m.vertices for m, _ in arm.meshes[-1]])[:, 1]).max()
    arm.add_tool_cube(0.08)
    assert np.isclose(np.abs(np.concatenate([m.vertices for m, _ in arm.meshes[-1]])[:, 1]).max(), y0 + 0.08)


def test_tool_cube_goes_on_the_free_end_not_into_the_arm(toy):
    """A flange drawn behind its own origin, as on the xArms: the cube belongs at the origin, away from the link before."""
    import trimesh

    arm, _, _, _ = toy
    w = arm.axis[-1]
    P = arm.pose[-1]
    flange = trimesh.creation.box([0.06, 0.028, 0.06])  # the joint axis is y
    before = trimesh.creation.box([0.06, 0.1, 0.06])
    arm.meshes[-1] = [(flange.apply_translation(-0.014 * w), np.ones(3))]
    arm.meshes[-2] = [(before.apply_translation(-0.078 * w).apply_transform(P), np.ones(3))]
    arm.add_tool_cube(0.08)
    y = arm.meshes[-1][-1][0].vertices @ w
    assert np.isclose(y.min(), 0) and np.isclose(y.max(), 0.08)


def test_moving_the_camera_moves_the_rendered_camera(toy):
    _, _, robot, rng = toy
    cam = random_camera(rng, robot.spec)
    robot.set_cameras([cam])
    i = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam")
    R = robot.data.cam_xmat[i].reshape(3, 3).T  # rows: right, up, backward
    assert np.allclose(R * [[1], [-1], [-1]], cam["R_cw"], atol=1e-5)
    assert np.allclose(robot.data.cam_xpos[i], cam["eye"])


def test_joint_order_when_a_roll_joint_barely_moves_the_wrist():
    """As on the xArm7: joint 1 turns link 1 clearly, but points straight at link 2, which moves only 1-3 px."""
    rng = np.random.default_rng(0)
    cmds, sweeps, home = schedule(2, rng, n_random=0)
    link = np.repeat([0, 1, 2], 20)
    slope = np.zeros((2, 60, 2))
    slope[0, link == 1, 0] = rng.uniform(4, 8, 20)
    slope[0, link == 2, 0] = rng.uniform(1.5, 3, 20)
    slope[1, link == 2, 1] = rng.uniform(5, 20, 20)
    home_px = rng.uniform(100, 300, (60, 2))
    tracks = home_px + np.einsum("tk,kpc->tpc", cmds, slope) + rng.normal(scale=0.5, size=(len(cmds), 60, 2))
    st = discover(tracks, sweeps, home, commands=cmds)
    assert st.channel_parent.tolist() == [-1, 0]
    assert (st.point_link == link).mean() > 0.95


def test_serial_chain_places_a_joint_that_moves_nothing_visible():
    """A bare flange: the last joint's link has no visible points, but a serial arm still has to end with it."""
    rng = np.random.default_rng(1)
    cmds, sweeps, home = schedule(3, rng, n_random=0)
    link = np.repeat([0, 1, 2], 20)
    slope = np.zeros((3, 60, 2))
    slope[2, link >= 1, 0] = rng.uniform(5, 20, 40)  # channel 2 drives joint 1
    slope[0, link == 2, 1] = rng.uniform(5, 20, 20)  # channel 0 drives joint 2, channel 1 the unseen joint 3
    tracks = rng.uniform(100, 300, (60, 2)) + np.einsum("tk,kpc->tpc", cmds, slope)
    tracks = tracks + rng.normal(scale=0.5, size=tracks.shape)
    st = discover(tracks, sweeps, home, commands=cmds, serial=True)
    assert st.channel_parent.tolist() == [2, 0, -1]
    assert st.inactive == [1]


def test_framing_moves_the_camera_in_until_the_arm_fits(toy):
    _, _, robot, rng = toy
    cmds, _, _ = schedule(2, rng, n_random=5)
    poses = [robot.joint_targets(u) for u in cmds]
    robot.frame_cameras(cmds)
    lo, hi = robot._outline_boxes(poses)[0]
    size = np.array([robot.cam["width"], robot.cam["height"]])
    assert (lo > 1).all() and (hi < size - 2).all()
    assert ((hi - lo) / size).max() > 0.85
