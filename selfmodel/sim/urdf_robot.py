"""Load a real robot's URDF as a simulated arm with the same interface as SimRobot.

The URDF is rewritten as MJCF instead of being handed to MuJoCo's own URDF reader: links
joined by fixed joints (and joints we lock, such as grippers) are merged into one body, so
there is exactly one body per driven joint, which is what the structure step can observe.
Visual meshes (STL, OBJ, DAE) are baked into the body frame. The true axes come from the URDF
and are used only for scoring.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import trimesh

from .record import SimRobot, look_at_camera, random_camera, second_camera
from .robot_gen import JointSpec, _fmt


CUBE_RGB = np.array([0.9, 0.6, 0.2])
# Thin or open meshes have no volume to compute an inertia from; MuJoCo 3.2 and later can be told to treat them as
# shells. Before 3.2 leave it out: every body has its own <inertial> anyway, and shellinertia="true" on the geom made
# those versions draw the mesh up to 20 cm away from its place (all recordings of 28 to 31 December 2026).
_OLD = tuple(int(v) for v in mujoco.__version__.split(".")[:2]) < (3, 2)
_MESH_SHELL = "" if _OLD else ' inertia="shell"'


@dataclass
class RobotDef:
    """Which part of a URDF to use, and a sensible home pose for it."""

    path: str  # URDF, relative to the robots folder
    joints: list  # driven joints, root to tip; every other joint is locked at `locked` or 0
    home: list  # joint values at command 0 (before the hidden random offset)
    locked: dict | None = None


_ERD = "example-robot-data/robots"
_UR = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
_UR_HOME = [0.0, -1.2, 1.2, -1.0, -1.2, 0.0]

ROBOTS = {
    "ur3": RobotDef(f"{_ERD}/ur_description/urdf/ur3_robot.urdf", _UR, _UR_HOME),
    "ur5": RobotDef(f"{_ERD}/ur_description/urdf/ur5_robot.urdf", _UR, _UR_HOME),
    "ur10": RobotDef(f"{_ERD}/ur_description/urdf/ur10_robot.urdf", _UR, _UR_HOME),
    "panda": RobotDef(f"{_ERD}/panda_description/urdf/panda.urdf", [f"panda_joint{i}" for i in range(1, 8)],
                      [0.0, -0.4, 0.0, -1.9, 0.0, 1.7, 0.8], {"panda_finger_joint1": 0.03, "panda_finger_joint2": 0.03}),
    "xarm7": RobotDef(f"{_ERD}/xarm_description/urdf/xarm7.urdf", [f"joint{i}" for i in range(1, 8)],
                      [0.0, -0.3, 0.0, 1.2, 0.0, 1.0, 0.0]),
    "z1": RobotDef(f"{_ERD}/z1_description/urdf/z1.urdf", [f"joint{i}" for i in range(1, 7)],
                   [0.0, 1.3, -1.4, 0.2, 0.0, 0.0]),
    "kinova_j2": RobotDef(f"{_ERD}/kinova_description/robots/kinova.urdf", [f"j2s6s200_joint_{i}" for i in range(1, 7)],
                          [0.0, 2.8, 2.0, 0.0, 2.2, 0.0]),
    "so100": RobotDef(f"{_ERD}/so_arm_description/urdf/so100.urdf",
                      ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
                      [0.0, 1.6, -1.5, -0.4, 0.0], {"gripper": 0.3}),
    "so101": RobotDef(f"{_ERD}/so_arm_description/urdf/so101.urdf",
                      ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
                      [0.0, -0.3, 0.3, 0.4, 0.0], {"gripper": 0.3}),
    "iiwa7": RobotDef("pybullet_data/kuka_iiwa/model.urdf", [f"lbr_iiwa_joint_{i}" for i in range(1, 8)],
                      [0.0, 0.5, 0.0, -1.2, 0.0, 0.9, 0.0]),
    "xarm6": RobotDef("pybullet_data/xarm/xarm6_robot.urdf", [f"joint{i}" for i in range(1, 7)],
                      [0.0, -0.3, -1.2, 0.0, 1.0, 0.0]),
}


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _vec(text, default):
    return np.array([float(v) for v in text.split()]) if text else np.array(default, dtype=float)


def _origin(el) -> np.ndarray:
    T = np.eye(4)
    o = None if el is None else el.find("origin")
    if o is not None:
        T[:3, :3] = _rpy(*_vec(o.get("rpy"), [0, 0, 0]))
        T[:3, 3] = _vec(o.get("xyz"), [0, 0, 0])
    return T


def _motion(kind, axis, q) -> np.ndarray:
    T = np.eye(4)
    if kind == "prismatic":
        T[:3, 3] = axis * q
    elif kind in ("revolute", "continuous"):
        T[:3, :3] = trimesh.transformations.rotation_matrix(q, axis)[:3, :3]
    return T


def _mesh_path(name: str, urdf: Path) -> Path:
    """package:// paths name a ROS package; find the longest tail of the path that exists near the URDF."""
    parts = Path(name.split("://")[-1]).parts
    for i in range(len(parts)):
        for base in [urdf.parent, *urdf.parents]:
            p = base.joinpath(*parts[i:])
            if p.is_file():
                return p
    raise FileNotFoundError(f"{name} (from {urdf})")


def _color(mesh, material):
    if material is not None:
        return material
    try:
        c = np.asarray(mesh.visual.to_color().main_color if hasattr(mesh.visual, "to_color") else mesh.visual.main_color)
        return c[:3] / 255.0
    except Exception:
        return np.array([0.7, 0.7, 0.7])


def _visual_meshes(link, urdf, materials):
    """(mesh in the link frame, rgb) for each visual of a link."""
    for vis in link.findall("visual"):
        T = _origin(vis)
        m = vis.find("material")
        rgb = None
        if m is not None:
            c = m.find("color")
            rgb = _vec(c.get("rgba"), [])[:3] if c is not None else materials.get(m.get("name"))
        g = vis.find("geometry")[0]
        if g.tag == "mesh":
            p = _mesh_path(g.get("filename"), urdf)
            S = np.diag([*_vec(g.get("scale"), [1, 1, 1]), 1.0])
            scene = trimesh.load(p, force="scene")
            use_file = p.suffix.lower() == ".dae"  # DAE files carry their own colours
            for part in scene.dump():
                if not hasattr(part, "faces") or len(part.faces) == 0:
                    continue
                col = _color(part, None if use_file else rgb)
                yield trimesh.Trimesh(part.vertices, part.faces).apply_transform(T @ S), col
        else:
            if g.tag == "box":
                part = trimesh.creation.box(_vec(g.get("size"), []))
            elif g.tag == "cylinder":
                part = trimesh.creation.cylinder(float(g.get("radius")), float(g.get("length")))
            else:
                part = trimesh.creation.icosphere(radius=float(g.get("radius")))
            yield part.apply_transform(T), rgb if rgb is not None else np.array([0.7, 0.7, 0.7])


@dataclass
class UrdfSpec:
    """The parts of ArmSpec that the simulator, the camera and the scoring use."""

    name: str
    joints: list
    perm: np.ndarray
    arm_length: float
    base_height: float

    @property
    def n_joints(self):
        return len(self.joints)


class UrdfArm:
    """Parsed URDF: per body, its pose in the parent body, joint axis and meshes in the body frame."""

    def __init__(self, urdf: Path, joints: list, locked: dict | None = None):
        self.urdf, self.joint_names = Path(urdf), list(joints)
        root = ET.parse(urdf).getroot()
        materials = {m.get("name"): _vec(m.find("color").get("rgba"), [])[:3]
                     for m in root.findall("material") if m.find("color") is not None}
        links = {el.get("name"): el for el in root.findall("link")}
        jel = {j.get("name"): j for j in root.findall("joint")}
        children = {}
        for j in jel.values():
            children.setdefault(j.find("parent").get("link"), []).append(j)
        base = (set(links) - {j.find("child").get("link") for j in jel.values()}).pop()
        n = len(joints)
        self.pose, self.axis, self.kind = [np.eye(4)] * (n + 1), [None] * (n + 1), [None] * (n + 1)
        self.limits, self.meshes = [None] * (n + 1), [[] for _ in range(n + 1)]
        locked = locked or {}
        stack = [(base, 0, np.eye(4))]  # link, body it belongs to, link pose in that body
        while stack:
            name, b, T = stack.pop()
            self.meshes[b] += [(m.apply_transform(T), c) for m, c in _visual_meshes(links[name], self.urdf, materials)]
            for j in children.get(name, []):
                child, Tj = j.find("child").get("link"), T @ _origin(j)
                a = j.find("axis")
                axis = _vec(a.get("xyz") if a is not None else None, [1, 0, 0])
                axis = axis / max(np.linalg.norm(axis), 1e-12)
                if j.get("name") in joints:
                    i = joints.index(j.get("name")) + 1
                    if i != b + 1:
                        raise ValueError(f"{j.get('name')} does not follow the joint before it in the chain")
                    lim = j.find("limit")
                    free = j.get("type") == "continuous" or lim is None
                    self.limits[i] = (-np.inf, np.inf) if free else (float(lim.get("lower", 0)), float(lim.get("upper", 0)))
                    self.pose[i], self.axis[i] = Tj, axis
                    self.kind[i] = "slide" if j.get("type") == "prismatic" else "hinge"
                    stack.append((child, i, np.eye(4)))
                else:
                    stack.append((child, b, Tj @ _motion(j.get("type"), axis, locked.get(j.get("name"), 0.0))))
        if any(k is None for k in self.kind[1:]):
            raise ValueError("not every driven joint was found in the URDF")

    def fk(self, q) -> list:
        T, out = np.eye(4), [np.eye(4)]
        for i in range(1, len(self.pose)):
            T = T @ self.pose[i] @ _motion("prismatic" if self.kind[i] == "slide" else "revolute", self.axis[i], q[i - 1])
            out.append(T)
        return out

    def add_tool_cube(self, side: float):
        """Mount a cube on the end of the last link, centred on its joint axis. Many arms end in a bare
        flange a few cm wide that turns about its own centre, so a camera sees almost nothing move
        with the last joint. A cube with a pattern on it stands in for a gripper or a marker block."""
        v = np.concatenate([m.vertices for m, _ in self.meshes[-1]])
        w = self.axis[-1]
        along = v @ w
        # the free end is the one that faces away from the link before it (turning the joint does not change this)
        before = np.concatenate([m.vertices for m, _ in self.meshes[-2]]).mean(0)
        away = 1.0 if (v.mean(0) - self.pose[-1][:3, :3].T @ (before - self.pose[-1][:3, 3])) @ w > 0 else -1.0
        end = along.max() if away > 0 else along.min()
        T = trimesh.geometry.align_vectors([0, 0, 1], w)
        T[:3, 3] = w * (end + away * side / 2)
        self.meshes[-1].append((trimesh.creation.box([side] * 3).apply_transform(T), CUBE_RGB))

    def tip(self) -> np.ndarray:
        """Point of the last body farthest from its joint origin, in the body frame."""
        v = np.concatenate([m.vertices for m, _ in self.meshes[-1]])
        return v[np.argmax(np.linalg.norm(v, axis=1))]


def _mjcf(arm: UrdfArm, cams: list, names: list, textured: bool) -> tuple[str, dict]:
    """Returns the MJCF text and the mesh files it refers to, {name: bytes}."""
    assets, bodies, files = [], [], {}
    for b, parts in enumerate(arm.meshes):
        by_color = {}
        for m, c in parts:
            by_color.setdefault(tuple(np.round(c, 2)), []).append(m)
        geoms = []
        for i, (c, ms) in enumerate(by_color.items()):
            m = trimesh.util.concatenate(ms)
            name = f"b{b}_{i}"
            pattern = textured or c == tuple(np.round(CUBE_RGB, 2))  # the tool cube always has its pattern
            for s, start in enumerate(range(0, len(m.faces), 150000)):  # MuJoCo reads at most 200k faces per STL
                files[f"{name}_{s}.stl"] = trimesh.Trimesh(m.vertices, m.faces[start:start + 150000]).export(file_type="stl")
                assets.append(f'<mesh name="{name}_{s}" file="{name}_{s}.stl"{_MESH_SHELL}/>')
                look = f'material="{name}"' if pattern else f'rgba="{_fmt(c)} 1"'
                geoms.append(f'<geom type="mesh" mesh="{name}_{s}" {look} contype="0" conaffinity="0" mass="0"/>')
            if pattern:
                assets.append(f'<texture name="{name}" type="cube" builtin="flat" mark="random" random="0.4" '
                              f'rgb1="{_fmt(c)}" markrgb="{_fmt(0.35 * np.array(c) + 0.1)}" width="32" height="32"/>')
                assets.append(f'<material name="{name}" texture="{name}"/>')
        T = arm.pose[b]
        q = trimesh.transformations.quaternion_from_matrix(T)
        joint = "" if b == 0 else f'<joint name="j{b}" type="{arm.kind[b]}" axis="{_fmt(arm.axis[b])}" damping="20" armature="0.01"/>'
        joint += '<inertial pos="0 0 0" mass="0.3" diaginertia="0.001 0.001 0.001"/>'
        bodies.append(f'<body name="link{b}" pos="{_fmt(T[:3, 3])}" quat="{_fmt(q)}">{joint}{"".join(geoms)}')
    n = len(arm.meshes) - 1
    cam = cams[0]
    cam_xml = "".join(f'<camera name="{nm}" pos="{_fmt(c["eye"])}" xyaxes="{_fmt(c["xyaxes"])}" fovy="{c["fovy"]}"/>'
                      for nm, c in zip(names, cams))
    acts = "".join(f'<position name="a{i}" joint="j{i}" kp="{400 if arm.kind[i] == "hinge" else 4000}"/>' for i in range(1, n + 1))
    xml = f"""<mujoco model="urdf_arm">
<option gravity="0 0 0" timestep="0.002"/>
<visual><global offwidth="{cam['width']}" offheight="{cam['height']}"/><map znear="0.005"/></visual>
<statistic extent="1"/>
<asset><texture name="grid" type="2d" builtin="checker" rgb1=".25 .26 .28" rgb2=".32 .33 .35" width="256" height="256"/>
<material name="grid" texture="grid" texrepeat="6 6"/>{"".join(assets)}</asset>
<worldbody>
<light pos="0 0 3" dir="0 0 -1" diffuse=".8 .8 .8"/><light pos="2 2 2" dir="-1 -1 -1" diffuse=".4 .4 .4"/>
<geom name="floor" type="plane" size="2 2 .1" material="grid" contype="0" conaffinity="0"/>
{cam_xml}
{"".join(bodies)}<site name="ee" pos="{_fmt(arm.tip())}" size="0.01"/>{"</body>" * (n + 1)}
</worldbody><actuator>{acts}</actuator></mujoco>"""
    return xml, files


def load_arm(name: str, robots_dir: str | Path, cube: float = 0.0) -> tuple[UrdfArm, RobotDef]:
    """cube: side of a patterned cube mounted on the last link, m (0 = none)."""
    d = ROBOTS[name]
    arm = UrdfArm(Path(robots_dir) / d.path, d.joints, d.locked)
    if cube > 0:
        arm.add_tool_cube(cube)
    return arm, d


def make_spec(name: str, arm: UrdfArm, home, rng: np.random.Generator, shuffle_channels: bool = True) -> UrdfSpec:
    """Hidden command model, drawn like random_arm's: gain 0.5-1.2 rad (0.06-0.15 m), channel shuffle and
    a small offset from the home pose. Gains shrink where the joint's own limits are tighter."""
    joints = []
    for i, q0 in enumerate(home, start=1):
        lo, hi = arm.limits[i]
        if arm.kind[i] == "hinge":
            off, gain = q0 + rng.uniform(-0.2, 0.2), rng.uniform(0.5, 1.2)
        else:
            off, gain = q0 + rng.uniform(-0.02, 0.02), rng.uniform(0.06, 0.15)
        off = float(np.clip(off, lo, hi))
        gain = float(min(gain, off - lo, hi - off))
        if gain < 0.05 * (1.0 if arm.kind[i] == "hinge" else 0.1):
            raise ValueError(f"home pose of {name} leaves joint {i} no room to move")
        joints.append(JointSpec(arm.kind[i], arm.axis[i], gain, off))
    T = arm.fk([js.offset for js in joints])
    pts = [t[:3, 3] for t in T[1:]] + [T[-1][:3, :3] @ arm.tip() + T[-1][:3, 3]]
    length = float(sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:])))
    n = len(joints)
    return UrdfSpec(name, joints, rng.permutation(n) if shuffle_channels else np.arange(n), length, max(float(pts[0][2]), 0.0))


class UrdfRobot(SimRobot):
    """SimRobot built from a URDF. Oracle points are sampled on the visual meshes, evenly by area."""

    def __init__(self, arm: UrdfArm, spec: UrdfSpec, cam, rng: np.random.Generator, points_per_link: int = 30,
                 noise_px: float = 0.5, settle_s: float = 1.0, textured: bool = False):
        self.spec, self.rng, self.noise_px = spec, rng, noise_px
        self.cams = list(cam) if isinstance(cam, (list, tuple)) else [cam]
        self.cam = self.cams[0]
        self.cam_names = ["cam"] + [f"cam{i + 1}" for i in range(1, len(self.cams))]
        self.settle_steps = int(settle_s / 0.002)
        self.n = spec.n_joints
        self._renderer = None
        self.model = mujoco.MjModel.from_xml_string(*_mjcf(arm, self.cams, self.cam_names, textured))
        self.data = mujoco.MjData(self.model)
        pts = [trimesh.sample.sample_surface(trimesh.util.concatenate([m for m, _ in parts]), points_per_link,
                                             seed=int(rng.integers(2**31)))[0] for parts in arm.meshes]
        self.local_pts = np.concatenate(pts)
        self.true_link = np.repeat(np.arange(self.n + 1), points_per_link)
        self.body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"link{b}") for b in range(self.n + 1)]
        self.reset()
        self.check_shapes(arm)

    def check_shapes(self, arm: UrdfArm, tol: float = 1e-4):
        """Stop if the simulator does not draw every link where the URDF puts it (it depends on the MuJoCo version)."""
        m, d = self.model, self.data
        for b, body in enumerate(self.body_ids):
            v = []
            for g in np.flatnonzero((m.geom_bodyid == body) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)):
                i = m.geom_dataid[g]
                x = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
                x = x @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                v.append((x - d.xpos[body]) @ d.xmat[body].reshape(3, 3))
            if v:
                v, w = np.concatenate(v), np.concatenate([x.vertices for x, _ in arm.meshes[b]])
                off = max(np.abs(v.min(0) - w.min(0)).max(), np.abs(v.max(0) - w.max(0)).max())
                if off > tol:
                    raise RuntimeError(f"link {b} of {self.spec.name} is drawn {1000 * off:.1f} mm from where its URDF puts it")

    def set_cameras(self, cams: list):
        """Move the cameras (same number, image size and field of view)."""
        assert len(cams) == len(self.cams)
        self.cams, self.cam = list(cams), cams[0]
        for name, cam in zip(self.cam_names, cams):
            i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            x, y = cam["xyaxes"][:3], cam["xyaxes"][3:]
            R = np.eye(4)
            R[:3, :3] = np.stack([x, y, np.cross(x, y)], axis=1)
            self.model.cam_pos[i] = cam["eye"]
            self.model.cam_quat[i] = trimesh.transformations.quaternion_from_matrix(R)
        mujoco.mj_forward(self.model, self.data)

    def visible_pixels(self, cam: int = 0) -> np.ndarray:
        """Pixels each link covers in one camera's current image."""
        from ..perception.pipeline import _render

        seg = _render(self, "seg", cam)
        g = seg[..., 0][seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)]
        return np.bincount(self.model.geom_bodyid[g], minlength=self.model.nbody)[self.body_ids]

    def choose_cameras(self, rng: np.random.Generator, angle_deg: float = 45.0, tries: int = 24):
        """Choose the random viewpoint (or pair, angle_deg apart) that shows the least visible moving link
        best at the home pose, as someone setting up cameras would. With two cameras every link should be
        seen by both, so that it can be triangulated. Uses rendered images only, not the kinematics."""
        self.reset()
        best = None
        for _ in range(tries):
            cam = random_camera(rng, self.spec)
            cams = [cam] + ([second_camera(self.spec, cam, angle_deg)] if len(self.cams) == 2 else [])
            self.set_cameras(cams)
            score = min(self.visible_pixels(c)[1:].min() for c in range(len(cams)))
            if best is None or score > best[0]:
                best = (score, cams)
        self.set_cameras(best[1])

    def frame_cameras(self, commands: np.ndarray, margin: float = 0.05, rounds: int = 10):
        """Move each camera along its line of sight and turn it until the arm, over a rehearsal of all the
        commands, just fits the image. A person can do the same with webcams: run the commands once, look at
        where the arm goes, move the camera closer. Uses only the arm's outline in the image."""
        poses = [self.joint_targets(np.asarray(u, dtype=float)) for u in commands]
        cams = [dict(c) for c in self.cams]
        aim = [c["eye"] + c["R_cw"][2] * c["dist_reach"] * (self.spec.arm_length + self.spec.base_height) for c in cams]
        best = [None] * len(cams)  # the closest view so far that holds the whole arm
        for _ in range(rounds):
            boxes = self._outline_boxes(poses)
            for c, cam in enumerate(cams):
                K, half = cam["K"], np.array([cam["width"], cam["height"]]) / 2
                lo, hi = boxes[c]
                ray = np.append(((lo + hi) / 2 - K[:2, 2]) / K[0, 0], 1.0) @ cam["R_cw"]
                dist = np.linalg.norm(aim[c] - cam["eye"])
                cut = (lo <= 1).any() or (hi >= 2 * half - 2).any()  # part of the arm is outside the image
                zoom = 1.12 if cut else float(((hi - lo) / 2 / half).max() / (1 - margin))
                if not cut and best[c] is not None and zoom > 0.97:
                    continue  # close enough
                if not cut and (best[c] is None or dist < best[c][0]):
                    best[c] = (dist, dict(cam))
                aim[c] = cam["eye"] + ray / np.linalg.norm(ray) * dist
                eye = aim[c] - ray / np.linalg.norm(ray) * dist * (zoom if zoom > 1 else max(0.5 + 0.5 * zoom, 0.6))
                R, t, xy = look_at_camera(eye, aim[c])
                cam.update(eye=eye, R_cw=R, t_cw=t, xyaxes=xy)
            self.set_cameras([dict(c) for c in cams])
        self.set_cameras([b[1] if b else dict(c) for b, c in zip(best, cams)])
        self.reset()

    def _outline_boxes(self, poses: list) -> list:
        """Per camera: smallest box (lo, hi in pixels) that holds the moving links in every pose."""
        from ..perception.pipeline import _render

        out = [[np.full(2, np.inf), np.full(2, -np.inf)] for _ in self.cams]
        moving = np.zeros(self.model.nbody, bool)
        moving[self.body_ids] = True
        for q in poses:
            self.data.qpos[:] = q
            mujoco.mj_forward(self.model, self.data)
            for c, box in enumerate(out):
                seg = _render(self, "seg", c)
                on = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & moving[self.model.geom_bodyid[np.clip(seg[..., 0], 0, None)]]
                y, x = np.nonzero(on)
                if len(x):
                    box[0] = np.minimum(box[0], [x.min(), y.min()])
                    box[1] = np.maximum(box[1], [x.max(), y.max()])
        return out
