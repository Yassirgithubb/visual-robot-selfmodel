"""Procedural generator of random serial arms, written as MuJoCo MJCF.

Every body keeps the identity orientation relative to its parent, so a joint
axis given in the parent body frame is also its world-frame axis at q = 0.
The generator also draws a hidden "command model": command channel k drives
joint perm[k] with target q = gain * u + offset. The identification code never
sees these values; they are only used for scoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class JointSpec:
    type: str  # "hinge" or "slide"
    axis: np.ndarray  # unit vector, parent frame (= world frame at q = 0)
    gain: float  # joint units per command unit (rad or m), always > 0
    offset: float  # joint value at command 0


@dataclass
class ArmSpec:
    base_height: float
    offsets: list  # offsets[i] = position of body i+1 relative to body i; last = end effector
    joints: list  # JointSpec per joint, root to tip
    radius: float
    perm: np.ndarray  # perm[k] = joint driven by command channel k
    colors: list = field(default_factory=list)

    @property
    def n_joints(self) -> int:
        return len(self.joints)

    @property
    def arm_length(self) -> float:
        return float(sum(np.linalg.norm(o) for o in self.offsets[1:]))


def _random_unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def random_arm(
    rng: np.random.Generator,
    n_joints: int = 4,
    p_slide: float = 0.0,
    shuffle_channels: bool = True,
) -> ArmSpec:
    """Draw a random serial arm.

    Axes are random unit vectors, half of them snapped near a world axis so the
    arms look like real ones (many real arms have parallel or perpendicular axes).
    """
    joints = []
    for _ in range(n_joints):
        if rng.random() < 0.5:
            axis = np.eye(3)[rng.integers(3)] * rng.choice([-1.0, 1.0])
            axis = axis + 0.15 * rng.normal(size=3)
            axis /= np.linalg.norm(axis)
        else:
            axis = _random_unit(rng)
        if rng.random() < p_slide:
            joints.append(JointSpec("slide", axis, gain=float(rng.uniform(0.06, 0.15)),
                                    offset=float(rng.uniform(-0.05, 0.05))))
        else:
            joints.append(JointSpec("hinge", axis, gain=float(rng.uniform(0.5, 1.2)),
                                    offset=float(rng.uniform(-0.5, 0.5))))
    base_height = float(rng.uniform(0.08, 0.15))
    offsets = [np.array([0.0, 0.0, base_height])]
    for _ in range(n_joints):
        d = _random_unit(rng)
        d[2] = abs(d[2]) * 0.8 + 0.2  # links tend to point up and outwards
        d /= np.linalg.norm(d)
        offsets.append(d * rng.uniform(0.15, 0.32))
    perm = rng.permutation(n_joints) if shuffle_channels else np.arange(n_joints)
    colors = [rng.uniform(0.2, 0.9, size=3) for _ in range(n_joints + 1)]
    return ArmSpec(base_height, offsets, joints, radius=0.04, perm=perm, colors=colors)


def _fmt(v) -> str:
    return " ".join(f"{x:.6f}" for x in np.ravel(v))


def to_mjcf(spec: ArmSpec, cameras: list | None = None, width: int = 640, height: int = 480,
            textured: bool = True) -> str:
    """Write the arm as an MJCF string. cameras: list of (name, pos, xyaxes, fovy).

    textured: give each link a speckle texture. Real robots have edges, screws and labels;
    plain shaded capsules would give a point tracker nothing to lock on to.
    """
    cameras = cameras or []
    lines = [
        '<mujoco model="random_arm">',
        '  <option gravity="0 0 0" timestep="0.002"/>',
        f'  <visual><global offwidth="{width}" offheight="{height}"/></visual>',
        "  <asset>",
        '    <texture name="grid" type="2d" builtin="checker" rgb1=".25 .26 .28" rgb2=".32 .33 .35" width="256" height="256"/>',
        '    <material name="grid" texture="grid" texrepeat="6 6"/>',
    ]
    for i, col in enumerate(spec.colors):
        dark = 0.35 * np.asarray(col)
        lines.append(f'    <texture name="tex{i}" type="cube" builtin="flat" mark="random" random="0.4" '
                     f'rgb1="{_fmt(col)}" markrgb="{_fmt(dark)}" width="32" height="32"/>')
        lines.append(f'    <material name="mat{i}" texture="tex{i}" texuniform="true" texrepeat="1 1"/>')
    lines += [
        "  </asset>",
        "  <worldbody>",
        '    <light pos="0 0 3" dir="0 0 -1" diffuse=".8 .8 .8"/>',
        '    <light pos="2 2 2" dir="-1 -1 -1" diffuse=".4 .4 .4"/>',
        '    <geom name="floor" type="plane" size="2 2 .1" material="grid" contype="0" conaffinity="0"/>',
    ]
    for name, pos, xyaxes, fovy in cameras:
        lines.append(f'    <camera name="{name}" pos="{_fmt(pos)}" xyaxes="{_fmt(xyaxes)}" fovy="{fovy}"/>')
    r = spec.radius
    look = (lambda i: f'material="mat{i}"') if textured else (lambda i: f'rgba="{_fmt(spec.colors[i])} 1"')
    lines.append('    <body name="link0" pos="0 0 0">')
    lines.append(f'      <geom type="cylinder" size="{2.2 * r} {spec.base_height / 2}" pos="0 0 {spec.base_height / 2}" '
                 f'{look(0)} contype="0" conaffinity="0"/>')
    indent = "      "
    for i, js in enumerate(spec.joints):
        pos = spec.offsets[i]
        nxt = spec.offsets[i + 1]
        lines.append(f'{indent}<body name="link{i + 1}" pos="{_fmt(pos)}">')
        lines.append(f'{indent}  <joint name="j{i + 1}" type="{js.type}" axis="{_fmt(js.axis)}" damping="20" armature="0.01"/>')
        lines.append(f'{indent}  <geom type="sphere" size="{1.4 * r}" {look(i + 1)} contype="0" conaffinity="0" mass="0.1"/>')
        lines.append(f'{indent}  <geom type="capsule" fromto="0 0 0 {_fmt(nxt)}" size="{r}" '
                     f'{look(i + 1)} contype="0" conaffinity="0" mass="0.3"/>')
        indent += "  "
    lines.append(f'{indent}<site name="ee" pos="{_fmt(spec.offsets[-1])}" size="0.01"/>')
    for i in range(spec.n_joints, -1, -1):
        indent = "      " + "  " * i
        lines.append(f"{indent[:-2]}</body>" if i > 0 else "    </body>")
    lines.append("  </worldbody>")
    lines.append("  <actuator>")
    for i, js in enumerate(spec.joints):
        kp = 400 if js.type == "hinge" else 4000
        lines.append(f'    <position name="a{i + 1}" joint="j{i + 1}" kp="{kp}"/>')
    lines.append("  </actuator>")
    lines.append("</mujoco>")
    return "\n".join(lines)
