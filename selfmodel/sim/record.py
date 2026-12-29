"""Simulated robot + camera: send commands, get 2D point tracks (and optionally images).

Tracks are "oracle" tracks: points sampled on each link's surface, projected with
the true camera, plus pixel noise. Occlusion is ignored at this stage. A real
tracker replaces this in phase 3 of the roadmap.

A robot can be watched by several cameras (a stereo rig). Camera 0 is the reference:
all identified geometry lives in its frame.
"""

from __future__ import annotations

import numpy as np
import mujoco

from .robot_gen import ArmSpec, to_mjcf


def look_at_camera(eye: np.ndarray, target: np.ndarray):
    """Return (R_cw, t_cw, xyaxes) for an OpenCV-style camera (x right, y down, z forward)."""
    z = target - eye
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)  # points down in the image
    R_cw = np.stack([x, y, z])  # rows: camera axes in world coords
    t_cw = -R_cw @ eye
    xyaxes = np.concatenate([x, -y])  # MuJoCo camera: x right, y up, looks along -z
    return R_cw, t_cw, xyaxes


def random_camera(rng: np.random.Generator, spec: ArmSpec, width=640, height=480, fovy=45.0):
    reach = spec.arm_length + spec.base_height
    az = rng.uniform(0, 2 * np.pi)
    el = np.deg2rad(rng.uniform(15, 40))
    dist = rng.uniform(1.7, 2.1) * reach
    return place_camera(spec, az, el, dist / reach, width, height, fovy)


def place_camera(spec: ArmSpec, az: float, el: float, dist_reach: float, width=640, height=480, fovy=45.0):
    """Camera on a sphere around the arm (az, el in radians, distance in multiples of the reach)."""
    reach = spec.arm_length + spec.base_height
    target = np.array([0.0, 0.0, 0.45 * reach])
    dist = dist_reach * reach
    eye = target + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    R_cw, t_cw, xyaxes = look_at_camera(eye, target)
    f = (height / 2) / np.tan(np.deg2rad(fovy) / 2)
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    return dict(eye=eye, R_cw=R_cw, t_cw=t_cw, xyaxes=xyaxes, K=K, fovy=fovy, width=width, height=height,
                az=az, el=el, dist_reach=dist_reach)


def second_camera(spec: ArmSpec, cam: dict, angle_deg: float = 45.0, el_deg: float | None = None):
    """A second camera at the same distance, angle_deg further round the arm. Uses no random numbers,
    so a seed gives the same arm and first camera with one or two cameras."""
    el = cam["el"] if el_deg is None else np.deg2rad(el_deg)
    return place_camera(spec, cam["az"] + np.deg2rad(angle_deg), el, cam["dist_reach"], cam["width"], cam["height"],
                        cam["fovy"])


def rig_from(cams: list) -> list:
    """Each camera's pose relative to camera 0 (X_i = R X_0 + t) and intrinsics: what stereo calibration gives."""
    R0, t0 = cams[0]["R_cw"], cams[0]["t_cw"]
    out = []
    for c in cams:
        R = c["R_cw"] @ R0.T
        out.append(dict(K=c["K"].copy(), R=R, t=c["t_cw"] - R @ t0, width=c["width"], height=c["height"]))
    return out


class SimRobot:
    """A simulated arm that accepts command vectors and returns tracked 2D points."""

    def __init__(self, spec: ArmSpec, cam, rng: np.random.Generator,
                 points_per_link: int = 30, noise_px: float = 0.5, settle_s: float = 1.0):
        """cam: one camera dict, or a list of them (camera 0 is the reference)."""
        self.spec = spec
        self.cams = list(cam) if isinstance(cam, (list, tuple)) else [cam]
        self.cam = self.cams[0]
        self.cam_names = ["cam"] + [f"cam{i + 1}" for i in range(1, len(self.cams))]
        self.rng = rng
        self.noise_px = noise_px
        self.settle_steps = int(settle_s / 0.002)
        cam = self.cam
        xml = to_mjcf(spec, [(nm, c["eye"], c["xyaxes"], c["fovy"]) for nm, c in zip(self.cam_names, self.cams)],
                      cam["width"], cam["height"])
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.n = spec.n_joints
        self._renderer = None
        # Sample tracked points on each link surface (body frame). Link 0 is the static base.
        pts, link_of = [], []
        r = spec.radius
        for b in range(self.n + 1):
            for _ in range(points_per_link):
                if b == 0:
                    ang = rng.uniform(0, 2 * np.pi)
                    p = np.array([2.2 * r * np.cos(ang), 2.2 * r * np.sin(ang), rng.uniform(0, spec.base_height)])
                else:
                    seg = spec.offsets[b]
                    t = rng.uniform(0, 1)
                    d = seg / np.linalg.norm(seg)
                    perp = np.cross(d, rng.normal(size=3))
                    perp /= np.linalg.norm(perp)
                    p = t * seg + r * perp
                pts.append(p)
                link_of.append(b)
        self.local_pts = np.array(pts)
        self.true_link = np.array(link_of)
        self.body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"link{b}") for b in range(self.n + 1)]
        self.reset()

    def set_points(self, local_pts: np.ndarray, link: np.ndarray):
        """Replace the tracked points (body-local coordinates and link index per point)."""
        self.local_pts = np.asarray(local_pts, dtype=float)
        self.true_link = np.asarray(link)

    # ----- hidden command model -------------------------------------------------
    def joint_targets(self, u: np.ndarray) -> np.ndarray:
        q = np.array([js.offset for js in self.spec.joints], dtype=float)
        for k, j in enumerate(self.spec.perm):
            js = self.spec.joints[j]
            q[j] = js.offset + js.gain * u[k]
        return q

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        q0 = self.joint_targets(np.zeros(self.n))
        self.data.qpos[:] = q0
        self.data.ctrl[:] = q0
        mujoco.mj_forward(self.model, self.data)

    def command(self, u: np.ndarray) -> np.ndarray:
        """Send one command vector and wait until the arm settles. Returns the true qpos."""
        self.data.ctrl[:] = self.joint_targets(np.asarray(u, dtype=float))
        for _ in range(self.settle_steps):
            mujoco.mj_step(self.model, self.data)
        return self.data.qpos.copy()

    # ----- observation ----------------------------------------------------------
    def world_points(self) -> np.ndarray:
        out = np.empty_like(self.local_pts)
        for b in range(self.n + 1):
            bid = self.body_ids[b]
            R = self.data.xmat[bid].reshape(3, 3)
            m = self.true_link == b
            out[m] = self.local_pts[m] @ R.T + self.data.xpos[bid]
        return out

    def project(self, Xw: np.ndarray, cam: int = 0) -> np.ndarray:
        c = self.cams[cam]
        Xc = Xw @ c["R_cw"].T + c["t_cw"]
        uv = Xc[:, :2] / Xc[:, 2:3]
        K = c["K"]
        return uv * K[0, 0] + K[:2, 2]

    def observe(self, noise: bool = True, cam: int = 0) -> np.ndarray:
        uv = self.project(self.world_points(), cam)
        if noise and self.noise_px > 0:
            uv = uv + self.rng.normal(scale=self.noise_px, size=uv.shape)
        return uv

    def observe_all(self, noise: bool = True) -> np.ndarray:
        """[C, P, 2]: the tracked points in every camera."""
        return np.stack([self.observe(noise, c) for c in range(len(self.cams))])

    def ee_pixel(self) -> np.ndarray:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee")
        return self.project(self.data.site_xpos[sid][None])[0]

    def render(self, cam: int = 0) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.cam["height"], self.cam["width"])
        self._renderer.update_scene(self.data, camera=self.cam_names[cam])
        img = self._renderer.render()
        fx = getattr(self, "fx", None)
        img = fx(img, cam) if fx is not None else img
        den = getattr(self, "denoise", None)
        img = den(img) if den is not None else img
        mm = getattr(self, "motion_mask", None)
        return mm(img, cam) if mm is not None else img

    def set_camera_fx(self, fx):
        """Pass frames through a camera model (selfmodel.sim.camera_fx.CameraFX) and relight the scene."""
        self.fx = fx
        fx.light_scene(self.model)
        self._renderer = None

    # ----- ground truth (for scoring only) -----------------------------------------
    def ground_truth(self) -> dict:
        """Joint axes and anchors at the home pose (command 0), in camera coordinates."""
        self.reset()
        R, t = self.cam["R_cw"], self.cam["t_cw"]
        axes, anchors = [], []
        for j in range(self.n):
            axes.append(R @ self.data.xaxis[j])
            anchors.append(R @ self.data.xanchor[j] + t)
        Xc = self.world_points() @ R.T + t
        # channel view: channel k drives joint perm[k]
        perm = self.spec.perm
        parent_joint = np.arange(self.n) - 1  # serial chain
        inv = np.argsort(perm)
        ch_parent = np.array([inv[parent_joint[perm[k]]] if parent_joint[perm[k]] >= 0 else -1 for k in range(self.n)])
        return dict(
            axes=np.array(axes)[perm], anchors=np.array(anchors)[perm],
            types=[self.spec.joints[j].type for j in perm],
            gains=np.array([self.spec.joints[j].gain for j in perm]),
            channel_parent=ch_parent, points_cam=Xc, point_link=self.true_link,
            K=self.cam["K"], arm_length=self.spec.arm_length, rig=rig_from(self.cams),
        )
