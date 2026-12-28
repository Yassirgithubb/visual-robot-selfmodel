"""DROID (Khazatsky et al. 2024): real Franka arms filmed by two fixed outside cameras, with joint angles.

Raw episodes are public on Google Cloud Storage (gs://gresearch/robotics/droid_raw, 1.0.1). Per episode we use:
- metadata_*.json: camera serial numbers and camera poses,
- trajectory.h5: joint angles at every step (15 Hz) and camera poses per step,
- recordings/MP4/<serial>.mp4: the left image of each outside ZED 2 camera, 1280x720, one frame per step.

Camera poses are 6-vectors in the robot base frame: position, then Euler angles ("xyz"), camera-to-base.
They were estimated by DROID's own calibration. Intrinsics are not published with the MP4s; ZED 2 at
720p has a focal length near 530 px, so the fit refines it. Nothing here uses the arm's known geometry
to identify it: cartesian_position (forward kinematics) is used only to choose recordings and to score.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

BUCKET = "https://storage.googleapis.com/storage/v1/b/gresearch/o"
FILES = "https://storage.googleapis.com/gresearch/"
ROOT = "robotics/droid_raw/1.0.1/"
NOMINAL_F = 530.0  # ZED 2, 1280x720


def _list(prefix: str, delimiter: bool = True, max_results: int = 1000):
    url = f"{BUCKET}?prefix={urllib.request.quote(prefix)}&maxResults={max_results}" + ("&delimiter=/" if delimiter else "")
    d = json.load(urllib.request.urlopen(url))
    return d.get("prefixes", []), [i["name"] for i in d.get("items", [])]


def list_episodes(lab: str, max_days: int = 3, per_day: int = 10, outcome: str = "success") -> list:
    """Episode folders (GCS prefixes) of one lab."""
    days, _ = _list(f"{ROOT}{lab}/{outcome}/")
    eps = []
    for d in days[:max_days]:
        eps += _list(d)[0][:per_day]
    return eps


def _get(name: str, dest: Path):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FILES + urllib.request.quote(name), dest)
    return dest


def download(episode: str, cache: str | Path = "data/droid", video: bool = True) -> Path:
    """Fetch metadata, trajectory.h5 and (video=True) both outside cameras' MP4s. Returns the local folder."""
    _, items = _list(episode, delimiter=False)
    local = Path(cache) / episode[len(ROOT):].replace(":", "-").rstrip("/")
    meta_name = next(i for i in items if Path(i).name.startswith("metadata_"))
    meta = json.loads(_get(meta_name, local / "metadata.json").read_text())
    _get(episode + "trajectory.h5", local / "trajectory.h5")
    if video:
        for k in ("ext1", "ext2"):
            _get(f"{episode}recordings/MP4/{meta[k + '_cam_serial']}.mp4", local / f"{k}.mp4")
    return local


def camera_pose(vec) -> tuple:
    """(R_cw, t_cw) world(base)->camera from DROID's camera-to-base 6-vector."""
    R = Rotation.from_euler("xyz", vec[3:]).as_matrix()  # camera axes in the base frame
    return R.T, -R.T @ np.asarray(vec[:3])


def load(local: Path) -> dict:
    """Joint angles [N, 7], flange position [N, 3] (scoring only), camera poses, and video paths."""
    import h5py

    local = Path(local)
    meta = json.loads((local / "metadata.json").read_text())
    with h5py.File(local / "trajectory.h5") as f:
        q = f["observation/robot_state/joint_positions"][:]
        ee = f["observation/robot_state/cartesian_position"][:]
        cams = []
        for k in ("ext1", "ext2"):
            s = meta[k + "_cam_serial"]
            R, t = camera_pose(f[f"observation/camera_extrinsics/{s}_left"][0])
            cams.append(dict(serial=s, R_cw=R, t_cw=t, video=local / f"{k}.mp4"))
    return dict(q=q, ee=ee, cams=cams, meta=meta, task=meta.get("current_task", ""))


def project(X, cam, f=NOMINAL_F, size=(1280, 720)):
    Xc = X @ cam["R_cw"].T + cam["t_cw"]
    uv = f * Xc[:, :2] / Xc[:, 2:3] + np.array(size) / 2
    return uv, Xc[:, 2]


def view_score(d: dict, margin: int = 60) -> dict:
    """How often the flange is in front of both cameras and inside both images (to choose recordings only),
    and how far the joints move."""
    inside = np.ones(len(d["q"]), bool)
    for cam in d["cams"]:
        uv, z = project(d["ee"][:, :3], cam)
        inside &= (z > 0.15) & (uv[:, 0] > margin) & (uv[:, 0] < 1280 - margin) & (uv[:, 1] > margin) & (uv[:, 1] < 720 - margin)
    rng = np.degrees(d["q"].max(0) - d["q"].min(0))
    return dict(both_views=float(inside.mean()), joint_range_deg=rng.round(0).tolist(), min_range_deg=float(rng.min()),
                steps=len(d["q"]))


def read_frames(path, step: int = 1) -> np.ndarray:
    """All frames of an MP4 as RGB uint8 [F, H, W, 3]."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    out, i = [], 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if i % step == 0:
            out.append(im[:, :, ::-1])
        i += 1
    return np.array(out)


def moving_mask(frames: np.ndarray, k: int, thresh: int = 40, sample: int = 60) -> np.ndarray:
    """Pixels of frame k that differ from the per-pixel median of the video: the arm (and anything else that
    moves, such as a held object or a person), standing in for a promptable segmenter."""
    import cv2

    idx = np.linspace(0, len(frames) - 1, min(sample, len(frames))).astype(int)
    med = np.median(frames[idx], axis=0).astype(np.int16)
    diff = np.abs(frames[k].astype(np.int16) - med).max(-1)
    m = (diff > thresh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.erode(m, np.ones((7, 7), np.uint8))
