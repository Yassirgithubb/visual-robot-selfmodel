"""Point trackers that turn a video into 2D tracks.

LKTracker: OpenCV pyramidal Lucas-Kanade, frame to frame, with a forward-backward
check. No learned weights, very cheap, but a lost point stays lost.

TapirTracker: DeepMind's BootsTAPIR (tapnet, Apache 2.0), run offline on chunks of
video. Needs `pip install --no-deps git+https://github.com/google-deepmind/tapnet`,
`dm-tree`, `einshape`, and the checkpoint from
https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt
"""

from __future__ import annotations

import cv2
import numpy as np


class LKTracker:
    def __init__(self, win: int = 21, levels: int = 4, fb_thresh: float = 0.7):
        self.params = dict(winSize=(win, win), maxLevel=levels,
                           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
        self.fb_thresh = fb_thresh

    def start(self, rgb: np.ndarray, points: np.ndarray):
        self.prev = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.pts = points.astype(np.float32).copy()
        self.alive = np.ones(len(points), bool)

    def step(self, rgb: np.ndarray):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        p0 = self.pts.reshape(-1, 1, 2)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, p0, None, **self.params)
        p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, p1, None, **self.params)
        fb = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < self.fb_thresh)
        self.alive &= ok
        self.pts = np.where(self.alive[:, None], p1.reshape(-1, 2), self.pts)
        self.prev = gray
        return self.pts.copy(), self.alive.copy()


class TapirTracker:
    """Collects frames, then tracks offline in chunks so long videos fit in memory."""

    def __init__(self, checkpoint: str, size: int = 256, chunk: int = 96, stride: int = 2):
        import torch
        from tapnet.torch import tapir_model

        self.torch = torch
        self.model = tapir_model.TAPIR(pyramid_level=1, extra_convs=True)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model.float().eval()  # the fit sets torch default dtype to float64
        self.size, self.chunk, self.stride = size, chunk, stride

    def start(self, rgb: np.ndarray, points: np.ndarray):
        self.h, self.w = rgb.shape[:2]
        self.points = points.astype(np.float32)
        self.frames = [rgb]
        self.index = [0]
        self.motion = np.zeros(rgb.shape[:2], np.float32)

    def step(self, rgb: np.ndarray, frame_index: int, keep: bool = False):
        if keep or frame_index % self.stride == 0:
            self.frames.append(rgb)
            self.index.append(frame_index)
            diff = np.abs(rgb.astype(np.int16) - self.frames[0].astype(np.int16)).max(-1)
            self.motion = np.maximum(self.motion, diff)

    def crop_box(self, pad: int = 24):
        """Square box around everything that moved (and the query points). The robot is
        usually a small part of the image; cropping before the 256 px resize keeps detail."""
        ys, xs = np.nonzero(self.motion > 25)
        xs = np.concatenate([xs, self.points[:, 0]])
        ys = np.concatenate([ys, self.points[:, 1]])
        x0, x1, y0, y1 = xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad
        side = max(x1 - x0, y1 - y0, self.size)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        return int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(side))

    def finish(self):
        """Returns (frame indices [F], tracks [F, P, 2] in pixels, visible [F, P]).

        Every chunk is prefixed with the first frame and queried there, so each frame is
        matched against the original appearance of each point. This avoids the drift that
        chaining chunk to chunk accumulates.
        """
        torch = self.torch
        bx, by, side = self.crop_box()
        scale = self.size / side

        def prep(img):
            # pad so the box may run past the image edge, crop, resize
            padded = cv2.copyMakeBorder(img, side, side, side, side, cv2.BORDER_CONSTANT)
            crop = padded[by + side:by + 2 * side, bx + side:bx + 2 * side]
            return cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)

        frames = [prep(f) for f in self.frames]
        q0 = (self.points - [bx, by]) * scale
        q = torch.from_numpy(np.concatenate([np.zeros((len(q0), 1)), q0[:, ::-1]], axis=1)).float()[None]  # (t, y, x)
        F = len(frames)
        tracks = np.zeros((F, len(q0), 2), np.float32)
        vis = np.zeros((F, len(q0)), bool)
        tracks[0], vis[0] = q0, True
        first = frames[0]
        for start in range(1, F, self.chunk - 1):
            end = min(F, start + self.chunk - 1)
            video = np.stack([first] + frames[start:end]).astype(np.float32) / 127.5 - 1
            with torch.no_grad():
                out = self.model(torch.from_numpy(video)[None], q)
            tr = out["tracks"][0].numpy()  # [P, T, 2] (x, y)
            p_vis = (1 - torch.sigmoid(out["occlusion"][0])) * (1 - torch.sigmoid(out["expected_dist"][0]))
            tracks[start:end] = tr[:, 1:].transpose(1, 0, 2)
            vis[start:end] = (p_vis > 0.5).numpy()[:, 1:].T
        tracks = tracks / scale + [bx, by]
        self.frames = None
        return np.array(self.index), tracks, vis
