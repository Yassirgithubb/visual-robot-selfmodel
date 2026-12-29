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

    def __init__(self, checkpoint: str, size: int = 256, chunk: int | None = None, stride: int = 2,
                 device: str | None = None):
        """size: side of the square image TAPIR sees. chunk: frames per chunk; None = as many as
        take about 3.5 GB (96 at 256 px, 24 at 512 px). device: None = CUDA when available."""
        import torch
        from tapnet.torch import tapir_model

        self.torch = torch
        self.model = tapir_model.TAPIR(pyramid_level=1, extra_convs=True)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.float().eval().to(self.device)  # the fit sets torch default dtype to float64
        self.size, self.stride = size, stride
        self.chunk = chunk or max(8, int(96 * (256 / size) ** 2))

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

    def crop_box(self, pad: int = 24, min_side: int = 256):
        """Square box around everything that moved (and the query points). The robot is
        usually a small part of the image; cropping before the resize keeps detail. The box
        does not depend on the input size, so a larger size means more pixels on the robot."""
        ys, xs = np.nonzero(self.motion > 25)
        xs = np.concatenate([xs, self.points[:, 0]])
        ys = np.concatenate([ys, self.points[:, 1]])
        x0, x1, y0, y1 = xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad
        side = max(x1 - x0, y1 - y0, min_side)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        return int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(side))

    def _prep(self, img, bx, by, side):
        """Crop the square box (it may run past the image edge) and resize it to the input size."""
        padded = cv2.copyMakeBorder(img, side, side, side, side, cv2.BORDER_CONSTANT)
        crop = padded[by + side:by + 2 * side, bx + side:bx + 2 * side]
        interp = cv2.INTER_AREA if side > self.size else cv2.INTER_CUBIC
        return cv2.resize(crop, (self.size, self.size), interpolation=interp)

    def _run(self, frames, q0):
        """TAPIR on [first frame] + frames, queried at the first frame. Returns tracks and confidence
        for the frames after the first, in input-image pixels."""
        torch = self.torch
        q = torch.from_numpy(np.concatenate([np.zeros((len(q0), 1)), q0[:, ::-1]], axis=1)).float()[None].to(self.device)
        video = np.stack(frames).astype(np.float32) / 127.5 - 1
        with torch.no_grad():
            out = self.model(torch.from_numpy(video)[None].to(self.device), q)
        p_vis = (1 - torch.sigmoid(out["occlusion"][0])) * (1 - torch.sigmoid(out["expected_dist"][0]))
        return out["tracks"][0].cpu().numpy()[:, 1:].transpose(1, 0, 2), p_vis.cpu().numpy()[:, 1:].T

    def finish(self, release: bool = True):
        """Returns (frame indices [F], tracks [F, P, 2] in pixels, confidence [F, P] in 0-1).

        Confidence is TAPIR's P(not occluded) * P(position is accurate); above 0.5 counts as visible.

        Every chunk is prefixed with the first frame and queried there, so each frame is
        matched against the original appearance of each point. This avoids the drift that
        chaining chunk to chunk accumulates. release=False keeps the frames for track_zoomed.
        """
        bx, by, side = self.crop_box()
        scale = self.size / side
        frames = [self._prep(f, bx, by, side) for f in self.frames]
        # pixel centres are at integers in our images and at +0.5 in TAPIR's coordinates
        q0 = (self.points - [bx, by] + 0.5) * scale
        F = len(frames)
        tracks = np.zeros((F, len(q0), 2), np.float32)
        conf = np.zeros((F, len(q0)), np.float32)
        tracks[0], conf[0] = q0, 1.0
        for start in range(1, F, self.chunk - 1):
            end = min(F, start + self.chunk - 1)
            tracks[start:end], conf[start:end] = self._run([frames[0]] + frames[start:end], q0)
        tracks = tracks / scale + [bx, by] - 0.5
        if release:
            self.release()
        return np.array(self.index), tracks, conf

    def track_zoomed(self, points: np.ndarray, guide: np.ndarray, guide_conf: np.ndarray, chunk: int = 12,
                     pad: int = 16, min_side: int = 96):
        """Track points in a small part of the robot (one link) with a crop that follows it.

        guide [F, G, 2] and guide_conf [F, G] are where a first pass put that part in every kept
        frame. Each chunk gets its own square crop around the points' first-frame positions and
        the guide's confident positions in that chunk, so the part fills much more of TAPIR's
        input. Every chunk is still queried at the first frame. Returns (tracks [F, P, 2], confidence [F, P])."""
        P, F = len(points), len(self.frames)
        tracks = np.zeros((F, P, 2), np.float32)
        conf = np.zeros((F, P), np.float32)
        tracks[0], conf[0] = points, 1.0
        for start in range(1, F, chunk - 1):
            end = min(F, start + chunk - 1)
            g, c = guide[start:end], guide_conf[start:end] > 0.5
            seen = g[c] if c.sum() >= 3 else g.reshape(-1, 2)
            lo, hi = np.percentile(seen, 2, axis=0), np.percentile(seen, 98, axis=0)  # ignore stray guide points
            lo = np.minimum(lo, np.minimum(points.min(0), guide[0].min(0))) - pad
            hi = np.maximum(hi, np.maximum(points.max(0), guide[0].max(0))) + pad
            side = int(round(max(*(hi - lo), min_side)))
            bx, by = (int(round(v)) for v in (lo + hi - side) / 2)
            scale = self.size / side
            frames = [self._prep(f, bx, by, side) for f in [self.frames[0]] + self.frames[start:end]]
            tr, cf = self._run(frames, (points - [bx, by] + 0.5) * scale)
            tracks[start:end], conf[start:end] = tr / scale + [bx, by] - 0.5, cf
        return tracks, conf

    def track_stabilized(self, points: np.ndarray, guide: np.ndarray, use: np.ndarray | None = None,
                         chunk: int = 12, pad: int = 16, max_zoom: float = 4.0, wider: float = 1.0):
        """Track points of one link in a small picture that moves, turns and scales with the link.

        use: which stored frames to track (positions in self.frames, first frame first); None = all.
        guide [F, P, 2]: where a fitted model puts these points in those frames. For each frame the best
        shift + turn + scale from the first frame to the guide is taken out before TAPIR sees it, and put back
        afterwards. TAPIR reports a few percent less motion than there is, for all points of a link alike; here
        it only sees what the model got wrong, so that error becomes a few percent of a small number.
        The picture is blown up max_zoom times at most (more only blurs it, and TAPIR gets unsure) and shows
        wider times the link's own size: a wider view is less exact but TAPIR is sure of more points.
        Returns (tracks [F, P, 2], confidence [F, P])."""
        stored = self.frames if use is None else [self.frames[i] for i in use]
        P, F = len(points), len(stored)
        lo, hi = points.min(0) - pad, points.max(0) + pad
        side = wider * float(max(*(hi - lo), self.size / max_zoom))
        corner, scale = (lo + hi - side) / 2, self.size / side
        c0 = points.mean(0)
        z0 = (points - c0) @ [1, 1j]
        M = np.zeros((F, 2, 3))  # first-frame pixel -> pixel in frame f
        for f in range(F):
            g = points if f == 0 else guide[f]
            z = (g - g.mean(0)) @ [1, 1j]
            a = (np.conj(z0) @ z) / max(float(np.sum(np.abs(z0) ** 2)), 1e-9) if P > 1 else 1.0
            a = a / max(abs(a), 1e-9) * np.clip(abs(a), 0.5, 2.0)
            R = np.array([[a.real, -a.imag], [a.imag, a.real]])
            M[f] = np.hstack([R, (g.mean(0) - R @ c0)[:, None]])
        # input pixel -> first-frame pixel (pixel centres at integers in both)
        In = np.diag([1 / scale, 1 / scale, 1.0])
        In[:2, 2] = corner + (0.5 / scale - 0.5)
        frames = [cv2.warpAffine(img, M[f] @ In, (self.size, self.size), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
                  for f, img in enumerate(stored)]
        q0 = (points - corner + 0.5) * scale
        tracks, conf = np.zeros((F, P, 2)), np.zeros((F, P))
        tracks[0], conf[0] = points, 1.0
        for start in range(1, F, chunk - 1):
            end = min(F, start + chunk - 1)
            tr, cf = self._run([frames[0]] + frames[start:end], q0)
            home = tr / scale + corner - 0.5
            tracks[start:end] = np.einsum("fij,fpj->fpi", M[start:end, :, :2], home) + M[start:end, None, :, 2]
            conf[start:end] = cf
        return tracks, conf

    def release(self):
        """Drop the stored frames and free GPU memory before the fit, which is slow and runs on the CPU."""
        self.frames = None
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()
