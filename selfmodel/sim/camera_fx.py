"""Make rendered frames look like real camera footage.

The scene lighting is randomized once (direction, colour, strength, shadows), then every
frame goes through a camera model: auto-exposure flicker, white balance, lens vignetting,
defocus, motion blur, sensor noise (shot + read), film grain, optional black and white, and
video-codec compression. Tracking runs on these frames; the fit and the scoring never see
them, so ground truth is unchanged.

Levels: "low" is a good webcam in a lit room, "high" a cheap webcam in a dim room.
The effects draw from their own random generator, so the arm, the points and the
commands stay the same as without them.
"""
from __future__ import annotations

import cv2
import numpy as np

LEVELS = {
    #        grain  read  shot  blur_px defocus jpeg flicker vignette wb    light_jitter
    "low": dict(grain=3.0, read=2.0, shot=0.6, blur=0.35, defocus=0.6, jpeg=80, flicker=0.03, vignette=0.25, wb=0.05, light=0.3),
    "high": dict(grain=8.0, read=5.0, shot=1.5, blur=0.7, defocus=1.2, jpeg=45, flicker=0.08, vignette=0.5, wb=0.12, light=0.6),
}


class CameraFX:
    def __init__(self, level: str = "low", seed: int = 0, gray: bool = False, n_cams: int = 1):
        self.p = LEVELS[level]
        self.rng = np.random.default_rng(seed + 1000)
        self.gray = gray
        p, r = self.p, self.rng
        # fixed per camera: white balance, vignette centre, base exposure, defocus
        self.cam = [dict(wb=1 + r.uniform(-p["wb"], p["wb"], 3),
                         exposure=r.uniform(0.85, 1.1),
                         defocus=r.uniform(0.5, 1.0) * p["defocus"],
                         vc=r.uniform(-0.1, 0.1, 2)) for _ in range(n_cams)]
        self.prev = [None] * n_cams
        self.ae = [None] * n_cams  # auto-exposure gain, adapts slowly
        self.t = 0

    def light_scene(self, model):
        """Randomize the MuJoCo lights once: direction, colour, strength and shadows."""
        r, s = self.rng, self.p["light"]
        for i in range(model.nlight):
            d = model.light_dir[i] + r.normal(scale=s, size=3)
            d[2] = -abs(d[2]) - 0.2
            model.light_dir[i] = d / np.linalg.norm(d)
            model.light_pos[i] += r.normal(scale=0.5 * s, size=3)
            tint = 1 + r.uniform(-0.15, 0.15, 3) * s
            model.light_diffuse[i] = np.clip(model.light_diffuse[i] * r.uniform(1 - s / 2, 1 + s / 3) * tint, 0, 1)
            model.light_specular[i] = r.uniform(0.1, 0.4)
            model.light_castshadow[i] = 1
        model.vis.headlight.ambient[:] = r.uniform(0.15, 0.3)
        model.vis.headlight.diffuse[:] = r.uniform(0.3, 0.6)

    def __call__(self, rgb: np.ndarray, cam: int = 0) -> np.ndarray:
        p, r, c = self.p, self.rng, self.cam[cam]
        h, w = rgb.shape[:2]
        img = rgb.astype(np.float32)
        # motion blur: the shutter stays open part of the frame time, so blend in the previous frame
        if self.prev[cam] is not None and p["blur"] > 0:
            img = (1 - p["blur"] / 2) * img + (p["blur"] / 2) * self.prev[cam]
        self.prev[cam] = rgb.astype(np.float32)
        if c["defocus"] > 0:
            img = cv2.GaussianBlur(img, (0, 0), c["defocus"])
        # exposure (slow flicker from auto-exposure and mains lighting), white balance, vignette
        gain = c["exposure"] * (1 + p["flicker"] * np.sin(0.7 * self.t + cam) + 0.3 * p["flicker"] * r.normal())
        # auto-exposure: aim the 95th percentile at about 200, adapting over a few frames
        target = 200.0 / max(np.percentile(img[::8, ::8], 95), 1.0)
        self.ae[cam] = target if self.ae[cam] is None else 0.8 * self.ae[cam] + 0.2 * target
        img = img * gain * self.ae[cam] * c["wb"]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rr = ((xx / w - 0.5 - c["vc"][0]) ** 2 + (yy / h - 0.5 - c["vc"][1]) ** 2) / 0.5
        img = img * (1 - p["vignette"] * rr)[..., None]
        # sensor: shot noise grows with brightness, read noise is constant, grain is blotchy
        img = img + r.normal(size=img.shape).astype(np.float32) * np.sqrt(np.maximum(img, 0)) * p["shot"] * 0.3
        img = img + r.normal(scale=p["read"], size=img.shape).astype(np.float32)
        grain = cv2.GaussianBlur(r.normal(size=(h, w)).astype(np.float32), (0, 0), 0.8)
        img = img + (p["grain"] * grain / (grain.std() + 1e-6))[..., None]
        if self.gray:
            img = np.repeat(img @ np.array([0.299, 0.587, 0.114], np.float32), 3).reshape(h, w, 3)
        img = np.clip(img, 0, 255).astype(np.uint8)
        # video codec: JPEG blocks and ringing
        ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(p["jpeg"])])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()
        if cam == len(self.cam) - 1:
            self.t += 1
        return img


def denoiser(strength: float = 5.0):
    """Clean a frame before tracking: non-local means on the colour image (OpenCV). This is
    the tracker's preprocessing, the part that would run on a real camera too."""
    def run(rgb: np.ndarray) -> np.ndarray:
        return cv2.fastNlMeansDenoisingColored(np.ascontiguousarray(rgb), None, strength, strength, 5, 15)
    return run


class MotionMask:
    """Keep only pixels that move: the cameras are fixed, so a background image is learned
    from the video itself (per-pixel median of frames with the arm in different poses),
    and every pixel close to it is set to the background's mean grey. A soft, dilated mask
    keeps the arm's edges and texture intact. Shadows the arm casts also count as moving."""

    def __init__(self, thresh: float = 25.0, grow_px: int = 7):
        self.thresh, self.grow = thresh, grow_px
        self.bg = {}

    def learn(self, robot, commands, n: int = 15, seed: int = 0):
        """Render the arm at n commands spread over the schedule and take the median per camera."""
        idx = np.linspace(0, len(commands) - 1, n).astype(int)
        shots = {c: [] for c in range(len(robot.cams))}
        mask, robot.motion_mask = getattr(robot, "motion_mask", None), None  # learn from unmasked frames
        for i in idx:
            robot.command(commands[i])
            for c in shots:
                shots[c].append(robot.render(c).astype(np.int16))
        robot.motion_mask = mask
        robot.reset()
        self.bg = {c: np.median(np.stack(s), 0).astype(np.int16) for c, s in shots.items()}

    def __call__(self, rgb: np.ndarray, cam: int = 0) -> np.ndarray:
        bg = self.bg.get(cam)
        if bg is None:
            return rgb
        diff = cv2.GaussianBlur(np.abs(rgb.astype(np.int16) - bg).max(-1).astype(np.float32), (0, 0), 1.5)
        m = (diff > self.thresh).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))  # drops isolated noise
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.grow + 1,) * 2))
        soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0)[..., None]
        fill = np.float32(bg.mean())
        return (rgb * soft + fill * (1 - soft)).astype(np.uint8)


class MotionEdges(MotionMask):
    """Track edges of what moves: the moving region is found as in MotionMask, then only its
    outline (the silhouette against the learned background) and the strong edges inside it
    (link boundaries, joints, texture) are kept, drawn white on black. Edges come from a
    smoothed frame, so sensor grain does not make edges of its own. mix > 0 keeps that share
    of the usual (full) frame under the edges, so the tracker sees both the image and the
    edges; with mix = 0 points are picked on the edges only (select_points sees robot.edge_points).
    no_shadow drops moving pixels that only got darker without changing colour (the arm's shadow)."""

    def __init__(self, thresh: float = 25.0, canny=(40, 100), smooth: float = 1.5, width: int = 1,
                 mix: float = 0.0, no_shadow: bool = True):
        super().__init__(thresh=thresh, grow_px=3)
        self.canny, self.smooth, self.width, self.mix, self.no_shadow = canny, smooth, width, mix, no_shadow

    def moving(self, rgb: np.ndarray, cam: int) -> np.ndarray:
        bg = self.bg[cam]
        diff = cv2.GaussianBlur(np.abs(rgb.astype(np.int16) - bg).max(-1).astype(np.float32), (0, 0), 1.5)
        m = diff > self.thresh
        if self.no_shadow:  # a shadow only darkens the background: every channel scaled by about the same factor < 1
            f = cv2.GaussianBlur(rgb, (0, 0), 1.5).astype(np.float32) + 4.0
            b = cv2.GaussianBlur(bg.astype(np.float32), (0, 0), 1.5) + 4.0
            r = f / b
            rm = r.mean(-1)
            m &= ~((rm < 0.92) & (rm > 0.15) & ((r.max(-1) - r.min(-1)) < 0.12 * np.maximum(rm, 0.3) + 0.05))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    def __call__(self, rgb: np.ndarray, cam: int = 0) -> np.ndarray:
        if self.bg.get(cam) is None:
            return rgb
        m = self.moving(rgb, cam)
        sm = cv2.GaussianBlur(rgb, (0, 0), self.smooth)
        inner = cv2.Canny(cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY), *self.canny)
        near = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.grow + 1,) * 2))
        outline = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        e = ((inner > 0) & (near > 0)) | (outline > 0)
        e = e.astype(np.uint8) * 255
        if self.width > 1:
            e = cv2.dilate(e, np.ones((self.width, self.width), np.uint8))
        e = cv2.GaussianBlur(e, (0, 0), 0.8).astype(np.float32)[..., None]
        if self.mix > 0:  # the usual frame, with the moving edges drawn over it
            a = e / 255.0
            return np.clip(rgb * self.mix * (1 - a) + 255.0 * a, 0, 255).astype(np.uint8)
        return np.repeat(e, 3, -1).astype(np.uint8)
