"""MP4 of what the tracker does: every tracked point drawn on the frames it was tracked on.

Each point is a coloured dot (colour = link), with a thin line to where that point really is
(white tick). Hollow = the tracker says it can't see the point. The top line gives the median
and 90th-percentile error of the visible points in that frame. Two cameras side by side.

python scripts/tracking_video.py --seed 0 --realism high --size 512 --out outputs/tracking_seed0_high.mp4
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402

from selfmodel.ident.excite import schedule  # noqa: E402
from selfmodel.perception.pipeline import pick_points_multi  # noqa: E402
from selfmodel.perception.trackers import TapirTracker  # noqa: E402
from selfmodel.sim.record import SimRobot, random_camera, second_camera  # noqa: E402
from selfmodel.sim.robot_gen import random_arm  # noqa: E402
from selfmodel.sim.video import run_video  # noqa: E402

COLORS = [(255, 255, 255), (255, 80, 80), (80, 220, 80), (80, 160, 255), (255, 200, 40), (220, 80, 255), (40, 230, 230), (255, 140, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--joints", type=int, default=4)
    ap.add_argument("--realism", choices=["none", "low", "high"], default="high")
    ap.add_argument("--denoise", type=float, default=0.0)
    ap.add_argument("--moving-only", action="store_true")
    ap.add_argument("--allow-impossible", action="store_true",
                    help="keep commands that put the arm through the floor or through itself (old behaviour)")
    ap.add_argument("--edges", action="store_true", help="track on edge images of what moves")
    ap.add_argument("--edge-mix", type=float, default=0.0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--max-points", type=int, default=150)
    ap.add_argument("--commands", type=int, default=0, help="how many commands to film; 0 = all sweeps (one joint at a time)")
    ap.add_argument("--fovy", type=float, default=45.0, help="camera field of view, deg; smaller = the arm fills more of the image")
    ap.add_argument("--move-s", type=float, default=0.8, help="seconds per move; larger = slower moves")
    ap.add_argument("--checkpoint", default="checkpoints/bootstapir_checkpoint_v2.pt")
    ap.add_argument("--out", default="outputs/tracking.mp4")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    spec = random_arm(rng, args.joints)
    cam = random_camera(rng, spec, fovy=args.fovy)
    robot = SimRobot(spec, [cam, second_camera(spec, cam, 45.0)], rng)
    if args.realism != "none":
        from selfmodel.sim.camera_fx import CameraFX
        robot.set_camera_fx(CameraFX(args.realism, seed=args.seed, n_cams=2))
    if args.denoise:
        from selfmodel.sim.camera_fx import denoiser
        robot.denoise = denoiser(args.denoise)
    cmds, sweeps, _ = schedule(spec.n_joints, rng, n_random=10)
    if not args.allow_impossible:  # no poses through the floor or through the arm itself
        from selfmodel.sim.feasible import make_feasible
        cmds, feas = make_feasible(robot, cmds, np.random.default_rng(args.seed + 1000), 1 + sum(len(v) for v in sweeps.values()))
        print(f"      impossible poses replaced: {feas}", flush=True)
    if args.moving_only:
        from selfmodel.sim.camera_fx import MotionMask
        mm = MotionMask(); mm.learn(robot, cmds); robot.motion_mask = mm
    if args.edges:
        from selfmodel.sim.camera_fx import MotionEdges
        me = MotionEdges(mix=args.edge_mix)
        me.learn(robot, cmds)
        robot.motion_mask = me
        robot.edge_points = args.edge_mix == 0
    n_cmd = args.commands or 1 + 7 * spec.n_joints  # home, then the one-joint-at-a-time sweeps
    cmds = cmds[:n_cmd]

    _, local, link, seen, _ = pick_points_multi(robot, args.max_points, fill=True)
    frames = [[], []]
    truth = [[], []]

    def on_frame(i, rgb0):
        for c in range(2):
            frames[c].append(rgb0 if c == 0 else robot.render(c))
            truth[c].append(robot.observe(noise=False, cam=c))

    run_video(robot, cmds, on_frame, move_s=args.move_s)
    print(f"{len(frames[0])} frames, {len(cmds)} commands", flush=True)

    trk = TapirTracker(args.checkpoint, size=args.size, stride=1)
    panels = []
    for c in range(2):
        px, ok = seen[c]
        ids = np.nonzero(ok)[0]
        trk.start(frames[c][0], px[ids])
        for i in range(1, len(frames[c])):
            trk.step(frames[c][i], i)
        _, tr, conf = trk.finish()
        true = np.stack(truth[c])[:, ids]
        err = np.linalg.norm(tr - true, axis=-1)
        vis = conf > 0.5
        print(f"camera {c + 1}: arm spans about {np.ptp(true.reshape(-1, 2), 0).round()} px; {len(ids)} points, median error {np.median(err[vis]):.2f} px, "
              f"90% {np.percentile(err[vis], 90):.2f} px, visible {vis.mean():.0%}", flush=True)
        for L in np.unique(link[ids]):
            k = link[ids] == L
            e_l = err[:, k][vis[:, k]]
            if len(e_l):
                print(f"   link {L}: {k.sum()} points, median {np.median(e_l):.2f} px, 90% {np.percentile(e_l, 90):.2f} px, "
                      f"over 5 px {np.mean(e_l > 5):.1%}", flush=True)
        # crop around the arm and enlarge, so pixel errors are visible
        allp = true.reshape(-1, 2)
        x0, y0 = np.maximum(allp.min(0) - 40, 0).astype(int)
        x1, y1 = np.minimum(allp.max(0) + 40, [img_w - 1 for img_w in (frames[c][0].shape[1], frames[c][0].shape[0])]).astype(int)
        side = max(x1 - x0, y1 - y0)
        z = 600 / side
        out = []
        for t, img in enumerate(frames[c]):
            crop = img[y0:y0 + side, x0:x0 + side]
            crop = cv2.copyMakeBorder(crop, 0, side - crop.shape[0], 0, side - crop.shape[1], cv2.BORDER_CONSTANT)
            im = np.ascontiguousarray(cv2.resize(crop, (600, 600), interpolation=cv2.INTER_NEAREST)[..., ::-1])
            P0 = (tr[t] - [x0, y0]) * z
            P1 = (true[t] - [x0, y0]) * z
            for k, p in enumerate(ids):
                col = COLORS[link[p] % len(COLORS)][::-1]
                a, b = tuple(np.round(P0[k]).astype(int)), tuple(np.round(P1[k]).astype(int))
                cv2.line(im, a, b, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.drawMarker(im, b, (255, 255, 255), cv2.MARKER_CROSS, 5, 1)
                cv2.circle(im, a, 3, col, -1 if vis[t, k] else 1, cv2.LINE_AA)
            e = err[t][vis[t]]
            txt = f"camera {c + 1} (x{z:.1f})  frame {t}  error median {np.median(e):.1f} px  90% {np.percentile(e, 90):.1f} px" if len(e) else f"camera {c + 1}  frame {t}"
            cv2.rectangle(im, (0, 0), (im.shape[1], 26), (0, 0, 0), -1)
            cv2.putText(im, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            out.append(im)
        panels.append(out)

    h, w = panels[0][0].shape[:2]
    legend = np.zeros((30, 2 * w, 3), np.uint8)
    x = 8
    for i in range(1, spec.n_joints + 1):
        cv2.circle(legend, (x + 6, 15), 5, COLORS[i % len(COLORS)][::-1], -1)
        cv2.putText(legend, f"link {i}", (x + 16, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        x += 80
    cv2.putText(legend, "dot = tracked, white cross = true position, hollow = tracker says hidden",
                (x + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    raw = str(Path(args.out).with_suffix(".raw.mp4"))
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), 20, (2 * w, h + 30))
    for a, b in zip(*panels):
        vw.write(np.vstack([legend, np.hstack([a, b])]))
    vw.release()
    # re-encode to H.264 so it plays on phones, if ffmpeg is around (imageio-ffmpeg ships one)
    try:
        import shutil
        import subprocess
        exe = shutil.which("ffmpeg")
        if exe is None:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([exe, "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "22", "-movflags", "+faststart", args.out], check=True)
        os.remove(raw)
    except Exception as e:  # keep the mp4v file
        os.replace(raw, args.out)
        print("H.264 re-encode skipped:", e)
    print(args.out)


if __name__ == "__main__":
    main()
