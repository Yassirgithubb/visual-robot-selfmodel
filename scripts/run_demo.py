"""End-to-end prototype: random simulated arm -> video tracks + commands -> URDF/DH -> pixel reaching.

    python scripts/run_demo.py --seed 0 --joints 4
    python scripts/run_demo.py --seed 3 --joints 4 --slide-prob 0.3 --render
    python scripts/run_demo.py --seed 0 --cameras 2 --tracker tapir     # calibrated stereo rig
    python scripts/run_demo.py --robot ur5 --cameras 2 --cube 0.08 --place-camera   # a real robot's URDF
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Headless rendering on Linux; Windows and macOS use MuJoCo's default backend.
if sys.platform.startswith("linux") and any(a in sys.argv for a in ("--render", "--seen-points", "--place-camera", "--frame", "lk", "tapir")):
    os.environ.setdefault("MUJOCO_GL", "egl")  # must be set before mujoco is imported

from selfmodel.evaluation.metrics import dh_consistency, geometry_errors, holdout_prediction, reaching  # noqa: E402
from selfmodel.ident.excite import collect, collect_all, schedule  # noqa: E402
from selfmodel.ident.export import dh_parameters, to_urdf  # noqa: E402
from selfmodel.ident.finish import finish, held_out_error, well_seen  # noqa: E402
from selfmodel.ident.fit import identify  # noqa: E402
from selfmodel.ident.fit_multiview import identify_multiview  # noqa: E402
from selfmodel.ident.order import refine_order  # noqa: E402
from selfmodel.ident.structure import discover  # noqa: E402
from selfmodel.sim.record import SimRobot, random_camera, rig_from, second_camera  # noqa: E402
from selfmodel.sim.robot_gen import random_arm  # noqa: E402


def overlay(robot, model, u, path):
    """Render the arm at command u; green = tracked points, red = model prediction."""
    from PIL import Image, ImageDraw

    robot.command(u)
    img = Image.fromarray(robot.render())
    draw = ImageDraw.Draw(img)
    obs = robot.observe(noise=False)
    pred = model.predict_pixels(u)[0]
    for i in np.flatnonzero(model.point_link > 0):
        x, y = obs[i]
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], outline=(40, 220, 90))
        x, y = pred[i]
        draw.line([x - 3, y, x + 3, y], fill=(240, 60, 60))
        draw.line([x, y - 3, x, y + 3], fill=(240, 60, 60))
    img.save(path)


def model_change(a, b):
    """Largest change of any joint between two fitted models: axis direction (deg) and, for revolute
    joints, axis position (% of the arm's size, from the tracked points). Needs no ground truth."""
    pts = a.X0[np.isfinite(a.X0[:, 0])]
    size = float(np.max(np.linalg.norm(pts - pts.mean(0), axis=1))) if len(pts) else 1.0
    da, dp = 0.0, 0.0
    for k in range(len(a.types)):
        da = max(da, float(np.degrees(np.arccos(np.clip(abs(a.w[k] @ b.w[k]), -1, 1)))))
        if a.types[k] == "hinge" and b.types[k] == "hinge":
            v = b.p[k] - a.p[k]
            dp = max(dp, 100 * float(np.linalg.norm(v - (v @ a.w[k]) * a.w[k])) / size)
    return da, dp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--joints", type=int, default=4)
    ap.add_argument("--robot", help="use a real robot's URDF instead of a random arm; names are in selfmodel/sim/urdf_robot.py")
    ap.add_argument("--robots-dir", default=str(Path(__file__).resolve().parents[1] / "robots"))
    ap.add_argument("--cube", type=float, default=0.0, metavar="M",
                    help="with --robot: mount a patterned cube of this side on the last link, m (for arms that end in a bare flange)")
    ap.add_argument("--place-camera", action="store_true",
                    help="with --robot: pick, out of 24 random viewpoints, the one that shows every link best")
    ap.add_argument("--frame", action="store_true",
                    help="with --robot: rehearse the commands once and move each camera in until the arm just fits the image")
    ap.add_argument("--speckle", action="store_true", help="with --robot: speckle the links, like the random arms")
    ap.add_argument("--slide-prob", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.5, help="tracking noise, px")
    ap.add_argument("--random-cmds", type=int, default=40)
    ap.add_argument("--render", action="store_true", help="save overlay images (needs MUJOCO_GL=egl)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--cache", default="outputs/cache", help="where rendered-video tracks are cached")
    ap.add_argument("--tracker", choices=["oracle", "lk", "tapir"], default="oracle",
                    help="oracle = simulator point positions; lk / tapir = track points in rendered video")
    ap.add_argument("--checkpoint", default="checkpoints/bootstapir_checkpoint_v2.pt", help="TAPIR weights")
    ap.add_argument("--seen-points", action="store_true",
                    help="oracle: use only points the camera sees in the first frame, as a real tracker would")
    ap.add_argument("--max-points", type=int, default=150)
    ap.add_argument("--size", type=int, default=256, help="TAPIR input size, px")
    ap.add_argument("--chunk", type=int, default=None, help="TAPIR frames per chunk; lower it if the GPU runs out of memory")
    ap.add_argument("--fill", action="store_true", help="top corners up to --max-points with other points on the robot")
    ap.add_argument("--zoom-last", type=int, default=0, metavar="N",
                    help="TAPIR: add up to N points on the most distal link and track it again with a crop that follows it")
    ap.add_argument("--zoom-fallback", action="store_true",
                    help="with --zoom-last: keep the first pass where the zoomed pass is not confident")
    ap.add_argument("--no-zoom-fallback", action="store_true",
                    help="two cameras with --zoom-last: use the zoomed pass even where it is unsure")
    ap.add_argument("--weighted", action="store_true", help="weight each observation in the fit by tracker confidence")
    ap.add_argument("--known-focal", action="store_true", help="use the true focal length (a calibrated camera)")
    ap.add_argument("--loss", default="soft_l1", help="robust loss for the fit: linear, soft_l1 or cauchy")
    ap.add_argument("--f-scale", type=float, default=2.0, help="pixel error where the robust loss starts to flatten")
    ap.add_argument("--iterate", type=int, default=0, metavar="N",
                    help="two cameras + TAPIR: up to N rounds of re-tracking every link with a crop that follows the "
                         "fitted model, then refitting; stops when the error on held-out commands stops dropping")
    ap.add_argument("--stabilize", action="store_true",
                    help="with --iterate: re-track each link in a picture that moves and turns with it as the model predicts, "
                         "so the tracker sees almost no motion")
    ap.add_argument("--iter-axis-deg", type=float, default=0.5,
                    help="with --iterate: a round that moves any joint axis by more than this still counts as progress")
    ap.add_argument("--iter-pos-pct", type=float, default=0.5,
                    help="with --iterate: same for an axis position, in %% of the arm's size")
    ap.add_argument("--holdout-frac", type=float, default=0.2,
                    help="with --iterate: share of the random commands kept out of the fit to judge each round")
    ap.add_argument("--realism", choices=["none", "low", "high"], default="none",
                    help="make the video look like real camera footage: random lighting and shadows, noise, grain, blur, compression")
    ap.add_argument("--denoise", type=float, default=0.0, metavar="H",
                    help="denoise every frame before tracking (non-local means, strength H; about 5-10 for --realism high)")
    ap.add_argument("--moving-only", action="store_true",
                    help="track on frames where only moving pixels are kept (background learned from the video)")
    ap.add_argument("--allow-impossible", action="store_true",
                    help="keep commands that put the arm through the floor or through itself (old behaviour)")
    ap.add_argument("--edges", action="store_true",
                    help="track on edge images of what moves: the moving region's outline and the edges inside it")
    ap.add_argument("--edge-mix", type=float, default=0.0, help="with --edges: 0 = edges only; e.g. 1 = the usual frame with the moving edges drawn over it")
    ap.add_argument("--fovy", type=float, default=45.0, help="camera field of view, deg; smaller = the arm fills more of the image")
    ap.add_argument("--move-s", type=float, default=0.8, help="seconds per move in the video; larger = slower moves")
    ap.add_argument("--gray", action="store_true", help="with --realism: black and white cameras")
    ap.add_argument("--cameras", type=int, choices=[1, 2], default=1, help="2 = a stereo rig (two cameras)")
    ap.add_argument("--cam-angle", type=float, default=45.0, help="degrees between the two cameras, seen from the arm")
    ap.add_argument("--rig", choices=["calibrated", "estimate"], default="calibrated",
                    help="two cameras: calibrated = known intrinsics and relative pose (metric scale); "
                         "estimate = known intrinsics only, relative pose fitted (scale = camera spacing)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    multi = args.cameras > 1
    if args.robot:
        from selfmodel.sim.urdf_robot import UrdfRobot, load_arm, make_spec

        arm, robot_def = load_arm(args.robot, args.robots_dir, cube=args.cube)
        spec = make_spec(args.robot, arm, robot_def.home, rng)
    else:
        spec = random_arm(rng, args.joints, p_slide=args.slide_prob)
    cam = random_camera(rng, spec, fovy=args.fovy)
    cams = [cam] + ([second_camera(spec, cam, args.cam_angle)] if multi else [])
    if args.robot:
        robot = UrdfRobot(arm, spec, cams, rng, noise_px=args.noise, textured=args.speckle)
        if args.place_camera:
            robot.choose_cameras(rng, args.cam_angle)
            cams, cam = robot.cams, robot.cam
    else:
        robot = SimRobot(spec, cams, rng, noise_px=args.noise)
    if args.realism != "none":
        from selfmodel.sim.camera_fx import CameraFX

        robot.set_camera_fx(CameraFX(args.realism, seed=args.seed, gray=args.gray, n_cams=len(robot.cams)))
    if args.denoise > 0:
        from selfmodel.sim.camera_fx import denoiser

        robot.denoise = denoiser(args.denoise)
    n = spec.n_joints
    run_name = f"{args.robot}_seed{args.seed}" if args.robot else f"seed{args.seed}"
    out = Path(args.out) / run_name
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    cmds, sweeps, home = schedule(n, rng, n_random=args.random_cmds)
    if not args.allow_impossible:  # no poses through the floor or through the arm itself
        from selfmodel.sim.feasible import make_feasible
        cmds, feas = make_feasible(robot, cmds, np.random.default_rng(args.seed + 1000), 1 + sum(len(v) for v in sweeps.values()))
        print(f"      impossible poses replaced: {feas}", flush=True)
    if args.robot and args.frame:
        robot.frame_cameras(cmds)
        cams, cam = robot.cams, robot.cam
    if args.moving_only:
        from selfmodel.sim.camera_fx import MotionMask

        mm = MotionMask()
        mm.learn(robot, cmds)
        robot.motion_mask = mm
    if args.edges:
        from selfmodel.sim.camera_fx import MotionEdges
        me = MotionEdges(mix=args.edge_mix)
        me.learn(robot, cmds)
        robot.motion_mask = me
        robot.edge_points = args.edge_mix == 0
    tstats, visible, weight = {}, None, None
    if args.tracker == "oracle":
        if args.seen_points:
            from selfmodel.perception.pipeline import pick_points_multi

            seen = pick_points_multi(robot, args.max_points, fill=True)[3]
            visible = np.repeat(np.stack([ok for _, ok in seen])[:, None], len(cmds), axis=1)  # [C, T, P]
            visible = visible if multi else visible[0]
        tracks = collect_all(robot, cmds) if multi else collect(robot, cmds)
    else:
        from selfmodel.perception.pipeline import collect_video_tracks, collect_video_tracks_multi

        size = f"_px{args.size}" if args.tracker == "tapir" else ""
        stereo = f"_cams2a{args.cam_angle:g}" if multi else ""
        setup = (f"{'_speckle' if args.speckle else ''}{'_placed' if args.place_camera else ''}{'_framed' if args.frame else ''}"
                 f"{f'_cube{args.cube}' if args.cube else ''}"
                 f"{f'_real{args.realism}' if args.realism != 'none' else ''}{'_gray' if args.gray else ''}{f'_dn{args.denoise:g}' if args.denoise else ''}{'_moving' if args.moving_only else ''}{f'_edges{args.edge_mix:g}' if args.edges else ''}{'' if args.allow_impossible else '_feas'}{f'_fov{args.fovy:g}' if args.fovy != 45 else ''}{f'_mv{args.move_s:g}' if args.move_s != 0.8 else ''}")
        cache = Path(args.cache) / (f"{run_name}{setup}_j{n}_s{args.slide_prob}_{args.tracker}{size}{stereo}"
                                    f"_p{args.max_points}{'f' if args.fill else ''}{f'z{args.zoom_last}' if args.zoom_last else ''}{'fb' if args.zoom_fallback else ''}{'nofb' if args.no_zoom_fallback else ''}_c{len(cmds)}.npz")
        session = None
        if cache.exists() and (args.stabilize or not args.iterate):  # tracking is the slow part; reuse it when only the fit changes
            z = np.load(cache, allow_pickle=True)
            tracks, visible, weight, tstats = z["tracks"], z["visible"], z["weight"], z["stats"].item()
            robot.set_points(z["local"], z["link"])
            if args.iterate:
                from selfmodel.perception.pipeline import session_from_tracks

                session = session_from_tracks(robot, cmds, tracks, visible, weight, args.checkpoint, size=args.size,
                                              move_s=args.move_s)
        else:
            t_track = time.time()
            if multi:
                tracks, visible, weight, tstats = collect_video_tracks_multi(
                    robot, cmds, args.tracker, args.checkpoint, args.max_points, size=args.size, chunk=args.chunk, move_s=args.move_s,
                    fill=args.fill, sweeps=sweeps, zoom_last=args.zoom_last, zoom_fallback=not args.no_zoom_fallback,
                    keep_session=bool(args.iterate))
                session = tstats.pop("session", None)
            else:
                tracks, visible, weight, tstats = collect_video_tracks(
                    robot, cmds, args.tracker, args.checkpoint, args.max_points, size=args.size, chunk=args.chunk,
                    fill=args.fill, sweeps=sweeps, zoom_last=args.zoom_last, zoom_fallback=args.zoom_fallback)
            tstats["seconds"] = time.time() - t_track
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, tracks=tracks, visible=visible, weight=weight, stats=tstats, local=robot.local_pts, link=robot.true_link)
        print(f"      {args.tracker} tracker: {tstats['frames']} video frames, {tstats['visible_frac']:.0%} of "
              f"observations visible, error vs true points median {tstats['err_median_px']:.2f} px, "
              f"90th percentile {tstats['err_p90_px']:.2f} px; render + track {tstats['seconds']:.0f} s")
    print(f"[1/5] excitation: {len(cmds)} commands, {tracks.shape[-2]} tracked points ({args.tracker}), "
          f"{len(cams)} camera(s)")

    st = discover(tracks, sweeps, home, visible=visible, commands=cmds, serial=True)  # one joint per command channel
    print(f"[2/5] structure: {len(st.link_signature)} links, parent channel per channel {st.channel_parent.tolist()}")

    if multi:  # intrinsics come from calibration; the relative pose too unless --rig estimate
        n_fit = len(cmds)
        if args.iterate:
            n_fit = len(cmds) - int(round(args.holdout_frac * args.random_cmds))  # held-out commands are the last ones

        def fit(tr, vis, w, init=None, structure=None):
            return identify_multiview(tr[:, :n_fit], cmds[:n_fit], sweeps, structure or st, rig_from(cams), rng,
                                      visible=(w if args.weighted or init is not None else vis)[:, :n_fit],
                                      estimate_rig=args.rig == "estimate", loss=args.loss, f_scale=args.f_scale, init=init)

        n_sweep = 1 + sum(len(v) for v in sweeps.values())  # home and sweeps come first in the schedule
        if n > 1 and n_fit > n_sweep:  # the multi-joint commands check the joint order
            draft = identify_multiview(tracks[:, :n_sweep], cmds[:n_sweep], sweeps, st, rig_from(cams), rng,
                                       visible=None if visible is None else visible[:, :n_sweep],
                                       estimate_rig=args.rig == "estimate", loss=args.loss, f_scale=args.f_scale, verbose=False)
            order = refine_order(draft, st, tracks, visible, cmds, sweeps, range(n_sweep, n_fit))
            st = discover(tracks, sweeps, home, visible=visible, commands=cmds, order=order)
        model = fit(tracks, visible, weight)
        if args.iterate:
            if session is None:
                raise SystemExit("--iterate needs --cameras 2 --tracker tapir")
            from selfmodel.perception.pipeline import retrack_with_model

            def held_err(m, tr, vis):  # measurable on a real robot
                return held_out_error(m, tr, vis, cmds, n_fit)

            def report(r, m, h, ts):
                g = geometry_errors(m, robot.ground_truth(), st)
                print(f"  round {r}: held-out error {h:.2f} px | sim only: tracking error {ts['err_median_px']:.2f} px, "
                      f"axis errors {[round(j['axis_err_deg'], 2) for j in g['joints']]} deg")
                return dict(round=r, heldout_px=h, track_err_px=ts["err_median_px"],
                            axis_err_deg=[j["axis_err_deg"] for j in g["joints"]],
                            pos_err_pct=[j["axis_pos_err_pct"] for j in g["joints"]])

            best = held_err(model, tracks, visible)
            rounds = [report(0, model, best, tstats)]
            for r in range(1, args.iterate + 1):
                t_r = time.time()
                tr2, vis2, w2, ts2 = retrack_with_model(robot, session, model, cmds, stabilize=args.stabilize)
                m2 = fit(tr2, vis2, w2, model if args.stabilize and args.rig == "calibrated" else None)
                h = held_err(m2, tr2, vis2)
                if args.stabilize:  # both models on the same new, exact views: a round can't win by seeing fewer points
                    sharp = w2 > 0.5
                    best, h = held_err(model, tr2, sharp), held_err(m2, tr2, sharp)
                rounds.append(report(r, m2, h, ts2))
                np.savez(out / f"tracks_round{r}.npz", tracks=tr2, visible=vis2, weight=w2, commands=cmds)
                rounds[-1]["seconds"] = time.time() - t_r
                da, dp = model_change(model, m2)
                rounds[-1].update(axis_change_deg=da, pos_change_pct=dp)
                # Keep a round if it does not make held-out commands worse, and either lowers their error
                # or still moves the joints measurably (both need no ground truth). Otherwise stop.
                better = h < 0.97 * best
                moving = da > args.iter_axis_deg or dp > args.iter_pos_pct
                if h <= 1.03 * best and (better or moving):
                    best, model, tracks, visible, weight, tstats = min(h, best), m2, tr2, vis2, w2, dict(tstats, **ts2)
                    rounds[-1]["kept"] = True
                    print(f"  round {r} kept: held-out {h:.2f} px, joints moved up to {da:.2f} deg / {dp:.2f} % of arm")
                else:
                    print(f"  round {r} not kept (held-out {h:.2f} px, joints moved up to {da:.2f} deg / {dp:.2f} %): "
                          f"stop, keep round {r - 1}")
                    break
            tstats["rounds"] = rounds
            if args.stabilize and args.rig == "calibrated":
                model, st, tstats["finish"] = finish(
                    model, st, tracks, visible, weight, cmds, sweeps, n_fit,
                    fit=lambda s, w, init: fit(tracks, visible, w, init, s),
                    find_structure=lambda order: discover(tracks, sweeps, home, visible=visible, commands=cmds, order=order))
            model.well_seen = well_seen(visible, weight)
            np.savez(out / "tracks_final.npz", tracks=tracks, visible=visible, weight=weight, commands=cmds,
                     local=robot.local_pts, link=robot.true_link, n_fit=n_fit)
            for trk in session["trks"]:
                trk.release()
    else:
        model = identify(tracks, cmds, sweeps, st, (cam["width"], cam["height"]), rng,
                         visible=weight if args.weighted else visible,
                         loss=args.loss, f_scale=args.f_scale, focal=float(cam["K"][0, 0]) if args.known_focal else None)
    print(f"[3/5] fit done in {time.time() - t0:.0f} s")

    gt = robot.ground_truth()
    geo = geometry_errors(model, gt, st)
    s = geo["scale"]  # stands in for one known length on a real robot (1 for a calibrated stereo rig)
    rows, _, _ = dh_parameters(model, scale=s)
    (out / "robot.urdf").write_text(to_urdf(model, scale=s, name=f"identified_{run_name}"))
    with open(out / "dh.csv", "w") as fh:
        fh.write("channel,type,theta_rad,d_m,a_m,alpha_rad\n")
        for r in rows:
            fh.write(f"{r['channel']},{r['type']},{r['theta']:.6f},{r['d']:.6f},{r['a']:.6f},{r['alpha']:.6f}\n")
    dh_err = dh_consistency(model, rng) * s
    print(f"[4/5] exported URDF and DH ({out}); DH vs PoE tool position max diff {1000 * dh_err:.3f} mm")

    hold, hold_median = holdout_prediction(model, robot, rng)
    reach = reaching(model, robot, rng)
    print("[5/5] evaluation")

    print(f"\n  tree correct: {geo['tree_correct']}   joint types correct: {geo['types_correct']}   "
          f"focal error {geo['focal_err_pct']:.2f}%")
    if geo["metric"]:
        print(f"  metric model from the calibrated rig, scored without the true scale; its scale is off by "
              f"{geo['scale_err_pct']:.2f}%")
    print("  channel  type(true/est)   axis err   axis position err   gain err")
    for r in geo["joints"]:
        print(f"  {r['channel']:>7}  {r['type_true']:>5}/{r['type_est']:<5}     {r['axis_err_deg']:6.2f} deg"
              f"   {r['axis_pos_err_pct']:8.2f} % of arm     {r['gain_err_pct']:6.2f} %")
    print(f"  held-out prediction RMS: {hold:.2f} px, median {hold_median:.2f} px")
    print(f"  reaching, open loop:   median {reach['open_loop_px_median']:.2f} px, max {reach['open_loop_px_max']:.2f} px")
    print(f"  reaching, + 4 servo steps: median {reach['closed_loop_px_median']:.2f} px, max {reach['closed_loop_px_max']:.2f} px")
    gate = (geo["tree_correct"] and geo["types_correct"] and geo["max_axis_err_deg"] < 2
            and geo["max_axis_pos_err_pct"] < 1 and reach["open_loop_px_median"] < 5)
    print(f"  phase-2 gate (axis < 2 deg, position < 1%, reach < 5 px): {'PASS' if gate else 'FAIL'}")

    gate_4_2 = (geo["tree_correct"] and geo["types_correct"] and geo["max_axis_err_deg"] < 4
                and geo["max_axis_pos_err_pct"] < 2)
    print(f"  phase-3 gate (axis < 4 deg, position < 2%): {'PASS' if gate_4_2 else 'FAIL'}")

    pts_link = None
    if visible is not None:  # guardrail: enough visible points on every moving link (true link used to count only)
        vis3 = visible if visible.ndim == 3 else visible[None]
        lk = np.asarray(robot.true_link)
        # a point counts if it is seen in at least 3 commands: enough to constrain it in the fit
        # per joint k: points that joint k moves (its link and every link after it), each seen in 3 or more commands
        pts_link = [[int((vis3[c][:, lk >= k].sum(0) >= 3).sum()) for k in range(1, n + 1)] for c in range(len(vis3))]
        print(f"  points moved by each joint, seen in 3 or more commands (per camera): {pts_link}")
    if args.render:
        overlay(robot, model, rng.uniform(-1, 1, n), out / "overlay.png")
    json.dump(dict(points_per_link=pts_link, seed=args.seed, robot=args.robot, joints=n, tracker=args.tracker, tracker_stats=tstats, geometry=geo, holdout_rms_px=hold, holdout_median_px=hold_median, reaching=reach,
                   dh_vs_poe_m=dh_err, gate_pass=gate, gate_4_2_pass=gate_4_2, seconds=time.time() - t0),
              open(out / "metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
