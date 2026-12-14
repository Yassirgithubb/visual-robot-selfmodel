"""End-to-end prototype: random simulated arm -> video tracks + commands -> URDF/DH -> pixel reaching.

    python scripts/run_demo.py --seed 0 --joints 4
    python scripts/run_demo.py --seed 3 --joints 4 --slide-prob 0.3 --render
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
if "--render" in sys.argv or "lk" in sys.argv or "tapir" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")  # must be set before mujoco is imported

from selfmodel.evaluation.metrics import dh_consistency, geometry_errors, holdout_prediction, reaching  # noqa: E402
from selfmodel.ident.excite import collect, schedule  # noqa: E402
from selfmodel.ident.export import dh_parameters, to_urdf  # noqa: E402
from selfmodel.ident.fit import identify  # noqa: E402
from selfmodel.ident.structure import discover  # noqa: E402
from selfmodel.sim.record import SimRobot, random_camera  # noqa: E402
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--joints", type=int, default=4)
    ap.add_argument("--slide-prob", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.5, help="tracking noise, px")
    ap.add_argument("--random-cmds", type=int, default=40)
    ap.add_argument("--render", action="store_true", help="save overlay images (needs MUJOCO_GL=egl)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--tracker", choices=["oracle", "lk", "tapir"], default="oracle",
                    help="oracle = simulator point positions; lk / tapir = track points in rendered video")
    ap.add_argument("--checkpoint", default="checkpoints/bootstapir_checkpoint_v2.pt", help="TAPIR weights")
    ap.add_argument("--max-points", type=int, default=150)
    ap.add_argument("--known-focal", action="store_true", help="use the true focal length (a calibrated camera)")
    ap.add_argument("--loss", default="soft_l1", help="robust loss for the fit (scipy least_squares)")
    ap.add_argument("--f-scale", type=float, default=2.0, help="pixel error where the robust loss starts to flatten")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    spec = random_arm(rng, args.joints, p_slide=args.slide_prob)
    cam = random_camera(rng, spec)
    robot = SimRobot(spec, cam, rng, noise_px=args.noise)
    n = spec.n_joints
    out = Path(args.out) / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    cmds, sweeps, home = schedule(n, rng, n_random=args.random_cmds)
    tstats, visible = {}, None
    if args.tracker == "oracle":
        tracks = collect(robot, cmds)
    else:
        from selfmodel.perception.pipeline import collect_video_tracks

        cache = Path(args.out) / "cache" / f"seed{args.seed}_j{n}_s{args.slide_prob}_{args.tracker}_c{len(cmds)}.npz"
        if cache.exists():  # tracking is the slow part; reuse it when only the fit changes
            z = np.load(cache, allow_pickle=True)
            tracks, visible, tstats = z["tracks"], z["visible"], z["stats"].item()
            robot.set_points(z["local"], z["link"])
        else:
            tracks, visible, tstats = collect_video_tracks(robot, cmds, args.tracker, args.checkpoint, args.max_points)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, tracks=tracks, visible=visible, stats=tstats, local=robot.local_pts, link=robot.true_link)
        print(f"      {args.tracker} tracker: {tstats['frames']} video frames, {tstats['visible_frac']:.0%} of "
              f"observations visible, error vs true points median {tstats['err_median_px']:.2f} px, "
              f"90th percentile {tstats['err_p90_px']:.2f} px")
    print(f"[1/5] excitation: {len(cmds)} commands, {tracks.shape[1]} tracked points ({args.tracker})")

    st = discover(tracks, sweeps, home, visible=visible)
    print(f"[2/5] structure: {len(st.link_signature)} links, parent channel per channel {st.channel_parent.tolist()}")

    model = identify(tracks, cmds, sweeps, st, (cam["width"], cam["height"]), rng, visible=visible,
                     loss=args.loss, f_scale=args.f_scale, focal=float(cam["K"][0, 0]) if args.known_focal else None)
    print(f"[3/5] fit done in {time.time() - t0:.0f} s")

    gt = robot.ground_truth()
    geo = geometry_errors(model, gt, st)
    s = geo["scale"]  # stands in for one known length on a real robot
    rows, _, _ = dh_parameters(model, scale=s)
    (out / "robot.urdf").write_text(to_urdf(model, scale=s, name=f"identified_seed{args.seed}"))
    with open(out / "dh.csv", "w") as fh:
        fh.write("channel,type,theta_rad,d_m,a_m,alpha_rad\n")
        for r in rows:
            fh.write(f"{r['channel']},{r['type']},{r['theta']:.6f},{r['d']:.6f},{r['a']:.6f},{r['alpha']:.6f}\n")
    dh_err = dh_consistency(model, rng) * s
    print(f"[4/5] exported URDF and DH ({out}); DH vs PoE tool position max diff {1000 * dh_err:.3f} mm")

    hold = holdout_prediction(model, robot, rng)
    reach = reaching(model, robot, rng)
    print("[5/5] evaluation")

    print(f"\n  tree correct: {geo['tree_correct']}   joint types correct: {geo['types_correct']}   "
          f"focal error {geo['focal_err_pct']:.2f}%")
    print("  channel  type(true/est)   axis err   axis position err   gain err")
    for r in geo["joints"]:
        print(f"  {r['channel']:>7}  {r['type_true']:>5}/{r['type_est']:<5}     {r['axis_err_deg']:6.2f} deg"
              f"   {r['axis_pos_err_pct']:8.2f} % of arm     {r['gain_err_pct']:6.2f} %")
    print(f"  held-out prediction RMS: {hold:.2f} px")
    print(f"  reaching, open loop:   median {reach['open_loop_px_median']:.2f} px, max {reach['open_loop_px_max']:.2f} px")
    print(f"  reaching, + 4 servo steps: median {reach['closed_loop_px_median']:.2f} px, max {reach['closed_loop_px_max']:.2f} px")
    gate = (geo["tree_correct"] and geo["types_correct"] and geo["max_axis_err_deg"] < 2
            and geo["max_axis_pos_err_pct"] < 1 and reach["open_loop_px_median"] < 5)
    print(f"  phase-2 gate (axis < 2 deg, position < 1%, reach < 5 px): {'PASS' if gate else 'FAIL'}")

    if args.render:
        overlay(robot, model, rng.uniform(-1, 1, n), out / "overlay.png")
    json.dump(dict(seed=args.seed, joints=n, tracker=args.tracker, tracker_stats=tstats, geometry=geo, holdout_rms_px=hold, reaching=reach,
                   dh_vs_poe_m=dh_err, gate_pass=gate, seconds=time.time() - t0),
              open(out / "metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
