"""Run the demo on many random arms in parallel and summarise the gate metrics.

    python scripts/benchmark.py --seeds 0-11 --joints 4 --slide-prob 0.25 --workers 4
    python scripts/benchmark.py --robots all --seeds 0-1        # real robots, one run per robot and seed
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(robot, seed, args):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [sys.executable, "-W", "ignore", str(ROOT / "scripts" / "run_demo.py"), "--seed", str(seed),
           "--joints", str(args.joints), "--slide-prob", str(args.slide_prob), "--noise", str(args.noise),
           "--out", args.out, "--tracker", args.tracker, "--checkpoint", args.checkpoint] + args.extra.split()
    if robot:
        cmd += ["--robot", robot]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    f = Path(args.out) / (f"{robot}_seed{seed}" if robot else f"seed{seed}") / "eval" / "metrics.json"
    if p.returncode != 0 or not f.exists():
        return f"{robot or ''} {seed}", None, p.stderr[-2000:]
    return f"{robot or ''} {seed}", json.loads(f.read_text()), ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--robots", help="'all' or a comma-separated list of names from selfmodel/sim/urdf_robot.py")
    ap.add_argument("--joints", type=int, default=4)
    ap.add_argument("--slide-prob", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="outputs/bench")
    ap.add_argument("--tracker", default="oracle")
    ap.add_argument("--extra", default="", help="extra arguments for run_demo.py, e.g. '--known-focal --loss cauchy'")
    ap.add_argument("--checkpoint", default="checkpoints/bootstapir_checkpoint_v2.pt")
    args = ap.parse_args()
    a, b = (int(x) for x in args.seeds.split("-"))
    robots = [None]
    if args.robots:
        sys.path.insert(0, str(ROOT))
        from selfmodel.sim.urdf_robot import ROBOTS

        robots = list(ROBOTS) if args.robots == "all" else args.robots.split(",")
    jobs = [(r, s) for r in robots for s in range(a, b + 1)]
    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(lambda j: run(*j, args), jobs))
    print("         arm  tree  types  max axis err  max pos err  holdout   reach(open)  reach(servo)  gate   time")
    passed = passed_4_2 = 0
    for seed, m, err in results:
        if m is None:
            print(f"{seed:>12}  ERROR {err.strip().splitlines()[-1] if err else ''}")
            continue
        g, r = m["geometry"], m["reaching"]
        passed += m["gate_pass"]
        passed_4_2 += m["gate_4_2_pass"]
        print(f"{seed:>12}  {str(g['tree_correct']):5} {str(g['types_correct']):5}  {g['max_axis_err_deg']:8.2f} deg"
              f"  {g['max_axis_pos_err_pct']:7.2f} %  {m['holdout_rms_px']:6.2f} px  {r['open_loop_px_median']:7.2f} px"
              f"  {r['closed_loop_px_median']:9.2f} px  {'PASS' if m['gate_pass'] else 'FAIL'}  {m['seconds']:4.0f} s")
    print(f"\n{passed}/{len(results)} arms pass the phase-2 gate (2 deg, 1 %), {passed_4_2}/{len(results)} the phase-3 gate (4 deg, 2 %)")


if __name__ == "__main__":
    main()
