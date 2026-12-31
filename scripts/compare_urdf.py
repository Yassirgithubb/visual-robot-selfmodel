"""How close are the URDFs we recover from video to the published ones?

    python scripts/compare_urdf.py outputs/goal2 outputs/goal2_seed1 --out outputs/urdf_comparison.json

Both URDFs are read from file. Ours has its own base frame and calls the pose at command 0 zero, so first our base is
laid on the published one (one rigid placement for the whole robot, as when bolting an arm to a table; the scale is not
touched). Then, per joint:
  axis      angle between our joint axis and the published one, deg
  offset    distance from the published joint centre to our axis, mm
  length    distance from this joint's centre to the next one's, published and ours, mm. A joint centre can sit anywhere
            along its axis, so ours is the point of our axis nearest to the published centre.
and for the whole arm: how far apart the two hands end up when both URDFs get the same joint angles, mm, over random
poses inside the range the robot moved in.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selfmodel.sim.urdf_robot import _vec, load_arm, make_spec  # noqa: E402

ROBOTS_DIR = Path(__file__).resolve().parents[1] / "robots"


def read_ours(path: Path) -> list:
    """Joints of a recovered URDF, base to tip: (command channel, kind, point on the axis, axis), base frame, zero pose.
    Our link frames are all parallel to the base."""
    joints = {}
    for j in ET.parse(path).getroot().findall("joint"):
        if j.get("type") != "fixed":
            joints[j.find("parent").get("link")] = j
    out, link, p = [], "base_link", np.zeros(3)
    while link in joints:
        j = joints[link]
        link = j.find("child").get("link")
        p = p + _vec(j.find("origin").get("xyz"), [0, 0, 0])
        a = _vec(j.find("axis").get("xyz"), [1, 0, 0])
        out.append((int(re.search(r"\d+$", j.get("name")).group()), j.get("type"), p.copy(), a / np.linalg.norm(a)))
    return out


def _move(chain, q, x):
    """Point x on the last link after the joint angles q (ordered like chain)."""
    for (_, kind, p, a), v in reversed(list(zip(chain, q))):
        x = x + a * v if kind == "prismatic" else p + Rotation.from_rotvec(a * v).apply(x - p)
    return x


def lay_over(name: str, seed: int, ours: list) -> dict:
    """The published chain and ours in the published base frame, at the pose of command 0 of this run."""
    arm, d = load_arm(name, ROBOTS_DIR)
    spec = make_spec(name, arm, d.home, np.random.default_rng(seed))  # the pose at command 0 and the ranges of this run
    T = arm.fk([js.offset for js in spec.joints])
    n = spec.n_joints
    ch = [int(c) for c in np.argsort(spec.perm)]  # command channel of each published joint, base to tip
    true = [(ch[i], "prismatic" if arm.kind[i + 1] == "slide" else "revolute", T[i + 1][:3, 3], T[i + 1][:3, :3] @ arm.axis[i + 1])
            for i in range(n)]
    hand = T[-1][:3, :3] @ arm.tip() + T[-1][:3, 3]
    by_ch = {j[0]: j for j in ours}
    P, A = np.array([j[2] for j in true]), np.array([j[3] for j in true])
    p, a = np.array([by_ch[c][2] for c in ch]), np.array([by_ch[c][3] for c in ch])

    # lay our base on the published one: joint axes as lines, compared at two points 10 cm to each side of the centre
    R0 = Rotation.align_vectors(A, a)[0]

    def lines(x):
        R = Rotation.from_rotvec(x[:3]) * R0
        return R.apply(p) + x[3:], R.apply(a)

    def res(x):
        pp, aa = lines(x)
        out = []
        for s in (-0.1, 0.1):
            v = P + s * A - pp - s * aa  # the sign of the axis counts
            out.append(v - ((v * aa).sum(1)[:, None]) * aa)
        return np.concatenate(out).ravel()

    x0 = np.concatenate([np.zeros(3), P.mean(0) - R0.apply(p).mean(0)])
    x = least_squares(res, x0, loss="soft_l1", f_scale=0.005).x
    pp, aa = lines(x)
    foot = pp + ((P - pp) * aa).sum(1)[:, None] * aa
    placed = {c: (c, by_ch[c][1], foot[i], aa[i]) for i, c in enumerate(ch)}
    return dict(arm=arm, spec=spec, ch=ch, published=true, ours=[placed[j[0]] for j in ours], hand=hand)  # each base to tip


def compare(name: str, seed: int, ours: list, n_poses: int = 500) -> dict:
    L = lay_over(name, seed, ours)
    spec, ch, true, mine, hand = L["spec"], L["ch"], L["published"], L["ours"], L["hand"]
    by_ch = {j[0]: j for j in mine}
    P, A = np.array([j[2] for j in true]), np.array([j[3] for j in true])
    foot, aa = np.array([by_ch[c][2] for c in ch]), np.array([by_ch[c][3] for c in ch])
    axis = np.degrees(np.arccos(np.clip((A * aa).sum(1), -1, 1)))
    offset = 1000 * np.linalg.norm(P - foot, axis=1)
    ends, feet = np.vstack([P, hand]), np.vstack([foot, hand])
    lt, lo = (1000 * np.linalg.norm(np.diff(e, axis=0), axis=1) for e in (ends, feet))

    rng, gap = np.random.default_rng(0), []
    for _ in range(n_poses):
        q = {c: rng.uniform(-1, 1) * spec.joints[i].gain for i, c in enumerate(ch)}
        gap.append(np.linalg.norm(_move(true, [q[c] for c in ch], hand) - _move(mine, [q[j[0]] for j in mine], hand)))
    gap = 1000 * np.array(gap)
    return dict(robot=name, seed=seed, arm_mm=1000 * spec.arm_length, joints_ours=len(ours), joints_published=spec.n_joints,
                types_right=[j[1] for j in true] == [by_ch[c][1] for c in ch], order_right=[j[0] for j in ours] == ch,
                axis_deg=axis.tolist(), offset_mm=offset.tolist(), length_published_mm=lt.tolist(),
                length_ours_mm=lo.tolist(), hand_gap_mm_median=float(np.median(gap)),
                hand_gap_mm_p95=float(np.percentile(gap, 95)), hand_gap_mm_max=float(gap.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", help="folders with <robot>_seed<k>/robot.urdf")
    ap.add_argument("--out", help="save everything as JSON")
    args = ap.parse_args()
    rows = []
    print(f"{'robot':<10} seed  joints types order   axis deg (med/max)  offset mm (med/max)  length err mm (med/max)  "
          f"hand gap mm (med/95%)  arm mm")
    for folder in args.folders:
        for f in sorted(Path(folder).glob("*_seed*/robot.urdf")):
            name, seed = re.fullmatch(r"(.+)_seed(\d+)", f.parent.name).groups()
            r = compare(name, int(seed), read_ours(f))
            rows.append(dict(r, file=str(f)))
            dl = np.abs(np.subtract(r["length_ours_mm"], r["length_published_mm"]))[:-1]
            md = lambda v: f"{np.median(v):7.2f} /{np.max(v):7.2f}"
            print(f"{name:<10} {seed:>4} {r['joints_ours']:>4}/{r['joints_published']} {'ok' if r['types_right'] else 'NO':>5} "
                  f"{'ok' if r['order_right'] else 'NO':>5}   {md(r['axis_deg'])}    {md(r['offset_mm'])}    {md(dl)}      "
                  f"{r['hand_gap_mm_median']:7.1f} /{r['hand_gap_mm_p95']:7.1f}   {r['arm_mm']:6.0f}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
