# visual-robot-selfmodel

This project learns a robot's kinematic model from video and the commands sent to it. The model gives the kinematic tree, joint types, joint axes, link geometry, command gains and camera focal length. It is exported as a **URDF** and a **DH table**, and the robot can then reach a pixel target using that model.

This is the first prototype (roadmap phases 0 and 2). It uses a simulated arm in MuJoCo, one RGB camera and *oracle* point tracks: points sampled on the links, projected with pixel noise, with occlusion ignored. It runs on a laptop CPU. There are no neural networks and no GPU.

![tracked points (green) vs identified model (red) on a held-out command](docs/overlay_seed0.png)

## How it works

1. **Excite.** Send the home command, then sweep one command channel at a time, then 40 random command vectors (65 frames in total for a 4-joint arm).
2. **Discover structure** (`ident/structure.py`). For each point, record which channels move it. Points with the same set of channels form one rigid link. Nested sets give the tree, so the code learns which channel drives which joint, and in what order.
3. **Fit** (`ident/fit.py`). The model is Product-of-Exponentials (PoE) kinematics in the camera frame (`ident/kinematics.py`). The fit runs in two stages:
   - Stage A fits each channel's sweep on its own. This decides between revolute and prismatic and gives starting values.
   - Stage B runs one bundle adjustment (scipy `least_squares`, with Jacobians from `torch.func.jacfwd`). It fits all screw axes, command gains, focal length and point depths at once.
4. **Export** (`ident/export.py`). This writes standard DH parameters along the longest chain, plus a tool frame and a URDF.
5. **Control** (`control/reach.py`). Open-loop inverse kinematics finds the commands that put the tool point on a target pixel. An optional damped visual-servo loop then corrects the remaining error.

Gauges and assumptions:
- World frame = camera frame.
- Square pixels, with the principal point at the image centre.
- Monocular video gives **geometry only up to one global scale**. Evaluation sets that scale from ground truth, which stands in for the one known length you would measure on a real robot.

## Results (oracle tracks, 0.5 px noise, 640x480 camera)

| Benchmark | Arms passing gate | Typical axis error | Typical axis position error | Held-out prediction | Reaching (open loop, median) |
| --- | --- | --- | --- | --- | --- |
| 4 revolute joints, seeds 0-7 | 8 / 8 | 0.2-1.1 deg | 0.06-0.8 % of arm | 0.6-0.8 px | 0.1-1.0 px |
| 4 joints, 30 % prismatic, seeds 0-11 | 11 / 12 | 0.2-1.1 deg | 0.1-1.4 % | 0.6-0.8 px | 0.1-1.0 px |
| 6 joints, 20 % prismatic, seeds 0-7 | 7 / 8 | 0.2-1.4 deg | 0.07-1.3 % | 0.6-0.8 px | 0.1-0.7 px |

After phase 3, the camera moved closer (1.7-2.1x the arm's reach, previously 2.4-3x) and the links got thicker and textured. Rerunning the 4-joint revolute benchmark under these settings passes 7 of 8 arms, with axis errors of 0.2-0.6 deg. Seed 5 fails: two joints settle in a wrong local minimum even though the model still predicts held-out frames to 0.76 px. It is listed as an open issue. The table rows were measured with the earlier camera.

Gate (roadmap phase 2): correct tree and joint types, axis error < 2 deg, axis position error < 1 % of arm length, and median reach error < 5 px.

The two failures came from axis position errors of 1.3-1.4 %. Every other metric passed on those arms. Rerunning the 4-joint failure (seed 3) with 100 random commands instead of 40 brings it to 0.34 % and a pass. Tree structure and joint types were correct on all 28 arms.

Runtime is about 35-45 s per 4-joint arm and 80-140 s per 6-joint arm on one CPU core.

## Run

```bash
pip install -r requirements.txt
python scripts/run_demo.py --seed 0 --joints 4                      # one arm, prints the metrics
python scripts/run_demo.py --seed 3 --slide-prob 0.3 --render       # with an overlay image (needs EGL)
python scripts/benchmark.py --seeds 0-11 --slide-prob 0.3 --workers 4
python -m pytest -q

# phase 3: real tracker on rendered video (EGL on Linux, MuJoCo's default renderer on Windows)
pip install -r requirements-tapir.txt && pip install --no-deps git+https://github.com/google-deepmind/tapnet
bash scripts/get_tapir_checkpoint.sh
python scripts/run_demo.py --seed 0 --tracker tapir --loss cauchy --f-scale 1.5               # 256 px
python scripts/run_demo.py --seed 0 --tracker tapir --loss cauchy --f-scale 1.5 --size 512 --known-focal --zoom-last 100   # best so far
```

Each run writes `outputs/seed<N>/robot.urdf`, `dh.csv` and `metrics.json`. Example outputs are in `docs/`.

## Layout

```
selfmodel/sim/robot_gen.py      random serial arm -> MJCF, hidden command model (gain, offset, channel shuffle)
selfmodel/sim/urdf_robot.py     real robots from URDF files, same interface as the random arms
selfmodel/sim/record.py         MuJoCo robot + camera, oracle point tracks, ground truth
selfmodel/ident/excite.py       excitation schedule, data collection
selfmodel/ident/structure.py    links and kinematic tree from sweeps
selfmodel/ident/kinematics.py   PoE kinematics in torch
selfmodel/ident/fit.py          one camera: stage A per-channel fits, stage B bundle adjustment
selfmodel/ident/fit_multiview.py  two or more calibrated cameras: triangulation, RANSAC stage A, sparse bundle adjustment
selfmodel/ident/export.py       DH and URDF export
selfmodel/control/reach.py      pixel-target IK and visual servoing
selfmodel/evaluation/metrics.py scoring against ground truth
scripts/run_demo.py             end-to-end demo
scripts/benchmark.py            many random arms in parallel
```

## Phase 3: real point tracking on rendered video

`--tracker lk|tapir` swaps the oracle tracks for a real tracker running on rendered video:

- **Video** (`sim/video.py`): the arm moves between commands along smooth minimum-jerk paths (0.8 s), then holds still (0.5 s). Video is rendered at 20 fps, which gives about 1,700 frames for 65 commands.
- **Point selection** (`perception/pipeline.py`): corners inside the robot's mask in the first frame. The simulator's segmentation stands in for a SAM-style segmenter. Links carry a speckle texture so there is something to track. Simulator depth is used only to score the tracker.
- **Trackers** (`perception/trackers.py`):
  - OpenCV Lucas-Kanade: frame to frame, no weights.
  - DeepMind BootsTAPIR: offline. It crops to the region that moves, works on 96-frame chunks, and queries every chunk against the first frame, so error does not build up from chunk to chunk.
  - For both trackers, output is averaged over the last 0.3 s of each hold.
- **Fit changes:**
  - Visibility masks for occluded or lost points.
  - Points the structure step cannot place are dropped.
  - A Cauchy robust loss (`--loss cauchy --f-scale 1.5`).
  - A second pass that drops the worst tracks.
  - `--known-focal` for a calibrated camera.

Results on 4-joint arms with 65 commands, run on CPU:

| Tracker | Arm | Track error (median / 90th pct) | Tree, types | Axis error per joint | Reach open loop / with servo (median) |
| --- | --- | --- | --- | --- | --- |
| oracle (0.5 px noise) | seed 0 | 0.5 px | correct | 0.1-0.9 deg | 0.2 px / 0.2 px |
| TAPIR | seed 0 | 1.9 / 6.4 px | correct | 1.7, 2.4, 2.0, **25** deg | 4.9 px / 0.6 px |
| TAPIR | seed 2 | 2.5 / 7.0 px | correct | 0.6, 1.6, 1.0, **9.7** deg | 3.8 px / 0.7 px |
| Lucas-Kanade | seeds 0-2 | loses about 2/3 of points | wrong on all 3 | unusable | unusable |

What this shows:
- With TAPIR the structure is right. Most joint axes are within about 2 deg, and the servo loop reaches pixel targets to under 1 px.
- The weak spot is the **last joint**, whose short link carries few, poorly tracked points (about 5 px error). This is a data problem, not a fit problem: the same points fitted from oracle positions give 0.1-0.7 deg.
- TAPIR jitters by about 1.3 px even on the static base, and 256 px inference limits precision.
- Plain Lucas-Kanade is not good enough for this.

### GPU results (RTX 3070 8 GB, 4-joint arms, seeds 0-4)

Gate used here: tree and joint types correct, axis error < 4 deg and axis position error < 2 % of arm for every joint. All runs use the Cauchy loss, with `--f-scale 1.5` unless noted. Tree and joint types were correct in every run except seed 1 with 300 points and `--weighted`. "Fit diverged" means stage B ended far from the truth: every axis is more than 60 deg off.

| Configuration | Arms passing | Track error, median px (seeds 0-4) | Worst axis error, deg (seeds 0-4) | Worst position error, % of arm (seeds 0-4) |
| --- | --- | --- | --- | --- |
| 256 px (baseline) | 0 / 5 | 1.90, 2.40, 2.49, 1.29, 1.24 | 25.5, 2.6, 10.3, 3.8, 1.9 | 5.7, 2.9, 5.2, 3.0, 2.6 |
| 512 px | 0 / 5 | 0.98, 1.54, 1.61, 0.69, 0.64 | 14.0, 2.9, 15.7, 3.3, 4.0 | 3.4, 2.3, 3.3, 3.5, 2.2 |
| 512 px, 300 points (`--max-points 300 --fill`) | 0 / 5 | 1.19, 1.42, 1.65, 0.72, 0.69 | 3.0, fit diverged, 17.9, 2.8, 4.0 | 5.1, fit diverged, 1.5, 3.5, 3.5 |
| 512 px, `--f-scale 0.5` | 1 / 5 | as 512 px | 16.8, 3.4, 14.4, 3.3, 2.6 | 4.0, 2.3, 4.0, 2.9, 2.0 |
| 512 px, `--known-focal` | **2 / 5** | as 512 px | 16.5, 3.1, 16.9, 2.5, 3.8 | 2.0, 2.2, 1.6, 1.3, 1.9 |
| 512 px, `--known-focal --f-scale 0.5` | **2 / 5** | as 512 px | 16.1, 3.7, 15.7, 2.6, 2.4 | 2.0, 2.2, 1.6, 1.3, 1.9 |
| 512 px, 300 points, `--known-focal` | 2 / 5 | as 300 points | 5.8, fit diverged, 18.1, 2.1, 3.5 | 1.9, fit diverged, 1.6, 1.3, 1.7 |
| 512 px, `--known-focal --zoom-last 100` | **3 / 5** | see below | 75.8, fit diverged, 1.7, 3.5, 0.8 | 227.8, fit diverged, 1.3, 0.9, 1.6 |
| 512 px, `--known-focal --zoom-last 100 --zoom-fallback` | 2 / 5 | see below | 5.1, fit diverged, 4.8, 3.3, 0.8 | 1.9, fit diverged, 1.6, 0.9, 1.5 |

- **512 px** cuts the median track error by about 35-50 %. The crop no longer grows with the input size; when it did, 512 px gained nothing.
- **Focal length** is the main source of position error. It was estimated 1.6-10.5 % off at 512 px, and fixing it brings most position errors under 2 %.
- **Confidence weighting** (`--weighted`) changes little: axis errors move by at most about 0.5 deg where the fit converges.
- **300 points** fixed seed 0's last joint (25 to 3 deg) but not seed 2's. Seed 1 diverged because stage A took its focal length from one joint and got about 37,000 px. `--max-points` alone did nothing on seed 0, where the corner detector only finds 93 points, so `--fill` adds other points on the robot.
- **The last joint** fails on seeds 0 and 2 (16.5 and 16.9 deg) with a known focal length and 150 points. 300 points bring seed 0 to 5.8 deg but leave seed 2 at 18.1 deg.
- **Zooming on the last link** (`--zoom-last N`): after a first pass, the structure step finds the most distal link from the tracks alone. Up to N more points are added on it, and its points are tracked again with a crop that follows the link through each 12-frame chunk. On seed 0, its points' median error fell from 4.5 to 0.7 px, but TAPIR marked most of them hidden (15 % visible, against 48 %). Seed 2's last joint went from 16.9 to 1.7 deg, a pass. Seed 0's last link then had too few visible points to be placed, and its fit failed.
- `--zoom-fallback` keeps the first pass wherever the zoomed pass is unsure. Seed 0 then fits (last joint 5.1 deg), but seed 2 drops back to 4.8 deg. Neither version passes both arms yet.
- **Seed 1 with many points** diverges even with a known focal length. Its first stage-A fits end with 2.5-4.7 px error, against 1.2 px with 150 points, and stage B goes wrong from there. 16 random starts instead of 6 gave exactly the same result, so it is not an unlucky start: bad tracks among the extra points pull the fit off.

Runtime: at 256 px, rendering and tracking one arm takes about 40 s on the GPU, against 6-8 minutes for tracking on 4 CPU cores. At 512 px tracking takes about 60 s, longer when fits run alongside. The fit runs on the CPU and is now the slow part: about 50 s for 93 points, and many minutes for 300. TAPIR's chunk size shrinks with the input size so that it stays near 3.5 GB of GPU memory; 96-frame chunks at 512 px need about 10 GB.

Windows: recent PyTorch and MuJoCo wheels need an up-to-date Microsoft Visual C++ runtime. With an old one (14.26), torch 2.4.1+cu121 and mujoco 3.1.6 work.

### Next
- Make the stage-A fit robust to bad tracks when there are many points, so seed 1 stops diverging. For example, drop the worst tracks per channel before stage B, and make stage A reject implausible focal lengths.
- Use the zoomed tracks only where the first pass agrees with them, to get seed 2's gain without losing seed 0.
- Speed up the fit's Jacobian (sparse, or on the GPU) so that more points are practical.

## Two cameras (stereo rig)

From now on the arm is filmed by two cameras. `--cameras 2` adds a second camera at the same distance, `--cam-angle` degrees (default 45) further round the arm. Both film the same run.

What the second view changes (`ident/fit_multiview.py`):
- **Depth is measured, not inferred.** Points seen by both cameras are triangulated at every settled frame.
- **Robust stage A, in closed form.** For each channel's sweep, the rigid motion of its downstream points is fitted with RANSAC, so bad tracks are voted out instead of pulling the fit (the cause of the one-camera failures on arm 1). The rotations and translations give each joint's type, axis, axis point and gain directly. The joint type is chosen by comparing how well a revolute and a prismatic joint explain the 3D motion.
- **Stage B** bundle-adjusts reprojection error in both cameras over every frame. Its Jacobian is sparse (point columns are written analytically), so a 4-joint arm with 150-200 points fits in about 15 s instead of minutes.
- **Metric scale.** With a calibrated rig (`--rig calibrated`, the default: intrinsics plus the pose of camera 2 relative to camera 1, from one checkerboard session with OpenCV `stereoCalibrate`) the model comes out in metres. It is scored without the true scale. `--rig estimate` uses only the intrinsics and fits the relative pose too (from the essential matrix, then bundle adjustment); the scale is then the camera spacing.
- Points seen by only one camera are still used: their depth comes from the motion.
- In the simulator, a point picked in one view is found in the other from the known geometry. On a real rig this match comes from feature matching along the epipolar line.

### Results with perfect tracks (0.5 px noise)

| Benchmark (2 cameras, 45 deg apart, calibrated) | Arms passing gate | Worst axis error per arm | Worst axis position error | Scale error |
| --- | --- | --- | --- | --- |
| 4 revolute joints, seeds 0-9 | 10 / 10 | 0.05-0.20 deg | 0.01-0.04 % of arm | under 0.01 % |
| 4 joints, 25 % prismatic, seeds 0-9 | 10 / 10 | 0.05-0.20 deg | 0.01-0.04 % | under 0.01 % |
| 4 joints, 50 % prismatic, seeds 0-9 | 10 / 10 | 0.06-0.53 deg | 0.00-0.03 % | under 0.01 % |
| 6 joints, seeds 0-7 | 8 / 8 | 0.05-0.20 deg | 0.01-0.06 % | under 0.01 % |
| 4 joints, 50 % prismatic, rig estimated, seeds 0-5 | 6 / 6 | similar | similar | (camera spacing) |

One camera gave 26 of 28 with axis errors of 0.2-1.4 deg and needed the true scale. Seed 5, a one-camera failure, passes.

### Results with real TAPIR tracks

CPU run in progress (256 px, 125 commands, seeds 0-4). Seed 0: tree and types correct, worst axis errors 1.85, 1.85, 0.97 and 11.2 deg (one camera at 256 px: 1.7, 2.4, 2.0, 25 deg), metric scale off by 0.12 %. Seed 1 (the arm that diverged with one camera and many points): it now converges, with tree and types correct, worst axis errors 1.5, 0.1, 9.0 and 3.2 deg, scale off by 0.10 %. Tracking error on this arm was higher (3.3 px median).

With perfect tracks on exactly the same points and visibility, the same fit gives 0.05, 0.00, 0.01 and 0.04 deg. So the tracker is the limit. Measured against the simulator, TAPIR's tracks lag behind large motions: tracked displacements are 3-6 % shorter than the true ones (median along-motion error -0.5 to -1 px at 10-100 px displacement), which biases the gains low. The last link, with the fewest points, suffers most. Next: the zoomed last-link pass (`--zoom-last`, now also for two cameras) and 512 px tracking on the GPU.

### GPU results (RTX 3070, 512 px, 100 random commands, seeds 0-4)

Gate: tree and joint types correct, every axis < 4 deg, every axis position < 2 % of arm. Worst axis error per arm, deg:

| Setting | Arm 0 | Arm 1 | Arm 2 | Arm 3 | Arm 4 | Passing |
| --- | --- | --- | --- | --- | --- | --- |
| Two cameras | 7.1 | 7.6 | 12.4 | 1.0 | 5.8 | 1 / 5 |
| + `--zoom-last 100` | 4.3 | 2.0 | 5.8 | 1.3 | 2.3 | 3 / 5 |
| + `--iterate 3` (kept round) | 3.0 | 1.6 | 6.6 | 0.9 | 1.8 | 4 / 5 |

All positions stay under 2 % of arm length and the metric scale is within 0.17 %. The loop's first round cuts tracking error by 16-39 % (for example 1.47 -> 0.90 px on arm 2) and lowers every position error; the second round changes almost nothing, so on every arm the loop stopped after round 2 and kept round 1. Arm 2's last joint stays near 6.6 deg in every round even at 0.9 px tracking, so it is limited by how few points pin down that link, not by tracking. Known flaw: on arm 0, round 2 brought the last joint from 3.0 to 1.8 deg but barely moved the held-out pixel error, so the stop rule kept round 1. Note that the `--iterate` run holds 20 % of the random commands out of the fit, so its round 0 is not identical to the zoom-only run. Time per arm: about 12 min for tracking and the first fit, then about 12.5 min per extra round.

```bash
python scripts/run_demo.py --seed 0 --cameras 2                                    # perfect tracks
python scripts/run_demo.py --seed 0 --cameras 2 --tracker tapir --random-cmds 100  # TAPIR in both cameras
python scripts/run_demo.py --seed 0 --cameras 2 --tracker tapir --random-cmds 100 --size 512 --zoom-last 100   # GPU
python scripts/benchmark.py --seeds 0-9 --extra "--cameras 2"
```

## Real robots (URDFs)

`--robot NAME` swaps the random arm for a real robot's URDF, with its real meshes, joint layout and joint limits. Eleven arms are set up in `sim/urdf_robot.py`: UR3, UR5, UR10, Franka Panda, KUKA iiwa 7, xArm6, xArm7, Kinova Jaco (6 joints), Unitree Z1, SO-100 and SO-101. The URDF is used to simulate the robot and to score the result. The identification never sees it.

```bash
bash scripts/get_robots.sh        # about 210 MB from PyPI, into robots/ (not committed)
python scripts/run_demo.py --robot panda --cameras 2 --seen-points --place-camera
python scripts/run_demo.py --robot ur5 --cameras 2 --seen-points --place-camera --cube 0.08
python scripts/benchmark.py --robots all --seeds 0-1 --extra "--cameras 2 --seen-points --place-camera"
```

Results with simulated point positions (0.5 px noise). Gate: correct tree and joint types, axis error < 4 deg and position error < 2 % of arm on every joint.

| Setup | Runs passing | Worst axis error in passing runs | Worst position error in passing runs |
| --- | --- | --- | --- |
| Two cameras, only points they can see, cube on bare flanges, chosen viewpoint | **22 / 22** | 0.9 deg | 0.2 % |
| Two cameras, only points they can see, no cube, random viewpoint | 13 / 22 | 1.0 deg | 0.2 % |
| One camera with a known focal length, only points it can see, cube, chosen viewpoint (seed 0) | 8 / 11 | 1.7 deg | 0.2 % |
| The same with the focal length estimated (seed 0) | 6 / 11 | 1.7 deg | 1.0 % |
| One camera, points sampled all over the robot (as in the random-arm benchmark), old structure step | 21 / 22 | 1.3 deg | 0.3 % |

What real robots needed:
- **Something to see on the last link.** The UR arms, the iiwa and the xArms end in a flange a few centimetres wide that turns about its own centre. The camera gets 0 to 2 points on it, so the last joint cannot be measured. All 9 failures without help are on these arms, 8 of them on the last joint. `--cube 0.08` mounts an 8 cm patterned cube, which stands in for a gripper or a marker block. Arms that carry a gripper or hand (Panda, Kinova, Z1, SO-100/101) do not need it.
- **A viewpoint that shows every link.** `--place-camera` tries 24 random viewpoints and keeps the one where the least visible link covers the most pixels, as a person setting up the cameras would.
- **A better structure step.** A roll joint often points straight at the wrist, so everything past it moves only 1 to 3 px. The fixed 3 px threshold then split links at random and once swapped two joints (xArm7). The step now compares each point's motion over the whole sweep with the tracking noise, and lets clearly still points decide the joint order. Structure alone, one camera, with the cube and chosen viewpoint: 132 of 132 runs correct (128 before).

With one camera the failures are fits that settle in a wrong solution (every joint off), even though the tree and joint types are right. The second camera removes them.

### Real tracker on the 11 robots

TAPIR at 512 px on rendered video, two calibrated cameras, 100 random commands, on an RTX 3070 (30-45 min per arm):

```bash
python scripts/run_demo.py --robot ur5 --cube 0.08 --seed 0 --cameras 2 --place-camera --frame --tracker tapir --size 512 \
    --random-cmds 100 --zoom-last 100 --iterate 4 --stabilize --loss cauchy --f-scale 1.5
```

`--cube 0.08` on the UR arms, the iiwa and the xArms, none on the others. (The recordings below had a 6 cm cube on the xArms.)

> **These recordings showed misplaced link surfaces (found 2026-12-31).** On the PC's MuJoCo 3.1.6, a setting of ours
> drew every link's surface 7 to 21 cm away from where the URDF puts it, on all 11 robots. The joints themselves were in
> the right place and each surface moved rigidly with its link, so the errors below are real measurements, but of robots
> that look different from the real ones. The impossible-pose check used the same shapes. Fixed, and the simulator now
> stops if a link is drawn in the wrong place; all 11 robots are being recorded again.

**9, 8 and 9 of 11 robots pass the gate in three recordings** (4 deg, 2 % on every joint, and the right joint order and types): 26 of 33 in all. The command and settings are the same for all robots; each recording (`--seed 0`, `1`, `2`) has its own cameras, movement ranges and commands. Between the second and the third a last step was added (`ident/finish.py`): the joint order is checked again on the final tracks, and the first link's points are left out if that predicts held-out commands better. It had nothing to correct in the third recording, so it is not confirmed on new data yet. On the saved first two recordings it would have fixed the UR10 and the iiwa 7. Worst joint of each robot after re-tracking:

| Robot | Recording 1 | Recording 2 | Recording 3 | Passes |
| --- | --- | --- | --- | --- |
| SO-100 | 0.64 deg, 0.33 % | 0.29 deg, 0.33 % | 0.68 deg, 0.27 % | 3 of 3 |
| SO-101 | 0.49 deg, 0.23 % | 0.94 deg, 0.29 % | 0.85 deg, 0.24 % | 3 of 3 |
| UR3 | 1.26 deg, 0.65 % | 0.79 deg, 0.35 % | 0.24 deg, 0.58 % | 3 of 3 |
| UR5 | 2.29 deg, 1.59 % | 1.63 deg, 0.58 % | 1.07 deg, 1.39 % | 3 of 3 |
| xArm6 | 1.46 deg, 1.53 % | 2.55 deg, 1.62 % | 2.92 deg, 1.29 % | 3 of 3 |
| xArm7 | 1.51 deg, 1.26 % | 1.46 deg, 0.94 % | 1.64 deg, 1.24 % | 3 of 3 |
| Z1 | 2.96 deg, 0.65 % | 1.33 deg, 0.53 % | 1.22 deg, 0.45 % | 3 of 3 |
| UR10 | 2.10 deg, 0.90 % | 1.54 deg, 0.72 %, **joints 5 and 6 swapped** | 1.49 deg, 0.55 % | 2 of 3 |
| Panda | 3.85 deg, 1.03 % | **4.17 deg**, 1.07 % (joint 5) | **10.99 deg**, 1.27 % (joint 5) | 1 of 3 |
| Kinova | **5.00 deg**, 0.84 % (joint 6) | 3.21 deg, 0.81 % | 3.91 deg, 0.54 % | 2 of 3 |
| iiwa 7 | 1.92 deg, **2.58 %** (joint 1) | 2.05 deg, **3.25 %** (joint 1) | **4.54 deg, 2.87 %** (joint 5) | 0 of 3 |

Joint types are right in all 33 results and joint order in 32.

**Read this with care.** These are clean renders with a known camera calibration. The method was developed on some of these same robots (UR5, SO-101, Kinova). The Panda (joint 5) and the Kinova (joint 6) are weak on one joint near the wrist, and whether they pass depends on the recording. The iiwa 7 fails every time, on joint 1 or joint 5. On the Panda in recording 3, re-tracking lowered the held-out pixel error (3.26 to 1.68 px) while joint 5 got worse (8.5 to 11.0 deg), so pixel error alone does not catch it. Earlier versions passed 0 and then 4 of 11, on other recordings: the cameras were further away, and some commands put the arm through the floor or through itself.

**Against the published URDFs** (`scripts/compare_urdf.py`): our base is laid on the published one, then both URDFs get the same joint angles, inside the range the robot moved in. Typical distance between the two hands (median over 500 poses), mm:

| Robot | Arm length | Recording 1 | Recording 2 | Recording 3 |
| --- | --- | --- | --- | --- |
| SO-100 | 529 | 0.8 | 0.3 | 1.0 |
| SO-101 | 490 | 0.8 | 0.7 | 0.9 |
| UR3 | 851 | 1.9 | 1.1 | 1.5 |
| UR5 | 1245 | 6.8 | 4.0 | 5.0 |
| UR10 | 1757 | 5.7 | 9.4 | 3.4 |
| xArm6 | 819 | 3.9 | 6.4 | 3.6 |
| xArm7 | 875 | 5.8 | 2.9 | 4.2 |
| Z1 | 942 | 3.0 | 2.3 | 2.1 |
| Panda | 1103 | 8.5 | 4.5 | 23.8 |
| Kinova | 1137 | 4.9 | 4.1 | 4.3 |
| iiwa 7 | 1159 | 5.2 | 10.3 | 5.9 |

The UR10 in recording 2 has two joints swapped; the Panda in recording 3 has the bad joint 5. Over the 67 joints of recording 3, the axis angle is off by 0.33 deg (median; 90 % are within 1.7), the axis position by 1.9 mm (5.5) and the length between joints by 1.5 mm (5.7). Our URDF has the joints only, not the meshes, masses or true joint limits.

What made the difference:
- **The fit.** An exact solver, a start for every joint from its own sweep, and points that can move to the link that explains them best (0 to 4 of 11 on the same recordings).
- **Stabilized re-tracking (`--iterate N --stabilize`).** TAPIR reports 1 to 5 % less motion than there is, alike for all points of a link, which shifts the axes. After a first fit, each link is tracked again in a picture that moves, turns and scales with it as the model predicts, so the error is a few percent of a small number. It lowered the worst position error in all 33 results. The worst axis got worse in seven of them.
- **Two picture sizes.** Close-ups alone lost most views of the outer links (the UR5's wrist went from 3.0 to 9.5 deg). A wider picture fills in, and the first pass stays at low weight where both are unsure.
- **Cameras closer (`--frame`)**, so that the arm fills the image over all its commands. Tested alone at low resolution it was a mixed result.

A run whose first pass is saved in `outputs/cache` goes on from there, so changes to the re-tracking take about 15 min per arm.

Limits of this test: the arms are simulated, gravity and self-collision are off, the robot mask comes from the simulator, and commands that hit the floor or the arm itself are replaced (`sim/feasible.py`), which a real run must do too.

## Known limits and next steps

- **Local minima.** Stage A can lock onto a wrong axis for a joint, as on seed 5 with the closer camera. Multi-start in stage B, or rechecking joints with a high residual, is the next fix.
- **Quasi-static commands.** Each command is held until the arm settles. Delays, velocity and torque commands, backlash and coupled joints are phase 4.
- **Scale.** One camera needs one known length. A calibrated stereo rig gives metres directly.
- **Serial chains and trees only.** Closed loops and soft robots need the Jacobian-field fallback described in the plan.

## Realistic camera footage (good webcam), 2026-12-29

Simulated camera realism (`--realism low|high`: random lighting and shadows, auto-exposure, flicker, white balance,
vignetting, defocus, motion blur, sensor noise, grain, JPEG compression). The setup will use a good webcam, so
`--realism low` is the target. Impossible poses (a link below the floor or through another link) are never commanded.

```bash
python scripts/run_demo.py --seed S --cameras 2 --tracker tapir --random-cmds 100 --size 512 --zoom-last 100 \
    --realism low --fovy 30 --loss cauchy --f-scale 0.7 --iterate 1 --stabilize      # RTX 3070, about 25-30 min per arm
```

Worst axis error per arm (seeds 0-4), pass = every axis within 4 deg and every position within 2 % of arm length:

| Setup | 0 | 1 | 2 | 3 | 4 | Pass |
|---|---|---|---|---|---|---|
| Clean renders, earlier pipeline | 3.0 | 1.6 | 6.6 | 0.9 | 1.8 | 4/5 |
| Good webcam, normal view, `--iterate 3` | 12.1 | 3.3 | 13.2 | 1.8 | 6.4 | 1/5 |
| + arm framed larger (`--fovy 30`), impossible poses removed, no iteration | 6.9 | 2.2 | 12.9 | 1.3 | 11.7 | 2/5 |
| same tracks, `--loss cauchy --f-scale 0.7` | 5.8 | 1.6 | 2.8 | 0.7 | 4.07 | 3/5 |
| + `--iterate 2 --stabilize` (per-link re-tracking) | **0.38** | **0.73** | **0.43** | **0.31** | **0.48** | **5/5** |

With the final settings every arm also passes the stricter gate (axis under 2 deg, position under 1 %); positions are
0.15-0.25 % of arm length, tracking error 0.3-0.5 px median (90 % within 1.2-3.9 px). The re-tracking keeps only
confident points: 21-68 % of points stay visible. The second round never changed an axis by more than 0.05 deg, so `--iterate 1` is the recommended setting.

Tried and rejected: tracking on moving-pixel edges (`--edges`, see `docs/research/2026-12-29-edges.md`), denoising
(`--denoise`, 1-2 deg better on the cheap webcam only), slower moves (`--move-s 2`, no gain).

Confirmation on five new arms nothing was tuned on (seeds 5-9, `--iterate 1`, same settings otherwise), 2026-12-30:
worst axis 0.20, 0.27, 0.30, 0.32, 0.11 deg; worst position 0.26, 0.32, 0.19, 0.36, 0.27 % of arm; 5/5 pass both gates,
joint tree, order and types right on all; tracking 0.46-0.59 px median, 90 % within 1.5-2.2 px; 26-38 min per arm
(GPU shared). Guardrail (points each joint moves, seen in 3 or more commands): lowest 52, every joint above 10.
So 10 of 10 random arms pass on good-webcam footage.

**Output.** The model's only output is `robot.urdf` (user decision, 2026-12-30). In simulation `run_demo.py` also writes
`metrics.json`, which scores that URDF against the true geometry and is not part of the output.
