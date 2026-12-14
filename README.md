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

# phase 3: real tracker on rendered video (needs EGL rendering)
pip install -r requirements-tapir.txt && pip install --no-deps git+https://github.com/google-deepmind/tapnet
bash scripts/get_tapir_checkpoint.sh
python scripts/run_demo.py --seed 0 --tracker tapir --loss cauchy --f-scale 1.5
```

Each run writes `outputs/seed<N>/robot.urdf`, `dh.csv` and `metrics.json`. Example outputs are in `docs/`.

## Layout

```
selfmodel/sim/robot_gen.py      random serial arm -> MJCF, hidden command model (gain, offset, channel shuffle)
selfmodel/sim/record.py         MuJoCo robot + camera, oracle point tracks, ground truth
selfmodel/ident/excite.py       excitation schedule, data collection
selfmodel/ident/structure.py    links and kinematic tree from sweeps
selfmodel/ident/kinematics.py   PoE kinematics in torch
selfmodel/ident/fit.py          stage A per-channel fits, stage B bundle adjustment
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

Runtime: TAPIR takes about 6-8 minutes per arm on 4 CPU cores. On a GPU it should take well under a minute.

### Next (GPU)
- Run TAPIR at 512 px, or use TAPNext, for precision.
- Track more points on the distal links: zoom the crop on the link, or choose excitation poses that face the camera.
- Weight observations by the tracker's own uncertainty.

## Known limits and next steps

- **Local minima.** Stage A can lock onto a wrong axis for a joint, as on seed 5 with the closer camera. Multi-start in stage B, or rechecking joints with a high residual, is the next fix.
- **Quasi-static commands.** Each command is held until the arm settles. Delays, velocity and torque commands, backlash and coupled joints are phase 4.
- **Scale.** Scale needs one known length, a depth camera or a second view.
- **Serial chains and trees only.** Closed loops and soft robots need the Jacobian-field fallback described in the plan.
