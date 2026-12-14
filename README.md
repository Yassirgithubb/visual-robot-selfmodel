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

## Known limits and next steps

- **Oracle tracks.** The next phase swaps in a frozen point tracker (CoTracker family) and segmenter (SAM 2 family) on rendered video. It also has to handle occlusion and track drift. The fit already uses a robust `soft_l1` loss.
- **Quasi-static commands.** Each command is held until the arm settles. Delays, velocity and torque commands, backlash and coupled joints are phase 4.
- **Scale.** Scale needs one known length, a depth camera or a second view.
- **Serial chains and trees only.** Closed loops and soft robots need the Jacobian-field fallback described in the plan.
