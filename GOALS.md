# Goals (targets set 2026-12-29, due Thursday 2026-12-31)

Pass gate used everywhere: every joint axis within 4 deg and every axis position within 2 % of arm length,
scored against the simulator's true geometry (or the URDF).

## Project goals, in priority order

### 1. Learn a robot's geometry from realistic two-camera video and commands alone
- **Outcome:** someone with two webcams gets a correct kinematic model (URDF) of their arm.
- **Metric:** arms passing the gate, 5 random 4-joint arms (seeds 0-4), two cameras, realistic footage.
- **Baseline (2026-12-29):** good webcam 1/5 (normal view). Clean renders 4/5. The setup uses a good webcam (user, 2026-12-29), so cheap-webcam footage is no longer a target.
- **Target:** good webcam 4/5 by Thursday 2026-12-31. **Met 2026-12-29: 5/5** (worst axis 0.31-0.73 deg); confirmed 2026-12-30 on new seeds 5-9: 5/5 (0.11-0.32 deg), with `--fovy 30 --loss cauchy --f-scale 0.7 --iterate 2 --stabilize`.
- **Guardrail:** clean renders stay at 4/5 or better; the joint tree and joint types stay right on every arm (5/5 today).
- **Method:** `python scripts/run_demo.py --seed S --cameras 2 --tracker tapir --random-cmds 100 --size 512 --zoom-last 100 --realism low --fovy 30` (impossible poses removed by default) for S = 0..4, on the 3070.

### 2. Work on real robot designs, not only random arms
- **Outcome:** the method holds on the arms people actually own.
- **Metric:** of the 11 real URDF arms (UR3/5/10, Panda, iiwa, xArm6/7, Jaco, Z1, SO-100, SO-101), how many pass the gate with real tracking.
- **Baseline (2026-12-29):** 4/11 (saved 512 px tracks refitted with the newest fit, clean renders).
- **Target:** 8/11 on clean renders by Thursday 2026-12-31, then a first number on realistic footage. **Met 2026-12-30: 9/11** on clean renders (seed 0; Kinova and iiwa 7 fail; tree and types right on 11/11). See the README on claude/project-thread-05f465.
- **Guardrail:** tree and joint types right on 11/11.
- **Method:** the real-robot thread's batch (`run_demo.py --robot NAME ...`, `refit_all.py`).

### 3. Control the robot with the learned model
- **Outcome:** the learned model can send the arm where it is asked to go.
- **Metric:** median open-loop reaching error, % of arm length, with the learned model.
- **Baseline:** unknown for the two-camera, realistic setup. Measuring it is the first task.
- **Target:** to agree once measured.
- **Guardrail:** goal 1's pass count.
- **Method:** the reaching metric printed by `run_demo.py`.

### 4. Stay cheap
- **Outcome:** anyone can reproduce it.
- **Metric:** hardware needed and run time per arm.
- **Baseline (2026-12-29):** two webcams (simulated) and one RTX 3070; 35-60 min per arm.
- **Target:** no extra hardware; 60 min or less per arm.
- **Guardrail:** goal 1.
- **Method:** wall time printed by `run_demo.py`.

## Subsystem goals

### Tracking (supports goal 1)
- **Metric:** tracked vs true point error on arm 0, good webcam, 512 px: median and 90th percentile, px.
- **Baseline (2026-12-29):** unknown on the good webcam alone; the 5-arm runs give 1.3-2.3 px typical and 8.5-11 px at 90 %. Clean: 0.45 / 4.4 px.
- **Target:** 90th percentile 3 px or less on the good webcam.
- **Guardrail:** for every joint, at least 10 points that the joint moves (its link and every link after it), in every camera, each seen in 3 or more commands. Replaced "80 % of points visible" on 2026-12-30 with the user's approval, because the accurate per-link re-tracking keeps only the confident 21-68 % of points. Counted per joint rather than per link because a short first link can hold only 1-8 points while its joint, fixed by everything it moves, still comes out within 0.12 deg.
- **Guardrail method:** `points_per_link` in `metrics.json` from `run_demo.py`.
- **Method:** `python scripts/tracking_video.py --seed 0 --realism low --size 512`.

### Fit (supports goals 1 and 2)
- **Metric:** worst axis error with the tracker's tracks minus worst axis error with perfect tracks on the same points.
- **Baseline:** unknown with the newest fit. Measure on the saved tracks first.
- **Target:** under 1 deg.
- **Guardrail:** fit time 5 min or less per arm.
- **Method:** `--tracker oracle --seen-points` vs `--tracker tapir` on the same seed.
