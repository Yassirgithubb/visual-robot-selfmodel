# visual-robot-selfmodel

**Film a robot arm with two cameras, send it commands, and get its URDF.**

The method is never told the robot's drawing, its link lengths, or which motor drives which joint. It works those out from the video and the commands alone, and writes them to one URDF file.

![The recovered URDF drawn over the published one on 11 robot models](docs/images/urdf_vs_published.png)

*Green: the published URDF. Orange: ours, recovered from simulated video. The robots are rendered for this figure and are not frames from the recorded video.*

## Results so far

| Test | Video | Arms that pass | Worst joint axis | Worst joint position |
| --- | --- | --- | --- | --- |
| 11 real robot models | clean, simulated | **11 of 11** | 2.35° | 1.54 % of arm length |
| 10 random 4-joint arms | good webcam, simulated | **10 of 10** | 0.73° | 0.36 % of arm length |

An arm passes when its joint order and joint types are right, **every** joint axis is within 4°, and **every** axis position is within 2 % of the arm's length. One bad joint fails the arm.

> **No real camera has been used yet.** The 11 robots are published URDF models filmed in the MuJoCo simulator, once each, with a known camera calibration. Some of them were also used while developing the method.

### 11 real robot models

![Worst joint axis and position error for each of the 11 robots, all inside the limits](docs/images/results_robots.png)

At the same joint angles, the hand of our URDF is typically 0.5 to 4.3 mm away from the hand of the published one, on arms 49 to 176 cm long. Over all 67 joints, the median error is 0.22° for the axis and 1.5 mm for its position.

<details>
<summary>Numbers for each robot</summary>

| Robot | Worst axis | Worst position | Typical hand gap |
| --- | --- | --- | --- |
| SO-101 | 0.43° | 0.48 % | 0.5 mm |
| SO-100 | 0.71° | 0.27 % | 0.6 mm |
| xArm6 | 0.84° | 0.39 % | 1.2 mm |
| UR3 | 0.32° | 0.61 % | 1.3 mm |
| UR10 | 0.87° | 0.49 % | 1.7 mm |
| KUKA iiwa 7 | 0.70° | 0.59 % | 2.2 mm |
| xArm7 | 0.74° | 1.11 % | 2.3 mm |
| Kinova Jaco | 0.74° | 0.87 % | 3.2 mm |
| Franka Panda | 2.12° | 0.82 % | 3.5 mm |
| Unitree Z1 | 2.35° | 0.90 % | 3.8 mm |
| UR5 | 0.64° | 1.54 % | 4.3 mm |

The hand gap is the median over 500 random poses. The picture at the top was computed in a separate run, so a value there can differ by 0.1 mm.

</details>

### Random arms on webcam-like video

The simulator can add what a good webcam adds: noise, blur, flicker, changing exposure and JPEG compression. The arm is also framed larger.

![The same arm in clean video and in simulated good-webcam video](docs/images/webcam_footage.png)

The first try passed 1 arm of 5. Following each link a second time, guided by the first fit, brought that to 5 of 5. Five new arms that the method was never tuned on then passed too.

![Worst joint axis of each random arm at each stage of the method](docs/images/results_webcam.png)

*Each dot is one arm. In the first row, one arm is inside the axis limit but fails on position.*

## How it works

![Points tracked on a moving arm in both cameras](docs/images/tracking.gif)

*First tracking pass on simulated webcam video, seen by both cameras. Dots are tracked points and white crosses are their true positions.*

1. **Move.** Send one command at a time, then 100 random mixes.
2. **Track.** Pick up to 150 spots per camera and follow them with [BootsTAPIR](https://github.com/google-deepmind/tapnet), DeepMind's point tracker. This is the only neural network, and it is used as published.
3. **Group.** Points that react to the same commands sit on the same link. This also gives the order of the joints.
4. **Go to 3D.** The two views together give each point's position in metres.
5. **Fit.** Find each joint's type, axis and gain from how its points move, voting out bad tracks. Then refine everything together against both videos (bundle adjustment).
6. **Track again.** Follow each link in a close-up that moves with it, as the first fit predicts, and fit again.
7. **Write the URDF.**

![Three steps on the SO-101: grouping points, voting out bad tracks, finding joint axes](docs/images/method_so101.png)

*The SO-101 after the first tracking pass, before the second one improves it.*

**Why two cameras?** One camera cannot see motion along its own line of sight, so depth has to be guessed. With two, a spot seen in camera 1 must lie on a known line in camera 2, and where the two lines of sight cross is its position in 3D.

![One spot on the gripper seen by both cameras](docs/images/two_cameras.png)

## Try it

> The code on `main` is the first prototype: one camera and simulated point positions. The two-camera version behind the results above is on the [`claude/stereo-rig`](https://github.com/Yassirgithubb/visual-robot-selfmodel/tree/claude/stereo-rig) branch.

```bash
git clone -b claude/stereo-rig https://github.com/Yassirgithubb/visual-robot-selfmodel
cd visual-robot-selfmodel
pip install -r requirements.txt

# quick check on a CPU: two cameras, simulated point positions
python scripts/run_demo.py --seed 0 --cameras 2

# with the real tracker (GPU; tested on an RTX 3070 with 8 GB)
pip install -r requirements-tapir.txt && pip install --no-deps git+https://github.com/google-deepmind/tapnet
bash scripts/get_tapir_checkpoint.sh
python scripts/run_demo.py --seed 0 --cameras 2 --tracker tapir --random-cmds 100 --size 512 --zoom-last 100 \
    --realism low --fovy 30 --loss cauchy --f-scale 0.7 --iterate 1 --stabilize      # about 25-40 min

# a real robot model
bash scripts/get_robots.sh        # downloads about 210 MB of URDFs and meshes
python scripts/run_demo.py --robot so101 --seed 3 --cameras 2 --place-camera --frame --tracker tapir --size 512 \
    --random-cmds 100 --zoom-last 100 --iterate 4 --stabilize --loss cauchy --f-scale 1.5
```

Each run writes `robot.urdf`. In simulation it also writes `metrics.json`, which scores that URDF against the true robot. See an [example URDF](docs/example_robot_seed0.urdf).

## Limits and next steps

- **Next test:** the 11 robot models on webcam-like video. After that, a real arm filmed with two webcams.
- **What the simulator still provides:** the robot's outline in the picture, the camera calibration, and the matching of points between the two cameras. A real setup has to replace these.
- **The last link needs visible texture.** On arms that end in a bare flange, the tests mount an 8 cm patterned cube.
- **The URDF holds the joints only.** It has no meshes, masses or true joint limits.
- **Slow moves only.** The arm settles after each command, so delays, backlash and coupled joints are not modelled.

All benchmarks, settings and ideas that did not work are in the [detailed results log](docs/results.md).

## Credits

Built with [MuJoCo](https://github.com/google-deepmind/mujoco) and [TAPIR / BootsTAPIR](https://github.com/google-deepmind/tapnet). The robot models come from [example-robot-data](https://github.com/Gepetto/example-robot-data) and [PyBullet](https://github.com/bulletphysics/bullet3). They are downloaded by a script, not stored here, and each keeps its own licence.
