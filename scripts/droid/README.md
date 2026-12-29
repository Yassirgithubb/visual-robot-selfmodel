# Real arm video: DROID (work in progress)

DROID raw episodes (Franka, two fixed outside ZED 2 cameras, joint angles) download from public GCS:
`selfmodel/real/droid.py` (`list_episodes`, `download`, `load`, `view_score`). The published Franka kinematics
in `selfmodel/real/franka.py` are used only for scoring.

`selfmodel/ident/fit_free.py` identifies a serial arm from free motion (all joints moving at once, commands =
measured joint angles), with growing time windows and per-point link assignment.

Status (episode AUTOLab 2023-07-07 09:43:39, "pour with a cup"):
- `synthetic_free_motion.py`: simulated tracks on DROID's real joint log, wrist links only, each point seen by one
  camera, occlusions and 25 % junk tracks: all 7 axes within 0.16 deg, 93 % of points on the right link.
- Real TAPIR tracks (256 px, CPU): the fit does not converge yet. Long tracks drift on the white, close, fast
  arm (only 30 % of observations within 5 px of the true geometry). Short tracks (`track_short.py`, new points
  every 20 frames, kept for ±25 frames) raise that to 58 %, still not enough. The video lags the joint log by
  about one frame. Paths in these scripts point at /tmp/droid; adjust them.
