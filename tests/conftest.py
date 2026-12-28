import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Headless rendering on Linux. Must be set before any test module imports mujoco.
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
