"""Draw the two result charts of the README from the numbers in docs/results.md.

    pip install matplotlib && python scripts/readme_charts.py        # writes docs/images/results_*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
INK, MUTED, GRID, BLUE = "#1f2328", "#59636e", "#e4e7eb", "#2a78d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK})

# worst joint of each robot: axis error (deg), axis position error (% of arm length); clean video, seed 3
ROBOTS = [("SO-101", 0.43, 0.48), ("SO-100", 0.71, 0.27), ("xArm6", 0.84, 0.39), ("UR3", 0.32, 0.61),
          ("UR10", 0.87, 0.49), ("iiwa 7", 0.70, 0.59), ("xArm7", 0.74, 1.11), ("Kinova Jaco", 0.74, 0.87),
          ("Panda", 2.12, 0.82), ("Z1", 2.35, 0.90), ("UR5", 0.64, 1.54)]
# worst axis error (deg) of each random arm, and arms passing (axis and position limits); simulated good-webcam video
STAGES = [("First try", 1, [12.1, 3.3, 13.2, 1.8, 6.4]),
          ("+ arm fills the picture", 2, [6.9, 2.2, 12.9, 1.3, 11.7]),
          ("+ stricter outlier handling", 3, [5.8, 1.6, 2.8, 0.7, 4.07]),
          ("+ each link tracked again", 5, [0.38, 0.73, 0.43, 0.31, 0.48]),
          ("Same method, 5 new arms", 5, [0.20, 0.27, 0.30, 0.32, 0.11])]


def clean(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)


def limit(ax, x, text):
    ax.axvline(x, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.annotate(text, (x, 1), xycoords=("data", "axes fraction"), xytext=(-5, 4), textcoords="offset points",
                ha="right", color=INK, fontsize=10)


fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), sharey=True)
for ax, k, lim, title, unit in ((axes[0], 1, 4, "Worst joint axis, degrees off", "°"),
                                (axes[1], 2, 2, "Worst joint position, % of arm length off", " %")):
    clean(ax)
    v = [r[k] for r in ROBOTS]
    ax.hlines(range(len(v)), 0, v, color=BLUE, lw=2, alpha=.35)
    ax.plot(v, range(len(v)), "o", color=BLUE, ms=9)
    for i, x in enumerate(v):
        ax.annotate(f"{x:.2f}{unit}", (x, i), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9.5, color=MUTED)
    ax.set_xlim(0, lim * 1.06)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=24)
    limit(ax, lim, f"limit {lim}{unit}")
axes[0].set_yticks(range(len(ROBOTS)), [r[0] for r in ROBOTS])
axes[0].invert_yaxis()
fig.tight_layout(w_pad=2.5)
fig.savefig(OUT / "results_robots.png", dpi=170, facecolor="white")

fig, ax = plt.subplots(figsize=(10, 3.7))
clean(ax)
for i, (_, passed, v) in enumerate(STAGES):
    ax.plot(v, [i] * 5, "o", color=BLUE, ms=10, mec="white", mew=1.5)
    ax.annotate(f"{passed} of 5 pass", (1.02, i), xycoords=("axes fraction", "data"), va="center", fontweight="bold")
ax.set_yticks(range(len(STAGES)), [s[0] for s in STAGES])
ax.set_ylim(4.5, -.5)
ax.set_xscale("log")
ax.set_xlim(.09, 20)
ax.set_xticks([.1, .3, 1, 3, 10], ["0.1°", "0.3°", "1°", "3°", "10°"])
ax.minorticks_off()
ax.set_xlabel("Worst joint axis of each arm, degrees off (log scale)")
limit(ax, 4, "limit 4°")
fig.tight_layout()
fig.savefig(OUT / "results_webcam.png", dpi=170, facecolor="white", bbox_inches="tight")
