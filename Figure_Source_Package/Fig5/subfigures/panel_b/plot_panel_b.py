import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import gaussian_kde

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.85,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "text.color": "#000000",
})

scene_cov = []
with open(os.path.join(BASE_DIR, "scene_coverage.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        scene_cov.append(float(row["cov_pw"]))
scene_cov = np.array(scene_cov, dtype=float)

with open(os.path.join(BASE_DIR, "coverage_summary.csv"), "r", encoding="utf-8") as f:
    srow = next(csv.DictReader(f))
    mean_cov = float(srow["mean_cov"])
    nominal = float(srow["nominal"])

c_blue_fill = "#5B9BD5"
c_blue_edge = "#1F4E79"
c_red = "#C82423"

bins = np.linspace(0.835, 1.000, 18)
counts, edges = np.histogram(scene_cov, bins=bins)
widths = np.diff(edges)
kde = gaussian_kde(scene_cov, bw_method=0.38)
xs = np.linspace(0.832, 1.000, 320)
ys_kde = kde(xs) * len(scene_cov) * float(widths[0])

fig, ax = plt.subplots(figsize=(4.4, 3.35), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#FFFFFF")
ax.set_axisbelow(True)

ax.set_xlim(0.830, 1.005)
ax.set_ylim(0.0, 28.0)
ax.set_xticks([0.84, 0.88, 0.92, 0.96, 1.00])
ax.set_xticklabels(["0.84", "0.88", "0.92", "0.96", "1.00"])
ax.set_xticks([0.86, 0.90, 0.94, 0.98], minor=True)
ax.set_yticks([0, 5, 10, 15, 20, 25])
ax.tick_params(axis="both", which="major", length=3.5, width=0.75, labelsize=9.0)
ax.tick_params(axis="x", which="minor", length=2.0, width=0.6, labelsize=0)
ax.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4")

ax.bar(
    edges[:-1], counts, width=widths, align="edge",
    facecolor=c_blue_fill, edgecolor=c_blue_edge, linewidth=0.75, zorder=2.5,
)
ax.plot(xs, ys_kde, color=c_red, lw=1.75, zorder=4.0)
ax.axvline(nominal, color="#000000", lw=1.1, ls=(0, (4.5, 3)), zorder=4.5)
ax.axvline(mean_cov, color=c_red, lw=1.05, ls="-", zorder=4.4)

handles = [
    Patch(facecolor=c_blue_fill, edgecolor=c_blue_edge, linewidth=0.75, label=f"Scene histogram ($n = {len(scene_cov)}$)"),
    Line2D([0], [0], color=c_red, lw=1.6, label="Gaussian KDE"),
    Line2D([0], [0], color="#000000", lw=1.1, ls=(0, (4.5, 3)), label="Nominal 0.95"),
    Line2D([0], [0], color=c_red, lw=1.05, label=f"Scene mean ({mean_cov:.3f})"),
]
leg = ax.legend(
    handles=handles, loc="upper left", frameon=True, fancybox=False,
    edgecolor="#333333", facecolor="#FFFFFF", framealpha=1.0,
    fontsize=7.7, borderpad=0.45, labelspacing=0.4, handlelength=2.0,
)
leg.get_frame().set_linewidth(0.75)

ax.set_xlabel("Per-scene empirical coverage", fontsize=9.8, labelpad=4.0)
ax.set_ylabel("Number of test scenes", fontsize=9.8, labelpad=4.0)

fig.tight_layout()
fig.savefig(os.path.join(BASE_DIR, "panel_b.png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
