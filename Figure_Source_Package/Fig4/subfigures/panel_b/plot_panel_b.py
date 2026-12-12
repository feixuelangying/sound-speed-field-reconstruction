import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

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

bands = []
labels = []
ratios = []
with open(os.path.join(BASE_DIR, "band_inflation_ratio.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        bands.append(int(row["band"]))
        labels.append(row["depth_band"])
        ratios.append(float(row["inflation_ratio"]))

c_blue_fill = "#5B9BD5"
c_blue_edge = "#1F4E79"
c_teal_fill = "#78C2B4"
c_teal = "#167D6B"

fig, ax = plt.subplots(figsize=(4.4, 3.3), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#FFFFFF")
ax.set_axisbelow(True)

ax.set_xlim(0.0, 6.70)
ax.set_ylim(5.55, -0.55)
ax.set_xticks([0, 1, 2, 3, 4, 5, 6])
ax.set_xticks([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], minor=True)
ax.set_yticks(bands)
ax.set_yticklabels(labels)
ax.tick_params(axis="both", which="major", length=3.5, width=0.75, labelsize=9.0)
ax.tick_params(axis="x", which="minor", length=2.0, width=0.6, labelsize=0)
ax.xaxis.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4")
ax.yaxis.grid(False)

for bi, r in zip(bands, ratios):
    if r >= 1.0:
        fc, ec = c_blue_fill, c_blue_edge
    else:
        fc, ec = c_teal_fill, c_teal
    ax.barh(bi, r, height=0.56, facecolor=fc, edgecolor=ec, linewidth=0.85, zorder=3.0)
    ax.text(
        r + 0.11, bi, f"{r:.2f}\u00d7",
        fontsize=8.6, fontweight="bold" if bi == 1 else "normal",
        color="#000000", va="center", ha="left", zorder=5.0,
    )

ax.axvline(1.0, color="#000000", lw=1.15, ls=(0, (4, 3)), zorder=4.0)

handles = [
    Patch(facecolor=c_blue_fill, edgecolor=c_blue_edge, linewidth=0.75, label="Inflation (> 1.0\u00d7)"),
    Patch(facecolor=c_teal_fill, edgecolor=c_teal, linewidth=0.75, label="Contraction (< 1.0\u00d7)"),
    Line2D([0], [0], color="#000000", lw=1.1, ls=(0, (4, 3)), label="Unity ratio (1.0\u00d7)"),
]
leg = ax.legend(
    handles=handles, loc="lower right", frameon=True, fancybox=False,
    edgecolor="#333333", facecolor="#FFFFFF", framealpha=1.0,
    fontsize=7.6, borderpad=0.45, labelspacing=0.4, handlelength=1.9,
)
leg.get_frame().set_linewidth(0.75)

ax.set_xlabel(r"Variance inflation ratio ($\sigma^2_{\mathrm{ML}} / \sigma^2_{\mathrm{mom}}$)", fontsize=10.0, labelpad=4.0)
ax.set_ylabel("Depth band (m)", fontsize=10.0, labelpad=4.0)

fig.tight_layout()
fig.savefig(os.path.join(BASE_DIR, "panel_b.png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
