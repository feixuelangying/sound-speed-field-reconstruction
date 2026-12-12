import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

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
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

band_labels, vals = [], []
with open(os.path.join(BASE_DIR, "variance_reduction_by_band.csv"), "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        band_labels.append(r["band_label"])
        vals.append(float(r["var_reduction_pct"]))

with open(os.path.join(BASE_DIR, "variance_reduction_summary.json"), "r", encoding="utf-8") as f:
    summary = json.load(f)

overall_vr = float(summary["overall_var_red_pct"])
ys = np.arange(len(band_labels), dtype=float)

fig, ax = plt.subplots(figsize=(4.6, 3.65))
ax.set_axisbelow(True)
ax.xaxis.grid(True, which="major", linestyle="--", linewidth=0.55, color="#D4D4D4")

ax.barh(ys, vals, height=0.56, facecolor="#5B9BD5", edgecolor="#1F4E79", linewidth=0.9, zorder=3)
ax.axvline(overall_vr, color="#C82423", linewidth=1.15, linestyle=(0, (4.5, 2.6)), alpha=0.92, zorder=4)

for bi, val in enumerate(vals):
    ax.text(
        val + 1.8,
        float(bi),
        f"{val:.1f}%",
        fontsize=8.4,
        fontweight="bold" if bi == len(vals) - 1 else "normal",
        color="#000000",
        ha="left",
        va="center",
        zorder=5,
    )

ax.set_xlim(0.0, 102.0)
ax.set_ylim(5.55, -0.55)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xticklabels(["0", "20", "40", "60", "80", "100"], fontsize=8.8)
ax.set_xticks([10, 30, 50, 70, 90], minor=True)
ax.set_yticks(ys)
ax.set_yticklabels(band_labels, fontsize=8.8)
ax.set_xlabel("Residual variance reduction (%)", fontsize=9.8, labelpad=4)
ax.set_ylabel("Depth band (m)", fontsize=9.8, labelpad=5)

handles = [
    Patch(facecolor="#5B9BD5", edgecolor="#1F4E79", lw=0.8, label="Depth-band reduction"),
    Line2D([0], [0], color="#C82423", lw=1.15, ls=(0, (4.0, 2.2)), label=f"Overall mean ({overall_vr:.1f}%)"),
]
leg = ax.legend(
    handles=handles,
    loc="upper right",
    frameon=True,
    facecolor="#FFFFFF",
    edgecolor="#333333",
    framealpha=1.0,
    fancybox=False,
    fontsize=7.9,
    handlelength=1.9,
    borderpad=0.45,
    labelspacing=0.38,
)
leg.get_frame().set_linewidth(0.65)

out_path = os.path.join(BASE_DIR, "panel_c_variance_reduction.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
