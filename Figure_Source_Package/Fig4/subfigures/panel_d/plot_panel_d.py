import csv
import os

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
    "text.color": "#000000",
})

bands = []
labels = []
w_ml = []
w_mom = []
cov_ml = []
cov_mom = []
with open(os.path.join(BASE_DIR, "band_width_coverage.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        bands.append(int(row["band"]))
        labels.append(row["depth_band"])
        w_ml.append(float(row["width_ml"]))
        w_mom.append(float(row["width_moment"]))
        cov_ml.append(float(row["cover_ml"]))
        cov_mom.append(float(row["cover_moment"]))

summary = {}
with open(os.path.join(BASE_DIR, "width_summary.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        summary[row["variant"]] = float(row["width_mean"])

c_blue = "#1F5AA6"
c_blue_fill = "#5B9BD5"
c_blue_edge = "#1F4E79"
c_red = "#C82423"
c_red_fill = "#D95F59"
c_red_edge = "#8E1B1A"

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(4.7, 3.3), dpi=300,
    gridspec_kw={"width_ratios": [36, 29], "wspace": 0.12},
)
fig.patch.set_facecolor("#FFFFFF")

ax1.set_facecolor("#FFFFFF")
ax1.set_axisbelow(True)
ax1.set_xlim(0.0, 10.8)
ax1.set_ylim(5.55, -2.05)
ax1.set_xticks([0, 2, 4, 6, 8, 10])
ax1.set_yticks(bands)
ax1.set_yticklabels(labels)
ax1.tick_params(axis="both", which="major", length=3.5, width=0.75, labelsize=8.8)
ax1.xaxis.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4")
ax1.yaxis.grid(False)

bh = 0.28
gap = 0.05
for bi in bands:
    ax1.barh(bi - (bh + gap) / 2.0, w_ml[bi], height=bh, facecolor=c_blue_fill, edgecolor=c_blue_edge, linewidth=0.75, zorder=3.0)
    ax1.barh(bi + (bh + gap) / 2.0, w_mom[bi], height=bh, facecolor=c_red_fill, edgecolor=c_red_edge, linewidth=0.75, zorder=3.2)

ax1.plot([summary["v1_ml"], summary["v1_ml"]], [-0.52, 5.55], color=c_blue, lw=1.0, ls=(0, (3, 2.5)), zorder=4.0)
ax1.plot([summary["v2_moment"], summary["v2_moment"]], [-0.52, 5.55], color=c_red, lw=1.0, ls=(0, (5, 2.5)), zorder=4.0)

h1 = [
    Patch(facecolor=c_blue_fill, edgecolor=c_blue_edge, linewidth=0.7, label=f"ML banded ({summary['v1_ml']:.2f})"),
    Patch(facecolor=c_red_fill, edgecolor=c_red_edge, linewidth=0.7, label=f"Moment ({summary['v2_moment']:.2f})"),
]
leg1 = ax1.legend(
    handles=h1, loc="upper center", frameon=True, fancybox=False,
    edgecolor="#333333", facecolor="#FFFFFF", framealpha=1.0,
    fontsize=7.5, borderpad=0.4, labelspacing=0.35, handlelength=1.7,
)
leg1.get_frame().set_linewidth(0.75)

ax1.set_xlabel("95% width (m/s)", fontsize=9.8, labelpad=4.0)
ax1.set_ylabel("Depth band (m)", fontsize=9.8, labelpad=4.0)

ax2.set_facecolor("#FFFFFF")
ax2.set_axisbelow(True)
ax2.set_xlim(0.90, 1.00)
ax2.set_ylim(5.55, -2.05)
ax2.set_xticks([0.90, 0.95, 1.00])
ax2.set_xticklabels(["0.90", "0.95", "1.00"])
ax2.set_xticks([0.925, 0.975], minor=True)
ax2.set_yticks(bands)
ax2.set_yticklabels([])
ax2.tick_params(axis="both", which="major", length=3.5, width=0.75, labelsize=8.8)
ax2.tick_params(axis="x", which="minor", length=2.0, width=0.6, labelsize=0)
ax2.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4")

ax2.plot([0.95, 0.95], [-0.52, 5.55], color="#000000", lw=1.1, ls=(0, (4.5, 3)), zorder=2.4)

for bi in bands:
    ax2.plot([cov_ml[bi], cov_mom[bi]], [bi, bi], color="#444444", lw=1.25, zorder=2.8)

ys_ml = [bi - (0.09 if abs(cov_ml[bi] - cov_mom[bi]) < 0.002 else 0.0) for bi in bands]
ys_mom = [bi + (0.09 if abs(cov_ml[bi] - cov_mom[bi]) < 0.002 else 0.0) for bi in bands]

ax2.scatter(cov_ml, ys_ml, s=30, marker="s", facecolor=c_blue_fill, edgecolor=c_blue_edge, linewidths=0.85, zorder=3.8)
ax2.scatter(cov_mom, ys_mom, s=36, marker="o", facecolor=c_red_fill, edgecolor=c_red_edge, linewidths=0.90, zorder=4.4)

h2 = [
    Line2D([0], [0], color="none", marker="s", markersize=5.0,
           markerfacecolor=c_blue_fill, markeredgecolor=c_blue_edge, markeredgewidth=0.85,
           label="ML banded"),
    Line2D([0], [0], color="none", marker="o", markersize=5.4,
           markerfacecolor=c_red_fill, markeredgecolor=c_red_edge, markeredgewidth=0.90,
           label="Moment"),
    Line2D([0], [0], color="#000000", lw=1.05, ls=(0, (4, 3)), label="Nominal 0.95"),
]
leg2 = ax2.legend(
    handles=h2, loc="upper center", frameon=True, fancybox=False,
    edgecolor="#333333", facecolor="#FFFFFF", framealpha=1.0,
    fontsize=7.2, borderpad=0.35, labelspacing=0.28, handlelength=1.6,
)
leg2.get_frame().set_linewidth(0.75)

ax2.set_xlabel("Coverage", fontsize=9.8, labelpad=4.0)

fig.subplots_adjust(left=0.18, right=0.98, top=0.96, bottom=0.15)
fig.savefig(os.path.join(BASE_DIR, "panel_d.png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
